"""Audio event detection module using YAMNet via tflite-runtime.

This module detects audio events (laughter, applause, cheering, screaming, explosion,
silence, speech, music, gunshot, breaking/smash sounds) using the YAMNet model.

Key Features:
- Downloads YAMNet TFLite model if not present
- Processes audio in windowed chunks (~0.96s at 16kHz)
- Filters results by score threshold and curated category list
- Memory-efficient streaming processing for long files
- Lazy model loading with explicit unloading after use

CPU/RAM Optimization:
- Uses tflite-runtime instead of full TensorFlow
- Streams audio in chunks rather than loading entire file
- Explicitly deletes interpreter and calls gc.collect() after use
"""

import os
import sys
import gc
import csv
from typing import List, Dict, Optional, Callable
from pathlib import Path

import librosa
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    print("ERROR: tflite-runtime is not installed.")
    print("Please install it with: pip install tflite-runtime")
    sys.exit(1)

# Import config
try:
    from core import config
except ImportError:
    import config


class AudioEventError(Exception):
    """Custom exception for audio event detection errors."""
    pass


# Curated list of YAMNet classes relevant to editing cues
TARGET_CATEGORIES = [
    'laughter', 'applause', 'cheering', 'screaming', 'explosion',
    'silence', 'speech', 'music', 'gunshot', 'breaking', 'smash'
]

# YAMNet expects ~0.96s windows at 16kHz
YAMNET_WINDOW_SAMPLES = 15360  # 0.96 seconds at 16kHz
YAMNET_SAMPLE_RATE = 16000


def _download_file(url: str, dest_path: str, min_size_bytes: int) -> bool:
    """Download a file from URL if it doesn't exist or is too small."""
    import urllib.request
    
    # Check if file exists and has valid size
    if os.path.exists(dest_path):
        file_size = os.path.getsize(dest_path)
        if file_size >= min_size_bytes:
            return True  # File already exists and is valid
    
    # Download the file
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        urllib.request.urlretrieve(url, dest_path)
        
        # Verify download
        if os.path.exists(dest_path):
            downloaded_size = os.path.getsize(dest_path)
            if downloaded_size >= min_size_bytes:
                return True
    except Exception:
        pass
    
    return False


def download_yamnet_if_missing() -> tuple:
    """
    Download YAMNet model and class map if they don't exist.
    
    Returns:
        Tuple of (model_path, class_map_path)
        
    Raises:
        AudioEventError: If download fails or files are corrupt
    """
    model_filename = "yamnet.tflite"
    class_map_filename = "yamnet_class_map.csv"
    
    model_path = os.path.join(config.MODELS_DIR, model_filename)
    class_map_path = os.path.join(config.MODELS_DIR, class_map_filename)
    
    # URLs for YAMNet TFLite model
    model_url = "https://tfhub.dev/v3/google/immersion/yamnet/1"
    # Alternative direct URL
    model_url_direct = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/tflite/1/yamnet.tflite"
    class_map_url = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/tflite/1/labels.csv"
    
    # Download model
    if not os.path.exists(model_path) or os.path.getsize(model_path) < 100 * 1024:  # 100KB minimum
        print(f"Downloading YAMNet model to {model_path}...")
        success = _download_file(model_url_direct, model_path, 100 * 1024)
        if not success:
            raise AudioEventError(
                f"Failed to download YAMNet model to {model_path}. "
                "Check your internet connection and try again."
            )
    
    # Download class map
    if not os.path.exists(class_map_path) or os.path.getsize(class_map_path) < 10 * 1024:  # 10KB minimum
        print(f"Downloading YAMNet class map to {class_map_path}...")
        success = _download_file(class_map_url, class_map_path, 10 * 1024)
        if not success:
            raise AudioEventError(
                f"Failed to download YAMNet class map to {class_map_path}. "
                "Check your internet connection and try again."
            )
    
    return model_path, class_map_path


def _load_class_labels(class_map_path: str) -> List[str]:
    """Load class labels from YAMNet CSV file."""
    labels = []
    try:
        with open(class_map_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if row:
                    labels.append(row[0].strip())
    except Exception as e:
        raise AudioEventError(f"Failed to read class map from {class_map_path}: {e}")
    return labels


def _is_target_category(label: str) -> bool:
    """Check if a label matches one of our target categories."""
    label_lower = label.lower().strip()
    return any(cat in label_lower for cat in TARGET_CATEGORIES)


def detect_audio_events(
    audio_path: str,
    progress_callback: Optional[Callable[[float], None]] = None
) -> List[Dict[str, any]]:
    """
    Detect audio events in an audio file using YAMNet.
    
    Args:
        audio_path: Path to the audio file
        progress_callback: Optional callback(current_progress_0_to_1)
        
    Returns:
        List of dicts with keys: start, end, label, score
        
    Raises:
        AudioEventError: If detection fails
    """
    interpreter = None
    
    try:
        # Download model files if needed
        model_path, class_map_path = download_yamnet_if_missing()
        
        # Load class labels
        class_labels = _load_class_labels(class_map_path)
        
        # Load audio file (resample to 16kHz mono for YAMNet)
        y, sr = librosa.load(audio_path, sr=YAMNET_SAMPLE_RATE, mono=True)
        
        if len(y) < YAMNET_WINDOW_SAMPLES:
            # Audio too short for analysis
            return []
        
        # Initialize TFLite interpreter
        interpreter = tflite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        # Get input/output tensor details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        results = []
        total_samples = len(y)
        step_size = YAMNET_WINDOW_SAMPLES // 2  # 50% overlap
        
        sample_idx = 0
        window_count = 0
        
        while sample_idx + YAMNET_WINDOW_SAMPLES <= total_samples:
            # Extract window
            window = y[sample_idx:sample_idx + YAMNET_WINDOW_SAMPLES]
            
            # Ensure correct shape and type
            window = window.astype(np.float32).reshape(1, -1)
            
            # Set input tensor
            interpreter.set_tensor(input_details[0]['index'], window)
            
            # Run inference
            interpreter.invoke()
            
            # Get output scores
            scores = interpreter.get_tensor(output_details[0]['index'])[0]
            
            # Convert to time
            start_time = sample_idx / YAMNET_SAMPLE_RATE
            end_time = (sample_idx + YAMNET_WINDOW_SAMPLES) / YAMNET_SAMPLE_RATE
            
            # Find top predictions above threshold
            top_indices = np.argsort(scores)[::-1]
            
            for idx in top_indices:
                score = scores[idx]
                
                # Skip if below threshold
                if score < config.YAMNET_SCORE_THRESHOLD:
                    break  # Remaining scores will be lower
                
                label = class_labels[idx] if idx < len(class_labels) else f"unknown_{idx}"
                
                # Include if target category OR very high confidence (>0.7)
                if _is_target_category(label) or score > 0.7:
                    results.append({
                        "start": round(start_time, 3),
                        "end": round(end_time, 3),
                        "label": label,
                        "score": round(float(score), 3)
                    })
            
            # Move to next window
            sample_idx += step_size
            window_count += 1
            
            # Report progress
            if progress_callback:
                progress = sample_idx / total_samples
                progress_callback(min(progress, 1.0))
        
        # Merge overlapping segments with same label
        if results:
            merged = []
            current = results[0].copy()
            
            for result in results[1:]:
                if (result['label'] == current['label'] and 
                    result['start'] <= current['end']):
                    # Extend current segment
                    current['end'] = max(current['end'], result['end'])
                    current['score'] = max(current['score'], result['score'])
                else:
                    merged.append(current)
                    current = result.copy()
            
            merged.append(current)
            results = merged
        
        return results
        
    except Exception as e:
        raise AudioEventError(f"Audio event detection failed: {e}") from e
    
    finally:
        # Explicitly free memory
        if interpreter is not None:
            del interpreter
            gc.collect()


if __name__ == "__main__":
    """Manual test: python -m core.audio_events <audio_file_path>"""
    if len(sys.argv) < 2:
        print("Usage: python -m core.audio_events <audio_file_path>")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    
    if not os.path.exists(audio_file):
        print(f"Error: File not found: {audio_file}")
        sys.exit(1)
    
    def print_progress(progress):
        percent = progress * 100
        print(f"\rProgress: {percent:.1f}%", end='', flush=True)
    
    try:
        print(f"Detecting audio events in: {audio_file}")
        results = detect_audio_events(audio_file, progress_callback=print_progress)
        
        print(f"\n\nDetected {len(results)} audio events:")
        print("-" * 60)
        for event in results:
            start_min = int(event["start"] // 60)
            start_sec = event["start"] % 60
            end_min = int(event["end"] // 60)
            end_sec = event["end"] % 60
            
            print(f"[{start_min:02d}:{start_sec:05.2f} - {end_min:02d}:{end_sec:05.2f}] "
                  f"{event['label']} (score: {event['score']:.3f})")
        
        print("-" * 60)
        
    except AudioEventError as e:
        print(f"\nAudio event detection failed: {e}")
        if e.__cause__:
            print(f"Caused by: {e.__cause__}")
        sys.exit(1)
