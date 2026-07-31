"""Speech transcription module.

This module handles speech-to-text conversion using faster-whisper.
It will provide functions to:
- Load Whisper models with specified compute type
- Transcribe audio segments
- Generate timestamped transcripts
- Cache transcription results
"""

import os
import sys
import gc
from typing import List, Dict, Optional, Callable

# Import from parent directory's config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    WHISPER_MODEL_SIZE,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    INFERENCE_THREADS
)


class TranscriptionError(Exception):
    """Custom exception for transcription failures."""
    pass


_model_instance = None


def load_model():
    """
    Lazily loads the faster-whisper model using configured settings.
    
    The model is stored in a module-level variable to avoid reloading if
    multiple transcriptions are run in the same session, but can be unloaded
    by calling unload_model().
    
    Returns:
        The loaded WhisperModel instance.
    """
    global _model_instance
    
    if _model_instance is not None:
        return _model_instance
    
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise TranscriptionError(
            "faster-whisper is not installed. Please install it with: pip install faster-whisper"
        )
    
    _model_instance = WhisperModel(
        model_size_or_path=WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
        cpu_threads=INFERENCE_THREADS
    )
    
    return _model_instance


def unload_model():
    """
    Explicitly unloads the model and frees memory.
    
    Call this after transcription is complete to free up RAM on memory-constrained systems.
    """
    global _model_instance
    if _model_instance is not None:
        del _model_instance
        _model_instance = None
        gc.collect()


def transcribe_audio(
    audio_path: str,
    progress_callback: Optional[Callable[[int, int], None]] = None
) -> List[Dict[str, any]]:
    """
    Transcribe audio file to text using faster-whisper.
    
    Args:
        audio_path: Path to the audio file to transcribe.
        progress_callback: Optional callback function called with (current_segment, total_segments)
                          as each segment is processed.
    
    Returns:
        List of dictionaries, each containing:
        - start: Start time in seconds (float)
        - end: End time in seconds (float)
        - text: Transcribed text (str)
        - confidence: Confidence score (float)
    
    Raises:
        TranscriptionError: If transcription fails for any reason.
    """
    model = None
    try:
        # Load model lazily
        model = load_model()
        
        # Run transcription
        # faster-whisper returns a tuple of (segments, info)
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            vad_filter=True  # Enable VAD to skip silent parts
        )
        
        # Convert segments to list to get total count for progress
        segments_list = list(segments)
        total_segments = len(segments_list)
        
        results = []
        for i, segment in enumerate(segments_list):
            # Call progress callback if provided
            if progress_callback is not None:
                progress_callback(i + 1, total_segments)
            
            results.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "confidence": float(segment.avg_logprob)  # Using avg_logprob as confidence proxy
            })
        
        return results
        
    except Exception as e:
        raise TranscriptionError(f"Failed to transcribe {audio_path}: {str(e)}") from e
    finally:
        # Always unload model and free memory after transcription
        unload_model()


if __name__ == "__main__":
    """
    Command-line interface for testing transcription.
    Usage: python transcription.py <audio_file_path>
    """
    if len(sys.argv) < 2:
        print("Usage: python transcription.py <audio_file_path>")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    
    if not os.path.exists(audio_file):
        print(f"Error: File not found: {audio_file}")
        sys.exit(1)
    
    def print_progress(current: int, total: int):
        print(f"Progress: {current}/{total} segments", end='\r')
    
    try:
        print(f"Transcribing: {audio_file}")
        transcript = transcribe_audio(audio_file, progress_callback=print_progress)
        
        print("\n\nTranscription Results:")
        print("-" * 60)
        for segment in transcript:
            start_min = int(segment["start"] // 60)
            start_sec = segment["start"] % 60
            end_min = int(segment["end"] // 60)
            end_sec = segment["end"] % 60
            
            print(f"[{start_min:02d}:{start_sec:05.2f} - {end_min:02d}:{end_sec:05.2f}] "
                  f"(conf: {segment['confidence']:.2f}) {segment['text']}")
        print("-" * 60)
        print(f"Total segments: {len(transcript)}")
        
    except TranscriptionError as e:
        print(f"Transcription failed: {e}")
        if e.__cause__:
            print(f"Caused by: {e.__cause__}")
        sys.exit(1)
