"""Vision analysis module using Ollama and Gemma3:4b.

This module performs video analysis by sampling frames and sending them to a 
vision model running in Ollama via its OpenAI-compatible API. It does not load
any models locally, keeping memory usage low.

Key Features:
- Efficient frame sampling using OpenCV seeking (no full decoding)
- Base64 JPEG encoding with resizing for manageable payload sizes
- Structured JSON response parsing for event detection
- Robust error handling for API connectivity issues
"""

import os
import sys
import json
import base64
from typing import List, Tuple, Dict, Any, Optional

import cv2
from openai import OpenAI
import requests

# Import configuration
try:
    from core import config
except ImportError:
    # Fallback for direct execution
    import config


class VisionAnalysisError(Exception):
    """Custom exception for vision analysis errors."""
    pass


# Allowed event types for validation
ALLOWED_EVENTS = {
    "reaction", "death", "win", "explosion", "funny",
    "awkward_silence", "jump_scare", "facial_expression", "none"
}

SYSTEM_PROMPT = """You are an AI assistant analyzing video frames for editing cues.
Analyze the provided image and identify any relevant events or moments.
Respond ONLY with a valid JSON object in this exact format:
{
    "timestamp": <float_seconds>,
    "events": ["event_type1", "event_type2", ...],
    "description": "Brief description of what is happening"
}

Allowed event types are: reaction, death, win, explosion, funny, awkward_silence, jump_scare, facial_expression, none.
If no specific event is detected, use "none" in the events list.
Do not include any markdown formatting, code fences, or extra text. Only return the raw JSON."""


def sample_frames(video_path: str, interval_sec: float) -> List[Tuple[float, str]]:
    """
    Samples frames from a video at specified intervals.
    
    Args:
        video_path: Path to the video file
        interval_sec: Time interval in seconds between sampled frames
        
    Returns:
        List of tuples: (timestamp_seconds, base64_encoded_jpeg_string)
    """
    frames_data = []
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise VisionAnalysisError(f"Could not open video file: {video_path}")
    
    try:
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        current_time = 0.0
        
        while current_time <= duration:
            # Seek to the specific timestamp
            cap.set(cv2.CAP_PROP_POS_MSEC, current_time * 1000)
            
            # Read the frame
            ret, frame = cap.read()
            if not ret:
                # If we can't read a frame, break
                break
            
            # Resize frame if necessary (max 768px on longest side)
            height, width = frame.shape[:2]
            max_dim = 768
            
            if max(height, width) > max_dim:
                if height > width:
                    new_height = max_dim
                    new_width = int(width * (max_dim / height))
                else:
                    new_width = max_dim
                    new_height = int(height * (max_dim / width))
                
                frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            # Encode to JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            _, buffer = cv2.imencode('.jpg', frame, encode_param)
            
            # Convert to base64
            frame_b64 = base64.b64encode(buffer).decode('utf-8')
            
            frames_data.append((current_time, frame_b64))
            
            # Move to next timestamp
            current_time += interval_sec
    
    finally:
        cap.release()
    
    return frames_data


def analyze_frame(client: OpenAI, frame_b64: str, timestamp: float) -> Dict[str, Any]:
    """
    Analyzes a single frame using the vision model.
    
    Args:
        client: OpenAI client instance configured for Ollama
        frame_b64: Base64 encoded JPEG image string
        timestamp: Timestamp of the frame in seconds
        
    Returns:
        Dictionary with keys: timestamp, events, description
    """
    # Create the image URL for the API
    image_url = f"data:image/jpeg;base64,{frame_b64}"
    
    try:
        response = client.chat.completions.create(
            model=config.VISION_MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Analyze this video frame at timestamp {timestamp:.2f}s."
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url}
                        }
                    ]
                }
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        # Extract response content
        content = response.choices[0].message.content.strip()
        
        # Remove markdown code fences if present
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        
        content = content.strip()
        
        # Parse JSON
        result = json.loads(content)
        
        # Validate and filter events
        if "events" in result:
            valid_events = []
            for event in result["events"]:
                if event.lower() in ALLOWED_EVENTS:
                    valid_events.append(event.lower())
            
            # Ensure at least one event is present
            if not valid_events:
                valid_events = ["none"]
            
            result["events"] = valid_events
        else:
            result["events"] = ["none"]
        
        # Ensure timestamp is present
        if "timestamp" not in result:
            result["timestamp"] = timestamp
        
        # Ensure description is present
        if "description" not in result:
            result["description"] = "No description provided"
        
        return result
        
    except json.JSONDecodeError as e:
        raise VisionAnalysisError(f"Failed to parse JSON response from vision model: {str(e)}") from e
    except Exception as e:
        raise VisionAnalysisError(f"Error analyzing frame: {str(e)}") from e


def analyze_video(video_path: str, progress_callback: Optional[callable] = None) -> List[Dict[str, Any]]:
    """
    Analyzes a video by sampling frames and processing them with the vision model.
    
    Args:
        video_path: Path to the video file
        progress_callback: Optional callback function(current_index, total_count)
        
    Returns:
        List of dictionaries containing analysis results for each sampled frame
    """
    results = []
    
    try:
        # Initialize OpenAI client for Ollama
        client = OpenAI(
            base_url=f"{config.OLLAMA_BASE_URL}/v1",
            api_key="ollama"  # Ollama ignores the key but client requires it
        )
        
        # Sample frames from video
        frames = sample_frames(video_path, config.VISION_FRAME_SAMPLE_INTERVAL_SEC)
        total_frames = len(frames)
        
        if total_frames == 0:
            return results
        
        # Process each frame
        for i, (timestamp, frame_b64) in enumerate(frames):
            try:
                result = analyze_frame(client, frame_b64, timestamp)
                results.append(result)
            except VisionAnalysisError as e:
                # Log warning but continue with other frames
                print(f"Warning: Failed to analyze frame at {timestamp:.2f}s: {e}", file=sys.stderr)
            
            # Report progress
            if progress_callback:
                progress_callback(i + 1, total_frames)
        
        return results
        
    except requests.exceptions.ConnectionError as e:
        raise VisionAnalysisError(
            "Could not connect to Ollama server. Please ensure:\n"
            "1. Ollama is running (run 'ollama serve' if needed)\n"
            f"2. The server is accessible at {config.OLLAMA_BASE_URL}\n"
            f"3. The model '{config.VISION_MODEL_NAME}' is available (run 'ollama pull {config.VISION_MODEL_NAME}')"
        ) from e
    except requests.exceptions.RequestException as e:
        raise VisionAnalysisError(f"Request error while communicating with Ollama: {str(e)}") from e
    except Exception as e:
        raise VisionAnalysisError(f"Unexpected error during video analysis: {str(e)}") from e


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m core.vision_analysis <video_file_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"Error: Video file does not exist: {video_path}")
        sys.exit(1)
    
    def print_progress(current: int, total: int):
        percent = (current / total) * 100
        print(f"\rProgress: {current}/{total} ({percent:.1f}%)", end='', flush=True)
    
    try:
        print(f"Analyzing video: {video_path}")
        print(f"Using model: {config.VISION_MODEL_NAME}")
        print(f"Base URL: {config.OLLAMA_BASE_URL}")
        
        results = analyze_video(video_path, progress_callback=print_progress)
        
        print(f"\n\nAnalysis complete! Found {len(results)} frames:")
        for result in results:
            timestamp = result.get('timestamp', 'N/A')
            events = result.get('events', [])
            description = result.get('description', 'No description')
            
            print(f"[{timestamp:.2f}s] Events: {', '.join(events)}")
            print(f"  Description: {description}")
            print()
    
    except VisionAnalysisError as e:
        print(f"\nVision analysis error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        sys.exit(1)
