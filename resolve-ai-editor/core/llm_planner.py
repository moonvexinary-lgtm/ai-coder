"""
LLM-based Edit Planner

This module takes combined analysis results (transcription, vision events, audio events)
and uses a local LLM (Qwen2.5:7b-instruct via Ollama) to decide which moments deserve
sound effect edits.

Strategy:
1. Merge all input events into a chronological timeline of "candidate moments"
2. Deduplicate events occurring within ~1 second of each other across sources
3. Build a compact prompt listing candidate moments and available SFX catalog
4. Request JSON-formatted edit decisions from the LLM
5. Parse, validate, and return the edit plan
"""

import json
import sys
from typing import List, Dict, Any, Optional
from openai import OpenAI
import requests

# Import config - adjust import path as needed for your project structure
try:
    from core import config
except ImportError:
    import config


class EditPlanError(Exception):
    """Custom exception for errors during edit plan generation."""
    pass


def _merge_events_chronologically(
    transcription: List[Dict],
    vision_events: List[Dict],
    audio_events: List[Dict]
) -> List[Dict]:
    """
    Merge all input events into a single chronological timeline.
    Deduplicates events within ~1 second of each other across sources.
    
    Args:
        transcription: List of transcription segments
        vision_events: List of vision event detections
        audio_events: List of audio event detections
        
    Returns:
        List of merged candidate moments with unified structure
    """
    candidates = []
    
    # Process transcription segments
    for seg in transcription:
        candidates.append({
            "timestamp": seg.get("start", 0.0),
            "source": "transcription",
            "description": seg.get("text", ""),
            "confidence": seg.get("confidence", 0.0),
            "end": seg.get("end", seg.get("start", 0.0) + 1.0)
        })
    
    # Process vision events
    for event in vision_events:
        ts = event.get("timestamp", 0.0)
        events_list = event.get("events", [])
        desc = event.get("description", "")
        
        for evt in events_list:
            if evt != "none":
                candidates.append({
                    "timestamp": ts,
                    "source": "vision",
                    "description": f"{evt}: {desc}" if desc else evt,
                    "confidence": 0.8,  # Default confidence for vision events
                    "end": ts + 1.0
                })
    
    # Process audio events
    for event in audio_events:
        start = event.get("start", 0.0)
        end = event.get("end", start + 1.0)
        mid_point = (start + end) / 2.0
        
        candidates.append({
            "timestamp": mid_point,
            "source": "audio",
            "description": event.get("label", ""),
            "confidence": event.get("score", 0.0),
            "end": end
        })
    
    # Sort by timestamp
    candidates.sort(key=lambda x: x["timestamp"])
    
    # Deduplicate events within ~1 second of each other
    deduped = []
    if not candidates:
        return deduped
    
    last_added_ts = -2.0  # Initialize to ensure first item is always added
    
    for candidate in candidates:
        ts = candidate["timestamp"]
        
        # If this event is more than 1 second from the last added one, add it
        if ts - last_added_ts >= 1.0:
            deduped.append(candidate)
            last_added_ts = ts
        else:
            # Within 1 second - merge with the last added event if it has higher confidence
            if deduped and candidate["confidence"] > deduped[-1]["confidence"]:
                # Replace the last added event with this higher-confidence one
                deduped[-1] = candidate
                last_added_ts = ts
    
    return deduped


def _build_prompt(candidate_moments: List[Dict], sfx_catalog: List[Dict]) -> str:
    """
    Build a compact prompt for the LLM.
    
    Args:
        candidate_moments: List of merged candidate moments
        sfx_catalog: List of available sound effects with filename and tags
        
    Returns:
        Formatted prompt string
    """
    # Build candidate moments section
    moments_text = ""
    for i, moment in enumerate(candidate_moments[:50], 1):  # Limit to 50 moments to keep prompt manageable
        moments_text += (
            f"{i}. [{moment['timestamp']:.2f}s] ({moment['source']}) "
            f"{moment['description'][:100]}...\n"  # Truncate long descriptions
        )
    
    # Build SFX catalog section (filename + tags only)
    sfx_text = ""
    for sfx in sfx_catalog:
        filename = sfx.get("filename", "unknown")
        tags = ", ".join(sfx.get("tags", []))
        sfx_text += f"- {filename}: [{tags}]\n"
    
    prompt = f"""You are an expert video editor assistant. Your task is to decide which moments in a video deserve sound effect enhancements.

Below is a chronological list of candidate moments detected in the video, followed by the available sound effect library.

CANDIDATE MOMENTS:
{moments_text}

AVAILABLE SOUND EFFECTS:
{sfx_text}

INSTRUCTIONS:
- Analyze the candidate moments and select appropriate sound effects from the library
- Only suggest edits where an SFX would genuinely enhance the moment
- Consider timing, context, and emotional impact
- Return ONLY a valid JSON array of edit decisions in this exact format:
[
  {{
    "timestamp": <float seconds>,
    "sfx_filename": "<exact filename from library>",
    "reason": "<brief explanation of why this SFX fits>",
    "confidence": <float 0.0-1.0>
  }},
  ...
]

IMPORTANT: Your response must be ONLY the JSON array. No markdown, no code fences, no explanatory text before or after."""

    return prompt


def _parse_llm_response(response_text: str) -> List[Dict]:
    """
    Parse LLM response defensively, handling markdown code fences and validation.
    
    Args:
        response_text: Raw response from the LLM
        
    Returns:
        Parsed list of edit decisions
        
    Raises:
        EditPlanError: If parsing fails after retry attempt
    """
    # Strip markdown code fences if present
    cleaned = response_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    
    cleaned = cleaned.strip()
    
    try:
        result = json.loads(cleaned)
        if not isinstance(result, list):
            raise ValueError("Response is not a JSON array")
        return result
    except json.JSONDecodeError as e:
        raise EditPlanError(f"Failed to parse LLM response as JSON: {e}")


def build_edit_plan(
    transcription: List[Dict],
    vision_events: List[Dict],
    audio_events: List[Dict],
    sfx_catalog: List[Dict]
) -> List[Dict]:
    """
    Generate an edit plan by asking a local LLM to decide which moments deserve SFX edits.
    
    Args:
        transcription: List of transcription segments
        vision_events: List of vision event detections
        audio_events: List of audio event detections
        sfx_catalog: List of available sound effects with filename and tags
        
    Returns:
        List of edit decisions: [{"timestamp": float, "sfx_filename": str, "reason": str, "confidence": float}, ...]
        
    Raises:
        EditPlanError: If LLM communication fails or response cannot be parsed
    """
    try:
        # Merge events into candidate moments
        candidate_moments = _merge_events_chronologically(
            transcription, vision_events, audio_events
        )
        
        if not candidate_moments:
            return []  # No moments to plan edits for
        
        # Build the prompt
        prompt = _build_prompt(candidate_moments, sfx_catalog)
        
        # Create SFX filename set for validation
        valid_sfx_filenames = {sfx.get("filename") for sfx in sfx_catalog if sfx.get("filename")}
        
        # Initialize OpenAI client for Ollama
        client = OpenAI(
            base_url=f"{config.OLLAMA_BASE_URL}/v1",
            api_key="ollama"  # Ollama ignores the key but client requires non-empty string
        )
        
        # First attempt
        try:
            response = client.chat.completions.create(
                model=config.PLANNER_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert video editor assistant. Respond ONLY with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,  # Low temperature for decision tasks
                max_tokens=2000
            )
            
            response_text = response.choices[0].message.content
            edit_decisions = _parse_llm_response(response_text)
            
        except (json.JSONDecodeError, ValueError) as e:
            # Retry once with a follow-up message
            retry_message = f"""Your previous response was not valid JSON. Please return ONLY the JSON array with no other text, no markdown, no code fences.

Original request was to analyze these candidate moments and suggest SFX edits.

Respond ONLY with a valid JSON array in this format:
[{{"timestamp": float, "sfx_filename": str, "reason": str, "confidence": float}}, ...]"""

            retry_response = client.chat.completions.create(
                model=config.PLANNER_MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert video editor assistant. Respond ONLY with valid JSON."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "I apologize, let me provide that in proper JSON format."},
                    {"role": "user", "content": retry_message}
                ],
                temperature=0.2,
                max_tokens=2000
            )
            
            retry_text = retry_response.choices[0].message.content
            edit_decisions = _parse_llm_response(retry_text)
        
        # Validate and filter edit decisions
        validated_decisions = []
        for decision in edit_decisions:
            sfx_filename = decision.get("sfx_filename")
            
            # Drop entries referencing non-existent SFX files
            if sfx_filename not in valid_sfx_filenames:
                continue
            
            # Ensure required fields exist and have correct types
            try:
                validated = {
                    "timestamp": float(decision.get("timestamp", 0.0)),
                    "sfx_filename": str(sfx_filename),
                    "reason": str(decision.get("reason", "")),
                    "confidence": float(decision.get("confidence", 0.5))
                }
                validated_decisions.append(validated)
            except (TypeError, ValueError):
                # Skip malformed entries
                continue
        
        return validated_decisions
        
    except requests.exceptions.ConnectionError as e:
        raise EditPlanError(
            f"Could not connect to Ollama server at {config.OLLAMA_BASE_URL}. "
            f"Please ensure Ollama is running and the model '{config.PLANNER_MODEL_NAME}' is available. "
            f"Original error: {e}"
        ) from e
    except Exception as e:
        raise EditPlanError(f"Error generating edit plan: {e}") from e


if __name__ == "__main__":
    # Fake sample inputs for manual testing
    sample_transcription = [
        {"start": 0.5, "end": 2.0, "text": "Welcome to our show!", "confidence": 0.95},
        {"start": 5.0, "end": 6.5, "text": "And now... the big reveal!", "confidence": 0.92},
        {"start": 10.0, "end": 11.5, "text": "Oh my god, I can't believe it!", "confidence": 0.88}
    ]
    
    sample_vision_events = [
        {"timestamp": 5.2, "events": ["reaction", "facial_expression"], "description": "Person shows surprised expression"},
        {"timestamp": 10.3, "events": ["explosion"], "description": "Visual explosion effect on screen"},
        {"timestamp": 15.0, "events": ["win"], "description": "Victory celebration scene"}
    ]
    
    sample_audio_events = [
        {"start": 4.8, "end": 5.5, "label": "Applause", "score": 0.85},
        {"start": 9.5, "end": 10.8, "label": "Explosion", "score": 0.92},
        {"start": 14.5, "end": 15.5, "label": "Cheering", "score": 0.78}
    ]
    
    sample_sfx_catalog = [
        {"filename": "applause_01.wav", "tags": ["applause", "crowd", "positive"]},
        {"filename": "explosion_boom.wav", "tags": ["explosion", "impact", "dramatic"]},
        {"filename": "cheer_crowd.wav", "tags": ["cheering", "celebration", "win"]},
        {"filename": "suspense_build.wav", "tags": ["suspense", "tension", "buildup"]},
        {"filename": "funny_boing.wav", "tags": ["funny", "cartoon", "light"]}
    ]
    
    print("Testing build_edit_plan with sample data...")
    print("=" * 60)
    
    try:
        edit_plan = build_edit_plan(
            sample_transcription,
            sample_vision_events,
            sample_audio_events,
            sample_sfx_catalog
        )
        
        print(f"\nGenerated {len(edit_plan)} edit decisions:\n")
        for i, decision in enumerate(edit_plan, 1):
            print(f"{i}. [{decision['timestamp']:.2f}s] {decision['sfx_filename']}")
            print(f"   Reason: {decision['reason']}")
            print(f"   Confidence: {decision['confidence']:.2f}\n")
        
        if not edit_plan:
            print("No edit decisions were generated. This may be due to:")
            print("- LLM service unavailable")
            print("- No suitable moments detected")
            print("- Response parsing issues")
    
    except EditPlanError as e:
        print(f"Edit plan generation failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)
