"""Core module for Resolve AI Editor.

This module contains the main processing components:
- resolve_connector: Integration with DaVinci Resolve
- cache: Caching mechanisms for models and processed data
- transcription: Speech-to-text using Whisper
- audio_events: Audio event detection using YAMNet
- vision_analysis: Video frame analysis via Ollama (gemma3:4b)
- llm_planner: LLM-based edit planning (qwen2.5:7b-instruct)
- sound_library: Sound effects matching and library management
- edit_planner: Edit decision list generation
- ollama_manager: Ollama API communication and model management
"""
