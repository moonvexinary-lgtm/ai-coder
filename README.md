# Resolve AI Editor

A Windows desktop application for AI-assisted video editing in DaVinci Resolve.

## Overview

This project provides an AI-powered editing assistant that:
- Transcribes audio using Whisper
- Detects audio events using YAMNet
- Analyzes video frames via LM Studio's vision model
- Generates edit plans using LLM reasoning
- Applies edits to DaVinci Resolve timelines

## Requirements

- Windows 10/11
- Python 3.10+
- DaVinci Resolve (for timeline integration)
- LM Studio running locally (for vision and planning models)

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Edit `config.py` to customize:
- Model settings (Whisper, YAMNet, vision model)
- LM Studio connection details
- Cache and log directories
- Processing parameters

## Project Structure

```
resolve-ai-editor/
├── config.py              # Configuration constants
├── main.py                # Application entry point
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── docs/
│   └── resolve_api_readme.txt
├── core/
│   ├── __init__.py
│   ├── resolve_connector.py   # DaVinci Resolve API integration
│   ├── cache.py               # Caching system
│   ├── transcription.py       # Whisper speech-to-text
│   ├── audio_events.py        # YAMNet sound classification
│   ├── vision_analysis.py     # Video frame analysis
│   ├── llm_planner.py         # LLM-based edit planning
│   ├── sound_library.py       # SFX matching
│   └── edit_planner.py        # Edit decision generation
├── gui/
│   ├── __init__.py
│   └── main_window.py         # PySide6 GUI
└── resolve_script/
    └── ai_auto_edit.py        # In-Resolve automation script
```

## Usage

1. Start LM Studio and load the required models
2. Run the application: `python main.py`
3. Import media files
4. Let the AI analyze and generate edit suggestions
5. Review and apply edits to Resolve

## License

MIT
