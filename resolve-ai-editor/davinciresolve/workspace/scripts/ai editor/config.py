"""Configuration settings for the Resolve AI Editor application."""

import os
from pathlib import Path

# Base directory where this config file resides
_CONFIG_DIR = Path(__file__).parent.resolve()

# Project root and derived directories (auto-created if missing)
PROJECT_ROOT = _CONFIG_DIR
CACHE_DIR = PROJECT_ROOT / "cache"
LOG_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure directories exist
for _dir in (CACHE_DIR, LOG_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Pipeline configuration
# Never load more than one heavy model at once — this machine is CPU-only with 16GB shared RAM
PIPELINE_SEQUENTIAL = True

# Inference threading: use available CPUs minus 2, minimum 1
INFERENCE_THREADS = max(1, os.cpu_count() - 2)

# Whisper transcription settings
WHISPER_MODEL_SIZE = "small"
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_DEVICE = "cpu"

# YAMNet audio event detection settings
YAMNET_SAMPLE_RATE = 16000
YAMNET_SCORE_THRESHOLD = 0.35

# Ollama API settings
OLLAMA_BASE_URL = "http://localhost:11434"

# Vision analysis settings
# Model to be pulled and run via Ollama
VISION_MODEL_NAME = "gemma3:4b"
VISION_FRAME_SAMPLE_INTERVAL_SEC = 2.0

# LLM planner settings
# Model to be pulled and run via Ollama
PLANNER_MODEL_NAME = "qwen2.5:7b-instruct-q4_K_M"

# Ollama timeout: allow generous time for model loading on CPU
OLLAMA_TIMEOUT_SEC = 120

# Sound library matching settings
SFX_MATCH_TOP_K = 3

# Cache schema version for migration purposes
CACHE_SCHEMA_VERSION = 1
