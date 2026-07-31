"""Custom exceptions for the Resolve AI Editor core modules."""


class TranscriptionError(Exception):
    """Exception raised when transcription fails."""
    pass


class AudioEventError(Exception):
    """Exception raised when audio event detection fails."""
    pass


class VisionAnalysisError(Exception):
    """Exception raised when vision analysis fails."""
    pass


class ResolveConnectionError(Exception):
    """Exception raised when connection to DaVinci Resolve fails."""
    pass


class LLMPlannerError(Exception):
    """Exception raised when LLM planning fails."""
    pass


class SoundLibraryError(Exception):
    """Exception raised when sound library operations fail."""
    pass


class EditPlannerError(Exception):
    """Exception raised when edit planning fails."""
    pass


class OllamaConnectionError(Exception):
    """Exception raised when connection to Ollama server fails."""
    pass


class OllamaModelError(Exception):
    """Exception raised when Ollama model operations fail."""
    pass
