"""DaVinci Resolve script for AI auto-editing.

This script is designed to run within DaVinci Resolve's scripting environment.
It orchestrates the entire AI editing pipeline:
1. Extract audio from video
2. Transcribe speech (Faster Whisper)
3. Detect audio events (YAMNet)
4. Analyze key frames (Ollama + gemma3:4b)
5. Build edit plan (Ollama + qwen2.5:7b)
6. Apply edits to timeline

CPU/RAM Optimization:
- Sequential execution (PIPELINE_SEQUENTIAL=True)
- Aggressive model unloading after each stage
- Smart frame sampling (only important frames sent to vision AI)
- Cached analysis results to avoid re-processing
"""

import os
import sys
import gc
import tempfile
from pathlib import Path
from typing import Optional, Callable, Dict, Any

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from core.exceptions import (
    TranscriptionError, AudioEventError, VisionAnalysisError,
    EditPlannerError, OllamaConnectionError, OllamaModelError
)


class AIAutoEditor:
    """
    Main orchestrator for the AI auto-editing pipeline.
    
    This class coordinates all analysis and editing stages while
    respecting memory constraints (sequential model loading).
    """
    
    def __init__(self, progress_callback: Optional[Callable[[str, float], None]] = None):
        """
        Initialize the AI auto-editor.
        
        Args:
            progress_callback: Optional callback(stage_name, progress_0_to_1)
        """
        self.progress_callback = progress_callback
        self._analysis_cache = None
        self._sfx_catalog = None
    
    def _report_progress(self, stage: str, progress: float):
        """Report progress to callback if available."""
        if self.progress_callback:
            self.progress_callback(stage, min(progress, 1.0))
    
    def _extract_audio(self, video_path: str) -> str:
        """Extract audio from video file to temporary WAV."""
        import librosa
        
        self._report_progress("Extracting audio", 0.0)
        
        # Load audio from video (librosa handles this via ffmpeg)
        y, sr = librosa.load(video_path, sr=None, mono=True)
        
        # Save to temporary WAV file
        temp_dir = tempfile.mkdtemp()
        audio_path = os.path.join(temp_dir, "extracted_audio.wav")
        
        import soundfile as sf
        sf.write(audio_path, y, sr)
        
        self._report_progress("Extracting audio", 1.0)
        return audio_path
    
    def _transcribe(self, audio_path: str) -> list:
        """Transcribe audio using Faster Whisper."""
        from core.transcription import transcribe_audio, unload_model
        
        self._report_progress("Transcribing speech", 0.0)
        
        try:
            result = transcribe_audio(
                audio_path,
                progress_callback=lambda curr, total: self._report_progress(
                    "Transcribing speech", curr / total
                )
            )
            return result
        finally:
            # Explicitly unload model to free RAM
            unload_model()
            gc.collect()
    
    def _detect_audio_events(self, audio_path: str) -> list:
        """Detect audio events using YAMNet."""
        from core.audio_events import detect_audio_events
        
        self._report_progress("Detecting audio events", 0.0)
        
        try:
            result = detect_audio_events(
                audio_path,
                progress_callback=lambda p: self._report_progress(
                    "Detecting audio events", p
                )
            )
            return result
        finally:
            gc.collect()
    
    def _analyze_vision(self, video_path: str) -> list:
        """Analyze video frames using Ollama + gemma3:4b."""
        from core.vision_analysis import analyze_video
        
        self._report_progress("Analyzing video frames", 0.0)
        
        result = analyze_video(
            video_path,
            progress_callback=lambda curr, total: self._report_progress(
                "Analyzing video frames", curr / total
            )
        )
        
        return result
    
    def _build_sfx_catalog(self, sfx_folder: str) -> list:
        """Build index of available sound effects."""
        from core.sound_library import build_sfx_index
        
        self._report_progress("Indexing sound library", 0.0)
        
        result = build_sfx_index(
            sfx_folder,
            progress_callback=lambda curr, total: self._report_progress(
                "Indexing sound library", curr / total
            )
        )
        
        return result
    
    def _plan_edits(self, transcription: list, vision_events: list, 
                    audio_events: list, sfx_catalog: list) -> list:
        """Generate edit plan using Ollama + qwen2.5:7b."""
        from core.llm_planner import build_edit_plan
        
        self._report_progress("Planning edits with AI", 0.0)
        
        result = build_edit_plan(
            transcription, vision_events, audio_events, sfx_catalog
        )
        
        self._report_progress("Planning edits with AI", 1.0)
        return result
    
    def _apply_edits(self, edit_decisions: list, sfx_catalog: list) -> dict:
        """Apply edit decisions to Resolve timeline."""
        from core.edit_planner import EditPlanner
        
        self._report_progress("Applying edits to timeline", 0.0)
        
        planner = EditPlanner()
        
        result = planner.apply_edit_plan(
            edit_decisions,
            sfx_catalog,
            progress_callback=lambda curr, total: self._report_progress(
                "Applying edits to timeline", curr / total
            )
        )
        
        self._report_progress("Applying edits to timeline", 1.0)
        return result
    
    def auto_edit(
        self,
        video_path: str,
        sfx_folder: str,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Run the complete AI auto-editing pipeline.
        
        Args:
            video_path: Path to the video file to edit
            sfx_folder: Path to folder containing sound effects
            use_cache: Whether to use cached analysis results
            
        Returns:
            Dictionary with pipeline results and statistics
            
        Raises:
            AIAutoEditorError: If any pipeline stage fails
        """
        from core.cache import AnalysisCache
        
        video_path = str(Path(video_path).absolute())
        sfx_folder = str(Path(sfx_folder).absolute())
        
        # Initialize cache
        cache = AnalysisCache(config.CACHE_DIR)
        
        # Check cache first
        cached_results = None
        if use_cache:
            cached_results = cache.get(Path(video_path))
            if cached_results and not cache.is_stale(Path(video_path)):
                print("Using cached analysis results...")
        
        results = {
            "video_path": video_path,
            "stages_completed": [],
            "edit_summary": None,
            "warnings": []
        }
        
        try:
            # Stage 1: Extract audio
            audio_path = self._extract_audio(video_path)
            results["stages_completed"].append("audio_extraction")
            
            # Stage 2: Transcription
            if cached_results and 'transcription' in cached_results:
                print("Using cached transcription")
                transcription = cached_results['transcription']
            else:
                transcription = self._transcribe(audio_path)
                cache.set_transcription(Path(video_path), transcription)
            results["stages_completed"].append("transcription")
            results["transcription_count"] = len(transcription)
            
            # Stage 3: Audio event detection
            if cached_results and 'audio_events' in cached_results:
                print("Using cached audio events")
                audio_events = cached_results['audio_events']
            else:
                audio_events = self._detect_audio_events(audio_path)
                cache.set_audio_events(Path(video_path), audio_events)
            results["stages_completed"].append("audio_events")
            results["audio_events_count"] = len(audio_events)
            
            # Clean up audio file
            try:
                os.remove(audio_path)
            except Exception:
                pass
            
            # Stage 4: Vision analysis
            if cached_results and 'vision_events' in cached_results:
                print("Using cached vision events")
                vision_events = cached_results['vision_events']
            else:
                vision_events = self._analyze_vision(video_path)
                cache.set_vision_events(Path(video_path), vision_events)
            results["stages_completed"].append("vision_analysis")
            results["vision_events_count"] = len(vision_events)
            
            # Stage 5: Build SFX catalog
            self._sfx_catalog = self._build_sfx_catalog(sfx_folder)
            results["stages_completed"].append("sfx_indexing")
            results["sfx_catalog_size"] = len(self._sfx_catalog)
            
            # Stage 6: Plan edits
            edit_decisions = self._plan_edits(
                transcription, vision_events, audio_events, self._sfx_catalog
            )
            results["stages_completed"].append("edit_planning")
            results["edit_decisions_count"] = len(edit_decisions)
            
            # Stage 7: Apply edits
            edit_summary = self._apply_edits(edit_decisions, self._sfx_catalog)
            results["edit_summary"] = edit_summary
            results["stages_completed"].append("edit_application")
            
            self._report_progress("Complete!", 1.0)
            
            return results
            
        except (TranscriptionError, AudioEventError, VisionAnalysisError,
                EditPlannerError, OllamaConnectionError, OllamaModelError) as e:
            error_msg = f"Pipeline failed at stage: {e}"
            results["warnings"].append(error_msg)
            raise type(e)(error_msg) from e
        except Exception as e:
            error_msg = f"Unexpected error: {e}"
            results["warnings"].append(error_msg)
            raise RuntimeError(error_msg) from e


def run_auto_edit(
    video_path: str,
    sfx_folder: str,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> Dict[str, Any]:
    """
    Convenience function to run the AI auto-edit pipeline.
    
    Args:
        video_path: Path to video file
        sfx_folder: Path to SFX folder
        progress_callback: Optional callback(stage_name, progress)
        
    Returns:
        Pipeline results dictionary
    """
    editor = AIAutoEditor(progress_callback=progress_callback)
    return editor.auto_edit(video_path, sfx_folder)


if __name__ == "__main__":
    """
    Standalone execution for testing outside of Resolve.
    
    Usage: python -m resolve_script.ai_auto_edit <video_path> <sfx_folder>
    """
    if len(sys.argv) < 3:
        print("Usage: python -m resolve_script.ai_auto_edit <video_path> <sfx_folder>")
        print("\nExample:")
        print("  python -m resolve_script.ai_auto_edit C:\\Videos\\my_video.mp4 C:\\Sounds")
        sys.exit(1)
    
    video_file = sys.argv[1]
    sfx_dir = sys.argv[2]
    
    if not os.path.exists(video_file):
        print(f"Error: Video file not found: {video_file}")
        sys.exit(1)
    
    if not os.path.isdir(sfx_dir):
        print(f"Error: SFX folder not found: {sfx_dir}")
        sys.exit(1)
    
    def print_progress(stage: str, progress: float):
        percent = int(progress * 100)
        print(f"\r[{stage}] {percent}%", end='', flush=True)
    
    print("=" * 60)
    print("Resolve AI Auto-Editor")
    print("=" * 60)
    print(f"\nVideo: {video_file}")
    print(f"SFX Folder: {sfx_dir}")
    print("\nStarting pipeline...\n")
    
    try:
        results = run_auto_edit(video_file, sfx_dir, progress_callback=print_progress)
        
        print("\n\n" + "=" * 60)
        print("Pipeline Complete!")
        print("=" * 60)
        print(f"\nStages completed: {len(results['stages_completed'])}")
        for stage in results['stages_completed']:
            print(f"  ✓ {stage}")
        
        print(f"\nAnalysis results:")
        print(f"  - Transcription segments: {results.get('transcription_count', 0)}")
        print(f"  - Audio events detected: {results.get('audio_events_count', 0)}")
        print(f"  - Vision events detected: {results.get('vision_events_count', 0)}")
        print(f"  - SFX catalog size: {results.get('sfx_catalog_size', 0)}")
        print(f"  - Edit decisions made: {results.get('edit_decisions_count', 0)}")
        
        if results.get('edit_summary'):
            summary = results['edit_summary']
            print(f"\nEdit application:")
            print(f"  - Applied: {summary.get('applied', 0)}")
            print(f"  - Failed: {summary.get('failed', 0)}")
            if summary.get('warnings'):
                print(f"  - Warnings: {len(summary['warnings'])}")
        
        if results.get('warnings'):
            print(f"\nWarnings ({len(results['warnings'])}):")
            for w in results['warnings']:
                print(f"  ⚠ {w}")
        
        print("\n" + "=" * 60)
        
    except Exception as e:
        print(f"\n\n✗ Pipeline failed: {e}")
        if hasattr(e, '__cause__') and e.__cause__:
            print(f"Caused by: {e.__cause__}")
        sys.exit(1)
