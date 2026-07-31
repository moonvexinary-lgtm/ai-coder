"""Edit decision list planning and timeline modification module.

This module converts LLM-generated edit decisions into actual DaVinci Resolve
timeline modifications. It handles:
- Inserting sound effect clips at precise timestamps
- Adding zoom effects using Resolve's Dynamic Zoom feature
- Adding caption text overlays
- Applying transitions between clips
- Managing track organization

CPU/RAM Optimization:
- No AI models loaded here - pure Resolve API operations
- Uses Resolve's built-in Dynamic Zoom (hardware accelerated) instead of Fusion
- Graceful fallbacks for features not available in free Resolve version
"""

import os
import sys
from typing import List, Dict, Any, Optional, Callable
from pathlib import Path

# Import config and connector
try:
    from core import config
    from core.resolve_connector import ResolveConnector, ResolveConnectionError
except ImportError:
    import config
    from resolve_connector import ResolveConnector, ResolveConnectionError


class EditPlannerError(Exception):
    """Custom exception for edit planning errors."""
    pass


class EditPlanner:
    """
    Applies edit decisions to a DaVinci Resolve timeline.
    
    This class takes the output from llm_planner.build_edit_plan() and
    executes the edits in Resolve via the scripting API.
    """
    
    def __init__(self):
        """Initialize the edit planner by connecting to Resolve."""
        try:
            self.connector = ResolveConnector()
            self.project = self.connector.get_current_project()
            self.timeline = self.connector.get_current_timeline()
            self.media_pool = self.project.GetMediaPool()
        except ResolveConnectionError as e:
            raise EditPlannerError(f"Cannot connect to Resolve: {e}")
    
    def _wrap_call(self, func: callable, error_msg: str, *args, **kwargs) -> Any:
        """Wrap Resolve API calls with error handling."""
        try:
            return func(*args, **kwargs)
        except Exception as e:
            raise EditPlannerError(f"{error_msg}: {e}")
    
    def insert_sfx(
        self,
        sfx_path: str,
        timestamp_seconds: float,
        track_index: Optional[int] = None,
        volume_db: float = 0.0,
        fade_in_ms: int = 50,
        fade_out_ms: int = 50
    ) -> bool:
        """
        Insert a sound effect clip at the specified timestamp.
        
        Args:
            sfx_path: Path to the sound effect file
            timestamp_seconds: Where to insert the SFX (in seconds)
            track_index: Which audio track to use (creates if doesn't exist)
            volume_db: Volume adjustment in dB (default 0)
            fade_in_ms: Fade in duration in milliseconds
            fade_out_ms: Fade out duration in milliseconds
            
        Returns:
            True if insertion succeeded
            
        Raises:
            EditPlannerError: If insertion fails
        """
        if not self.timeline:
            raise EditPlannerError("No active timeline to insert SFX into")
        
        # Get timeline FPS for frame conversion
        fps = self.connector.get_timeline_fps(self.timeline)
        start_frame = int(timestamp_seconds * fps)
        
        # Import media file into Media Pool
        media_storage = self.media_pool.GetMediaStorage()
        
        # Add file to Media Pool
        media_clip = self._wrap_call(
            media_storage.AddClipToMediaPool,
            f"Failed to add {sfx_path} to Media Pool",
            sfx_path
        )
        
        if not media_clip:
            raise EditPlannerError(f"Could not import media file: {sfx_path}")
        
        # Determine target track
        if track_index is None:
            # Find first available audio track or create one
            track_index = self._find_or_create_audio_track()
        
        # Insert clip at timestamp
        success = self.timeline.InsertMediaOnTrack(
            track_index + 1,  # Resolve uses 1-based indexing
            start_frame,
            media_clip
        )
        
        if not success:
            raise EditPlannerError(
                f"Failed to insert {os.path.basename(sfx_path)} at {timestamp_seconds}s"
            )
        
        # Apply volume adjustment if needed
        if volume_db != 0.0:
            self._apply_volume_to_clip(track_index, start_frame, volume_db)
        
        # Apply fades
        if fade_in_ms > 0 or fade_out_ms > 0:
            self._apply_fades_to_clip(track_index, start_frame, fade_in_ms, fade_out_ms)
        
        return True
    
    def _find_or_create_audio_track(self) -> int:
        """Find or create an audio track for SFX."""
        # Try to find existing audio tracks
        for i in range(1, 20):  # Check up to 20 tracks
            track = self.timeline.GetTrack('audio', i)
            if track is None:
                # Create new track
                success = self.timeline.AddTrack('audio')
                if success:
                    return i - 1  # Convert to 0-based
                break
        
        # Return last track index as fallback
        return 0
    
    def _apply_volume_to_clip(self, track_index: int, start_frame: int, volume_db: float):
        """Apply volume adjustment to a clip."""
        # Note: This requires Resolve Studio for advanced audio automation
        # Free version has limited support
        try:
            items = self.timeline.GetItemListInTrack('audio', track_index + 1)
            for item in items:
                if item.GetStart() == start_frame:
                    # Set clip gain
                    item.SetProperty({
                        'Clip Audio Gain': volume_db
                    })
                    break
        except Exception:
            # Non-fatal: volume adjustment failed but clip was inserted
            print(f"Warning: Could not apply volume adjustment ({volume_db}dB)")
    
    def _apply_fades_to_clip(self, track_index: int, start_frame: int, fade_in_ms: int, fade_out_ms: int):
        """Apply fade in/out to a clip."""
        try:
            items = self.timeline.GetItemListInTrack('audio', track_index + 1)
            for item in items:
                if item.GetStart() == start_frame:
                    # Set fade in/out durations (in frames)
                    fps = self.connector.get_timeline_fps(self.timeline)
                    fade_in_frames = int((fade_in_ms / 1000.0) * fps)
                    fade_out_frames = int((fade_out_ms / 1000.0) * fps)
                    
                    item.SetProperty({
                        'Fade In': fade_in_frames,
                        'Fade Out': fade_out_frames
                    })
                    break
        except Exception:
            # Non-fatal
            print("Warning: Could not apply fade effects")
    
    def add_zoom_effect(
        self,
        timestamp_seconds: float,
        duration_seconds: float = 2.0,
        zoom_level: float = 1.5
    ) -> bool:
        """
        Add a dynamic zoom effect at the specified timestamp.
        
        Uses Resolve's built-in Dynamic Zoom feature which is hardware-accelerated
        and doesn't require heavy Fusion compositions.
        
        Args:
            timestamp_seconds: When to start the zoom
            duration_seconds: How long the zoom lasts
            zoom_level: Zoom multiplier (1.5 = 150% zoom)
            
        Returns:
            True if effect was applied successfully
        """
        if not self.timeline:
            return False
        
        fps = self.connector.get_timeline_fps(self.timeline)
        start_frame = int(timestamp_seconds * fps)
        
        # Find video clip at this timestamp
        for track_idx in range(1, 10):
            items = self.timeline.GetItemListInTrack('video', track_idx)
            for item in items:
                item_start = item.GetStart()
                item_end = item.GetEnd()
                
                if item_start <= start_frame <= item_end:
                    # Enable Dynamic Zoom on this clip
                    try:
                        item.SetProperty({
                            'Dynamic Zoom Enabled': True,
                            'Dynamic Zoom Start Scale': 1.0,
                            'Dynamic Zoom End Scale': zoom_level
                        })
                        return True
                    except Exception as e:
                        raise EditPlannerError(
                            f"Failed to apply zoom effect: {e}. "
                            "Note: Dynamic Zoom may require Resolve Studio."
                        )
        
        return False  # No clip found at timestamp
    
    def add_caption(
        self,
        text: str,
        timestamp_seconds: float,
        duration_seconds: float = 3.0,
        position: str = "bottom_center"
    ) -> bool:
        """
        Add a text caption overlay.
        
        Note: Full caption support requires Resolve 18+ and may have
        limitations in the free version.
        
        Args:
            text: Caption text to display
            timestamp_seconds: When to show the caption
            duration_seconds: How long to display it
            position: Position preset ("bottom_center", "top_center", etc.)
            
        Returns:
            True if caption was added successfully
        """
        if not self.timeline:
            return False
        
        fps = self.connector.get_timeline_fps(self.timeline)
        start_frame = int(timestamp_seconds * fps)
        end_frame = start_frame + int(duration_seconds * fps)
        
        # Try to add subtitle/caption track (Resolve 18+)
        try:
            # Check if subtitle tracks are supported
            subtitle_track = self.timeline.AddTrack('subtitle')
            if subtitle_track:
                # Add subtitle item
                success = self.timeline.CreateSubtitle(
                    1,  # Track index
                    start_frame,
                    end_frame,
                    text
                )
                return success is not None
        except Exception:
            # Subtitle API not available (older Resolve or free version)
            pass
        
        # Fallback: Create text title in Fusion
        # This is more complex and may not work in all versions
        print("Note: Advanced captions require Resolve 18+ Studio version")
        return False
    
    def add_transition(
        self,
        timestamp_seconds: float,
        transition_type: str = "cross_dissolve",
        duration_frames: int = 30
    ) -> bool:
        """
        Add a transition between clips at the specified timestamp.
        
        Args:
            timestamp_seconds: Where to place the transition
            transition_type: Type of transition ("cross_dissolve", "dip_to_color", etc.)
            duration_frames: Transition duration in frames
            
        Returns:
            True if transition was added
        """
        if not self.timeline:
            return False
        
        fps = self.connector.get_timeline_fps(self.timeline)
        center_frame = int(timestamp_seconds * fps)
        half_duration = duration_frames // 2
        
        start_frame = center_frame - half_duration
        end_frame = center_frame + half_duration
        
        try:
            # Add transition between clips
            success = self.timeline.AddTransition(
                start_frame,
                end_frame,
                transition_type
            )
            return success is not None
        except Exception as e:
            raise EditPlannerError(f"Failed to add transition: {e}")
    
    def apply_edit_plan(
        self,
        edit_decisions: List[Dict[str, Any]],
        sfx_catalog: List[Dict[str, Any]],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Dict[str, Any]:
        """
        Apply a complete edit plan to the timeline.
        
        Args:
            edit_decisions: List from llm_planner.build_edit_plan()
            sfx_catalog: SFX index from sound_library.build_sfx_index()
            progress_callback: Optional callback(current, total)
            
        Returns:
            Summary dict with counts of applied edits
        """
        if not edit_decisions:
            return {"applied": 0, "failed": 0, "warnings": []}
        
        # Build path lookup for SFX files
        sfx_path_map = {entry['filename']: entry['path'] for entry in sfx_catalog}
        
        results = {
            "applied": 0,
            "failed": 0,
            "warnings": []
        }
        
        total = len(edit_decisions)
        
        for i, decision in enumerate(edit_decisions):
            try:
                sfx_filename = decision.get('sfx_filename')
                timestamp = decision.get('timestamp', 0.0)
                
                if not sfx_filename:
                    results["warnings"].append(f"Decision {i}: Missing sfx_filename")
                    continue
                
                # Look up SFX path
                sfx_path = sfx_path_map.get(sfx_filename)
                if not sfx_path:
                    results["warnings"].append(
                        f"Decision {i}: SFX '{sfx_filename}' not found in catalog"
                    )
                    continue
                
                if not os.path.exists(sfx_path):
                    results["warnings"].append(
                        f"Decision {i}: SFX file not found: {sfx_path}"
                    )
                    continue
                
                # Insert the SFX
                self.insert_sfx(
                    sfx_path=sfx_path,
                    timestamp_seconds=timestamp,
                    volume_db=-3.0,  # Slightly lower to not overpower original audio
                    fade_in_ms=50,
                    fade_out_ms=100
                )
                
                results["applied"] += 1
                
            except EditPlannerError as e:
                results["failed"] += 1
                results["warnings"].append(f"Decision {i}: {e}")
            
            # Report progress
            if progress_callback:
                progress_callback(i + 1, total)
        
        return results


if __name__ == "__main__":
    """Manual smoke test for EditPlanner."""
    print("EditPlanner Smoke Test")
    print("=" * 60)
    
    # Sample edit decisions (would normally come from llm_planner)
    sample_decisions = [
        {
            "timestamp": 5.2,
            "sfx_filename": "applause_01.wav",
            "reason": "Applause detected, reinforce with SFX",
            "confidence": 0.85
        },
        {
            "timestamp": 10.5,
            "sfx_filename": "explosion_boom.wav",
            "reason": "Explosion moment needs impact enhancement",
            "confidence": 0.92
        }
    ]
    
    # Sample SFX catalog
    sample_catalog = [
        {
            "filename": "applause_01.wav",
            "path": r"C:\Sounds\applause_01.wav",
            "duration_seconds": 3.5,
            "sample_rate": 44100,
            "tags": ["applause", "crowd"]
        },
        {
            "filename": "explosion_boom.wav",
            "path": r"C:\Sounds\explosion_boom.wav",
            "duration_seconds": 2.0,
            "sample_rate": 44100,
            "tags": ["explosion", "impact"]
        }
    ]
    
    print("\nSample edit decisions:")
    for d in sample_decisions:
        print(f"  [{d['timestamp']:.2f}s] {d['sfx_filename']} - {d['reason']}")
    
    print("\nAttempting to connect to Resolve...")
    
    try:
        planner = EditPlanner()
        print("✓ Connected to Resolve")
        
        print("\nApplying edit plan...")
        results = planner.apply_edit_plan(
            sample_decisions,
            sample_catalog,
            progress_callback=lambda c, t: print(f"  Progress: {c}/{t}")
        )
        
        print(f"\nResults:")
        print(f"  Applied: {results['applied']}")
        print(f"  Failed: {results['failed']}")
        if results['warnings']:
            print(f"  Warnings:")
            for w in results['warnings']:
                print(f"    - {w}")
        
        print("\n" + "=" * 60)
        print("Smoke test completed!")
        
    except EditPlannerError as e:
        print(f"✗ Edit planner error: {e}")
        print("\nNote: This test requires DaVinci Resolve to be running")
        print("with a project open and a timeline active.")
        sys.exit(1)
