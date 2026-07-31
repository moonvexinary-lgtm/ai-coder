"""DaVinci Resolve connector module.

This module handles communication with DaVinci Resolve via its Python API.
It provides functions to:
- Connect to a running Resolve instance
- Access project and timeline data
- Retrieve clip information from timelines
- Browse the media pool
"""

import os
import sys
from typing import Any, Dict, List, Optional


class ResolveConnectionError(Exception):
    """Custom exception for Resolve API connection errors.
    
    Wraps cryptic Resolve API errors with human-readable messages.
    """
    pass


def _add_resolve_to_path() -> None:
    """Add the DaVinci Resolve Scripting module path to sys.path if needed.
    
    Checks the standard Windows install location and adds it if the
    DaVinciResolveScript module is not already importable.
    """
    # Standard Windows install path for Resolve scripting modules
    resolve_script_path = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting\Modules"
    
    if os.path.isdir(resolve_script_path) and resolve_script_path not in sys.path:
        sys.path.insert(0, resolve_script_path)


def get_resolve() -> Any:
    """Get the DaVinci Resolve application object.
    
    Imports DaVinciResolveScript and returns the Resolve application object.
    Handles the case where Resolve is not running or the module is not found.
    
    Returns:
        The Resolve application object from DaVinciResolveScript.
        
    Raises:
        RuntimeError: If DaVinci Resolve is not running or the scripting
                      module cannot be imported. Includes instructions for
                      the user to resolve the issue.
    """
    _add_resolve_to_path()
    
    try:
        import DaVinciResolveScript as dvr_script
    except ImportError as e:
        raise RuntimeError(
            "Cannot import DaVinciResolveScript module.\n\n"
            "Please ensure:\n"
            "1. DaVinci Resolve is installed on this machine.\n"
            "2. You are running this script on Windows (the Resolve scripting "
            "API is Windows-only for external scripting).\n"
            "3. If running externally, the script path is added in Resolve's "
            "preferences under 'System' > 'Enable Remote Scripting'.\n\n"
            f"Original error: {e}"
        )
    
    try:
        resolve = dvr_script.scriptapp("Resolve")
    except Exception as e:
        raise RuntimeError(
            "Failed to connect to DaVinci Resolve.\n\n"
            "Please ensure:\n"
            "1. DaVinci Resolve is currently running.\n"
            "2. A project is open in Resolve.\n"
            "3. Remote scripting is enabled in Resolve preferences "
            "(System > Enable Remote Scripting) if running externally.\n\n"
            f"Original error: {e}"
        )
    
    if resolve is None:
        raise RuntimeError(
            "DaVinci Resolve is not running or returned a null object.\n"
            "Please launch DaVinci Resolve and open a project before running this script."
        )
    
    return resolve


class ResolveConnector:
    """Wrapper class for DaVinci Resolve API interactions.
    
    Provides a higher-level interface to common Resolve operations with
    proper error handling and human-readable error messages.
    
    Attributes:
        resolve: The DaVinci Resolve application object.
        project_manager: The ProjectManager object from Resolve.
    """
    
    def __init__(self) -> None:
        """Initialize the connector by connecting to Resolve.
        
        Raises:
            ResolveConnectionError: If connection to Resolve fails.
        """
        try:
            self.resolve = get_resolve()
            self.project_manager = self._wrap_call(
                self.resolve.GetProjectManager,
                "Failed to get ProjectManager from Resolve"
            )
        except RuntimeError as e:
            # Re-raise runtime errors from get_resolve as ResolveConnectionError
            raise ResolveConnectionError(str(e))
    
    def _wrap_call(self, func: callable, error_msg: str, *args: Any, **kwargs: Any) -> Any:
        """Wrap a Resolve API call with exception handling.
        
        Args:
            func: The Resolve API function to call.
            error_msg: Base error message to use if the call fails.
            *args: Positional arguments to pass to func.
            **kwargs: Keyword arguments to pass to func.
            
        Returns:
            The result of the function call.
            
        Raises:
            ResolveConnectionError: If the API call raises an exception.
        """
        try:
            return func(*args, **kwargs)
        except Exception as e:
            raise ResolveConnectionError(f"{error_msg}: {e}")
    
    def get_current_project(self) -> Any:
        """Get the currently active project in Resolve.
        
        Returns:
            The current Project object.
            
        Raises:
            ResolveConnectionError: If no project is open or the API call fails.
        """
        return self._wrap_call(
            self.project_manager.GetCurrentProject,
            "Failed to get current project. Ensure a project is open in Resolve"
        )
    
    def get_current_timeline(self) -> Any:
        """Get the currently active timeline in the current project.
        
        Returns:
            The current Timeline object, or None if no timeline is active.
            
        Raises:
            ResolveConnectionError: If the API call fails (but returns None if
                                    no timeline is selected, which is valid).
        """
        project = self.get_current_project()
        return self._wrap_call(
            project.GetCurrentTimeline,
            "Failed to get current timeline"
        )
    
    def list_timelines(self) -> List[str]:
        """List all timeline names in the current project.
        
        Returns:
            A list of timeline names (strings).
            
        Raises:
            ResolveConnectionError: If the API call fails.
        """
        project = self.get_current_project()
        timelines = self._wrap_call(
            project.GetTimelines,
            "Failed to get timelines from project"
        )
        
        if timelines is None:
            return []
        
        timeline_names = []
        for timeline in timelines:
            name = self._wrap_call(
                timeline.GetName,
                "Failed to get timeline name"
            )
            if name:
                timeline_names.append(name)
        
        return timeline_names
    
    def get_timeline_clips(self, timeline: Any) -> List[Dict[str, Any]]:
        """Get all clips from the specified timeline.
        
        Args:
            timeline: A Timeline object from Resolve.
            
        Returns:
            A list of dicts, each containing:
            - name: Clip name (str)
            - start_frame: Start frame in the timeline (int)
            - end_frame: End frame in the timeline (int)
            - track_index: Track index (int, 0-based)
            - track_type: Track type ('video' or 'audio')
            
        Raises:
            ResolveConnectionError: If the API call fails.
        """
        if timeline is None:
            return []
        
        clips_data = []
        
        # Get video and audio tracks
        for track_type, get_track_func, get_clips_func in [
            ('video', lambda t, i: t.GetTrack('video', i), lambda tr: tr.GetItems()),
            ('audio', lambda t, i: t.GetTrack('audio', i), lambda tr: tr.GetItems())
        ]:
            track_index = 1  # Resolve API uses 1-based indexing for tracks
            while True:
                track = self._wrap_call(
                    get_track_func,
                    f"Failed to get {track_type} track {track_index}",
                    timeline, track_index
                )
                
                if track is None:
                    break  # No more tracks of this type
                
                items = self._wrap_call(
                    get_clips_func,
                    f"Failed to get items from {track_type} track {track_index}",
                    track
                )
                
                if items:
                    for item in items:
                        clip_info = self._get_clip_info(item, track_index - 1, track_type)
                        if clip_info:
                            clips_data.append(clip_info)
                
                track_index += 1
        
        return clips_data
    
    def _get_clip_info(self, item: Any, track_index: int, track_type: str) -> Optional[Dict[str, Any]]:
        """Extract clip information from a timeline item.
        
        Args:
            item: A TimelineItem object from Resolve.
            track_index: The 0-based track index.
            track_type: The track type ('video' or 'audio').
            
        Returns:
            A dict with clip info, or None if the item is invalid.
        """
        try:
            name = item.GetName()
            start_frame = item.GetStart()
            end_frame = item.GetEnd()
            
            return {
                'name': name,
                'start_frame': start_frame,
                'end_frame': end_frame,
                'track_index': track_index,
                'track_type': track_type
            }
        except Exception:
            # Skip items that can't be read
            return None
    
    def get_timeline_fps(self, timeline: Any) -> float:
        """Get the frame rate of the specified timeline.
        
        Args:
            timeline: A Timeline object from Resolve.
            
        Returns:
            The timeline's frame rate as a float.
            
        Raises:
            ResolveConnectionError: If the API call fails.
        """
        if timeline is None:
            raise ResolveConnectionError("Cannot get FPS: timeline is None")
        
        fps = self._wrap_call(
            timeline.GetSetting,
            "Failed to get timeline frame rate",
            "timelineFrameRate"
        )
        
        if fps is None:
            raise ResolveConnectionError(
                "Timeline frame rate setting returned None. "
                "Ensure the timeline is valid."
            )
        
        try:
            return float(fps)
        except (ValueError, TypeError) as e:
            raise ResolveConnectionError(
                f"Timeline frame rate is not a valid number: {fps}. Error: {e}"
            )
    
    def get_media_pool_root(self) -> Any:
        """Get the root folder of the Media Pool in the current project.
        
        Returns:
            The root MediaPoolFolder object for browsing imported media.
            
        Raises:
            ResolveConnectionError: If the API call fails.
        """
        project = self.get_current_project()
        media_pool = self._wrap_call(
            project.GetMediaPool,
            "Failed to get MediaPool from project"
        )
        
        if media_pool is None:
            raise ResolveConnectionError(
                "MediaPool is None. Ensure a project is open in Resolve."
            )
        
        root_folder = self._wrap_call(
            media_pool.GetRootFolder,
            "Failed to get root folder from MediaPool"
        )
        
        return root_folder


if __name__ == "__main__":
    """Smoke test: Connect to Resolve and print current project/timeline names."""
    print("DaVinci Resolve Connector Smoke Test")
    print("=" * 40)
    
    try:
        connector = ResolveConnector()
        print("✓ Successfully connected to DaVinci Resolve\n")
        
        # Get current project
        project = connector.get_current_project()
        project_name = connector._wrap_call(
            project.GetName,
            "Failed to get project name"
        )
        print(f"Current Project: {project_name}")
        
        # Get current timeline
        timeline = connector.get_current_timeline()
        if timeline:
            timeline_name = connector._wrap_call(
                timeline.GetName,
                "Failed to get timeline name"
            )
            print(f"Current Timeline: {timeline_name}")
            
            # Show timeline FPS
            fps = connector.get_timeline_fps(timeline)
            print(f"Timeline FPS: {fps}")
            
            # List all timelines
            all_timelines = connector.list_timelines()
            print(f"\nAll Timelines ({len(all_timelines)}):")
            for name in all_timelines:
                print(f"  - {name}")
            
            # Get clips from current timeline
            clips = connector.get_timeline_clips(timeline)
            print(f"\nClips in current timeline ({len(clips)}):")
            for clip in clips[:10]:  # Show first 10
                print(f"  - {clip['name']} [{clip['track_type']}] "
                      f"track {clip['track_index']}: "
                      f"frames {clip['start_frame']}-{clip['end_frame']}")
            if len(clips) > 10:
                print(f"  ... and {len(clips) - 10} more clips")
        else:
            print("Current Timeline: None (no timeline is active)")
            all_timelines = connector.list_timelines()
            if all_timelines:
                print(f"\nAvailable Timelines ({len(all_timelines)}):")
                for name in all_timelines:
                    print(f"  - {name}")
        
        # Show media pool root
        root = connector.get_media_pool_root()
        root_name = connector._wrap_call(
            root.GetName,
            "Failed to get root folder name"
        )
        print(f"\nMedia Pool Root: {root_name}")
        
    except ResolveConnectionError as e:
        print(f"✗ Connection Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"✗ Unexpected Error: {e}")
        sys.exit(1)
    
    print("\n" + "=" * 40)
    print("Smoke test completed successfully!")
