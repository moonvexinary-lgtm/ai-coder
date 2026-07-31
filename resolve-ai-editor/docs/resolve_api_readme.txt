DaVinci Resolve Python API Documentation Reference
==================================================

This file contains reference information for working with DaVinci Resolve's
Python scripting API.

Key Resources:
--------------
1. Official DaVinci Resolve Developer Documentation
   https://developer.blackmagicdesign.com/

2. DaVinci Resolve Scripting Guide (PDF)
   Usually installed with Resolve at:
   C:\Program Files\Blackmagic Design\DaVinci Resolve\Documentation\

3. Python API Reference
   The resolve module provides these main objects:
   - Resolve(): Main application object
   - Project: Current project
   - MediaPool: Media storage and organization
   - Timeline: Edit sequences
   - Track: Audio/video tracks within timelines
   - Clip: Individual media clips

Basic Usage Pattern:
--------------------
import DaVinciResolveScript as dvr_script

resolve = dvr_script.scriptapp("Resolve")
project_manager = resolve.GetProjectManager()
project = project_manager.GetCurrentProject()
media_pool = project.GetMediaPool()
timeline = project.GetCurrentTimeline()

Common Operations:
------------------
- Get/Set timeline properties
- Create/delete clips
- Modify clip positions and durations
- Apply transitions and effects
- Export/import EDL, AAF, XML

Note: The Resolve Python API must be called from within Resolve's
scripting environment or via remote scripting with proper permissions.
