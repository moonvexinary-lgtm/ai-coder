"""Cache management module for analysis results.

This module provides a SQLite-based caching mechanism for expensive analysis results:
- Transcription data (from Whisper)
- Vision events (from Ollama vision model)
- Audio events (from YAMNet)

Caching Strategy:
-----------------
To avoid re-running expensive analysis when re-opening projects, we cache results per source
video file. The cache key is computed from:
  - Absolute file path
  - File size in bytes
  - File modification time (mtime)
  - Cache schema version (from config)

This approach avoids hashing entire large video files (which would be slow), while still
detecting when a file has been replaced or modified. If any of these attributes change,
the cache is considered stale and will be invalidated.

The cache stores partial results independently - if only transcription has been computed,
only that field is populated. This allows incremental analysis pipelines.

Schema versioning ensures that when the cache structure changes, old entries are automatically
detected as stale and can be cleared.

Usage:
------
    from core.cache import AnalysisCache
    
    cache = AnalysisCache()
    
    # Check if we have cached data
    cached = cache.get("/path/to/video.mp4")
    if cached and cached.get('transcription_json'):
        # Use cached transcription
        pass
    
    # Store new results
    cache.set_transcription("/path/to/video.mp4", {"segments": [...]})
    cache.set_vision_events("/path/to/video.mp4", [{"time": 0.0, "label": "person"}])
    
    # Check if file changed since caching
    if cache.is_stale("/path/to/video.mp4"):
        cache.clear("/path/to/video.mp4")
"""

import json
import sqlite3
import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

import config


class CustomJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles datetime and Path objects safely."""
    
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def _compute_cache_key(source_path: str) -> str:
    """
    Compute a cache key based on file path, size, mtime, and schema version.
    
    Args:
        source_path: Absolute path to the source video file.
        
    Returns:
        A SHA256 hash string representing the cache key.
    """
    abs_path = str(Path(source_path).resolve())
    
    try:
        stat_info = os.stat(abs_path)
        file_size = stat_info.st_size
        file_mtime = stat_info.st_mtime
    except OSError:
        # File doesn't exist or isn't accessible
        file_size = 0
        file_mtime = 0
    
    key_string = f"{abs_path}|{file_size}|{file_mtime}|{config.CACHE_SCHEMA_VERSION}"
    return hashlib.sha256(key_string.encode('utf-8')).hexdigest()


class AnalysisCache:
    """
    SQLite-based cache for analysis results per source video file.
    
    Stores transcription, vision events, and audio events as JSON blobs,
    keyed by a hash of file path, size, mtime, and schema version.
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize the cache with a database connection.
        
        Args:
            db_path: Optional custom path for the SQLite database.
                     Defaults to config.CACHE_DIR / "analysis_cache.sqlite".
        """
        if db_path is None:
            db_path = config.CACHE_DIR / "analysis_cache.sqlite"
        
        self.db_path = db_path
        self._init_db()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a new database connection with row factory enabled."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_db(self):
        """Initialize the database schema if it doesn't exist."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS analysis_cache (
                    cache_key TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    schema_version INTEGER NOT NULL,
                    file_size INTEGER,
                    file_mtime REAL,
                    transcription_json TEXT,
                    vision_events_json TEXT,
                    audio_events_json TEXT
                )
            """)
            conn.commit()
        finally:
            conn.close()
    
    def get(self, source_path: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve cached analysis results for a source file.
        
        Args:
            source_path: Path to the source video file.
            
        Returns:
            A dictionary containing any cached data (partial results included),
            or None if no cache entry exists for this file.
            Keys may include: 'transcription_json', 'vision_events_json', 'audio_events_json'
        """
        cache_key = _compute_cache_key(source_path)
        
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT transcription_json, vision_events_json, audio_events_json
                FROM analysis_cache
                WHERE cache_key = ?
            """, (cache_key,))
            
            row = cursor.fetchone()
            if row is None:
                return None
            
            result = {}
            if row['transcription_json']:
                result['transcription_json'] = json.loads(row['transcription_json'])
            if row['vision_events_json']:
                result['vision_events_json'] = json.loads(row['vision_events_json'])
            if row['audio_events_json']:
                result['audio_events_json'] = json.loads(row['audio_events_json'])
            
            return result if result else None
        finally:
            conn.close()
    
    def _update_field(self, source_path: str, field_name: str, data: Any):
        """
        Internal method to update a specific JSON field for a source file.
        Creates a new row if none exists, or updates the existing one.
        
        Args:
            source_path: Path to the source video file.
            field_name: Name of the JSON field to update.
            data: Data to serialize and store.
        """
        abs_path = str(Path(source_path).resolve())
        cache_key = _compute_cache_key(source_path)
        
        try:
            stat_info = os.stat(abs_path)
            file_size = stat_info.st_size
            file_mtime = stat_info.st_mtime
        except OSError:
            file_size = 0
            file_mtime = 0
        
        created_at = datetime.now().isoformat()
        json_data = json.dumps(data, cls=CustomJSONEncoder)
        
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # Check if entry exists
            cursor.execute("SELECT cache_key FROM analysis_cache WHERE cache_key = ?", (cache_key,))
            exists = cursor.fetchone() is not None
            
            if exists:
                cursor.execute(f"""
                    UPDATE analysis_cache
                    SET {field_name} = ?, created_at = ?, file_size = ?, file_mtime = ?
                    WHERE cache_key = ?
                """, (json_data, created_at, file_size, file_mtime, cache_key))
            else:
                cursor.execute(f"""
                    INSERT INTO analysis_cache
                    (cache_key, source_path, created_at, schema_version, file_size, file_mtime, {field_name})
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (cache_key, abs_path, created_at, config.CACHE_SCHEMA_VERSION, 
                      file_size, file_mtime, json_data))
            
            conn.commit()
        finally:
            conn.close()
    
    def set_transcription(self, source_path: str, data: Any):
        """
        Cache transcription results for a source file.
        
        Args:
            source_path: Path to the source video file.
            data: Transcription data (will be JSON serialized).
        """
        self._update_field(source_path, 'transcription_json', data)
    
    def set_vision_events(self, source_path: str, data: Any):
        """
        Cache vision analysis events for a source file.
        
        Args:
            source_path: Path to the source video file.
            data: Vision events data (will be JSON serialized).
        """
        self._update_field(source_path, 'vision_events_json', data)
    
    def set_audio_events(self, source_path: str, data: Any):
        """
        Cache audio event detection results for a source file.
        
        Args:
            source_path: Path to the source video file.
            data: Audio events data (will be JSON serialized).
        """
        self._update_field(source_path, 'audio_events_json', data)
    
    def is_stale(self, source_path: str) -> bool:
        """
        Check if the cached data is stale (file changed since caching).
        
        Args:
            source_path: Path to the source video file.
            
        Returns:
            True if the file has changed or no cache exists, False if cache is valid.
        """
        abs_path = str(Path(source_path).resolve())
        
        try:
            stat_info = os.stat(abs_path)
            current_size = stat_info.st_size
            current_mtime = stat_info.st_mtime
        except OSError:
            # File doesn't exist, consider stale
            return True
        
        cache_key = _compute_cache_key(source_path)
        
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT file_size, file_mtime, schema_version
                FROM analysis_cache
                WHERE cache_key = ?
            """, (cache_key,))
            
            row = cursor.fetchone()
            if row is None:
                return True  # No cache entry
            
            # Check schema version
            if row['schema_version'] != config.CACHE_SCHEMA_VERSION:
                return True
            
            # Check file size and mtime
            if row['file_size'] != current_size or row['file_mtime'] != current_mtime:
                return True
            
            return False
        finally:
            conn.close()
    
    def clear(self, source_path: str):
        """
        Clear cached data for a specific source file.
        
        Args:
            source_path: Path to the source video file.
        """
        cache_key = _compute_cache_key(source_path)
        
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM analysis_cache WHERE cache_key = ?", (cache_key,))
            conn.commit()
        finally:
            conn.close()
    
    def clear_all(self):
        """Clear all cached data from the database."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM analysis_cache")
            conn.commit()
        finally:
            conn.close()


if __name__ == "__main__":
    """
    Smoke test for the AnalysisCache module.
    Writes fake data and reads it back to verify functionality.
    """
    import tempfile
    
    # Create a temporary file to simulate a video file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(b"fake video content")
        tmp_path = tmp.name
    
    try:
        print("=== AnalysisCache Smoke Test ===\n")
        
        cache = AnalysisCache()
        
        # Clear any existing data for this file
        cache.clear(tmp_path)
        
        # Test setting and getting transcription
        print("1. Testing transcription cache...")
        fake_transcription = {
            "segments": [
                {"start": 0.0, "end": 2.5, "text": "Hello world"},
                {"start": 2.5, "end": 5.0, "text": "This is a test"}
            ],
            "language": "en"
        }
        cache.set_transcription(tmp_path, fake_transcription)
        
        result = cache.get(tmp_path)
        assert result is not None, "Expected cached data"
        assert result.get('transcription_json') == fake_transcription, "Transcription mismatch"
        print("   OK Transcription cached and retrieved successfully")
        
        # Test setting vision events
        print("2. Testing vision events cache...")
        fake_vision_events = [
            {"time": 0.0, "label": "person", "confidence": 0.95},
            {"time": 2.0, "label": "car", "confidence": 0.87}
        ]
        cache.set_vision_events(tmp_path, fake_vision_events)
        
        result = cache.get(tmp_path)
        assert result.get('vision_events_json') == fake_vision_events, "Vision events mismatch"
        print("   OK Vision events cached and retrieved successfully")
        
        # Test setting audio events
        print("3. Testing audio events cache...")
        fake_audio_events = [
            {"time": 1.0, "label": "laughter", "score": 0.82},
            {"time": 3.5, "label": "applause", "score": 0.76}
        ]
        cache.set_audio_events(tmp_path, fake_audio_events)
        
        result = cache.get(tmp_path)
        assert result.get('audio_events_json') == fake_audio_events, "Audio events mismatch"
        print("   OK Audio events cached and retrieved successfully")
        
        # Test partial results (all three should be present now)
        print("4. Testing partial results aggregation...")
        assert 'transcription_json' in result
        assert 'vision_events_json' in result
        assert 'audio_events_json' in result
        print("   OK All three analysis types present in cache")
        
        # Test is_stale with unchanged file
        print("5. Testing is_stale (unchanged file)...")
        assert not cache.is_stale(tmp_path), "Cache should not be stale for unchanged file"
        print("   OK Cache correctly reports not stale")
        
        # Test is_stale after modifying file
        print("6. Testing is_stale (modified file)...")
        with open(tmp_path, 'ab') as f:
            f.write(b"modified content")
        assert cache.is_stale(tmp_path), "Cache should be stale after file modification"
        print("   OK Cache correctly reports stale after modification")
        
        # Test clear
        print("7. Testing clear()...")
        cache.clear(tmp_path)
        result = cache.get(tmp_path)
        assert result is None, "Cache should be empty after clear"
        print("   OK Cache cleared successfully")
        
        # Test clear_all
        print("8. Testing clear_all()...")
        cache.set_transcription(tmp_path, {"test": "data"})
        cache.clear_all()
        result = cache.get(tmp_path)
        assert result is None, "Cache should be empty after clear_all"
        print("   OK clear_all() successful")
        
        print("\n=== All smoke tests passed! ===")
        
    finally:
        # Clean up temp file
        os.unlink(tmp_path)
