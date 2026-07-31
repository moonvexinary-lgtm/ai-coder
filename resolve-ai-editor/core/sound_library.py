"""
Sound Library Indexing and Matching Module.

This module handles:
1. Scanning a folder for sound effect files (.wav/.mp3/.ogg).
2. Extracting metadata (duration, sample rate) using librosa/soundfile.
3. Generating simple tags by parsing filenames (splitting on underscores/hyphens/spaces).
4. Matching a text query (e.g., "explosion loud") against the indexed sounds using
   a lightweight TF-IDF + cosine similarity approach (no heavy external NLP deps).
5. Returning the top-K matches sorted by relevance score.

All operations are designed to be CPU-light and memory-efficient.
"""

import os
import re
import math
from typing import List, Dict, Optional, Tuple
from pathlib import Path

import librosa
import soundfile as sf
import numpy as np

# Import config
try:
    from core import config
except ImportError:
    import config


class SoundLibraryError(Exception):
    """Custom exception for sound library errors."""
    pass


def _extract_tags_from_filename(filename: str) -> List[str]:
    """
    Generate simple tags by parsing the filename.
    Splits on underscores, hyphens, spaces, and removes extension.
    Converts to lowercase and filters out very short tokens.
    """
    # Remove extension
    name = Path(filename).stem
    
    # Split on underscores, hyphens, spaces
    tokens = re.split(r'[_\-\s]+', name)
    
    # Filter: lowercase, min length 2, remove pure numbers if desired (optional)
    tags = [t.lower() for t in tokens if len(t) >= 2]
    
    return tags


def _compute_tf_idf_query(query: str, documents: List[List[str]]) -> List[float]:
    """
    Compute TF-IDF similarity between a query and a list of document tag lists.
    Returns a list of similarity scores (one per document).
    
    This is a lightweight implementation without external NLP libraries.
    """
    if not documents or not query:
        return [0.0] * len(documents)
    
    # Tokenize query
    query_tokens = _extract_tags_from_filename(query)
    if not query_tokens:
        return [0.0] * len(documents)
    
    # Build vocabulary from all documents + query
    all_tokens = set(query_tokens)
    for doc in documents:
        all_tokens.update(doc)
    
    vocab = sorted(list(all_tokens))
    token_to_idx = {token: idx for idx, token in enumerate(vocab)}
    
    if not vocab:
        return [0.0] * len(documents)
    
    num_docs = len(documents)
    
    # Compute Document Frequency (DF) for each term
    df = np.zeros(len(vocab))
    for doc in documents:
        unique_tokens_in_doc = set(doc)
        for token in unique_tokens_in_doc:
            if token in token_to_idx:
                df[token_to_idx[token]] += 1
    
    # Compute IDF (with smoothing to avoid division by zero)
    idf = np.log((num_docs + 1) / (df + 1)) + 1
    
    # Compute TF-IDF vectors for documents
    doc_vectors = np.zeros((num_docs, len(vocab)))
    for i, doc in enumerate(documents):
        # Term Frequency (raw count)
        for token in doc:
            if token in token_to_idx:
                doc_vectors[i, token_to_idx[token]] += 1
        
        # Multiply by IDF
        doc_vectors[i] *= idf
        
        # L2 Normalize
        norm = np.linalg.norm(doc_vectors[i])
        if norm > 0:
            doc_vectors[i] /= norm
    
    # Compute TF-IDF vector for query
    query_vector = np.zeros(len(vocab))
    for token in query_tokens:
        if token in token_to_idx:
            query_vector[token_to_idx[token]] += 1
    
    query_vector *= idf
    norm = np.linalg.norm(query_vector)
    if norm > 0:
        query_vector /= norm
    
    # Compute cosine similarity (dot product since vectors are normalized)
    similarities = np.dot(doc_vectors, query_vector)
    
    return similarities.tolist()


def build_sfx_index(folder_path: str, progress_callback: Optional[callable] = None) -> List[Dict]:
    """
    Walk the folder for .wav/.mp3/.ogg files and extract metadata.
    
    Args:
        folder_path: Path to the sound library folder.
        progress_callback: Optional callback(current_file_index, total_files).
        
    Returns:
        List of dicts with keys: filename, path, duration_seconds, sample_rate, tags.
    """
    supported_extensions = {'.wav', '.mp3', '.ogg'}
    sound_files = []
    
    # Collect all supported files
    for root, _, files in os.walk(folder_path):
        for file in files:
            ext = Path(file).suffix.lower()
            if ext in supported_extensions:
                sound_files.append(os.path.join(root, file))
    
    if not sound_files:
        return []
    
    index = []
    total_files = len(sound_files)
    
    for i, file_path in enumerate(sound_files):
        try:
            # Extract metadata using librosa (handles various formats)
            # We load with sr=None to preserve original sample rate
            y, sr = librosa.load(file_path, sr=None, duration=1.0)  # Load only 1s for speed
            
            # Get full duration without loading entire file
            duration = librosa.get_duration(path=file_path, sr=sr)
            
            filename = os.path.basename(file_path)
            tags = _extract_tags_from_filename(filename)
            
            entry = {
                "filename": filename,
                "path": file_path,
                "duration_seconds": round(duration, 3),
                "sample_rate": sr,
                "tags": tags
            }
            index.append(entry)
            
        except Exception as e:
            # Skip files that can't be read, log warning if needed
            print(f"Warning: Could not process {file_path}: {e}")
        
        if progress_callback:
            progress_callback(i + 1, total_files)
    
    return index


def match_sfx(query: str, sfx_catalog: List[Dict], top_k: int = None) -> List[Dict]:
    """
    Match a text query against the SFX catalog using TF-IDF similarity.
    
    Args:
        query: Text query (e.g., "explosion loud").
        sfx_catalog: List of SFX entries from build_sfx_index.
        top_k: Number of top results to return (defaults to config.SFX_MATCH_TOP_K).
        
    Returns:
        List of matching SFX entries with an added 'score' field, sorted by score desc.
    """
    if top_k is None:
        top_k = getattr(config, 'SFX_MATCH_TOP_K', 3)
    
    if not sfx_catalog or not query:
        return []
    
    # Prepare documents (list of tag lists)
    documents = [entry['tags'] for entry in sfx_catalog]
    
    # Compute similarities
    scores = _compute_tf_idf_query(query, documents)
    
    # Attach scores to entries
    scored_entries = []
    for entry, score in zip(sfx_catalog, scores):
        if score > 0:  # Only include positive matches
            entry_with_score = entry.copy()
            entry_with_score['score'] = round(score, 4)
            scored_entries.append(entry_with_score)
    
    # Sort by score descending
    scored_entries.sort(key=lambda x: x['score'], reverse=True)
    
    return scored_entries[:top_k]


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m core.sound_library <folder_path> [query]")
        print("Example: python -m core.sound_library ./sounds explosion")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    query = sys.argv[2] if len(sys.argv) > 2 else None
    
    def print_progress(current, total):
        print(f"\rIndexing: {current}/{total}", end='', flush=True)
    
    print(f"Scanning folder: {folder_path}")
    catalog = build_sfx_index(folder_path, progress_callback=print_progress)
    print(f"\nIndexed {len(catalog)} sound files.")
    
    if catalog:
        print("\nSample entries:")
        for entry in catalog[:3]:
            print(f"  - {entry['filename']} ({entry['duration_seconds']}s) Tags: {entry['tags']}")
    
    if query:
        print(f"\nSearching for: '{query}'")
        matches = match_sfx(query, catalog)
        
        if matches:
            print(f"Top {len(matches)} matches:")
            for m in matches:
                print(f"  [{m['score']:.3f}] {m['filename']} - Tags: {m['tags']}")
        else:
            print("No matches found.")
