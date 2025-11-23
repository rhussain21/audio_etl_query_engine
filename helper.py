# utils.py
import re
from typing import *
import subprocess

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    
    if len(words) <= chunk_size:
        return [text]  # If text is short, return as single chunk
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk = ' '.join(chunk_words)
        chunks.append(chunk)
        
        # Stop if we've reached the end
        if i + chunk_size >= len(words):
            break
    
    return chunks


def chunk_text_by_sentences(text: str, episode_id: str, episode_title: str, chunk_size: int = 500, overlap: int = 50) -> Tuple[List[str], List[Dict]]:
    
    # Split into sentences (simple approach)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    

    chunks = []
    current_chunk = []
    current_word_count = 0
    chunk_id = 0
    metadata = []
    
    for sentence in sentences:
        sentence_words = len(sentence.split())
        
        # If adding this sentence would exceed chunk_size, start new chunk
        if current_word_count + sentence_words > chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))


            metadata.append({
                "chunk_id": chunk_id,
                "episode_id": episode_id,
                "episode_title": episode_title,
                "word_count":current_word_count
            })
            

            chunk_id += 1


            # Keep last few sentences for overlap
            overlap_sentences = []
            overlap_words = 0
            for s in reversed(current_chunk):
                overlap_words += len(s.split())
                overlap_sentences.insert(0, s)
                if overlap_words >= overlap:
                    break
            
            current_chunk = overlap_sentences
            current_word_count = overlap_words
        
        current_chunk.append(sentence)
        current_word_count += sentence_words

        
    

    if current_chunk:
        chunks.append(' '.join(current_chunk))
        metadata.append({
                "chunk_id": chunk_id,
                "episode_id": episode_id,
                "episode_title": episode_title,
                "word_count":current_word_count
            })
    
    return chunks, metadata


def chunk_segments_with_overlap(segments, episode_id, episode_title, max_words=200, overlap_words=30):
    chunks, metadata = [], []
    current_chunk, current_words = [], 0
    chunk_id = 0
    chunk_start = None
    last_words = []  # for overlap
    
    for seg in segments:
        seg_words = seg["text"].split()
        seg_len = len(seg_words)

        # if adding this segment would exceed max_words → close current chunk
        if current_words + seg_len > max_words and current_chunk:
            chunk_text = " ".join(current_chunk)
            chunk_end = seg["start"]  # use start of next segment as cutoff
            
            chunks.append(chunk_text)
            metadata.append({
                "episode_id": episode_id,
                "episode_title": episode_title,
                "chunk_id": chunk_id,
                "start_time": chunk_start,
                "end_time": chunk_end,
                "word_count": current_words
            })
            
            # prepare next chunk with overlap
            chunk_id += 1
            overlap = last_words[-overlap_words:] if last_words else []
            current_chunk = overlap[:]  # copy overlap into next chunk
            current_words = len(overlap)
            chunk_start = seg["start"] if overlap == [] else chunk_end

        # add this segment
        if chunk_start is None:
            chunk_start = seg["start"]
        current_chunk.append(seg["text"])
        current_words += seg_len
        last_words.extend(seg_words)

        # trim memory of last_words (to avoid it growing infinitely)
        if len(last_words) > overlap_words:
            last_words = last_words[-overlap_words:]

    # last chunk
    if current_chunk:
        chunk_text = " ".join(current_chunk)
        chunk_end = segments[-1]["end"]
        
        chunks.append(chunk_text)
        metadata.append({
            "episode_id": episode_id,
            "episode_title": episode_title,
            "chunk_id": chunk_id,
            "start_time": chunk_start,
            "end_time": chunk_end,
            "word_count": current_words
        })

    return chunks, metadata


def run_ollama(prompt, model="llama3"):
    """Run a local LLM via Ollama CLI and return text output."""
    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode("utf-8"),
        capture_output=True
    )
    return result.stdout.decode("utf-8").strip()