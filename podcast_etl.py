import feedparser
import requests
import os
import json
from datetime import datetime
from podcast_db import PodcastStorage
from pydub import AudioSegment
from helper import *
from faster_whisper import WhisperModel
from vector_database import VectorDatabase
import whisper
import torch



class PodcastETL:

    def __init__(self, db: PodcastStorage = None,vdb: VectorDatabase = None, backend: str = "faster_whisper",  root_dir="podcast_files"):
        self.db = db
        self.vdb = vdb
        self.root_dir = root_dir
        self.backend = backend #default model for transcription
    

    def get_last_n_podcasts(self, rss_url: str, n: int = 10) -> dict:

        # --- Parse RSS feed ---
        feed = feedparser.parse(rss_url)
        if not feed.entries:
            print(f"⚠️ No entries found in RSS feed: {rss_url}")
            return

        # --- Extract podcast name from feed metadata ---
        podcast_name = feed.feed.get("title", "Unknown_Podcast")
        podcast_name_clean = re.sub(r'\s+', ' ', podcast_name)
        podcast_name = re.sub(r'[^\w\s-]', '', podcast_name).strip().replace(" ", "_")
        

        # --- Create folder structure ---
        podcast_folder = os.path.join(self.root_dir, podcast_name)
        os.makedirs(podcast_folder, exist_ok=True)

        print(f"\nFetching latest {n} episodes from {podcast_name}\n")

        # --- Process episodes ---
        for ep in feed.entries[:n]:
            audio_url = ep.enclosures[0].href if ep.enclosures else None
            if not audio_url:
                print(f"No audio found for episode: {ep.title}")
                continue

            # Clean up title for safe filenames
            title = re.sub(r'[^\w\s-]', '', ep.title).strip().replace(" ", "_")
            filename = os.path.join(podcast_folder, f"{title}.mp3")

            pub_date = ep.get("published", "")
            if not os.path.exists(filename):
                print(f"Downloading: {ep.title}")
                try:
                    r = requests.get(audio_url)
                    r.raise_for_status()
                    with open(filename, "wb") as f:
                        f.write(r.content)
                except Exception as e:
                    print(f"Failed to download {ep.title}: {e}")
                    continue
            else:
                print(f"Already downloaded: {ep.title}")

            # --- Get audio duration + file size ---
            try:
                audio = AudioSegment.from_file(filename)
                duration_seconds = len(audio) / 1000.0
                file_size_mb = round(os.path.getsize(filename) / (1024 * 1024), 2)
            except Exception as e:
                print(f"Error reading audio file for {ep.title}: {e}")
                duration_seconds = 0
                file_size_mb = 0

            # --- Build metadata entry ---
            metadata_entry = {
                "podcast_name": podcast_name_clean,
                "episode_title": ep.title,
                "pub_date": pub_date,
                "file_path": filename,
                "audio_url": audio_url,
                "duration_seconds": float(duration_seconds),
                "file_size_mb": float(file_size_mb),
            }

            # --- Add to DB if not already exists ---
            if not self.db.episode_exists(filename):
                print(f"Adding metadata for: {ep.title}")
                self.db.add_episode_metadata(metadata_entry)
            else:
                print(f"Episode already in DB: {ep.title}")

        print(f"\nDone fetching episodes for {podcast_name}\n")


    def _mlx_available(self):
        """Check if MLX Whisper can be imported and used."""
        try:
            import mlx_whisper
            return mlx_whisper
        except ImportError:
            return False

    # %%
    def transcribe_with_mlx(self, audio_file, model_repo="mlx-community/whisper-base-mlx"):

        """
        Transcribe audio using Apple MLX Whisper backend.
        Automatically runs on Apple Silicon via MLX (no CUDA/MPS headaches).
        """
        try:
            import mlx_whisper
    
        except ImportError:
            print("MLX not available")
        
        try:
            
            print(f"Transcribing with MLX Whisper | Model: {model_repo}")
            result = mlx_whisper.transcribe(
                audio_file,
                path_or_hf_repo=model_repo,   # can use other repos like small-mlx, tiny-mlx, etc.
                verbose=False
            )

            # Build output in same format as other backends
            transcript_text = result.get("text", "").strip()
            segments = result.get("segments", [])
            return {
                "transcript": transcript_text,
                "language": result.get("language", "unknown"),
                "segments": json.dumps(segments, ensure_ascii=False),
                "method": "mlx_whisper"
            }

        except Exception as e:
            print(f"Error during MLX Whisper transcription: {e}")
            raise



    # %%
    def transcribe_with_faster_whisper(self, audio_file, model_size="base.en", device="cpu", compute_type="int8"):
        
        try:
            # Initialize model with optimization settings
            model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                cpu_threads=0 if device == "cpu" else None,  # Use all CPU cores
            )
            
            # Transcribe with speed optimizations
            segments, info = model.transcribe(
                audio_file,
                beam_size=1,        # Lower = faster
                best_of=1,          # Lower = faster  
                temperature=0,      # Deterministic output
                vad_filter=True,    # Skip silence for speed
                vad_parameters=dict(min_silence_duration_ms=1000)
            )
            
            # Convert segments to list and extract text
            segments_list = list(segments)
            transcript = " ".join([segment.text for segment in segments_list])
            
            return {
                "transcript": transcript.strip(),
                "language": info.language,
                "segments": json.dumps([
                    {"text": s.text.strip(), "start": float(s.start), "end": float(s.end)}
                    for s in segments_list
                ], ensure_ascii=False),
                "method":self.backend
            }
            
        except Exception as e:
            print(f"Error during faster-whisper transcription: {e}")
            raise

    def transcribe_with_whisper(self, audio_file, model_size="base", device="auto"):
        """
        Transcribe audio using OpenAI's Whisper (PyTorch).
        Automatically uses MPS on Apple Silicon if available.
        """
        
        # --- Device auto-selection ---
        if device == "auto":
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"

        print(f"Transcribing with OpenAI Whisper | Model: {model_size}, Device: {device}")

        try:
            model = whisper.load_model(model_size, device=device)
            result = model.transcribe(audio_file, verbose=False)

            # Build output structure similar to faster-whisper
            segments_json = json.dumps([
                {"text": s["text"].strip(), "start": float(s["start"]), "end": float(s["end"])}
                for s in result["segments"]
            ], ensure_ascii=False)

            return {
                "transcript": result["text"].strip(),
                "language": result.get("language", "unknown"),
                "segments": segments_json,
                "method": "openai_whisper"
            }

        except Exception as e:
            print(f"Error during OpenAI Whisper transcription: {e}")
            raise

    def transcribe_all_podcasts(self, file_path_list, model_size="base.en", device="auto", compute_type="int8"):
        """
        Transcribe all podcasts from a list of file paths (DB-provided).
        """
        for filepath in file_path_list:
            print(f"\nProcessing: {filepath}")

            entry = self.db.get_episode_entry_with_path(filepath)
            if (entry and entry["transcript"] is not None) & (entry["transcript"] != "failed"):
                print(f"Skipping {filepath}: already transcribed.")
                continue

            if self.backend == "faster_whisper":
                try:
                    result = self.transcribe_with_faster_whisper(audio_file=filepath, device=device,compute_type=compute_type)
                except Exception as e:
                    print(f"Failed to transcribe {filepath}: {e}")
                    # optional defensive check
                    if entry and "id" in entry:
                        self.db.update_transcript(entry["file_path"], {
                                "transcript": "failed",
                                "transcription_status": "failed",
                                "transcript_method": "faster_whisper"
                            })
                    continue
            elif self.backend == "mlx":
                
                try:
                    print("Transcribing with mlx Whisper")
                    result = self.transcribe_with_mlx(audio_file=filepath) 
                except Exception as e:
                    print(f"Failed to transcribe {filepath}: {e}")
                    print("Falling back to faster_whisper model")

                    try:
                        result = self.transcribe_with_faster_whisper(audio_file=filepath, device=device,compute_type=compute_type)
                    except Exception as e2:

                        print("Transcription failed.")

                        if entry and "id" in entry:
                            self.db.update_transcript(entry["file_path"], {
                                    "transcript": "failed",
                                    "transcription_status": "failed",
                                    "transcript_method": "faster_whisper"
                                })
                        continue

            elif self.backend == "openai_whisper":
                try:
                    print(f"Transcribing with OpenAI Whisper | Model: {model_size}, Device: {device}")
                    result = self.transcribe_with_whisper(
                        audio_file=filepath,
                        model_size=model_size,
                        device='mps'
                    )

                except Exception as e:
                    print(f"GPU (MPS) transcription failed for {filepath}: {e}")
                    print("Retrying on CPU...")

                    try:
                        result = self.transcribe_with_whisper(
                            audio_file=filepath,
                            model_size=model_size,
                            device="cpu"
                        )

                    except Exception as e2:
                        print(f"CPU transcription also failed for {filepath}: {e2}")

                        if entry and "file_path" in entry:
                            self.db.update_transcript(entry["file_path"], {
                                "transcript": "failed",
                                "transcription_status": "failed",
                                "transcript_method": "openai_whisper"
                            })

                        continue  # skip to next file if both attempts failed

            # Update DB
            if entry:
                entry.update({
                    'transcript': result['transcript'],
                    'language': result['language'],
                    'transcription_status': 'completed',
                    'transcript_method': result['method'],
                    'transcription_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'segments': result['segments']
                })
                self.db.update_episode_entry_with_path(entry)
                print(f"Transcribed: {entry['episode_title']}")

    def vectorize_episodes_in_batches(self, ep_list, vdb_path, batch_size=10):

        batch_ids = []

        for i, ep in enumerate(ep_list, 1):
            try:
                print(f"\n🔹 Processing episode {ep['id']}: {ep['episode_title']}")
                self.db.update_vectorization_status([ep['id']], 'in_progress')

                # --- Chunk text into overlapping segments ---
                segments = json.loads(ep['segments'])
                ep_chunks, ep_metadata = chunk_segments_with_overlap(
                    segments, ep['id'], ep['episode_title']
                )

                # --- Vectorize and add to FAISS index ---
                self.vdb.upsert_documents(ep_chunks, ep_metadata)

                batch_ids.append(ep['id'])

                # --- Save every batch_size episodes ---
                if i % batch_size == 0:
                    print(f"💾 Saving batch of {len(batch_ids)} episodes...")
                    self.vdb.save(vdb_path)
                    self.db.update_vectorization_status(batch_ids, 'completed')
                    batch_ids = []  # reset batch

            except Exception as e:
                self.db.update_vectorization_status([ep['id']], 'failed')
                print(f" Episode {ep['id']} failed: {e}")

        # --- Final save for leftover items ---
        if batch_ids:
            print(f"Saving final batch of {len(batch_ids)} episodes...")
            self.vdb.save(vdb_path)
            self.db.update_vectorization_status(batch_ids, 'completed')

        print("Vectorization completed for all episodes.")


if __name__ == "__main__":
    print("Running podcast_tools as main function")

    print("Create db instance")
    try:
        db = PodcastStorage()
    except Exception as e:
        print("Could not instantiate")

    print("create instance of PodcastIngestor")
    try:
        ingestor = PodcastETL(db)
        print("Success")
    except Exception as e:
        print("Could not instantiate")


    # print("Attempt to download podcast")
    # try:
    #     ingestor.get_last_n_podcasts(10)
    #     print("Success")
    # except Exception as e:
    #     print("Failed to ingest last n podcasts")

    print("Attempting to transcribe podcasts")
    try:
        file_paths = db.get_episodes_needing_transcription()
        ingestor.transcribe_all_podcasts(file_path_list=file_paths)
        print("Success")
    except Exception as e:
        "Failed to transcribe"

