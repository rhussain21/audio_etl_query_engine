import os
import sys
import torch
from config import AppConfig
from podcast_db import PodcastStorage
from vector_database import VectorDatabase
from podcast_etl import PodcastETL
from agent import make_agent
from dotenv import load_dotenv
load_dotenv()



os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("Using Python from:", sys.executable)

print("Database exist?")
print(os.path.exists("Database/podcasts.db"))

print("test querying from db")
import sqlite3
conn = sqlite3.connect("Database/podcasts.db")
cursor = conn.cursor()
cursor.execute("SELECT COUNT(*) FROM episodes;")
print(cursor.fetchone())
print("end testing querying db")

def pick_device() -> str:
    """Choose the most capable compute device."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def initialize_system(cfg: AppConfig):
    """Prepare database connections, vector index, and optionally refresh ETL."""
    print("Initializing local databases and vector index...")

    db = PodcastStorage()
    vdb = VectorDatabase(model_name=cfg.embed_model)
    vdb_path = 'vectors/podcastvectors'
    
    etl = PodcastETL(db, vdb, backend="mlx")

    #vdb_path = cfg.vector_index_path
    print(f"vdb_path: {vdb_path}")
    try:
        vdb.load(vdb_path)
        print(f"Vector index loaded from: {vdb_path}")
        print("Number of vectors:", len(vdb.documents))
    except Exception as e:
        print("Warning: could not load vector index:", e)

    # Optional: uncomment to run ETL updates before starting chat
    """
    rss_list = [
        'https://media.rss.com/manufacturinginsiders/feed.xml',
        'https://blog.gembaacademy.com/podcast/feed'
    ]

    for rss_link in rss_list:
        etl.get_last_n_podcasts(rss_url=rss_link, n=10)

    to_transcribe = db.get_episodes_needing_transcription()
    if to_transcribe:
        etl.transcribe_all_podcasts(file_path_list=to_transcribe)

    to_vectorize = db.get_episodes_needing_vectorization()
    if to_vectorize:
        etl.vectorize_episodes_in_batches(vdb_path=vdb_path, ep_list=to_vectorize)
    """

    return db, vdb


def run_chat(cfg: AppConfig, db, vdb):
    """Launch the conversational agent runtime."""
    print("Loading LangChain agent runtime...")
    agent = make_agent(cfg,db=db,vdb=vdb)

    print("\nPodcast Assistant ready. Type your question ('exit' to quit):\n")
    while True:
        try:
            query = input(">> ").strip()
            if query.lower() in {"exit", "quit"}:
                print("Exiting chat.")
                break

            if not query:
                continue

            result = agent.invoke({"input": query})
            output = result.get("output") or result.get("result") or str(result)
            print("\n" + output.strip() + "\n")

        except KeyboardInterrupt:
            print("\nInterrupted. Type 'exit' to quit.\n")
        except Exception as e:
            print(f"\nRuntime error: {e}\n")


def main():
    device = pick_device()
    print(f"Running on device: {device}")

    cfg = AppConfig(
        offline_mode=False,          # set to False to enable web search
        verbose=False
    )

    db,vdb = initialize_system(cfg)
    run_chat(cfg,db,vdb)


if __name__ == "__main__":
    main()
