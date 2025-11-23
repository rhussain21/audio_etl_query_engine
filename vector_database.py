# vector_database.py

import os
import faiss
import pickle
import numpy as np
from typing import Optional, List, Dict
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS as LCFAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


class VectorDatabase:
    """FAISS-based vector database for podcast chunks."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize vector database.

        Args:
            model_name: SentenceTransformer model to use for embeddings
        """
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

        self.index: Optional[faiss.Index] = None
        self.documents: List[str] = []
        self.metadata: List[Dict] = []

        print(f"Model loaded. Embedding dimension: {self.dimension}")

    # ----------------------------------------------------------------------
    # Embedding + Index Building
    # ----------------------------------------------------------------------
    def create_embeddings(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Convert texts to embeddings."""
        print(f"Creating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return embeddings

    def build_index(self, texts: List[str], metadata: List[Dict]):
        """Build FAISS index from scratch."""
        if len(texts) != len(metadata):
            raise ValueError("texts and metadata must have same length")

        print(f"Building FAISS index for {len(texts)} documents...")

        embeddings = self.create_embeddings(texts)
        faiss.normalize_L2(embeddings)

        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings.astype("float32"))

        self.documents = texts
        self.metadata = metadata

        print(f"Index built with {self.index.ntotal} vectors")

    def add_documents(self, texts: List[str], metadata: List[Dict]):
        """Add new documents to existing index."""
        if self.index is None:
            self.build_index(texts, metadata)
            return

        print(f"Adding {len(texts)} new documents to index...")

        embeddings = self.create_embeddings(texts)
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings.astype("float32"))
        self.documents.extend(texts)
        self.metadata.extend(metadata)

        print(f"Index now contains {self.index.ntotal} vectors")

    def upsert_documents(self, texts: List[str], metadata: List[Dict]):
        """Build new index or add to existing one."""
        if self.index is None or self.index.ntotal == 0:
            print("No index found — building new FAISS index.")
            self.build_index(texts, metadata)
        else:
            print("Existing index found — adding new documents.")
            self.add_documents(texts, metadata)

    # ----------------------------------------------------------------------
    # Search
    # ----------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 5,
        cosine_threshold: float = 0.35,
        adaptive: bool = True,
    ) -> List[Dict]:
        """
        Search for semantically similar documents using cosine similarity.

        Args:
            query: Search query text
            top_k: Number of results to return
            cosine_threshold: Minimum cosine similarity to include
            adaptive: If True, lower threshold slightly when no matches found

        Returns:
            List of dicts with text, metadata, and similarity.
        """
        if self.index is None or self.index.ntotal == 0:
            print("Index is empty")
            return []

        # Encode + normalize query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)

        similarities, indices = self.index.search(
            query_embedding.astype("float32"),
            min(top_k, self.index.ntotal),
        )

        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx != -1:
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "similarity": float(sim),
                    "index": int(idx),
                })

        # Filter by cosine threshold
        filtered = [r for r in results if r["similarity"] >= cosine_threshold]

        # Adaptive fallback
        if not filtered and adaptive:
            relaxed = cosine_threshold * 0.75
            print(f"[DEBUG] No results above {cosine_threshold:.2f}, relaxing to {relaxed:.2f}")
            filtered = [r for r in results if r["similarity"] >= relaxed]

        if not filtered:
            print(f"[DEBUG] No results passed threshold {cosine_threshold}")
            return []

        return filtered

    # ----------------------------------------------------------------------
    # Save / Load
    # ----------------------------------------------------------------------
    def save(self, filepath: str):
        """Save index and metadata to disk."""
        if self.index is None:
            print("No index to save")
            return

        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)

        faiss.write_index(self.index, f"{filepath}.faiss")

        with open(f"{filepath}.pkl", "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "metadata": self.metadata,
                "dimension": self.dimension,
            }, f)

        print(f"Index saved to {filepath}.faiss and {filepath}.pkl")

    def load(self, filepath: str) -> bool:
        """Load index and metadata from disk."""
        if not os.path.exists(f"{filepath}.faiss"):
            print(f"Index file not found: {filepath}.faiss")
            return False
        if not os.path.exists(f"{filepath}.pkl"):
            print(f"Metadata file not found: {filepath}.pkl")
            return False

        self.index = faiss.read_index(f"{filepath}.faiss")

        with open(f"{filepath}.pkl", "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.metadata = data["metadata"]
            self.dimension = data["dimension"]

        print(f"Loaded index with {self.index.ntotal} vectors")
        return True

    # ----------------------------------------------------------------------
    # Stats + Utilities
    # ----------------------------------------------------------------------
    def get_stats(self) -> dict:
        """Get statistics about the index."""
        if self.index is None:
            return {
                "total_vectors": 0,
                "dimension": self.dimension,
                "total_documents": 0,
            }

        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "total_documents": len(self.documents),
            "index_type": type(self.index).__name__,
        }

    def as_langchain_retriever(self):
        """Return a LangChain retriever interface."""
        embeddings = HuggingFaceEmbeddings(model_name=self.model.name_or_path)
        faiss_store = LCFAISS.from_texts(
            texts=self.documents,
            embedding=embeddings,
            metadatas=self.metadata,
        )
        return faiss_store.as_retriever(search_kwargs={"k": 5})

    # ----------------------------------------------------------------------
    # Clustering / Thematic Analysis
    # ----------------------------------------------------------------------
    def cluster_documents(self, n_clusters: int = 4) -> Dict[int, List[str]]:
        """
        Group all indexed documents into N semantic clusters.

        Returns:
            Dict of cluster_id -> list of episode titles
        """
        if self.index is None or not self.documents:
            raise ValueError("Index not built or empty")

        from sklearn.cluster import KMeans

        print(f"[DEBUG] Clustering {len(self.documents)} embeddings into {n_clusters} themes...")

        # Reconstruct embeddings from FAISS index
        xb = np.zeros((self.index.ntotal, self.dimension), dtype=np.float32)
        for i in range(self.index.ntotal):
            xb[i] = self.index.reconstruct(i)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto").fit(xb)

        clusters = {i: [] for i in range(n_clusters)}
        for i, label in enumerate(kmeans.labels_):
            title = self.metadata[i].get("episode_title") or f"chunk_{i}"
            clusters[label].append(title)

        return clusters


# ----------------------------------------------------------------------
# Standalone test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Create test data
    texts = [
        "Inflation affects housing prices significantly.",
        "The Federal Reserve raises interest rates to combat inflation.",
        "Supply chain disruptions cause product shortages.",
        "Housing market sees record high prices.",
        "Central banks struggle with monetary policy decisions.",
    ]

    metadata = [
        {"episode": "Inflation Crisis", "chunk": 0, "episode_title": "Inflation Crisis"},
        {"episode": "Fed Policy", "chunk": 0, "episode_title": "Fed Policy"},
        {"episode": "Supply Chains", "chunk": 0, "episode_title": "Supply Chains"},
        {"episode": "Housing Market", "chunk": 0, "episode_title": "Housing Market"},
        {"episode": "Central Banks", "chunk": 0, "episode_title": "Central Banks"},
    ]

    # Build index
    vector_db = VectorDatabase()
    vector_db.build_index(texts, metadata)

    # Test search
    results = vector_db.search("How does inflation impact real estate?", top_k=3, cosine_threshold=0.3)
    print("\nSearch Results:")
    for i, r in enumerate(results, 1):
        print(f"\n{i}. Similarity: {r['similarity']:.3f}")
        print(f"   Episode: {r['metadata']['episode']}")
        print(f"   Text: {r['text']}")

    # Save/load test
    vector_db.save("test_vectors")
    print("\nTesting save/load...")
    new_db = VectorDatabase()
    new_db.load("test_vectors")
    print(f"Stats: {new_db.get_stats()}")

    # Cluster test
    print("\nTesting clustering into 3 themes...")
    clusters = new_db.cluster_documents(n_clusters=3)
    for cid, eps in clusters.items():
        print(f"Cluster {cid+1}: {eps[:5]}")
