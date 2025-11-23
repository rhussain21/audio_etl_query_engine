# tools/vector_tool.py

from langchain.tools import Tool
from vector_database import VectorDatabase
from config import AppConfig


class VectorRetrieverTool:
    """
    Wraps the local VectorDatabase as a LangChain Tool.
    Uses the same FAISS/Chroma index that is loaded at startup.
    """

    def __init__(self, cfg: AppConfig, vdb: VectorDatabase | None = None):
        self.cfg = cfg

        # Use existing loaded vector DB if provided, otherwise load from disk
        if vdb is not None:
            self.vdb = vdb
            print(
                f"[DEBUG] VectorRetrieverTool using existing vector DB with "
                f"{getattr(self.vdb, 'num_vectors', len(getattr(self.vdb, 'documents', [])))} vectors."
            )
        else:
            self.vdb = VectorDatabase(model_name=cfg.embed_model)
            try:
                self.vdb.load(cfg.vector_index_path)
                count = getattr(self.vdb, "num_vectors", len(getattr(self.vdb, "documents", [])))
                print(f"[DEBUG] VectorRetrieverTool loaded {count} vectors from {cfg.vector_index_path}")
            except Exception as e:
                print(f"[ERROR] Could not load vector index: {e}")
                self.vdb = None

    # ------------------------------------------------------------------
    # Retrieval logic
    # ------------------------------------------------------------------
    def _retrieve(self, query: str) -> str:
        if not self.vdb:
            return "Vector index not loaded."

        try:
            results = self.vdb.search(query, top_k=self.cfg.retriever_k)
        except Exception as e:
            return f"Vector search failed: {e}"

        if not results:
            return f"No relevant results found for '{query}'."

        # Filter by cosine similarity threshold
        filtered = []
        for r in results:
            score = getattr(r, "score", None)
            if score is None and isinstance(r, dict):
                score = r.get("score")
            if score is not None and score >= self.cfg.cosine_threshold:
                filtered.append(r)

        if not filtered:
            return (
                f"No results passed the cosine similarity threshold "
                f"({self.cfg.cosine_threshold}). Try rephrasing or using web_search."
            )

        lines = [f"Top {len(filtered)} results for '{query}' (threshold ≥ {self.cfg.cosine_threshold}):"]

        # Handle both Document and dict-style results
        for r in filtered:
            if hasattr(r, "page_content"):  # LangChain Document
                text = r.page_content.strip()
                meta = getattr(r, "metadata", {})
                score = getattr(r, "score", None)
            else:  # custom dict format
                text = (r.get("text") or "").strip()
                meta = r.get("meta") or r.get("metadata") or {}
                score = r.get("score")

            title = meta.get("episode_title") or meta.get("source") or "unknown"
            snippet = text[:300].replace("\n", " ")
            score_str = f"{score:.3f}" if score is not None else "N/A"
            lines.append(f"- {snippet}... [source: {title}, score: {score_str}]")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # LangChain Tool interface
    # ------------------------------------------------------------------
    def as_tool(self) -> Tool:
        return Tool(
            name="semantic_retriever",
            description=(
                "Retrieve semantically similar podcast passages using the local vector database. "
                "Only results with cosine similarity above the configured threshold are shown."
            ),
            func=self._retrieve,
        )
