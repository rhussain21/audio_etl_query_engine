from dataclasses import dataclass

@dataclass
class AppConfig:
    # LLM
    llm_model: str = "llama3"                # Ollama model name
    max_output_tokens: int = 2048

    # Embeddings
    embed_model: str = "all-MiniLM-L6-v2"

    # Retrieval settings
    retriever_k: int = 5
    cosine_threshold: float = 0.35

    # Data sources / flags
    sqlite_path: str = "Database/podcasts.db"
    vector_index_path: str = "vectors/podcastvectors"
    offline_mode: bool = False                # if True, disables web tool
    enable_python_tool: bool = True          # for data crunching / code
    enable_sql_tool: bool = True
    enable_vector_tool: bool = True

    # Tracing / debug
    verbose: bool = False
