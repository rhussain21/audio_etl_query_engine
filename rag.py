from vector_database import VectorDatabase
from helper import run_ollama
import traceback
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama


class RAGEngine:
    def __init__(self, vector_path='data/vector_index.faiss'):
        try:
            self.vdb = VectorDatabase()
            self.vdb.load(vector_path)
        except Exception as e:
            print("Failed to initialize VectorDatabase:", e)
            traceback.print_exc()
            self.vdb = None

    def retrieve_context(self, query, top_k=5):
        """Retrieve relevant context from the vector database."""
        if not self.vdb:
            print("VectorDB not initialized.")
            return "No context available."

        try:
            results = self.vdb.search(query, top_k=top_k)
            if not results:
                print("No results found for query.")
                return "No relevant context found."

            context_chunks = []
            for r in results:
                if isinstance(r, (list, tuple)):
                    text = r[0]
                elif isinstance(r, dict):
                    text = r.get("text") or str(r)
                else:
                    text = str(r)
                context_chunks.append(text.strip())

            return "\n\n".join(context_chunks)

        except Exception as e:
            print("Error retrieving context:", e)
            traceback.print_exc()
            return "No context found due to retrieval error."

    def generate_answer(self, query, context):
        """Generate an answer using the Ollama model."""
        try:
            prompt = f"""
            You are an assistant summarizing podcast content.

            Context:
            {context}

            Question:
            {query}

            Provide a concise, factual response using only the given context.
            """
            return run_ollama(prompt)
        except Exception as e:
            print("Error generating answer: ") 
            traceback.print_exc()
            return "I could not generate a response."

    def query(self, query, top_k=5):
        """End-to-end retrieval and generation pipeline."""
        try:
            context = self.retrieve_context(query, top_k)
            answer = self.generate_answer(query, context)
            return answer or "No answer produced."
        except Exception as e:
            print("Unexpected error in RAG pipeline:", e)
            traceback.print_exc()
            return "An internal error occurred while processing your query."


class HybridRAG:
    def __init__(self, vector_db, sql_db, enable_web=False):
        self.vdb = vector_db
        self.db = sql_db
        self.enable_web = enable_web

    def answer(self, query):
        # 1. Check if query matches structured pattern
        if "total size" in query.lower():
            return self.query_podcast_size()

        # 2. Try semantic retrieval
        context = self.vdb.search(query)
        if context:
            return self.generate_from_context(query, context)

        # 3. Optionally fallback to web
        if self.enable_web:
            return self.query_web(query)

        # 4. Fallback
        return "I couldn't find that locally."

    def query_podcast_size(self):
        from podcastdb import PodcastDB
        db = PodcastDB()
        rows = db.fetch_all_sizes()  # SELECT SUM(file_size_mb) FROM episodes
        return f"The total size of all podcasts is {rows[0][0]:.2f} MB."

    def query_web(self, query):
        import requests
        url = f"https://api.duckduckgo.com/?q={query}&format=json"
        data = requests.get(url).json()
        return data.get("AbstractText") or "No relevant info online."

    def generate_from_context(self, query, context):
        prompt = f"""Context:\n{context}\n\nQuestion: {query}\nAnswer:"""
        
        return run_ollama(prompt)
    

class LangChainRAG:
    def __init__(self, model_name="llama3", embed_model="all-MiniLM-L6-v2"):
        self.vector_db = VectorDatabase(model_name=embed_model)
        self.retriever = self.vector_db.as_langchain_retriever()
        self.llm = Ollama(model=model_name)

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.retriever,
            chain_type="stuff"
        )

    def query(self, question: str):
        """Query through the full LangChain pipeline."""
        try:
            result = self.qa_chain.invoke({"query": question})
            return result["result"]
        except Exception as e:
            print("LangChain RAG error:", e)
            return "An error occurred while processing your query."