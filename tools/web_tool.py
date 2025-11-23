# tools/web_tool.py
from langchain.tools import Tool

def make_web_tool() -> Tool:
    """
    Return a LangChain Tool named 'web_search' using the Tavily API.
    Requires a valid TAVILY_API_KEY environment variable.
    """

    # ---------------------------------------------------------------
    # Try LangChain's built-in TavilySearchResults tool (preferred)
    # ---------------------------------------------------------------
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults

        tavily_tool = TavilySearchResults()
        return Tool(
            name="web_search",
            description="Search the web using the Tavily API for recent or factual information. Input: search query.",
            func=lambda q: tavily_tool.run(q),
        )

    except Exception:
        # -----------------------------------------------------------
        # Fallback: use the standalone Tavily client directly
        # -----------------------------------------------------------
        try:
            from tavily import TavilyClient
            import os

            api_key = os.getenv("TAVILY_API_KEY")
            if not api_key:
                def _no_key(_q: str) -> str:
                    return (
                        "WEB_SEARCH_UNAVAILABLE: Missing Tavily API key.\n"
                        "Set it via 'export TAVILY_API_KEY=your-key'.\n"
                        "You can get a free key at https://app.tavily.com."
                    )
                return Tool(
                    name="web_search",
                    description="Tavily web search (requires API key).",
                    func=_no_key,
                )

            client = TavilyClient(api_key=api_key)

            def _search(q: str, k: int = 5) -> str:
                """Perform Tavily search and format results."""
                try:
                    response = client.search(q, max_results=k)
                except Exception as e:
                    return f"WEB_SEARCH_ERROR: {e}"

                results = response.get("results", [])
                if not results:
                    return f"No web results found for '{q}'."

                lines = []
                for r in results:
                    title = r.get("title") or ""
                    url = r.get("url") or ""
                    content = r.get("content") or ""
                    lines.append(f"- {title}\n  {url}\n  {content}")
                return "\n".join(lines)

            return Tool(
                name="web_search",
                description="Search the web via Tavily and return concise factual snippets.",
                func=_search,
            )

        except Exception:
            def _nope(_q: str) -> str:
                return (
                    "WEB_SEARCH_UNAVAILABLE: Tavily client not installed.\n"
                    "Run: pip install tavily-python\n"
                    "Then set your API key via: export TAVILY_API_KEY=your-key"
                )

            return Tool(
                name="web_search",
                description="Tavily web search (fallback). Install 'tavily-python' to enable.",
                func=_nope,
            )


# ----------------------------------------------------------------------
# Standalone test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("[TEST] Performing Tavily web search...")

    try:
        from tavily import TavilyClient
        import os

        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError("No Tavily API key found. Set TAVILY_API_KEY first.")

        client = TavilyClient(api_key=api_key)
        response = client.search("latest Allen Bradley ControlLogix", max_results=3)
        results = response.get("results", [])

    except Exception as e:
        print("WEB_SEARCH_ERROR:", e)
        results = []

    if not results:
        print("No results.")
    else:
        for r in results:
            print(f"- {r['title']}\n  {r['url']}\n  {r['content']}\n")
