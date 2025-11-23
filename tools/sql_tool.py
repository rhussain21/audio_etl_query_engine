# tools/sql_tool.py

from sqlalchemy import create_engine, text
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.tools import Tool
from config import AppConfig


class SQLAnswerTool:
    """
    Converts natural-language questions into SQL, executes them against
    the local SQLite database, and returns readable results.
    Compatible with LangChain ≥ 0.2.
    """

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.engine = create_engine(f"sqlite:///{cfg.sqlite_path}")
        self.db = SQLDatabase(self.engine)
        self.llm = Ollama(model=cfg.llm_model)

        # Retrieve schema information to ground the LLM in real table names
        schema_info = self.db.get_table_info()

        # Strict, schema-aware SQL generation prompt
        self.prompt = PromptTemplate.from_template(
        "You are an expert SQLite query generator. "
        "Using only the provided schema, output ONE valid SQL SELECT query that answers the question. "
        "The database stores podcast episodes. "
        "If the question mentions a theme or topic (for example, 'manufacturing'), "
        "search for that word within text fields such as 'podcast_name', 'episode_title', or 'transcript'. "
        "Use LIKE or LOWER(...) patterns instead of strict equality. "
        "Do not include explanations, markdown, or code fences.\n\n"
        "Schema:\n{schema}\n\n"
        "Question: {question}\n"
        "SQL:"
        )
        

        # Chain combines the LLM with the schema-aware prompt
        self.sql_gen_chain = LLMChain(
            llm=self.llm,
            prompt=self.prompt.partial(schema=schema_info)
        )

    def _answer_sql(self, nl_query: str) -> str:
        """Generate SQL, execute it, and return formatted output."""
        try:
            response = self.sql_gen_chain.invoke({"question": nl_query})
            sql_query = str(response.get("text") or "").strip()
            sql_query = sql_query.replace("```sql", "").replace("```", "")
            print(f"[DEBUG] Generated SQL: {sql_query}")

            if not sql_query.lower().startswith("select"):
                return f"Refusing to run non-SELECT SQL:\n{sql_query}"

            with self.engine.connect() as conn:
                result = conn.execute(text(sql_query))
                rows = result.fetchall()
                columns = result.keys()

            if not rows:
                return f"No rows returned.\nSQL: {sql_query}"

            lines = [f"SQL: {sql_query}", "", "RESULT:"]
            lines.append(" | ".join(columns))
            for r in rows[:20]:
                lines.append(" | ".join(str(v) for v in r))
            if len(rows) > 20:
                lines.append(f"... ({len(rows) - 20} more rows)")

            return "\n".join(lines)

        except Exception as e:
            return f"SQL_ERROR: {e}"

    def as_tool(self) -> Tool:
        """Expose this class as a LangChain-compatible tool."""
        return Tool(
            name="sql_database",
            description=(
                "Query the local SQLite podcast database for counts, totals, "
                "averages, dates, or file sizes. Input: natural-language question."
            ),
            func=self._answer_sql,
        )
