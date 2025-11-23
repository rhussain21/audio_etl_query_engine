# tools/python_tool.py
from langchain_experimental.tools.python.tool import PythonREPLTool
from langchain.tools import Tool


def make_python_tool() -> Tool:
    """Create a Python execution tool usable by the agent."""
    repl = PythonREPLTool()
    return Tool(
        name="python_repl",
        description=(
            "Execute short Python snippets for calculations, parsing, and "
            "data transformations. Input must be valid Python."
        ),
        func=repl.run,
    )
