"""
agent.py
Builds and returns the LangChain ReAct agent executor used in main.py.
Compatible with LangChain ≥ 0.2.x and Python 3.10.
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama

from config import AppConfig
from memory import make_memory
from tools.vector_tool import VectorRetrieverTool
from tools.sql_tool import SQLAnswerTool
from tools.web_tool import make_web_tool
from tools.python_tool import make_python_tool


def build_tools(cfg: AppConfig,vdb=None, db=None):
    """Assemble the list of active LangChain tools based on config flags."""
    tools = []
    if cfg.enable_vector_tool:
        tools.append(VectorRetrieverTool(cfg, vdb=vdb).as_tool())
    if cfg.enable_sql_tool:
        tools.append(SQLAnswerTool(cfg).as_tool())
    if cfg.enable_python_tool:
        tools.append(make_python_tool())
    if not cfg.offline_mode:
        tools.append(make_web_tool())

    #print(f"tools being added: {tools}")
    return tools


def make_agent(cfg: AppConfig, db=None, vdb=None) -> AgentExecutor:
    """
    Create the LangChain ReAct-style agent that can reason over
    multiple tools (SQL, retriever, Python, web).
    """
    llm = Ollama(model=cfg.llm_model)
    tools = build_tools(cfg)
    memory = make_memory()

    # ------------------------------------------------------------------
    # Load system + router guidance text
    # ------------------------------------------------------------------
    with open("prompts/system_prompt.txt", "r", encoding="utf-8") as f:
        system_prompt = f.read()
    with open("prompts/router_prompt.txt", "r", encoding="utf-8") as f:
        router_hint = f.read()

    # ------------------------------------------------------------------
    # Full ReAct-style prompt template
    # ------------------------------------------------------------------
    template = """{system}

{router}

You can use the following tools:
{tools}

Available tool names: {tool_names}

When you use a tool, format your reasoning like this:
Thought: Do I need to use a tool? Yes
Action: tool_name
Action Input: the input
Observation: tool result
... (you can repeat Thought/Action/Observation as needed)
When you have a final answer to give to the user, write it as:
Final Answer: your answer here

Chat history:
{chat_history}

User: {input}

{agent_scratchpad}
"""

    # ------------------------------------------------------------------
    # Build the prompt
    # ------------------------------------------------------------------
    prompt = PromptTemplate(
        input_variables=[
            "input",
            "chat_history",
            "agent_scratchpad",
            "tools",
            "tool_names",
        ],
        template=template,
        partial_variables={
            "system": system_prompt,
            "router": router_hint,
        },
    )

    # ------------------------------------------------------------------
    # Create the ReAct agent and executor
    # ------------------------------------------------------------------
    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt,
    )

    executor = AgentExecutor.from_agent_and_tools(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=False,
        handle_parsing_errors=True,
    )

    return executor
