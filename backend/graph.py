from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from config import settings
from tools import ALL_TOOLS, REAL_TOOLS
from schema import GraphState


# ---------------------------------------------------------------------------
# LLM – OpenRouter via the OpenAI-compatible endpoint
# ---------------------------------------------------------------------------

llm: ChatOpenAI = ChatOpenAI(
    base_url=settings.openrouter_base_url,
    api_key=SecretStr(settings.openrouter_api_key),
    model=settings.openrouter_model,
    temperature=0.7,
    max_completion_tokens=1024,
)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

ROUTER_SYSTEM_PROMPT: str = (
    "You are a routing assistant. Your job is to classify ONLY the latest user "
    "message into one of three categories by calling the `route` tool:\n"
    "- math: arithmetic, algebra, geometry, calculus, any numeric calculation\n"
    "- code: programming, debugging, code review, algorithms, software design\n"
    "- general: everything else (writing, research, conversation, trivia)\n\n"
    "IMPORTANT: Only classify and act on the LAST user message. Do not re-process "
    "or re-answer earlier messages — they have already been handled.\n\n"
    "You may call calculator, word_count, or text_stats directly if they are "
    "helpful for the latest message. Always call route() at least once."
)


def router(state: GraphState) -> dict[str, Any]:
    """LLM classifies the user's intent and optionally calls tools."""
    messages: list[Any] = [SystemMessage(content=ROUTER_SYSTEM_PROMPT)] + state["messages"]
    llm_with_tools: Runnable = llm.bind_tools(ALL_TOOLS)
    response: AIMessage = llm_with_tools.invoke(messages)  # type: ignore[assignment]

    if response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "route":
                category: str = tc["args"]["category"]
                return {
                    "messages": [
                        AIMessage(
                            content=response.content or f"Classifying as {category}",
                        )
                    ],
                    "category": category,
                }
        return {"messages": [response]}

    return {"messages": [response], "category": "general"}


def math_solver(state: GraphState) -> dict[str, Any]:
    """Specialised node for math questions – uses the LLM to show work."""
    system: SystemMessage = SystemMessage(
        content="You are a math tutor. Show step-by-step reasoning for the LATEST "
        "question only. Use the calculator tool when computation is needed. "
        "Do not re-answer earlier questions."
    )
    llm_with_tools: Runnable = llm.bind_tools([REAL_TOOLS[0]])
    response: AIMessage = llm_with_tools.invoke([system] + state["messages"])  # type: ignore[assignment]
    return {"messages": [response]}


def code_helper(state: GraphState) -> dict[str, Any]:
    """Specialised node for code / programming questions."""
    system: SystemMessage = SystemMessage(
        content="You are a senior software engineer. Help the user with code, "
        "debugging, or software design for the LATEST question only. "
        "Be concise and practical. Do not re-answer earlier questions."
    )
    response: AIMessage = llm.invoke([system] + state["messages"])  # type: ignore[assignment]
    return {"messages": [response]}


def responder(state: GraphState) -> dict[str, Any]:
    """General-purpose response node."""
    system: SystemMessage = SystemMessage(
        content="You are a helpful, knowledgeable assistant. Answer the LATEST "
        "question only. Be concise. Do not re-answer earlier questions."
    )
    response: AIMessage = llm.invoke([system] + state["messages"])  # type: ignore[assignment]
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Tool executor (LangGraph prebuilt)
# ---------------------------------------------------------------------------

tool_executor: ToolNode = ToolNode(REAL_TOOLS)


# ---------------------------------------------------------------------------
# Routing decision
# ---------------------------------------------------------------------------

def route_decision(state: GraphState) -> Literal["math", "code", "tool_executor", "responder"]:
    """Choose the next node based on the router's classification."""
    category: str = state.get("category", "")
    if category in ("math", "code"):
        return category  # type: ignore[return-value]

    last_msg: Any = state["messages"][-1]
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tool_executor"

    return "responder"


# ---------------------------------------------------------------------------
# Build the graph
#   START → router → [conditional] → math → tool_executor → router (loop)
#                                             → code → END
#                                             → tool_executor → router (loop)
#                                             → responder → END
# ---------------------------------------------------------------------------

graph_builder: StateGraph = StateGraph(GraphState)

# Nodes
graph_builder.add_node("router", router)
graph_builder.add_node("math_solver", math_solver)
graph_builder.add_node("code_helper", code_helper)
graph_builder.add_node("tool_executor", tool_executor)
graph_builder.add_node("responder", responder)

# Edges
graph_builder.add_edge(START, "router")
graph_builder.add_conditional_edges(
    "router",
    route_decision,
    {
        "math": "math_solver",
        "code": "code_helper",
        "tool_executor": "tool_executor",
        "responder": "responder",
    },
)
graph_builder.add_edge("tool_executor", "router")
graph_builder.add_edge("math_solver", "tool_executor")
graph_builder.add_edge("code_helper", END)
graph_builder.add_edge("responder", END)

# Compile with in-memory checkpointing (persists state per thread_id)
memory: MemorySaver = MemorySaver()
compiled_graph = graph_builder.compile(checkpointer=memory)
