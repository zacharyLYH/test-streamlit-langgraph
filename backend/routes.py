from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from graph import compiled_graph, llm
from tools import ALL_TOOLS, REAL_TOOLS
from schema import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    RunMetadata,
    ToolCallInfo,
    ToolInfo,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_token_usage(raw: Any) -> dict[str, int]:
    """Pull token counts from the LangChain response metadata."""
    meta: dict[str, Any] = getattr(raw, "response_metadata", {}) or {}
    token_usage: dict[str, int] = meta.get("token_usage", {})
    return {
        "prompt_tokens": int(token_usage.get("prompt_tokens", 0)),
        "completion_tokens": int(token_usage.get("completion_tokens", 0)),
        "total_tokens": int(token_usage.get("total_tokens", 0)),
    }


def _extract_tool_calls(messages: list[Any]) -> list[ToolCallInfo]:
    """Collect tool-call / tool-result pairs from the message list."""
    tool_results: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_results[str(msg.tool_call_id)] = msg.content if isinstance(msg.content, str) else str(msg.content)

    calls: list[ToolCallInfo] = []
    seen_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                call_id = tc.get("id") or ""
                if call_id in seen_ids:
                    continue
                seen_ids.add(call_id)
                calls.append(
                    ToolCallInfo(
                        name=tc["name"],
                        args=tc["args"],
                        result=tool_results.get(call_id, ""),
                    )
                )
    return calls


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/", response_model=dict[str, str])
async def root() -> dict[str, str]:
    return {"service": "LangGraph + OpenRouter Math Tutor", "docs": "/docs"}


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model=llm.model_name,
        graph_compiled=True,
    )


@router.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    thread_id: str = payload.thread_id or str(uuid.uuid4())
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    if payload.image and payload.image_media_type:
        user_message = HumanMessage(content=[
            {"type": "text", "text": payload.message},
            {"type": "image_url", "image_url": {"url": f"data:{payload.image_media_type};base64,{payload.image}"}},
        ])
    else:
        user_message = HumanMessage(content=payload.message)

    initial_state: dict[str, Any] = {
        "messages": [user_message],
        "category": "",
    }

    try:
        final_state: dict[str, Any] = compiled_graph.invoke(initial_state, config=config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {exc}")

    messages: list[Any] = final_state.get("messages", [])
    last_ai: str = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            last_ai = msg.content if isinstance(msg.content, str) else str(msg.content)
            break

    token_usage: dict[str, int] = {}
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.response_metadata:
            token_usage = _extract_token_usage(msg)
            break

    return ChatResponse(
        reply=last_ai,
        thread_id=thread_id,
        run=RunMetadata(
            node=final_state.get("category", "general"),
            thread_id=thread_id,
            token_usage=token_usage,
            tool_calls=_extract_tool_calls(messages),
        ),
    )


@router.get("/api/tools", response_model=list[ToolInfo])
async def list_tools() -> list[ToolInfo]:
    return [
        ToolInfo(name=t.name, description=t.description or "")
        for t in ALL_TOOLS
    ]


@router.delete("/api/thread/{thread_id}")
async def clear_thread(thread_id: str) -> dict[str, str]:
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    compiled_graph.checkpointer.delete(config)  # type: ignore[union-attr]
    return {"status": "cleared", "thread_id": thread_id}
