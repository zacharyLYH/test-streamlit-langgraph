from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# LangGraph state schema
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    category: str


# ---------------------------------------------------------------------------
# Route classification enum
# ---------------------------------------------------------------------------

class RouteCategory(str, Enum):
    MATH = "math"
    CODE = "code"
    GENERAL = "general"


# ---------------------------------------------------------------------------
# API request / response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message")
    thread_id: str | None = Field(default=None, description="Conversation thread ID for checkpointing")
    image: str | None = Field(default=None, description="Base64-encoded image data")
    image_media_type: str | None = Field(default=None, description="Image MIME type, e.g. image/jpeg")


class ToolCallInfo(BaseModel):
    name: str
    args: dict[str, str]
    result: str


class RunMetadata(BaseModel):
    node: str
    thread_id: str
    token_usage: dict[str, int] = Field(default_factory=dict)
    tool_calls: list[ToolCallInfo] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    run: RunMetadata


class ToolInfo(BaseModel):
    name: str
    description: str


class HealthResponse(BaseModel):
    status: str
    model: str
    graph_compiled: bool
