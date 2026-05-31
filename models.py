from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ResponseMeta(BaseModel):
    can_answer: bool = True
    notes: Optional[str] = None
    steps_summary: Optional[str] = None


class AssistantMessage(BaseModel):
    response_text: str
    widgets: List[Dict[str, Any]] = Field(default_factory=list)
    meta: ResponseMeta = Field(default_factory=ResponseMeta)


class ToolStep(BaseModel):
    tool: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class LLMPlan(BaseModel):
    steps: List[ToolStep] = Field(default_factory=list)
    assistant_text: Optional[str] = None


class ChatRequest(BaseModel):
    message: str
    attachments: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    model: str = "deepseek-v4-flash"


class SettingsUpdate(BaseModel):
    api_key: Optional[str] = None
    allowed_data_root: Optional[str] = None
    theme: Optional[str] = None


class SettingsResponse(BaseModel):
    api_key_set: bool
    allowed_data_root: str
    theme: Optional[str] = None
