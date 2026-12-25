"""
Pydantic models for request/response validation.
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Optional


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    message: str = Field(
        ..., min_length=1, max_length=200, description="User's message"
    )
    conversation_id: Optional[str] = Field(None, description="Optional conversation ID")

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        """Validate and clean the message."""
        v = v.strip()
        if not v:
            raise ValueError("Message cannot be empty")
        if len(v) > 200:
            raise ValueError("Message cannot exceed 200 characters")
        return v


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    response: str = Field(..., description="AI-generated response")
    conversation_id: Optional[str] = Field(
        None, description="Conversation ID for tracking context"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "response": "We offer Web Development, Mobile Development, and Cloud Data Analytics.",
                "conversation_id": "abc123",
            }
        }
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str = Field(default="healthy")
    message: str = Field(default="FastAPI chatbot service is running")
