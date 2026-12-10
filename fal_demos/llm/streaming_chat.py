"""Streaming text completion demo using fal-ai/any-llm and Server-Sent Events.

Demonstrates how to stream LLM output token-by-token via SSE,
complementing the non-streaming ChatApp in chat.py.
"""

import fal
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class StreamingChatInput(BaseModel):
    prompt: str = Field(
        description="The user prompt / instruction to send to the LLM.",
        examples=[
            "Explain what SSE streaming means in three sentences.",
        ],
    )
    system_prompt: str = Field(
        default="You are a helpful AI assistant.",
        description="Optional system prompt that sets the behavior of the assistant.",
        examples=[
            "You are a helpful AI assistant. Respond concisely.",
        ],
    )
    model: str = Field(
        default="google/gemini-flash-1.5",
        description="Model identifier to use. See fal-ai/any-llm for available models.",
        examples=["google/gemini-flash-1.5", "meta-llama/llama-3.2-3b-instruct"],
    )


class StreamingChatApp(fal.App):
    """Streaming text completion powered by fal-ai/any-llm.

    Takes a text prompt and optional system prompt / model selection,
    then streams the LLM's response token-by-token as Server-Sent Events.
    This demonstrates the streaming proxy pattern, complementing the
    non-streaming ChatApp in chat.py.
    """

    machine_type = "M"
    requirements = ["fal-client"]

    def setup(self):
        import os

        # Forward the fal key from app secrets if set
        os.environ.setdefault(
            "FAL_KEY", os.environ.get("MY_SECRET_KEY", "")
        )

    @fal.endpoint("/")
    async def chat(self, input: StreamingChatInput) -> StreamingResponse:
        import fal_client

        async def event_stream():
            async for event in fal_client.stream(
                "fal-ai/any-llm",
                arguments={
                    "prompt": input.prompt,
                    "system_prompt": input.system_prompt,
                    "model": input.model,
                },
            ):
                if isinstance(event, fal_client.IncrementalResponse):
                    yield f"data: {event.data}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
        )