"""Streaming vision chat demo using fal-ai/any-llm/vision and Server-Sent Events.

Demonstrates how to stream vision LLM output token-by-token via SSE,
complementing the non-streaming CaptionApp in image/caption.py and
the text-only StreamingChatApp in streaming_chat.py.
"""

import fal
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class StreamingVisionInput(BaseModel):
    image_url: str = Field(
        description="URL of the image to reason about.",
        examples=[
            "https://storage.googleapis.com/falserverless/model_tests/video_models/robot.png",
        ],
    )
    prompt: str = Field(
        description="The user prompt / question about the image.",
        examples=[
            "Describe this image in detail, including the robot's features and surroundings.",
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
        examples=["google/gemini-flash-1.5", "meta-llama/llama-3.2-11b-vision-instruct"],
    )


class StreamingVisionChatApp(fal.App):
    """Streaming vision chat powered by fal-ai/any-llm/vision.

    Takes an image URL and a text prompt (plus optional system prompt / model
    selection), then streams the LLM's response token-by-token as Server-Sent
    Events. This demonstrates the streaming proxy pattern for vision-language
    models, complementing the non-streaming CaptionApp in image/caption.py
    and the text-only StreamingChatApp in streaming_chat.py.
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
    async def chat(self, input: StreamingVisionInput) -> StreamingResponse:
        import fal_client

        async def event_stream():
            async for event in fal_client.stream(
                "fal-ai/any-llm/vision",
                arguments={
                    "image_url": input.image_url,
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