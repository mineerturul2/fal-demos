"""Text completion demo using fal-ai/any-llm (pure-text LLM proxy)."""

import fal
from pydantic import BaseModel, Field


class ChatInput(BaseModel):
    prompt: str = Field(
        description="The user prompt / instruction to send to the LLM.",
        examples=[
            "Explain what a fal endpoint decorator does in three sentences.",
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


class ChatOutput(BaseModel):
    output: str = Field(
        description="The generated text response.",
        examples=[
            "The `@fal.endpoint` decorator exposes a method of your `fal.App` class as an HTTP endpoint. "
            "It allows you to define multiple endpoints within a single app, each serving different functionality. "
            "The decorator handles request routing, input parsing, and response serialization automatically."
        ],
    )


class ChatApp(fal.App):
    """Simple text completion app powered by fal-ai/any-llm.

    Takes a text prompt and optional system prompt / model selection,
    then returns the LLM's generated response. This demonstrates the
    proxy pattern for pure-text LLM calls, complementing the vision-based
    caption demo.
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
    def chat(self, input: ChatInput) -> ChatOutput:
        import fal_client

        messages = []
        if input.system_prompt:
            messages.append({"role": "system", "content": input.system_prompt})
        messages.append({"role": "user", "content": input.prompt})

        result = fal_client.subscribe(
            "fal-ai/any-llm",
            arguments={
                "prompt": input.prompt,
                "system_prompt": input.system_prompt,
                "model": input.model,
            },
        )
        return ChatOutput(output=result["output"])