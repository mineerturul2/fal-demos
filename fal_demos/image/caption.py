"""Image captioning demo using fal-ai/any-llm/vision."""

import fal
from pydantic import BaseModel, Field


class CaptionInput(BaseModel):
    image_url: str = Field(
        description="URL of the image to generate a caption for.",
        examples=[
            "https://storage.googleapis.com/falserverless/model_tests/video_models/robot.png",
        ],
    )
    prompt: str = Field(
        default="Describe this image in a single, concise sentence.",
        description="Optional custom prompt to guide the caption generation.",
        examples=[
            "Describe this image in a single, concise sentence.",
        ],
    )


class CaptionOutput(BaseModel):
    caption: str = Field(
        description="The generated caption for the input image.",
        examples=[
            "A friendly robot with glowing blue eyes stands on a rocky terrain under a bright sky.",
        ],
    )


class CaptionApp(fal.App):
    """Simple image captioning app powered by fal-ai/any-llm/vision.

    Takes an image URL and returns a text caption describing its contents.
    This demonstrates the proxy pattern: calling another fal function from
    within your own app for vision-language tasks.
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
    def caption(self, input: CaptionInput) -> CaptionOutput:
        import fal_client

        result = fal_client.subscribe(
            "fal-ai/any-llm/vision",
            arguments={
                "image_url": input.image_url,
                "prompt": input.prompt,
                "model": "google/gemini-flash-1.5",
            },
        )
        return CaptionOutput(caption=result["output"])
