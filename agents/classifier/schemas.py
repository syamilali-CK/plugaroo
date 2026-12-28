"""What this agent returns: data the calling agent can use, instead of a text reply."""

from typing import Literal

from pydantic import BaseModel, Field


class Sorted(BaseModel):
    topic: Literal["question", "task", "other"] = Field(description="What kind of request it is")
    confidence: Literal["high", "low"] = Field(description="How clear the request is")
    summary: str = Field(description="One sentence saying what the user needs")


OUTPUT = Sorted
