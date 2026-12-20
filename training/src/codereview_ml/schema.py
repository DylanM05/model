"""Structured review output schema, parsing, and JSON Schema validation."""

from __future__ import annotations

import json
import re
from typing import Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field

from .paths import schema_dir

Severity = Literal["critical", "high", "medium", "low"]
Category = Literal["bug", "security", "performance", "correctness", "maintainability"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str = Field(min_length=1)
    line: int = Field(ge=1)
    severity: Severity
    category: Category
    title: str = Field(min_length=1, max_length=120)
    comment: str = Field(min_length=1, max_length=1500)
    suggestion: str | None = None


class CodeReviewOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=400)
    findings: list[Finding] = Field(default_factory=list)


def load_json_schema() -> dict:
    schema_path = schema_dir() / "review_output.schema.json"
    return json.loads(schema_path.read_text(encoding="utf-8"))


def strip_thinking_and_extract_json(raw_text: str) -> str:
    """Remove Qwen3 <think> traces and optional markdown fences to isolate JSON."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


def parse_review_response(raw_text: str) -> CodeReviewOutput:
    """Parse raw model output into a validated CodeReviewOutput."""
    json_str = strip_thinking_and_extract_json(raw_text)
    payload = json.loads(json_str)
    validator = Draft202012Validator(load_json_schema())
    validator.validate(payload)
    return CodeReviewOutput.model_validate(payload)
