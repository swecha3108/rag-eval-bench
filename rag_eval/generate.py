"""Ask Gemini to judge a scientific claim using only the retrieved abstracts."""
import os
import time
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_MODEL = os.getenv("GEN_MODEL", "gemini-3.5-flash-lite")
MAX_ATTEMPTS = 4
RETRYABLE = ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")

INSTRUCTIONS = """You are checking a scientific claim against retrieved paper abstracts.
Use ONLY the abstracts provided. Do not use outside knowledge.
Decide the verdict:
- SUPPORTED if the abstracts support the claim
- CONTRADICTED if the abstracts contradict the claim
- NOT_ENOUGH_INFO if the abstracts do not contain enough information
For SUPPORTED or CONTRADICTED give one or two evidence items. Each item has the
doc_id of the abstract and a quote copied word for word from that abstract
(one sentence or less). For NOT_ENOUGH_INFO return an empty evidence list."""


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"


class Evidence(BaseModel):
    doc_id: str = Field(description="The id of the abstract the quote comes from")
    quote: str = Field(description="A quote copied word for word from that abstract")


class ClaimAnswer(BaseModel):
    verdict: Verdict
    evidence: list[Evidence]


_client = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    return _client


def answer_claim(claim: str, passages: list[tuple[str, str, str]], model: str | None = None) -> dict:
    """passages: list of (doc_id, title, text).
    Returns {'answer': dict or None, 'error': str or None, 'latency_s', 'tokens'}."""
    model = model or DEFAULT_MODEL
    context = "\n\n".join(f"[doc {doc_id}] {title}. {text}" for doc_id, title, text in passages)
    prompt = f"{INSTRUCTIONS}\n\nClaim: {claim}\n\nAbstracts:\n{context}"
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=ClaimAnswer,
        temperature=0, max_output_tokens=2048)

    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.time()
        try:
            response = _get_client().models.generate_content(
                model=model, contents=prompt, config=config)
            parsed = response.parsed
            if isinstance(parsed, dict):
                parsed = ClaimAnswer(**parsed)
            if parsed is None and response.text:
                parsed = ClaimAnswer.model_validate_json(response.text)
            if parsed is None:
                raise ValueError("model returned no parsable output")
            usage = response.usage_metadata
            return {"answer": parsed.model_dump(mode="json"), "error": None,
                    "latency_s": round(time.time() - started, 1),
                    "tokens": getattr(usage, "total_token_count", None) if usage else None}
        except Exception as exc:
            last_error = str(exc)[:300]
            if attempt < MAX_ATTEMPTS and any(code in last_error for code in RETRYABLE):
                wait = 10 * attempt
                print(f"   attempt {attempt} failed ({last_error[:80]}); waiting {wait}s")
                time.sleep(wait)
                continue
            break
    return {"answer": None, "error": last_error, "latency_s": None, "tokens": None}