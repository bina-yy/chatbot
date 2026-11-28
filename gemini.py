"""Server-side Gemini Developer API requests."""

import re
from dataclasses import dataclass, field

import httpx2
from google import genai
from google.genai import errors, types

from ai_service import MAX_TOKENS, ServiceError

DEFAULT_MODEL = "gemini-3.1-pro-preview"
FLASH_LITE_MODEL = "gemini-3.1-flash-lite"
IMAGE_MODELS = frozenset({DEFAULT_MODEL, FLASH_LITE_MODEL})
BLOCKED_RESPONSE = "Gemini could not respond to that content. Try rephrasing your request."
INCOMPLETE_RESPONSE = "Gemini returned an incomplete response. Please try again."


@dataclass(frozen=True)
class GeminiSettings:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    image_input: bool = True

    @property
    def available(self) -> bool:
        return bool(
            self.api_key
            and self.api_key != "YOUR_GEMINI_API_KEY"
            and re.fullmatch(r"gemini-[a-z0-9][a-z0-9.-]*", self.model)
        )


def _status_message(status: int) -> str:
    if status == 402:
        return "The app's AI credits or spending allowance have run out."
    if status == 429:
        return "Gemini reached a rate, quota, or spending limit. Please try again later."
    if status in {401, 403}:
        return "The app could not access Gemini. The app operator can check the API key and project access."
    if status in {404, 503}:
        return "The selected Gemini model is unavailable. Please try again later."
    if status in {400, 413, 422}:
        return "Gemini could not accept this request. Try a shorter message or a smaller image."
    if status in {408, 504}:
        return "Gemini took too long to respond. Please try again."
    return "Gemini did not respond successfully. Please try again later."


def complete(
    settings: GeminiSettings,
    system_instruction: str,
    contents: list[types.Content],
    fields: tuple[str, ...],
) -> str:
    if not settings.available:
        raise ServiceError("The app operator needs to finish configuring the AI service.")
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        max_output_tokens=MAX_TOKENS,
        response_mime_type="application/json",
        response_json_schema={
            "type": "object",
            "properties": {field: {"type": "string"} for field in fields},
            "required": list(fields),
            "additionalProperties": False,
        },
        thinking_config=(
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
            if settings.model == DEFAULT_MODEL else None
        ),
    )
    try:
        with genai.Client(
            api_key=settings.api_key,
            enterprise=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com",
                api_version="v1beta",
                timeout=75_000,
                retry_options=types.HttpRetryOptions(attempts=1),
                client_args={"follow_redirects": False},
            ),
        ) as client:
            response = client.models.generate_content(
                model=settings.model, contents=contents, config=config
            )
    except errors.APIError as error:
        raise ServiceError(_status_message(error.code)) from None
    except httpx2.TimeoutException:
        raise ServiceError("Gemini took too long to respond. Please try again.") from None
    except httpx2.RequestError:
        raise ServiceError("OpenHand AI could not reach Gemini. Please try again.") from None
    except (TypeError, ValueError, AttributeError, KeyError):
        raise ServiceError("Gemini returned an unreadable response. Please try again.") from None

    if response.prompt_feedback and response.prompt_feedback.block_reason not in (
        None, types.BlockedReason.BLOCKED_REASON_UNSPECIFIED,
    ):
        raise ServiceError(BLOCKED_RESPONSE)
    if not response.candidates:
        raise ServiceError(INCOMPLETE_RESPONSE)
    finish_reason = response.candidates[0].finish_reason
    if finish_reason == types.FinishReason.MAX_TOKENS:
        raise ServiceError("The reply reached its size limit. Try asking for a smaller set of controls.")
    if finish_reason in {
        types.FinishReason.SAFETY, types.FinishReason.RECITATION,
        types.FinishReason.BLOCKLIST, types.FinishReason.PROHIBITED_CONTENT, types.FinishReason.SPII,
    }:
        raise ServiceError(BLOCKED_RESPONSE)
    if finish_reason != types.FinishReason.STOP or not (text := response.text):
        raise ServiceError(INCOMPLETE_RESPONSE)
    return text
