"""Requests to Poe's official external application and usage APIs."""

import re
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic

import httpx2

from ai_service import MAX_TOKENS, ServiceError

POE_HOST = "https://api.poe.com"
DEFAULT_DAILY_COMPLETIONS = 120
POINTS_ERROR = "The app's Poe compute points are exhausted or below its configured reserve."
INCOMPLETE_RESPONSE = "Poe returned an incomplete response. Please try again."


class CompletionBudget:
    """Limit billable attempts across sessions in this server process."""

    def __init__(self):
        self._starts = deque()
        self._lock = Lock()

    def record_attempt(self, limit: int) -> None:
        with self._lock:
            now = monotonic()
            while self._starts and now - self._starts[0] >= 86_400:
                self._starts.popleft()
            if len(self._starts) >= limit:
                raise ServiceError("OpenHand AI has reached its daily Poe request limit. Please try again later.")
            self._starts.append(now)


_completion_budget = CompletionBudget()


@dataclass(frozen=True)
class PoeSettings:
    api_key: str = field(repr=False)
    bot_name: str
    point_reserve: int | None = 0
    image_input: bool = True
    daily_completions: int | None = DEFAULT_DAILY_COMPLETIONS

    @property
    def available(self) -> bool:
        return bool(
            self.api_key
            and self.api_key != "YOUR_POE_API_KEY"
            and self.bot_name != "YOUR_POE_BOT_HANDLE"
            and re.fullmatch(r"[a-zA-Z0-9_.-]{4,20}", self.bot_name)
            and self.point_reserve is not None
            and self.point_reserve >= 0
            and self.daily_completions is not None
            and self.daily_completions > 0
        )


def _check_error(status: int, data: dict, *, checking_balance: bool) -> None:
    error = data.get("error")
    if status == 200 and error is None:
        return
    code = error.get("code") if isinstance(error, dict) else None
    category = error.get("type") if isinstance(error, dict) else None
    if status == 402 or code in (402, "insufficient_points") or category in (
        "insufficient_credits", "insufficient_quota",
    ):
        raise ServiceError(POINTS_ERROR)
    if status == 429:
        raise ServiceError("Poe reached its rate limit. Please wait and try again.")
    if status == 401:
        raise ServiceError("Poe rejected the app's API key. The app operator can check POE_API_KEY.")
    if status in (403, 404):
        if checking_balance:
            raise ServiceError("Poe could not provide the app's point balance. The app operator can check the account's API access.")
        if status == 404:
            raise ServiceError("Poe could not find the configured bot. Check that POE_BOT_NAME matches the exact handle of a public bot.")
        raise ServiceError("Poe denied the bot request. Check that the bot is public. If text-only messages work, Poe may have rejected the attachment or message content.")
    if status in (400, 413, 422):
        raise ServiceError("Poe could not accept this message. Try a shorter message or a smaller image.")
    if status in (408, 504):
        raise ServiceError("Poe took too long to respond. Please try again.")
    raise ServiceError("Poe did not respond successfully. Please try again later.")


def _response_data(response: httpx2.Response, *, checking_balance: bool = False) -> dict:
    try:
        data = response.json()
    except ValueError:
        _check_error(response.status_code, {}, checking_balance=checking_balance)
        raise ServiceError(INCOMPLETE_RESPONSE) from None
    _check_error(
        response.status_code, data if isinstance(data, dict) else {}, checking_balance=checking_balance
    )
    if not isinstance(data, dict):
        raise ServiceError(INCOMPLETE_RESPONSE)
    return data


def complete(settings: PoeSettings, messages: list[dict]) -> str:
    if not settings.available:
        raise ServiceError("The app operator needs to finish configuring Poe.")
    try:
        with httpx2.Client(
            headers={"Authorization": f"Bearer {settings.api_key}", "Accept": "application/json"},
            timeout=httpx2.Timeout(75, connect=5),
            follow_redirects=False,
        ) as client:
            balance = _response_data(
                client.get(f"{POE_HOST}/usage/current_balance", timeout=12), checking_balance=True
            )
            points = balance.get("current_point_balance")
            if type(points) is not int:
                raise ServiceError("OpenHand AI could not verify the app's Poe point balance.")
            if points <= settings.point_reserve:
                raise ServiceError(POINTS_ERROR)
            _completion_budget.record_attempt(settings.daily_completions)
            response = _response_data(client.post(
                f"{POE_HOST}/v1/chat/completions",
                json={
                    "model": settings.bot_name,
                    "messages": messages,
                    "max_tokens": MAX_TOKENS,
                    "stream": False,
                },
            ))
    except httpx2.TimeoutException:
        raise ServiceError("Poe took too long to respond. Please try again.") from None
    except (httpx2.RequestError, ValueError):
        raise ServiceError("OpenHand AI could not reach Poe. Please try again.") from None

    try:
        choice = response["choices"][0]
        reason = choice.get("finish_reason")
        if reason == "length":
            raise ServiceError("The reply reached its size limit. Try asking for a smaller set of controls.")
        if reason == "content_filter":
            raise ServiceError("Poe could not respond to that content. Try rephrasing your request.")
        if reason in (None, "stop"):
            content = choice["message"]["content"]
            if isinstance(content, list):
                content = "\n".join(
                    part["text"] for part in content
                    if isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                )
            if isinstance(content, str) and content.strip():
                return content.strip()
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    raise ServiceError(INCOMPLETE_RESPONSE)
