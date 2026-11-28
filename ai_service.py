"""Request limits and visitor-facing errors shared by both AI backends."""

from collections import deque
from contextlib import contextmanager
from threading import Lock
from time import monotonic

MAX_TOKENS = 2400
MAX_SESSION_REQUESTS = 18
SESSION_COOLDOWN = 4


class ServiceError(Exception):
    """An error message suitable for the visitor."""


class RequestLimiter:
    def __init__(self, per_minute: int = 12, concurrent: int = 3):
        self.per_minute = per_minute
        self.concurrent = concurrent
        self.started = deque()
        self.active = 0
        self.lock = Lock()

    @contextmanager
    def slot(self):
        with self.lock:
            now = monotonic()
            while self.started and now - self.started[0] >= 60:
                self.started.popleft()
            if len(self.started) >= self.per_minute or self.active >= self.concurrent:
                raise ServiceError("OpenHand AI is busy. Please try again in a moment.")
            self.started.append(now)
            self.active += 1
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1
