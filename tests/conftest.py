import json
from dataclasses import dataclass

import pytest


def completion(content, finish_reason="stop"):
    """A chat completions reply with one answer."""
    message = {"role": "assistant", "content": content}
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish_reason}]}


@dataclass
class Request:
    url: str
    headers: dict
    body: dict
    timeout: float


class Endpoint:
    """Stands in for the HTTP transport: records each request, then replies or raises."""

    def __init__(self):
        self.reply = completion("An answer.")
        self.error = None
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append(Request(url, headers, json.loads(body), timeout))
        if self.error:
            raise self.error
        return json.dumps(self.reply).encode()

    def answer(self, content, finish_reason="stop"):
        self.reply = completion(content, finish_reason)


@pytest.fixture
def endpoint():
    return Endpoint()


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """No test depends on the kflow settings of the shell that runs it."""
    for name in ("KFLOW_INDEX", "KFLOW_BASE_URL", "KFLOW_MODEL", "KFLOW_API_KEY"):
        monkeypatch.delenv(name, raising=False)
