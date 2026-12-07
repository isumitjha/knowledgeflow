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
        self.lines = [json.dumps(completion("An answer.")).encode()]
        self.error = None
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append(Request(url, headers, json.loads(body), timeout))
        if self.error:
            raise self.error
        return iter(self.lines)

    def answer(self, content, finish_reason="stop"):
        self.lines = [json.dumps(completion(content, finish_reason)).encode()]

    def stream(self, pieces, finish_reason="stop"):
        """Reply with server-sent events, one for each piece of the answer."""
        chunks: list[dict] = [{"delta": {"content": piece}} for piece in pieces]
        chunks.append({"delta": {}, "finish_reason": finish_reason})
        events = [f"data: {json.dumps({'choices': [chunk]})}\n".encode() for chunk in chunks]
        self.lines = [line for event in events for line in (event, b"\n")] + [b"data: [DONE]\n"]


@pytest.fixture
def endpoint():
    return Endpoint()


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """No test depends on the kflow settings of the shell that runs it."""
    for name in ("KFLOW_INDEX", "KFLOW_BASE_URL", "KFLOW_MODEL", "KFLOW_API_KEY"):
        monkeypatch.delenv(name, raising=False)
