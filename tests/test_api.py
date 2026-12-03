import json
from functools import partial
from http import HTTPStatus

import httpx2
import pytest
from openai import OpenAI, PermissionDeniedError
from pydantic import BaseModel, ValidationError

from planmaxer import _api


class Summary(BaseModel):
    summary: str


@pytest.fixture
def serve(monkeypatch):
    # Exercise SDK serialization and SSE parsing, including credential precedence.
    monkeypatch.setenv("OPENAI_API_KEY", "paid-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "authorization: Bearer paid-key")

    def install(path, response):
        requests = []

        def handler(request):
            assert str(request.url) == f"https://api.openai.com/v1/{path}"
            assert request.headers.get_list("Authorization") == ["Bearer app-grant"]
            requests.append(request)
            return response

        client = httpx2.Client(transport=httpx2.MockTransport(handler))
        monkeypatch.setattr(_api, "OpenAI", partial(OpenAI, http_client=client))
        return requests

    return install


def test_catalog_preserves_visible_models_in_server_order(serve):
    catalog = {
        "models": [
            {"slug": "z", "display_name": "Zeta", "visibility": "list"},
            {"slug": "h", "display_name": "Hidden", "visibility": "hide"},
            {"slug": "other", "display_name": "Other"},
            {"slug": "a", "display_name": "Alpha", "visibility": "list"},
        ]
    }
    requests = serve("models", httpx2.Response(HTTPStatus.OK, json=catalog))
    assert list(_api.list_models("app-grant").items()) == [
        ("z", "Zeta"),
        ("a", "Alpha"),
    ]
    assert requests[0].method == "GET"


def stream_response(*events):
    events = ({"type": "response.created", "response": {"output": []}}, *events)
    payload = "".join(
        f"event: {event['type']}\ndata: {json.dumps(dict(event, sequence_number=i))}\n\n"
        for i, event in enumerate(events)
    )
    return httpx2.Response(
        HTTPStatus.OK, headers={"Content-Type": "text/event-stream"}, text=payload
    )


def completed(part):
    return {
        "type": "response.completed",
        "response": {
            "output": [
                {
                    "type": "message",
                    "id": "msg",
                    "role": "assistant",
                    "status": "completed",
                    "content": [part],
                }
            ]
        },
    }


@pytest.mark.parametrize("kind", [str, Summary])
def test_completed_response_and_wire_format(serve, kind):
    answer = "Hello" if kind is str else '{"summary":"Hello"}'
    event = completed({"type": "output_text", "text": answer, "annotations": []})
    requests = serve("responses", stream_response(event))
    result = _api.respond("app-grant", "selected-model", "Question", kind)
    assert result == ("Hello" if kind is str else Summary(summary="Hello"))

    (request,) = requests
    assert request.method == "POST"
    body = json.loads(request.content)
    if kind is Summary:
        schema = body.pop("text")["format"]
        assert schema["type"] == "json_schema"
        assert schema["strict"] is True
        assert schema["schema"]["required"] == ["summary"]
        assert schema["schema"]["additionalProperties"] is False
    assert body == {
        "input": [{"role": "user", "content": "Question"}],
        "model": "selected-model",
        "store": False,
        "stream": True,
    }


@pytest.mark.parametrize(
    ("events", "error"),
    [
        ([], "response.completed"),
        (
            [
                {
                    "type": "response.failed",
                    "response": {
                        "error": {
                            "code": "subscription_sharing_usage_limit_exceeded",
                            "message": "Limit",
                        }
                    },
                }
            ],
            "subscription_sharing_usage_limit_exceeded",
        ),
        ([{"type": "response.incomplete", "response": {}}], "incomplete"),
        ([{"type": "error", "code": "bad", "message": "error"}], "bad"),
        (
            [completed({"type": "refusal", "refusal": "I can't help with that."})],
            "declined",
        ),
    ],
)
def test_no_answer_on_failed_or_interrupted_stream(serve, events, error):
    serve("responses", stream_response(*events))
    with pytest.raises(RuntimeError, match=error):
        _api.respond("app-grant", "selected-model", "Question", str)


def test_typed_response_validates_json(serve):
    serve(
        "responses", stream_response(completed({"type": "output_text", "text": "{}"}))
    )
    with pytest.raises(ValidationError):
        _api.respond("app-grant", "selected-model", "Question", Summary)


def test_permission_denied_never_replays_request(serve):
    requests = serve(
        "responses", httpx2.Response(HTTPStatus.FORBIDDEN, json={"detail": "Denied"})
    )
    with pytest.raises(PermissionDeniedError) as error:
        _api.respond("app-grant", "selected-model", "Question", str)
    assert error.value.body == {"detail": "Denied"}
    assert len(requests) == 1


def test_malformed_catalog(serve):
    serve("models", httpx2.Response(HTTPStatus.OK, json={"data": []}))
    with pytest.raises(RuntimeError, match="catalog"):
        _api.list_models("app-grant")
