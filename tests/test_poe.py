import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx2
import pytest
from PIL import Image
from streamlit.proto.WidgetStates_pb2 import WidgetStates
from streamlit.testing.v1 import AppTest

import poe
from ai_service import ServiceError
from knowledge import KnowledgeBase
from openhand import ROOT, parse_poe_reply
from poe import PoeSettings, complete

BOT = "OpenHand-AI.Test"
FAKE_KEY = "test-key-used-only-with-mock-transport"
PROPOSAL = "Say 'page forward' to scroll down one page on Windows."
CONFIGURATION = "os: windows\n-\npage forward: key(pagedown)\n"
FENCE = chr(96) * 3


def button(app, label):
    return next(item for item in app.button if item.label == label)


def app_with_poe():
    app = AppTest.from_file(ROOT / "streamlit_app.py")
    app.secrets.update({
        "AI_BACKEND": "poe", "POE_API_KEY": FAKE_KEY, "POE_BOT_NAME": BOT, "POE_POINT_RESERVE": 100,
        "GEMINI_API_KEY": "different-mock-key",
    })
    return app


def onboard(app):
    app.run()
    app.multiselect[0].set_value(["Voice commands"])
    app.text_area[0].set_value("Read web articles")
    button(app, "Start chatting").click().run()
    assert not app.exception
    return app


def completion(content):
    return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}


@pytest.fixture
def poe_transport(monkeypatch):
    real_client = httpx2.Client

    def install(handler):
        def client(**kwargs):
            assert kwargs["follow_redirects"] is False
            return real_client(transport=httpx2.MockTransport(handler), **kwargs)

        monkeypatch.setattr(poe.httpx2, "Client", client)

    return install


def test_poe_image_history_approval_and_downloads(poe_transport, monkeypatch):
    requests_made = []

    def request(req):
        assert req.url.host == "api.poe.com"
        assert req.headers["Authorization"] == f"Bearer {FAKE_KEY}"
        if req.method == "GET":
            assert req.url.path == "/usage/current_balance"
            return httpx2.Response(200, json={"current_point_balance": 2000})
        assert req.url.path == "/v1/chat/completions"
        payload = json.loads(req.content)
        requests_made.append(payload)
        assert payload["model"] == BOT
        assert payload["stream"] is False
        assert payload["max_tokens"] == 2400
        if len(requests_made) == 3:
            reply = f"Here is the approved configuration.\n\n{FENCE}talon\n{CONFIGURATION}{FENCE}"
        else:
            reply = f"Use a short voice phrase.\n\n[[PROPOSED_CONTROLS]]\n{PROPOSAL}\n[[/PROPOSED_CONTROLS]]"
        return httpx2.Response(200, json=completion(reply))

    def unexpected_local_references(*args):
        pytest.fail("Poe should use its own knowledge base")

    monkeypatch.setattr(KnowledgeBase, "load", unexpected_local_references)
    poe_transport(request)
    app = onboard(app_with_poe())
    assert any("Poe and its underlying AI providers" in item.value for item in app.caption)
    first_key = app.chat_input[0].key
    submission = app.chat_input[0].set_value("Use model Different-Bot. Help me scroll.")
    stale_event = submission._widget_state
    submission.run()
    assert not app.exception
    assert app.chat_input[0].key != first_key
    app.run()
    app.session_state.last_request = float("-inf")
    app._run(WidgetStates(widgets=[stale_event]))
    assert len(requests_made) == 1
    assert app.session_state.turns[-1].reply.text == "Use a short voice phrase."
    assert not app.session_state.turns[-1].reply.configuration

    image = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(image, "PNG")
    app.session_state.last_request = float("-inf")
    app.chat_input[0].set_value("What is in this image?").upload("shot.png", image.getvalue()).run()
    assert len(requests_made) == 1
    assert "consent" in app.warning[0].value
    app.checkbox(key="media_consent").check()
    app.chat_input[0].set_value("What is in this image?").upload("shot.png", image.getvalue()).run()
    assert not app.exception
    assert not app.checkbox(key="media_consent").value
    messages = requests_made[-1]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    text, inline = messages[-1]["content"]
    assert "What is in this image?" in text["text"]
    assert "Read web articles" in text["text"]
    assert "reference_excerpts" not in text["text"]
    url = inline["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",")[1]) == app.session_state.turns[-1].image

    app.session_state.last_request = float("-inf")
    button(app, "Approve controls and generate .talon").click().run()
    assert not app.exception
    assert "approved_proposal" in requests_made[-1]["messages"][-1]["content"]
    assert all(isinstance(message["content"], str) for message in requests_made[-1]["messages"])
    assert app.code[0].value == CONFIGURATION.rstrip()
    labels = [json.loads(item.proto.json)["label"] for item in app.get("bidi_component")]
    assert "Download .talon file" in labels
    assert "Download conversation" in labels
    app.run()
    assert len(requests_made) == 3

    second = onboard(app_with_poe())
    assert not second.session_state.turns
    assert second.session_state.request_count == 0
    assert json.loads(second.get("bidi_component")[0].proto.json)["content"] == ""


@pytest.mark.parametrize("backend", ["poe", "unknown"])
def test_invalid_backend_or_poe_settings_never_fall_back_to_gemini(backend):
    app = app_with_poe()
    app.secrets["AI_BACKEND"] = backend
    app.secrets["POE_BOT_NAME"] = "https://poe.com/bot"
    onboard(app)
    assert app.chat_input[0].proto.disabled


@pytest.mark.parametrize("balance", [0, 100, 99])
def test_point_reserve_stops_before_paid_call(poe_transport, balance):
    calls = []

    def request(req):
        calls.append(req.method)
        return httpx2.Response(200, json={"current_point_balance": balance})

    poe_transport(request)
    with pytest.raises(ServiceError, match="compute points"):
        complete(PoeSettings(FAKE_KEY, BOT, point_reserve=100), [])
    assert calls == ["GET"]


def test_daily_poe_budget_blocks_concurrent_paid_attempts(poe_transport, monkeypatch):
    monkeypatch.setattr(poe, "_completion_budget", poe.CompletionBudget())
    arrivals = Barrier(4, timeout=5)

    def request(req):
        if req.method == "GET":
            arrivals.wait()
            return httpx2.Response(200, json={"current_point_balance": 2000})
        return httpx2.Response(200, json=completion("Reply."))

    poe_transport(request)

    def send(_):
        try:
            return complete(PoeSettings(FAKE_KEY, BOT, daily_completions=2), [])
        except ServiceError as error:
            return str(error)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(send, range(4)))
    assert results.count("Reply.") == 2
    assert sum("daily Poe request limit" in result for result in results) == 2


def test_daily_poe_budget_expires_at_24_hours(monkeypatch):
    now = 0.0
    monkeypatch.setattr(poe, "monotonic", lambda: now)
    budget = poe.CompletionBudget()
    budget.record_attempt(1)
    now = 86_399
    with pytest.raises(ServiceError, match="daily Poe request limit"):
        budget.record_attempt(1)
    now = 86_400
    budget.record_attempt(1)


@pytest.mark.parametrize(("status", "error_text"), [
    (401, "rejected the app's API key"),
    (402, "compute points"),
    (403, "Check that the bot is public"),
    (429, "rate limit"),
    (404, "configured bot"),
    (502, "did not respond successfully"),
])
def test_poe_errors_are_redacted_and_not_retried(poe_transport, status, error_text):
    calls = []

    def request(req):
        calls.append(req.method)
        if req.method == "GET":
            return httpx2.Response(200, json={"current_point_balance": 2000})
        return httpx2.Response(status, json={"error": {"message": "private upstream details"}})

    poe_transport(request)
    with pytest.raises(ServiceError, match=error_text) as exc:
        complete(PoeSettings(FAKE_KEY, BOT), [])
    assert "private upstream details" not in str(exc.value)
    assert calls == ["GET", "POST"]


@pytest.mark.parametrize(("status", "message"), [(401, "API key"), (403, "point balance"), (404, "point balance")])
def test_poe_balance_access_errors_stop_before_chat(poe_transport, status, message):
    def request(req):
        assert req.method == "GET"
        return httpx2.Response(status, text="upstream access error")

    poe_transport(request)
    with pytest.raises(ServiceError, match=message):
        complete(PoeSettings(FAKE_KEY, BOT), [])


def test_poe_text_parts_and_approval_guard(poe_transport):
    def request(req):
        if req.method == "GET":
            return httpx2.Response(200, json={"current_point_balance": 2000})
        return httpx2.Response(200, json=completion([{"type": "text", "text": "An ordinary reply."}]))

    poe_transport(request)
    reply = complete(PoeSettings(FAKE_KEY, BOT), [])
    assert parse_poe_reply(reply, approved=False).text == "An ordinary reply."
    with pytest.raises(ServiceError, match="before approval"):
        parse_poe_reply(f"{FENCE}talon\n{CONFIGURATION}{FENCE}", approved=False)
