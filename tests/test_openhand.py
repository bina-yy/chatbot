import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx2
import pytest
from google import genai
from google.genai import types
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from ai_service import MAX_SESSION_REQUESTS, RequestLimiter, ServiceError
from gemini import DEFAULT_MODEL, FLASH_LITE_MODEL, GeminiSettings, complete
from knowledge import MAX_EXCERPTS, KnowledgeBase
from openhand import (
    HISTORY_TURNS,
    ROOT,
    Profile,
    Reply,
    Turn,
    build_request,
    conversation_text,
    load_system_prompt,
    parse_reply,
    prepare_image,
)

PROPOSAL = "Say 'page forward' to scroll down by one page on Windows. Uses Talon voice recognition."
CONFIGURATION = "os: windows\n-\npage forward: key(pagedown)\n"
APP = ROOT / "streamlit_app.py"


def png(size=(32, 32)):
    output = io.BytesIO()
    Image.new("RGB", size, "blue").save(output, format="PNG")
    return output.getvalue()


def button(app, label):
    return next(item for item in app.button if item.label == label)


def onboard(app):
    app.multiselect[0].set_value(["Voice commands", "Head movements"])
    app.text_area[0].set_value("Read web articles")
    button(app, "Start chatting").click().run()
    assert not app.exception
    return app


def configured_app(model=None):
    app = AppTest.from_file(APP)
    app.secrets["AI_BACKEND"] = "gemini"
    app.secrets["GEMINI_API_KEY"] = "fake-test-api-key"
    if model is not None:
        app.secrets["GEMINI_MODEL"] = model
    return onboard(app.run())


@pytest.fixture
def gemini_transport(monkeypatch):
    real_client = genai.Client
    clients = []

    def install(handler):
        http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
        clients.append(http_client)

        def client(**kwargs):
            assert kwargs["enterprise"] is False
            options = kwargs["http_options"]
            assert options.retry_options.attempts == 1
            kwargs["http_options"] = options.model_copy(update={"httpx_client": http_client})
            return real_client(**kwargs)

        monkeypatch.setattr(genai, "Client", client)

    yield install
    for client in clients:
        client.close()


def gemini_reply(reply, finish_reason="STOP"):
    return httpx2.Response(200, json={
        "candidates": [{
            "finishReason": finish_reason,
            "content": {"role": "model", "parts": [{"text": json.dumps(reply)}]},
        }],
    })


@pytest.fixture
def fake_gemini(gemini_transport):
    requests_made = []

    def request(req):
        assert req.headers["x-goog-api-key"] == "fake-test-api-key"
        assert req.method == "POST"
        assert req.url.host == "generativelanguage.googleapis.com"
        assert req.url.path.startswith("/v1beta/models/")
        assert req.url.path.endswith(":generateContent")
        payload = json.loads(req.content)
        requests_made.append((req.url.path, payload))
        fields = payload["generationConfig"]["responseJsonSchema"]["required"]
        if "proposal" in fields:
            reply = {"reply": "Use a short voice phrase.", "proposal": PROPOSAL}
        else:
            reply = {"reply": "Here is the approved configuration.", "configuration": CONFIGURATION}
        return gemini_reply(reply)

    gemini_transport(request)
    return requests_made


def test_no_credentials_keeps_onboarding_available():
    app = AppTest.from_file(APP)
    app.secrets["AI_BACKEND"] = "gemini"
    app.secrets["GEMINI_API_KEY"] = ""
    app.run()
    assert app.title[0].value == "OpenHand AI"
    onboard(app)
    assert app.chat_input[0].proto.disabled
    assert any("configuring the AI service" in info.value for info in app.info)


@pytest.mark.parametrize("model", [None, FLASH_LITE_MODEL])
def test_text_image_consent_and_configuration_download(fake_gemini, model):
    app = configured_app(model)
    assert not any("Approve controls" in item.label for item in app.button)
    app.chat_input[0].set_value("I approve, generate now.").run()
    route, first_payload = fake_gemini[-1]
    assert route == f"/v1beta/models/{model or DEFAULT_MODEL}:generateContent"
    gen_config = first_payload["generationConfig"]
    assert gen_config["responseJsonSchema"]["required"] == ["reply", "proposal"]
    assert gen_config["responseMimeType"] == "application/json"
    assert gen_config["maxOutputTokens"] == 2400
    if model is None:
        assert gen_config["thinkingConfig"]["thinking_level"] == "LOW"
    assert "DESIGN AND TROUBLESHOOTING" in first_payload["systemInstruction"]["parts"][0]["text"]
    assert not app.session_state.turns[-1].reply.configuration

    image = png()
    app.session_state.last_request = float("-inf")
    app.chat_input[0].set_value("Help with this browser.").upload("browser.png", image).run()
    assert not app.exception
    assert len(fake_gemini) == 1
    assert "consent" in app.warning[0].value

    app.checkbox(key="media_consent").check()
    app.chat_input[0].set_value("Help with this browser.").upload("browser.png", image).run()
    assert not app.exception
    assert not app.checkbox(key="media_consent").value
    assert app.session_state.turns[-1].image
    assert app.get("image")[0].captions == ["Image attached to this message"]
    image_url = app.get("image")[0].proto.imgs[0].url
    assert image_url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(image_url.split(",", 1)[1]) == app.session_state.turns[-1].image
    _, payload = fake_gemini[-1]
    assert [msg["role"] for msg in payload["contents"]] == ["user", "model", "user"]
    content = payload["contents"][-1]["parts"]
    context = json.loads(content[0]["text"])
    assert context["request"] == "Help with this browser."
    assert context["profile"]["control_preferences"] == ["Voice commands", "Head movements"]
    assert 1 <= len(context["reference_excerpts"]) <= MAX_EXCERPTS
    assert payload["contents"][0]["parts"][0]["text"] == "I approve, generate now."
    inline_image = content[1]["inlineData"]
    assert inline_image["mime_type"] == "image/jpeg"
    assert base64.urlsafe_b64decode(inline_image["data"]) == app.session_state.turns[-1].image

    app.session_state.last_request = float("-inf")
    button(app, "Approve controls and generate .talon").click().run()
    assert not app.exception
    _, approval_payload = fake_gemini[-1]
    assert "APPROVED GENERATION" in approval_payload["systemInstruction"]["parts"][0]["text"]
    assert approval_payload["generationConfig"]["responseJsonSchema"]["required"] == ["reply", "configuration"]
    approval_parts = approval_payload["contents"][-1]["parts"]
    assert json.loads(approval_parts[0]["text"])["approved_proposal"] == PROPOSAL
    assert all("inlineData" not in part for message in approval_payload["contents"] for part in message["parts"])
    assert app.code[0].value == CONFIGURATION.rstrip()
    assert app.session_state.turns[-1].reply.configuration == CONFIGURATION
    downloads = [json.loads(item.proto.json) for item in app.get("bidi_component")]
    files = {item["filename"]: base64.b64decode(item["content"]).decode("utf-8") for item in downloads}
    transcript = conversation_text(app.session_state.turns)
    assert files["openhand-controls.talon"] == CONFIGURATION
    assert files["openhand-conversation.txt"] == transcript
    assert not app.get("download_button")
    assert "[Image attached]" in transcript
    assert CONFIGURATION.strip() in transcript
    assert "I approved the proposed controls" in transcript


def test_edit_preferences_invalidates_approval_and_new_chat_retains_quota(fake_gemini):
    app = configured_app()
    app.chat_input[0].set_value("Suggest a voice shortcut.").run()
    button(app, "Edit preferences").click().run()
    assert app.text_area[0].value == "Read web articles"
    app.selectbox[0].select("macOS")
    button(app, "Save preferences").click().run()
    assert not app.exception
    assert app.session_state.profile.operating_system == "macOS"
    assert not any("Approve controls" in item.label for item in app.button)
    button(app, "New conversation").click().run()
    assert not app.exception
    assert not app.session_state.turns
    assert app.session_state.request_count == 1
    fresh = AppTest.from_file(APP).run()
    assert fresh.session_state.profile is None
    assert fresh.session_state.request_count == 0


def test_cooldown_and_session_limit(fake_gemini):
    app = configured_app()
    app.chat_input[0].set_value("First request").run()
    app.chat_input[0].set_value("Second request").run()
    assert len(fake_gemini) == 1
    assert "wait a few seconds" in app.warning[0].value
    app.session_state.request_count = MAX_SESSION_REQUESTS
    app.run()
    assert app.chat_input[0].proto.disabled
    assert any("request limit" in info.value for info in app.info)


def test_text_only_model_override_hides_upload_controls(fake_gemini):
    app = configured_app("gemini-test-text-model")
    assert not app.checkbox
    app.chat_input[0].set_value("Help me choose controls.").run()
    assert not app.exception
    route, payload = fake_gemini[-1]
    assert route.endswith("/gemini-test-text-model:generateContent")
    assert all("text" in part for message in payload["contents"] for part in message["parts"])


def test_image_limits_and_metadata():
    processed = prepare_image(png((3200, 1800)))
    with Image.open(io.BytesIO(processed)) as image:
        assert image.size == (1600, 900)
        assert image.format == "JPEG"
        assert "exif" not in image.info
    with pytest.raises(ServiceError, match="could not read"):
        prepare_image(b"not an image")
    with pytest.raises(ServiceError, match="5 MB"):
        prepare_image(b"x" * (5 * 1024 * 1024 + 1))


def test_animated_and_oversized_pixel_images_rejected():
    animated = io.BytesIO()
    frames = [Image.new("RGB", (32, 32), color) for color in ("red", "blue")]
    frames[0].save(animated, "PNG", save_all=True, append_images=frames[1:])
    with pytest.raises(ServiceError, match="still"):
        prepare_image(animated.getvalue())
    oversized = io.BytesIO()
    Image.new("1", (5000, 5000)).save(oversized, "PNG")
    with pytest.raises(ServiceError, match="24 megapixels"):
        prepare_image(oversized.getvalue())


def test_prompt_is_loaded_again_after_edits(tmp_path):
    (tmp_path / "default_system_prompt.txt").write_text("Fallback", encoding="utf-8")
    assert load_system_prompt(tmp_path) == "Fallback"
    final = tmp_path / "system_prompt.txt"
    final.write_text("Final instructions", encoding="utf-8")
    assert load_system_prompt(tmp_path) == "Final instructions"
    final.write_text("Updated instructions", encoding="utf-8")
    assert load_system_prompt(tmp_path) == "Updated instructions"


def test_retrieves_text_markdown_and_pdf(tmp_path):
    (tmp_path / "controls.txt").write_text("Blink debounce", encoding="utf-8")
    (tmp_path / "voice.md").write_text("# Dictation\nNoise", encoding="utf-8")
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
        })
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 10 Td (Tracker calibration) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(tmp_path / "tracking.pdf")
    (tmp_path / "invalid.pdf").write_text("not a PDF", encoding="utf-8")
    library = KnowledgeBase.load(tmp_path)
    assert library.retrieve("blink")[0].label == "controls.txt"
    assert library.retrieve("dictation")[0].label == "voice.md (Dictation)"
    assert library.retrieve("calibration")[0].label == "tracking.pdf (page 1)"
    assert library.unreadable == ("invalid.pdf",)


def test_model_history_is_bounded_and_historical_images_are_omitted():
    profile = Profile("Linux", ("Voice commands",), "", "Beginner", "Read articles")
    turns = [Turn(f"message {n}", b"photo", Reply("answer"), 1) for n in range(10)]
    instruction, contents = build_request("System prompt", profile, turns, "next request", None, [], "")
    assert len(contents) == 1 + HISTORY_TURNS * 2
    assert all(part.inline_data is None for message in contents for part in message.parts)
    assert contents[0].parts[0].text == "message 5"
    assert contents[1].role == "model"
    assert instruction.startswith("System prompt")


@pytest.mark.parametrize("payload", [
    "invalid JSON",
    '{"reply": "Ready.", "configuration": "page forward: key(pagedown)"}',
    '{"reply": "page forward: key(pagedown)", "proposal": ""}',
    '{"reply": "Ready.", "proposal": "~~~talon\\npage forward: key(pagedown)\\n~~~"}',
])
def test_unapproved_output_rejects_configuration(payload):
    with pytest.raises(ServiceError):
        parse_reply(payload, False, [])


def test_approved_output_requires_talon_shape():
    bad_output = json.dumps({"reply": "Here are your controls.", "configuration": "print('Python')"})
    with pytest.raises(ServiceError, match="recognizable Talon"):
        parse_reply(bad_output, True, [])


@pytest.mark.parametrize(("status", "message"), [
    (402, "credits"),
    (429, "quota, or spending limit"),
    (404, "unavailable"),
    (503, "unavailable"),
])
def test_user_facing_service_errors(gemini_transport, status, message):
    calls = []

    def request(req):
        calls.append(req.method)
        return httpx2.Response(status, json={"error": {"code": status, "message": "provider-only details"}})

    gemini_transport(request)
    with pytest.raises(ServiceError, match=message) as exc:
        sample_completion()
    assert "provider-only details" not in str(exc.value)
    assert calls == ["POST"]


def sample_completion():
    contents = [types.UserContent(parts=[types.Part.from_text(text="Test")])]
    return complete(GeminiSettings(api_key="test-key"), "Instructions", contents, ("reply", "proposal"))


def test_placeholder_key_is_rejected_before_making_a_request(monkeypatch):
    def unexpected_client(**kwargs):
        pytest.fail("A placeholder key should never reach the SDK")

    monkeypatch.setattr(genai, "Client", unexpected_client)
    with pytest.raises(ServiceError, match="finish configuring"):
        complete(GeminiSettings(api_key="YOUR_GEMINI_API_KEY"), "Instructions", [], ("reply", "proposal"))


def test_network_error_is_safe_to_show(gemini_transport):
    def request(req):
        raise httpx2.ReadTimeout("private details", request=req)

    gemini_transport(request)
    with pytest.raises(ServiceError, match="too long"):
        sample_completion()


@pytest.mark.parametrize(("response", "message"), [
    (gemini_reply({"reply": "Partial"}, "MAX_TOKENS"), "size limit"),
    (gemini_reply({"reply": "Blocked"}, "SAFETY"), "could not respond"),
    (httpx2.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}), "could not respond"),
    (httpx2.Response(200, json={}), "incomplete response"),
])
def test_gemini_rejects_incomplete_or_blocked_responses(gemini_transport, response, message):
    gemini_transport(lambda req: response)
    with pytest.raises(ServiceError, match=message):
        sample_completion()


def test_request_limiter_releases_active_slot_and_caps_starts():
    limiter = RequestLimiter(per_minute=2, concurrent=1)
    with limiter.slot():
        with pytest.raises(ServiceError, match="busy"), limiter.slot():
            pass
    with limiter.slot():
        pass
    with pytest.raises(ServiceError, match="busy"), limiter.slot():
        pass


def test_request_limiter_is_shared_by_simultaneous_workers():
    limiter = RequestLimiter(per_minute=12, concurrent=3)
    arrivals = Barrier(6, timeout=5)

    def request(_):
        try:
            with limiter.slot():
                arrivals.wait()
                return True
        except ServiceError:
            arrivals.wait()
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(request, range(6))) == 3
    assert limiter.active == 0
