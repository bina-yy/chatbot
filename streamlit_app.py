"""OpenHand AI's Streamlit Community Cloud entrypoint."""

from mimetypes import add_type
from string import punctuation
from threading import Lock
from time import monotonic

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from ai_service import MAX_SESSION_REQUESTS, SESSION_COOLDOWN, RequestLimiter, ServiceError
from gemini import DEFAULT_MODEL, IMAGE_MODELS, GeminiSettings
from knowledge import KnowledgeBase
from openhand import (
    MAX_IMAGE_MB,
    MAX_MESSAGE_CHARS,
    ROOT,
    UPLOAD_SUFFIXES,
    BackendSettings,
    Profile,
    Turn,
    conversation_text,
    jpeg_data_url,
    prepare_image,
    respond,
)
from poe import DEFAULT_DAILY_COMPLETIONS, PoeSettings
from private_download import private_download

OPERATING_SYSTEMS = ("Windows", "macOS", "Linux")
CONTROL_OPTIONS = (
    "Voice commands",
    "Facial expressions",
    "Eye tracking",
    "Head movements",
    "Mouth sounds",
    "Help me decide",
)
EXPERIENCE_LEVELS = ("Beginner", "Intermediate", "Advanced")
APPROVAL_MESSAGE = "I approved the proposed controls and requested a Talon configuration."
MARKDOWN_ESCAPES = str.maketrans({char: "\\" + char for char in punctuation})


def server_setting(name: str, default: str = "") -> str:
    try:
        return str(st.secrets[name]).strip()
    except (KeyError, StreamlitSecretNotFoundError):
        return default


def integer_setting(name: str, default: int) -> int | None:
    try:
        return int(server_setting(name, str(default)))
    except ValueError:
        return None


def backend_settings() -> BackendSettings | None:
    backend = server_setting("AI_BACKEND", "gemini").lower()
    if backend == "poe":
        return PoeSettings(
            api_key=server_setting("POE_API_KEY"),
            bot_name=server_setting("POE_BOT_NAME"),
            point_reserve=integer_setting("POE_POINT_RESERVE", 0),
            image_input=server_setting("POE_IMAGE_INPUT", "true").lower() == "true",
            daily_completions=integer_setting("POE_DAILY_COMPLETIONS", DEFAULT_DAILY_COMPLETIONS),
        )
    if backend != "gemini":
        return None
    model = server_setting("GEMINI_MODEL", DEFAULT_MODEL)
    return GeminiSettings(
        api_key=server_setting("GEMINI_API_KEY"),
        model=model,
        image_input=server_setting(
            "GEMINI_IMAGE_INPUT", str(model in IMAGE_MODELS)
        ).lower() == "true",
    )


@st.cache_resource
def reference_library() -> KnowledgeBase:
    return KnowledgeBase.load(ROOT / "knowledge_base")


@st.cache_resource
def shared_limiter() -> RequestLimiter:
    return RequestLimiter()


def plain_text(text: str) -> None:
    # Streamlit's Markdown renderer wraps text on small screens. Escape input so
    # neither model output nor visitor text can embed remote images or active links.
    escaped = text.translate(MARKDOWN_ESCAPES)
    st.markdown(escaped.replace("\n", "  \n"))


def profile_form(profile: Profile | None) -> None:
    st.header("Your preferences" if profile else "Set up your preferences", anchor=False)
    with st.form("preferences", border=True):
        left, right = st.columns(2)
        platform = left.selectbox(
            "Operating system", OPERATING_SYSTEMS,
            index=OPERATING_SYSTEMS.index(profile.operating_system) if profile else 0,
        )
        experience = right.selectbox(
            "Talon experience", EXPERIENCE_LEVELS,
            index=EXPERIENCE_LEVELS.index(profile.experience) if profile else 0,
        )
        controls = st.multiselect(
            "Preferred controls",
            CONTROL_OPTIONS,
            default=profile.control_preferences if profile else (),
            placeholder="Choose one or more, or ask for help deciding",
        )
        release = st.text_input(
            "Talon version or release channel (optional)",
            value=profile.talon_release if profile else "",
            placeholder="For example, public release",
            max_chars=100,
        )
        activities = st.text_area(
            "What would you like to do hands-free?",
            value=profile.activities if profile else "",
            placeholder="For example, scroll through articles and switch browser tabs.",
            max_chars=500,
        )
        saved = st.form_submit_button(
            "Save preferences" if profile else "Start chatting", type="primary"
        )
    if saved:
        if not activities.strip():
            st.warning("Enter an activity you want to do hands-free.")
            return
        updated = Profile(
            platform, tuple(controls) or ("Help me decide",), release.strip(), experience, activities.strip()
        )
        if updated != profile:
            st.session_state.profile = updated
            st.session_state.profile_revision += 1
        st.session_state.editing = False
        st.rerun()
    if profile and st.button("Return to conversation"):
        st.session_state.editing = False
        st.rerun()


def run_request(
    settings: BackendSettings,
    text: str,
    uploaded_image: bytes | None = None,
    proposal: str = "",
) -> None:
    state = st.session_state
    session_lock = state.request_lock
    if not session_lock.acquire(blocking=False):
        raise ServiceError("A request is already in progress. Please wait for its reply.")
    try:
        if state.request_count >= MAX_SESSION_REQUESTS:
            raise ServiceError("This session has reached its request limit.")
        if monotonic() - state.last_request < SESSION_COOLDOWN:
            raise ServiceError("Please wait a few seconds before sending another request.")
        with shared_limiter().slot():
            image = prepare_image(uploaded_image) if uploaded_image is not None else None
            state.request_count += 1
            state.last_request = monotonic()
            conversation_id, revision = state.conversation_id, state.profile_revision
            turns, profile = state.turns, state.profile
            status = "Preparing your Talon configuration…" if proposal else "Reviewing your request…"
            references = reference_library() if isinstance(settings, GeminiSettings) else None
            with st.spinner(status, show_time=True):
                reply = respond(settings, profile, turns, text, image, references, proposal)
                if (state.conversation_id, state.profile_revision) == (conversation_id, revision):
                    turns.append(Turn(text, image, reply, revision))
    finally:
        session_lock.release()


def render_turn(turn: Turn, index: int) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        plain_text(turn.text)
        if turn.image:
            st.image(jpeg_data_url(turn.image), width=360, caption="Image attached to this message")
    with st.chat_message("assistant", avatar=":material/chat_bubble:"):
        plain_text(turn.reply.text)
        if turn.reply.proposal:
            with st.container(border=True):
                st.markdown("**Proposed controls**")
                plain_text(turn.reply.proposal)
        if turn.reply.configuration:
            st.markdown("**Approved Talon configuration**")
            st.caption("Review and test these controls in Talon before relying on them.")
            st.code(turn.reply.configuration, language=None)
            private_download(
                "Download .talon file",
                "openhand-controls.talon",
                turn.reply.configuration,
                key=f"talon_{index}",
            )
        if turn.reply.sources:
            with st.expander("Talon references retrieved"):
                for source in turn.reply.sources:
                    plain_text(source)


def main() -> None:
    # Some Windows MIME databases classify WOFF2 as a generic binary download.
    add_type("font/woff2", ".woff2")
    st.set_page_config(page_title="OpenHand AI", page_icon=":material/back_hand:", layout="centered")
    st.html(ROOT / ".streamlit" / "openhand.css")
    settings = backend_settings()
    configured = settings is not None and settings.available
    image_input = settings is not None and settings.image_input
    provider = "Poe and its underlying AI providers" if isinstance(settings, PoeSettings) else "Google Gemini"
    state = st.session_state
    if "profile" not in state:
        state.profile = None
        state.profile_revision = 0
        state.editing = False
        state.turns = []
        state.conversation_id = 0
        state.request_count = 0
        state.last_request = float("-inf")
        state.request_lock = Lock()
    if "chat_submission" not in state:
        state.chat_submission = 0
        state.approval_submission = 0
    chat_key = f"chat_draft_{state.chat_submission}"
    if state.pop("reset_media_consent", False):
        state.media_consent = False
    if draft := state.pop("draft", ""):
        state[chat_key] = draft

    with st.container(key="openhand-header", gap=None):
        st.title("OpenHand AI", anchor=False)
        st.caption("Making accessibility technology more accessible.")

    if not configured:
        st.info("The app operator needs to finish configuring the AI service before chat is available.")

    if settings is not None:
        st.caption(
            "Messages, relevant profile details, recent chat and any image you approve "
            f"are shared with {provider}. Avoid personal or sensitive information."
        )

    if state.profile and not state.editing:
        with st.sidebar:
            st.header("Conversation", anchor=False)
            if st.button("New conversation", width="stretch", icon=":material/add:"):
                state.turns = []
                state.conversation_id += 1
                state.chat_submission += 1
                state.pop("draft", None)
                state.pop("notice", None)
                state.reset_media_consent = True
                st.rerun()
            private_download(
                "Download conversation",
                "openhand-conversation.txt",
                conversation_text(state.turns) if state.turns else "",
                key="conversation_download",
                stretch=True,
            )
            st.divider()
            st.header("Preferences", anchor=False)
            st.write(f"{state.profile.operating_system} · {state.profile.experience}")
            st.caption(", ".join(state.profile.control_preferences))
            if st.button("Edit preferences", width="stretch", icon=":material/tune:"):
                state.editing = True
                st.rerun()

    if state.profile is None or state.editing:
        profile_form(state.profile)
        return

    exhausted = state.request_count >= MAX_SESSION_REQUESTS
    if not state.turns:
        st.subheader("How can I help?", anchor=False)
        st.write("Describe a task you want to do hands-free or a Talon control you want to troubleshoot.")
    for index, turn in enumerate(state.turns):
        render_turn(turn, index)

    if notice := state.pop("notice", ""):
        st.warning(notice)
    if exhausted:
        st.info("This session has reached its request limit. You can still review or download this conversation.")
    elif state.turns:
        latest = state.turns[-1]
        if latest.reply.proposal and latest.profile_revision == state.profile_revision:
            if st.button(
                "Approve controls and generate .talon",
                key=f"approve_{state.conversation_id}_{len(state.turns)}_{state.approval_submission}",
                type="primary",
                disabled=not configured,
            ) and settings is not None:
                state.approval_submission += 1
                try:
                    run_request(settings, APPROVAL_MESSAGE, proposal=latest.reply.proposal)
                except ServiceError as error:
                    state.notice = str(error)
                st.rerun()

    media_consent = False
    if image_input:
        media_consent = st.checkbox(
            f"Allow the image attached to my next message to be sent to {provider}",
            key="media_consent",
            help=f"Attach one JPEG, PNG or WebP image, up to {MAX_IMAGE_MB} MB. Earlier images stay in this session.",
            disabled=exhausted or not configured,
        )
    submitted = st.chat_input(
        "Message OpenHand AI",
        key=chat_key,
        max_chars=MAX_MESSAGE_CHARS,
        accept_file=image_input,
        file_type=UPLOAD_SUFFIXES if image_input else None,
        max_upload_size=MAX_IMAGE_MB,
        disabled=exhausted or not configured,
    )
    if not submitted or settings is None:
        return
    # A completed or rejected submission gets a new widget key so stale events
    # cannot repeat a billable request after Streamlit reruns the script.
    state.chat_submission += 1
    text = (submitted.text if image_input else submitted).strip()
    files = submitted.files if image_input else []
    try:
        if not text:
            raise ServiceError("Enter a message describing what you want help with.")
        if len(text) > MAX_MESSAGE_CHARS or len(files) > 1:
            raise ServiceError("Send one image at most and keep your message under 3,000 characters.")
        if files and not media_consent:
            raise ServiceError("Check the consent box and attach your image again to send it with this message.")
        if media_consent:
            state.reset_media_consent = True
        run_request(settings, text, files[0].getvalue() if files else None)
    except ServiceError as error:
        state.notice = str(error)
        if files and media_consent:
            state.notice += " Attach the image again if you resend this message."
        state.draft = text
    st.rerun()


if __name__ == "__main__":
    main()
