"""Tests for MediaChatWindow against a scripted fake backend."""

import threading

import pytest
from PIL import Image
from PySide6.QtWidgets import QWidget

from extensions.llm import LLMClient, LLMResponseException, LLMSettings, LLMUnavailable
from extensions.llm.types import Delta, Final
from tests.unit.llm.fakes import FakeBackend, text_script
from Weidr.ui.image.media_chat_window_qt import MediaChatWindow, provider_label, server_address
from Weidr.utils.media_chat import ROLE_ASSISTANT, ROLE_NOTICE, ROLE_USER
from Weidr.utils.translations import _


class _AppActions:
    def __init__(self, active):
        self.active = active
        self.toasts = []

    def get_active_media_filepath(self):
        return self.active

    def toast(self, message):
        self.toasts.append(message)


@pytest.fixture
def images(tmp_path):
    paths = []
    for name, color in (("a.png", "red"), ("b.png", "blue")):
        path = tmp_path / name
        Image.new("RGB", (8, 8), color).save(path)
        paths.append(str(path))
    return paths


@pytest.fixture
def make_window(qtbot, images):
    # qtbot.addWidget keeps only a weak reference; a parent collected by
    # Python takes its child chat window with it.
    parents = []

    def make(*scripts, on_event=None, model="m", models=None, software=None):
        backend = FakeBackend(*scripts, on_event=on_event, models=models)
        if software is not None:
            backend.server_software = lambda *, timeout: software
        client = LLMClient(LLMSettings(model=model, state_key="chat"), backend)
        parent = QWidget()
        parents.append(parent)
        qtbot.addWidget(parent)
        actions = _AppActions(images[0])
        window = MediaChatWindow(parent, actions, images[0], client_factory=lambda: client)
        qtbot.addWidget(window)
        return window, backend, actions

    yield make
    for window in list(MediaChatWindow._windows.values()):
        window.close()
    MediaChatWindow._windows.clear()


def _send(qtbot, window, text):
    window._input.setPlainText(text)
    window.send()
    qtbot.waitUntil(lambda: not window._busy, timeout=5000)


def test_send_streams_and_records_the_answer(qtbot, make_window, images):
    window, backend, _actions = make_window(text_script("Hel", "lo"))
    chunks = []
    window._bridge.chunk.connect(lambda generation, accumulated: chunks.append(accumulated))
    _send(qtbot, window, "What is this?")
    assert chunks and chunks[-1] == "Hello"
    assert [(t.role, t.text) for t in window.session.turns] == [
        (ROLE_USER, "What is this?"), (ROLE_ASSISTANT, "Hello")]
    assert window.session.turns[0].media_path == images[0]
    req = backend.calls[0]["req"]
    assert req.session_id == window.session.session_id
    assert len(req.messages[1].media_parts) == 1
    assert window._input.toPlainText() == ""


def test_media_and_thinking_are_not_sent_again(qtbot, make_window):
    window, backend, _actions = make_window(
        [Delta(reasoning="pondering"), Delta(text="A cat."), Final("stop")],
        text_script("Red."),
    )
    _send(qtbot, window, "What is this?")
    assert window._thinking_view.toPlainText() == "pondering"
    _send(qtbot, window, "What colour?")
    messages = backend.calls[1]["req"].messages
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2].text == "A cat."
    assert messages[3].media_parts == []


def test_pinned_media_stays_when_the_window_moves_on(qtbot, make_window, images):
    window, _backend, actions = make_window(text_script("1"), text_script("2"))
    _send(qtbot, window, "q1")
    actions.active = images[1]
    _send(qtbot, window, "q2")
    users = [t for t in window.session.turns if t.role == ROLE_USER]
    assert [t.media_path for t in users] == [images[0], images[0]]


def test_follow_reads_the_active_media_when_sending(qtbot, make_window, images):
    window, backend, actions = make_window(text_script("1"), text_script("2"))
    window._follow_cb.setChecked(True)
    _send(qtbot, window, "q1")
    actions.active = images[1]
    _send(qtbot, window, "q2")
    users = [t for t in window.session.turns if t.role == ROLE_USER]
    assert [t.media_path for t in users] == images
    assert _("New media: {0}").format("b.png") in [
        t.text for t in window.session.turns if t.role == ROLE_NOTICE]
    assert len(backend.calls[1]["req"].messages[3].media_parts) == 1


def test_stop_keeps_the_partial_answer(qtbot, make_window):
    started = threading.Event()
    holder = {}

    def on_event():
        # Second event: wait until the window cancels.
        holder["count"] = holder.get("count", 0) + 1
        if holder["count"] == 2:
            started.set()
            holder["backend"].calls[-1]["cancel"].wait(5)

    window, backend, _actions = make_window(
        [Delta(text="Hel"), Delta(text="lo"), Final("stop")], on_event=on_event)
    holder["backend"] = backend
    window._input.setPlainText("q")
    window.send()
    assert started.wait(5)
    window.stop()
    qtbot.waitUntil(lambda: not window._busy, timeout=5000)
    answer = window.session.turns[-1]
    assert answer.role == ROLE_ASSISTANT and answer.cancelled
    assert answer.text == "Hel"
    assert _("[cancelled]") in window._history.toPlainText()


def test_closing_cancels_the_request(qtbot, make_window):
    started = threading.Event()
    holder = {}

    def on_event():
        started.set()
        holder["backend"].calls[-1]["cancel"].wait(5)

    window, backend, _actions = make_window(text_script("x"), on_event=on_event)
    holder["backend"] = backend
    window._input.setPlainText("q")
    window.send()
    assert started.wait(5)
    window.close()
    assert backend.calls[0]["cancel"].is_cancelled
    assert window.has_closed


def test_failure_is_shown_in_the_history_and_the_question_kept(qtbot, make_window):
    window, _backend, _actions = make_window([LLMResponseException("server down")])
    _send(qtbot, window, "What is this?")
    assert [t.role for t in window.session.turns] == [ROLE_NOTICE]
    assert window.session.turns[0].text == _("The request failed: {0}").format("server down")
    assert window._input.toPlainText() == "What is this?"


def test_audio_cannot_be_sent(qtbot, make_window, tmp_path, monkeypatch):
    from Weidr.utils.config import config

    monkeypatch.setattr(config, "enable_audio", True, raising=False)
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    window, _backend, _actions = make_window(text_script("x"))
    window.pin_media(str(audio))
    assert not window._send_btn.isEnabled()
    assert window._status.text() == _("Chatting about audio is not available.")


def test_moved_pinned_file_offers_the_current_media(qtbot, make_window, images, tmp_path):
    window, _backend, actions = make_window(text_script("x"))
    window.pin_media(str(tmp_path / "gone.png"))
    assert not window._send_btn.isEnabled()
    assert not window._use_current_btn.isHidden()
    window.use_current_media()
    assert window._send_btn.isEnabled()
    assert window._use_current_btn.isHidden()


def test_one_window_per_app_window(qtbot, images):
    parent = QWidget()
    qtbot.addWidget(parent)
    actions = _AppActions(images[0])
    try:
        first = MediaChatWindow.open_for(parent, actions, images[0])
        qtbot.addWidget(first)
        again = MediaChatWindow.open_for(parent, actions, images[1])
        assert again is first
        assert first._pinned_path == images[1]
        MediaChatWindow.close_for(parent)
        assert first.has_closed
    finally:
        MediaChatWindow._windows.clear()


def test_copy_conversation_as_markdown(qtbot, make_window):
    from PySide6.QtGui import QGuiApplication

    window, _backend, actions = make_window(
        [Delta(reasoning="pondering"), Delta(text="A cat."), Final("stop")])
    assert not window._copy_all_btn.isEnabled()
    _send(qtbot, window, "What is this?")
    assert window._copy_all_btn.isEnabled()
    window.copy_conversation()
    copied = QGuiApplication.clipboard().text()
    assert copied.startswith("## " + _("You"))
    assert "A cat." in copied and "pondering" not in copied
    window._include_thinking_cb.setChecked(True)
    window.copy_conversation()
    assert "> pondering" in QGuiApplication.clipboard().text()
    assert actions.toasts[-1] == _("Copied the conversation")


FAKE_PROVIDER = "fake (127.0.0.1:8080)"


def test_header_names_the_provider_and_model(make_window):
    window, _backend, _actions = make_window(text_script("hi"))
    assert window._llm_label.text() == _("Provider: {0} · Model: {1}").format(FAKE_PROVIDER, "m")
    assert window._llm_label.toolTip() == "http://127.0.0.1:8080/v1"


def test_header_names_the_detected_server_software(qtbot, make_window):
    window, _backend, _actions = make_window(text_script("hi"), software="vLLM")
    qtbot.waitUntil(lambda: "vLLM" in window._llm_label.text(), timeout=5000)
    assert window._llm_label.text() == _("Provider: {0} · Model: {1}").format("vLLM (127.0.0.1:8080)", "m")


def test_header_shows_the_model_the_server_picked(qtbot, make_window):
    window, _backend, _actions = make_window(text_script("hi"), model="", models=["vision-1"])
    assert window._llm_label.text() == _("Provider: {0} · Model: {1}").format(FAKE_PROVIDER, _("server default"))
    _send(qtbot, window, "What is this?")
    assert window._llm_label.text() == _("Provider: {0} · Model: {1}").format(FAKE_PROVIDER, "vision-1")


def test_header_says_when_the_llm_is_unavailable(qtbot, images):
    parent = QWidget()
    qtbot.addWidget(parent)

    def factory():
        raise LLMUnavailable(_("The LLM is switched off in the configuration"))

    window = MediaChatWindow(parent, _AppActions(images[0]), images[0], client_factory=factory)
    qtbot.addWidget(window)
    try:
        assert window._llm_label.text() == _("LLM unavailable: {0}").format(
            _("The LLM is switched off in the configuration"))
    finally:
        window.close()


def test_provider_label_names_known_backends():
    assert provider_label("ollama") == "Ollama"
    assert provider_label("openai_compatible") == _("OpenAI-compatible server")
    assert provider_label("other") == "other"


def test_server_address_drops_credentials():
    assert server_address("http://user:pw@10.0.0.5:8000/v1") == "10.0.0.5:8000"
    assert server_address("https://api.anthropic.com/v1") == "api.anthropic.com"
