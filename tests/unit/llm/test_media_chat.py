"""Tests for Weidr.utils.media_chat: turns, media binding and message building."""

from types import SimpleNamespace

import pytest
from PIL import Image

from extensions.llm import BackendCapabilities, ContentPart, LLMUnavailable
from Weidr.utils.media_chat import (
    ROLE_NOTICE,
    SYSTEM_PROMPT,
    MediaChatSession,
    conversation_markdown,
)
from Weidr.utils.llm_media import MediaAttachment, media_attachment
from Weidr.utils.translations import _


class _Attacher:
    def __init__(self):
        self.calls = []

    def __call__(self, path):
        self.calls.append(path)
        return MediaAttachment([ContentPart.of_image(b"x", "image/png", source_path=path)])


def test_media_goes_only_with_the_first_turn_about_it():
    session = MediaChatSession()
    attach = _Attacher()
    session.add_user_turn("What is this?", "/m/a.png")
    session.add_assistant_turn("A cat.")
    session.add_user_turn("What colour?", "/m/a.png")
    messages = session.build_messages(attach)
    assert messages[0].text == SYSTEM_PROMPT
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert len(messages[1].media_parts) == 1
    assert messages[3].media_parts == []
    session.build_messages(attach)
    assert attach.calls == ["/m/a.png"]


def test_changed_media_is_announced_but_not_sent_as_text():
    session = MediaChatSession()
    session.add_user_turn("q1", "/m/a.png")
    session.add_assistant_turn("a1")
    session.add_user_turn("q2", "/m/b.png")
    notices = [t for t in session.turns if t.role == ROLE_NOTICE]
    assert [n.text for n in notices] == [_("New media: {0}").format("b.png")]
    messages = session.build_messages(_Attacher())
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert len(messages[3].media_parts) == 1


def test_thinking_is_not_sent_back():
    session = MediaChatSession()
    session.add_user_turn("q", "/m/a.png")
    turn = session.add_assistant_turn("<think>pondering</think>The answer.", reasoning="pondering")
    assert turn.text == "The answer."
    assert session.build_messages(_Attacher())[2].text == "The answer."


def test_context_text_goes_before_the_question():
    session = MediaChatSession()
    session.add_user_turn("q", "/m/a.png", context_text="File name: a.png")
    assert session.build_messages(_Attacher())[1].text == "File name: a.png\n\nq"


def test_failed_turn_is_withdrawn_with_its_notice():
    session = MediaChatSession()
    session.add_user_turn("q1", "/m/a.png")
    session.add_assistant_turn("a1")
    session.add_user_turn("q2", "/m/b.png")
    session.attachment_for("/m/b.png", _Attacher())
    turn = session.withdraw_last_user_turn()
    assert turn.text == "q2"
    assert [t.role for t in session.turns] == ["user", "assistant"]
    assert "/m/b.png" not in session._attachments


def test_clear_starts_a_new_server_session():
    session = MediaChatSession()
    session.add_user_turn("q", "/m/a.png")
    first_id = session.session_id
    session.clear()
    assert session.turns == [] and session.session_id != first_id


def _client(remote=False, as_jpeg=False, **caps):
    return SimpleNamespace(
        settings=SimpleNamespace(image_max_dim=256, is_remote=remote, send_images_as_jpeg=as_jpeg),
        backend=SimpleNamespace(capabilities=BackendCapabilities(**caps)),
    )


def test_image_is_attached_as_one_image(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8), "red").save(path)
    attachment = media_attachment(str(path), _client(vision=True))
    assert [p.kind for p in attachment.parts] == ["image"]
    assert attachment.parts[0].source_path == str(path)
    assert (attachment.frame_count, attachment.as_video) == (0, False)


def _png_with_text_chunk(path):
    from PIL import PngImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "secret prompt")
    Image.new("RGB", (8, 8), "red").save(path, pnginfo=info)


def test_local_server_gets_the_image_file_unchanged(tmp_path):
    path = tmp_path / "a.png"
    _png_with_text_chunk(path)
    attachment = media_attachment(str(path), _client(vision=True))
    assert b"secret prompt" in attachment.parts[0].data


def test_remote_server_gets_no_embedded_metadata(tmp_path):
    path = tmp_path / "a.png"
    _png_with_text_chunk(path)
    attachment = media_attachment(str(path), _client(remote=True, vision=True))
    assert b"secret prompt" not in attachment.parts[0].data


def test_jpeg_option_strips_metadata_for_a_local_server(tmp_path):
    path = tmp_path / "a.png"
    _png_with_text_chunk(path)
    attachment = media_attachment(str(path), _client(as_jpeg=True, vision=True))
    assert attachment.parts[0].mime_type == "image/jpeg"
    assert b"secret prompt" not in attachment.parts[0].data


def test_audio_is_refused(tmp_path, monkeypatch):
    from Weidr.utils.config import config

    monkeypatch.setattr(config, "enable_audio", True, raising=False)
    path = tmp_path / "a.mp3"
    path.write_bytes(b"x")
    with pytest.raises(LLMUnavailable, match=_("The LLM cannot read audio files")):
        media_attachment(str(path), _client(vision=True))


def test_unreadable_media_is_reported(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"nope")
    with pytest.raises(LLMUnavailable):
        media_attachment(str(path), _client(vision=True))


def _conversation():
    session = MediaChatSession()
    session.add_user_turn("What is this?", "/m/a.png")
    session.add_assistant_turn("A **cat**.", reasoning="Fur.\n\nWhiskers.")
    session.add_user_turn("And this?", "/m/b.png")
    session.add_assistant_turn("A do", cancelled=True)
    session.add_notice(_("The request failed: {0}").format("down"), error=True)
    return session


def test_conversation_as_markdown():
    expected = "\n\n".join([
        "## " + _("You"),
        "*" + _("Media: {0}").format("a.png") + "*",
        "What is this?",
        "## " + _("Assistant"),
        "A **cat**.",
        "## " + _("You"),
        "*" + _("Media: {0}").format("b.png") + "*",
        "And this?",
        "## " + _("Assistant"),
        "A do",
        "*" + _("[cancelled]") + "*",
        "*" + _("The request failed: {0}").format("down") + "*",
    ]) + "\n"
    assert conversation_markdown(_conversation()) == expected


def test_conversation_with_thinking_quotes_the_reasoning():
    text = conversation_markdown(_conversation(), include_reasoning=True)
    quote = "> **" + _("Thinking") + "**\n>\n> Fur.\n>\n> Whiskers."
    assert "## " + _("Assistant") + "\n\n" + quote + "\n\nA **cat**." in text


def test_same_media_is_named_once():
    session = MediaChatSession()
    session.add_user_turn("q1", "/m/a.png")
    session.add_assistant_turn("a1")
    session.add_user_turn("q2", "/m/a.png")
    assert conversation_markdown(session).count(_("Media: {0}").format("a.png")) == 1


def test_empty_conversation_is_empty():
    assert conversation_markdown(MediaChatSession()) == ""
