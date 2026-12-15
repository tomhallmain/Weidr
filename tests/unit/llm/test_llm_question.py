"""Tests for src/compare/llm_question.py, against a scripted fake backend."""

import os

import pytest
from PIL import Image

from compare import llm_question
from compare.llm_question import (
    MAX_ANSWER_TOKENS,
    REASONING_MODEL_MAX_TOKENS,
    SYSTEM_PROMPT,
    ask_about_media,
    clear_llm_question_cache,
    track_llm_calls,
)
from extensions.llm import LLMClient, LLMSettings, LLMUnavailable
from extensions.llm.types import BackendCapabilities, Delta, Final
from tests.unit.llm.fakes import FakeBackend, text_script


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "cat.png"
    Image.new("RGB", (8, 8), "gray").save(path)
    return str(path)


@pytest.fixture
def use_backend(monkeypatch):
    """Route ask_about_media to a FakeBackend; returns a function taking the
    backend's scripts and options."""
    clear_llm_question_cache()
    holder = {}

    def install(*scripts, settings=None, **backend_kwargs):
        backend = FakeBackend(*scripts, **backend_kwargs)
        client = LLMClient(settings or LLMSettings(model="m", state_key="classifier"), backend)
        monkeypatch.setattr(llm_question, "get_llm_client", lambda purpose: client)
        holder["backend"] = backend
        return backend

    yield install
    clear_llm_question_cache()


def test_yes_answer(image, use_backend):
    backend = use_backend(text_script("Yes"))
    outcome = ask_about_media(image, "Is it a cat?")
    assert outcome.answer.answer is True
    assert not outcome.cached
    req = backend.calls[0]["req"]
    assert req.messages[0].text == SYSTEM_PROMPT
    user = req.messages[1]
    assert user.text == "Is it a cat?"
    assert [p.kind for p in user.media_parts] == ["image"]
    assert user.media_parts[0].source_path == image
    assert (req.max_tokens, req.temperature, req.stream) == (MAX_ANSWER_TOKENS, 0, False)


def test_dynamic_media_go_as_one_request_with_all_frames(image, use_backend, monkeypatch):
    from utils.llm_media import MediaAttachment
    from extensions.llm import ContentPart

    parts = [ContentPart.of_image(b"x", "image/png", source_path="/m/clip.mp4") for _i in range(3)]
    monkeypatch.setattr(llm_question, "media_attachment",
                        lambda path, client: MediaAttachment(parts, frame_count=3))
    backend = use_backend(text_script("Yes"))
    assert ask_about_media(image, "Is it a cat?").answer.answer is True
    assert len(backend.calls) == 1
    assert backend.calls[0]["req"].messages[1].media_parts == parts


def test_optional_request_fields_follow_capabilities(image, use_backend):
    caps = BackendCapabilities(vision=True, reasoning_effort=True, logprobs=True)
    backend = use_backend(text_script("No"), capabilities=caps)
    ask_about_media(image, "q")
    req = backend.calls[0]["req"]
    assert req.reasoning_effort == "none"
    assert req.top_logprobs == 5

    backend = use_backend(text_script("No"), capabilities=BackendCapabilities(vision=True))
    clear_llm_question_cache()
    ask_about_media(image, "q")
    req = backend.calls[0]["req"]
    assert req.reasoning_effort is None and req.top_logprobs is None


def test_reasoning_model_gets_room_to_think(image, use_backend):
    backend = use_backend(text_script("yes"))
    ask_about_media(image, "q", model="qwen3:8b")
    assert backend.calls[0]["req"].max_tokens == REASONING_MODEL_MAX_TOKENS
    assert backend.calls[0]["model"] == "qwen3:8b"


def test_reasoning_is_ignored_when_reading_the_answer(image, use_backend):
    use_backend([Delta(reasoning="Maybe yes"), Delta(text="No."), Final("stop")])
    assert ask_about_media(image, "q").answer.answer is False


def test_answers_are_cached_per_file_version(image, use_backend):
    backend = use_backend(text_script("Yes"), text_script("No"))
    assert ask_about_media(image, "q").answer.answer is True
    second = ask_about_media(image, "q")
    assert second.cached and second.answer.answer is True
    assert len(backend.calls) == 1

    Image.new("RGB", (9, 9), "black").save(image)
    os.utime(image, (1, 2))
    assert ask_about_media(image, "q").answer.answer is False
    assert len(backend.calls) == 2


def test_cache_can_be_bypassed(image, use_backend):
    backend = use_backend(text_script("Yes"), text_script("Yes"))
    ask_about_media(image, "q")
    ask_about_media(image, "q", use_cache=False)
    assert len(backend.calls) == 2


def test_failure_gives_no_answer_counts_as_unanswered_and_is_not_cached(image, use_backend):
    from extensions.llm import LLMResponseException

    backend = use_backend([LLMResponseException("server down")], text_script("Yes"))
    with track_llm_calls() as tracker:
        outcome = ask_about_media(image, "q")
    assert outcome.answer is None
    assert "server down" in outcome.error
    assert tracker.unanswered == 1
    assert ask_about_media(image, "q").answer.answer is True
    assert len(backend.calls) == 2


def test_unclear_reply_is_an_answer_without_yes_or_no(image, use_backend):
    use_backend(text_script("I cannot tell."))
    with track_llm_calls() as tracker:
        outcome = ask_about_media(image, "q")
    assert outcome.answer is not None and outcome.answer.answer is None
    assert tracker.unanswered == 0


def test_llm_switched_off(image, monkeypatch):
    def off(purpose):
        raise LLMUnavailable("off")

    monkeypatch.setattr(llm_question, "get_llm_client", off)
    outcome = ask_about_media(image, "q")
    assert outcome.answer is None and outcome.error == "off"


def test_empty_question_is_not_sent(image, use_backend):
    backend = use_backend(text_script("Yes"))
    assert ask_about_media(image, "  ").answer is None
    assert backend.calls == []


def test_unreadable_media_gives_no_answer(tmp_path, use_backend):
    path = tmp_path / "broken.png"
    path.write_bytes(b"nope")
    backend = use_backend(text_script("Yes"))
    outcome = ask_about_media(str(path), "q")
    assert outcome.answer is None
    assert backend.calls == []
