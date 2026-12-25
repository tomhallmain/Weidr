"""Tests for src/Weidr/utils/llm_media_query.py, the functions behind the MCP LLM
tools."""

import pytest
from PIL import Image

from Weidr.compare import llm_question
from Weidr.compare.llm_question import LLMQuestionOutcome
from extensions.llm import LLMClient, LLMSettings, LLMUnavailable, YesNo
from extensions.llm.types import Delta, Final
from tests.unit.llm.fakes import FakeBackend, text_script
from Weidr.utils import llm_config
from Weidr.utils.llm_media_query import ask_free_text, ask_yes_no


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "cat.png"
    Image.new("RGB", (8, 8), "gray").save(path)
    return str(path)


@pytest.fixture
def answers(monkeypatch):
    calls = []
    queue = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        calls.append((media_path, question, model, use_cache))
        return queue.pop(0)

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    return calls, queue


@pytest.fixture
def chat_backend(monkeypatch):
    def install(*scripts):
        backend = FakeBackend(*scripts)
        client = LLMClient(LLMSettings(model="m", state_key="chat"), backend)
        monkeypatch.setattr(llm_config, "get_llm_client", lambda purpose: client)
        return backend

    return install


# -- Yes/no ----------------------------------------------------------------------

def test_yes_answer(image, answers):
    calls, queue = answers
    queue.append(LLMQuestionOutcome(YesNo(True, 0.9, "Yes"), seconds=1.234))
    result = ask_yes_no(image, "  A cat? ", model=" m ", use_cache=False)
    assert (result["answer"], result["unclear"], result["confidence"], result["raw"]) == ("yes", False, 0.9, "Yes")
    assert (result["seconds"], result["error"], result["cached"]) == (1.23, None, False)
    assert calls == [(image, "A cat?", "m", False)]


def test_unclear_and_unanswered(image, answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(YesNo(None, None, "Maybe")))
    result = ask_yes_no(image, "q")
    assert (result["answer"], result["unclear"], result["raw"]) == (None, True, "Maybe")
    queue.append(LLMQuestionOutcome(None, "down"))
    result = ask_yes_no(image, "q")
    assert (result["answer"], result["unclear"], result["error"]) == (None, False, "down")


def test_refusal_is_unclear_and_refused(image, answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(YesNo(None, None, "I can't help with that.", refused=True)))
    result = ask_yes_no(image, "q")
    assert (result["answer"], result["unclear"], result["refused"]) == (None, True, True)


@pytest.mark.parametrize("path, question", [("/no/such/file.png", "q"), (None, "q"), ("IMAGE", "  ")])
def test_wrong_input_raises(image, answers, path, question):
    with pytest.raises(ValueError):
        ask_yes_no(image if path == "IMAGE" else path, question)
    assert answers[0] == []


# -- Free text --------------------------------------------------------------------

def test_prompt_goes_with_the_image(image, chat_backend):
    backend = chat_backend(text_script("A gray ", "square."))
    result = ask_free_text(image, "Describe it", model="other")
    assert (result["text"], result["sent_as"], result["frame_count"], result["error"]) == (
        "A gray square.", "image", 0, None)
    assert "reasoning" not in result
    req = backend.calls[0]["req"]
    assert req.model == "other" and backend.calls[0]["model"] == "other"
    user = req.messages[-1]
    assert user.text == "Describe it"
    assert [p.kind for p in user.media_parts] == ["image"]


def test_metadata_goes_before_the_prompt(image, chat_backend):
    backend = chat_backend(text_script("ok"))
    ask_free_text(image, "Describe it", include_metadata=True, include_reasoning=True)
    text = backend.calls[0]["req"].messages[-1].text
    assert "cat.png" in text and text.endswith("Describe it")


def test_reasoning_is_returned_on_request(image, chat_backend):
    chat_backend([Delta(reasoning="looking"), Delta(text="A square."), Final("stop")])
    result = ask_free_text(image, "Describe it", include_reasoning=True)
    assert result["text"] == "A square."
    assert result["reasoning"] == "looking"


def test_llm_failure_is_reported(image, monkeypatch):
    def unavailable(purpose):
        raise LLMUnavailable("switched off")

    monkeypatch.setattr(llm_config, "get_llm_client", unavailable)
    result = ask_free_text(image, "Describe it")
    assert result["text"] is None
    assert result["error"] == "switched off"


def test_empty_prompt_raises(image):
    with pytest.raises(ValueError):
        ask_free_text(image, " ")
