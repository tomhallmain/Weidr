"""Tests for src/Weidr/compare/llm_question.py, against a scripted fake backend."""

import os

import pytest
from PIL import Image

from Weidr.compare import llm_question
from Weidr.compare.llm_question import (
    MAX_ANSWER_TOKENS,
    REASONING_MODEL_MAX_TOKENS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_WITH_UNSURE,
    ask_about_media,
    clear_llm_question_cache,
    history_scope,
    refusal_binding_scope,
    track_llm_calls,
)
from extensions.llm import LLMClient, LLMSettings, LLMUnavailable
from extensions.llm.types import BackendCapabilities, Delta, Final
from tests.unit.llm.fakes import FakeBackend, text_script
from Weidr.utils.config import config
from Weidr.utils.llm_config import DEFAULT_LLM_TASK_CONTEXT, llm_cache_signature, with_task_context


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
    assert req.messages[0].text == with_task_context(SYSTEM_PROMPT)
    user = req.messages[1]
    assert user.text == "Is it a cat?"
    assert [p.kind for p in user.media_parts] == ["image"]
    assert user.media_parts[0].source_path == image
    assert (req.max_tokens, req.temperature, req.stream) == (MAX_ANSWER_TOKENS, 0, False)


def test_dynamic_media_go_as_one_request_with_all_frames(image, use_backend, monkeypatch):
    from Weidr.utils.llm_media import MediaAttachment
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
    assert not outcome.answer.refused
    assert tracker.unanswered == 0
    assert tracker.unreadable == 1
    assert not tracker.cacheable


def test_task_context_follows_the_config(image, use_backend, monkeypatch):
    backend = use_backend(text_script("Yes"), text_script("Yes"), text_script("Yes"))
    monkeypatch.setattr(config, "llm_task_context", None, raising=False)
    ask_about_media(image, "q")
    assert backend.calls[0]["req"].messages[0].text == SYSTEM_PROMPT + "\n\n" + DEFAULT_LLM_TASK_CONTEXT

    monkeypatch.setattr(config, "llm_task_context", "  ", raising=False)
    second = ask_about_media(image, "q")
    assert not second.cached
    assert backend.calls[1]["req"].messages[0].text == SYSTEM_PROMPT

    monkeypatch.setattr(config, "llm_task_context", "Own photos.", raising=False)
    ask_about_media(image, "q")
    assert backend.calls[2]["req"].messages[0].text.endswith("\n\nOwn photos.")


def test_cache_signature_follows_the_task_context(monkeypatch):
    monkeypatch.setattr(config, "llm_task_context", None, raising=False)
    before = llm_cache_signature()
    monkeypatch.setattr(config, "llm_task_context", "Own photos.", raising=False)
    assert llm_cache_signature() != before


def test_history_scopes_tag_the_request(image, use_backend):
    backend = use_backend(text_script("Yes"), text_script("Yes"))
    with history_scope(run_id="r1", pipeline="p"):
        with history_scope(node="n1"):
            ask_about_media(image, "first?")
    ask_about_media(image, "second?")
    assert backend.calls[0]["req"].history_tags == {"run_id": "r1", "pipeline": "p", "node": "n1"}
    assert backend.calls[1]["req"].history_tags is None


def test_outcome_names_the_model(image, use_backend):
    use_backend(text_script("Yes"))
    assert ask_about_media(image, "q", model="m2").model == "m2"
    cached = ask_about_media(image, "q", model="m2")
    assert cached.cached and cached.model == "m2"


@pytest.fixture
def retries(monkeypatch):
    def set_retries(count=1, temperature=0.7, model=""):
        monkeypatch.setattr(config, "llm_refusal_retries", count, raising=False)
        monkeypatch.setattr(config, "llm_refusal_retry_temperature", temperature, raising=False)
        monkeypatch.setattr(config, "llm_refusal_retry_model", model, raising=False)
    return set_retries


def test_refusal_is_asked_again_as_a_new_request(image, use_backend, retries):
    retries(1, 0.7)
    backend = use_backend(text_script("I'm sorry, but I can't help with that."), text_script("No"))
    outcome = ask_about_media(image, "q")
    assert outcome.answer.answer is False
    assert (outcome.attempts, outcome.attempt_kinds) == (2, ("refusal", "no"))
    first, second = (c["req"] for c in backend.calls)
    assert (first.temperature, second.temperature) == (0, 0.7)
    assert [m.text for m in second.messages] == [m.text for m in first.messages]
    assert second.session_id is None


def test_retry_can_use_another_model(image, use_backend, retries):
    retries(1, model="other")
    backend = use_backend(text_script("unsure"), text_script("Yes"))
    outcome = ask_about_media(image, "q", model="m")
    assert [c["req"].model for c in backend.calls] == ["m", "other"]
    assert outcome.model == "other"


def test_retries_end_after_the_limit(image, use_backend, retries):
    retries(2)
    backend = use_backend(text_script("unsure"), text_script("unsure"), text_script("unsure"), text_script("Yes"))
    with track_llm_calls() as tracker:
        outcome = ask_about_media(image, "q")
    assert outcome.answer.answer is None and outcome.attempts == 3
    assert len(backend.calls) == 3
    assert (tracker.model_calls, tracker.unreadable) == (3, 1)


def test_answers_and_failures_are_not_asked_again(image, use_backend, retries):
    from extensions.llm import LLMResponseException

    retries(3)
    backend = use_backend(text_script("Yes"), [LLMResponseException("down")])
    assert ask_about_media(image, "q").attempts == 1
    assert ask_about_media(image, "other q").answer is None
    assert len(backend.calls) == 2


def test_retried_answer_is_cached_only_for_runs_with_retries(image, use_backend, retries):
    retries(1)
    backend = use_backend(text_script("unsure"), text_script("Yes"), text_script("No"))
    ask_about_media(image, "q")
    again = ask_about_media(image, "q")
    assert again.cached and again.attempts == 2 and len(backend.calls) == 2
    retries(0)
    assert ask_about_media(image, "q").answer.answer is False
    assert len(backend.calls) == 3


def test_refusal_is_not_read_as_no(image, use_backend):
    use_backend(text_script("No, I can't help with that."))
    outcome = ask_about_media(image, "q")
    assert outcome.answer.answer is None
    assert outcome.answer.refused
    assert outcome.answer.kind == "refusal"


@pytest.mark.parametrize("reply", ["I'm sorry, but I can't assist with this.", "unsure"])
def test_refusals_and_unclear_replies_are_asked_again(image, use_backend, reply):
    backend = use_backend(text_script(reply), text_script("Yes"))
    assert ask_about_media(image, "q").answer.answer is None
    second = ask_about_media(image, "q")
    assert not second.cached and second.answer.answer is True
    assert len(backend.calls) == 2


def test_each_question_is_one_stateless_request(image, use_backend):
    backend = use_backend(text_script("No."), text_script("Yes"))
    ask_about_media(image, "first?")
    ask_about_media(image, "second?")
    for call in backend.calls:
        req = call["req"]
        assert [m.role for m in req.messages] == ["system", "user"]
        assert req.session_id is None
    assert "first?" not in backend.calls[1]["req"].messages[1].text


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


# -- "unsure" as an allowed answer ----------------------------------------------------

def test_allow_unsure_names_the_three_words_in_the_system_prompt(image, use_backend):
    backend = use_backend(text_script("unsure"))
    outcome = ask_about_media(image, "Is it a cat?", allow_unsure=True)
    assert outcome.answer.kind == "unsure"
    req = backend.calls[0]["req"]
    assert req.messages[0].text == with_task_context(SYSTEM_PROMPT_WITH_UNSURE)
    assert req.messages[1].text == "Is it a cat?"


def test_unsure_is_final_cached_and_not_unreadable(image, use_backend, retries):
    retries(2, model="other")
    backend = use_backend(text_script("unsure"), text_script("Yes"))
    with track_llm_calls() as tracker:
        first = ask_about_media(image, "q", allow_unsure=True)
        second = ask_about_media(image, "q", allow_unsure=True)
    assert first.answer.kind == "unsure" and first.attempts == 1
    assert second.cached and second.answer.kind == "unsure"
    assert len(backend.calls) == 1
    assert (tracker.unreadable, tracker.unanswered) == (0, 0)


def test_unreadable_replies_are_still_asked_again_with_unsure_allowed(image, use_backend, retries):
    retries(1)
    backend = use_backend(text_script("I'm sorry, but I can't help with that."), text_script("unsure"))
    outcome = ask_about_media(image, "q", allow_unsure=True)
    assert outcome.attempt_kinds == ("refusal", "unsure")
    assert len(backend.calls) == 2


def test_questions_with_and_without_unsure_share_no_cache_entry(image, use_backend):
    backend = use_backend(text_script("Yes"), text_script("No"))
    assert ask_about_media(image, "q", allow_unsure=True).answer.answer is True
    without = ask_about_media(image, "q")
    assert not without.cached and without.answer.answer is False
    assert len(backend.calls) == 2


# -- Fallback model bound to a file after a refusal ------------------------------------

REFUSAL = "I'm sorry, but I can't help with that."


def _models(backend):
    return [c["req"].model for c in backend.calls]


def _temperatures(backend):
    return [c["req"].temperature for c in backend.calls]


def test_refusal_binds_the_file_to_the_fallback(image, use_backend, retries):
    retries(1, model="fallback")
    backend = use_backend(text_script(REFUSAL), text_script("Yes"), text_script("No"), text_script("Yes"))
    with refusal_binding_scope():
        first = ask_about_media(image, "q1")
        second = ask_about_media(image, "q2")
        third = ask_about_media(image, "q3")
    assert first.answer.answer is True and not first.bound
    assert second.bound and third.bound
    assert second.model == third.model == "fallback"
    assert _models(backend) == ["m", "fallback", "fallback", "fallback"]
    assert _temperatures(backend) == [0, 0.7, 0, 0]


def test_unclear_reply_does_not_bind(image, use_backend, retries):
    retries(1, model="fallback")
    backend = use_backend(text_script("maybe"), text_script("Yes"), text_script("No"))
    with refusal_binding_scope():
        ask_about_media(image, "q1")
        assert not ask_about_media(image, "q2").bound
    assert _models(backend) == ["m", "fallback", "m"]


def test_no_binding_outside_a_scope_or_without_a_fallback(image, use_backend, retries):
    retries(1, model="fallback")
    backend = use_backend(text_script(REFUSAL), text_script("Yes"), text_script("No"))
    ask_about_media(image, "q1")
    ask_about_media(image, "q2")
    assert _models(backend) == ["m", "fallback", "m"]

    clear_llm_question_cache()
    retries(1)
    backend = use_backend(text_script(REFUSAL), text_script("Yes"), text_script("No"))
    with refusal_binding_scope():
        ask_about_media(image, "q1")
        ask_about_media(image, "q2")
    assert _models(backend) == ["m", "m", "m"]


def test_binding_is_per_file_and_keeps_a_named_model(image, tmp_path, use_backend, retries):
    other_image = str(tmp_path / "dog.png")
    Image.new("RGB", (8, 8), "white").save(other_image)
    retries(1, model="fallback")
    backend = use_backend(text_script(REFUSAL), text_script("Yes"), text_script("No"), text_script("No"))
    with refusal_binding_scope():
        ask_about_media(image, "q1")
        ask_about_media(other_image, "q2")
        ask_about_media(image, "q3", model="named")
    assert _models(backend) == ["m", "fallback", "m", "named"]


def test_binding_ends_with_the_scope(image, use_backend, retries):
    retries(1, model="fallback")
    backend = use_backend(text_script(REFUSAL), text_script("Yes"), text_script("No"))
    with refusal_binding_scope():
        ask_about_media(image, "q1")
    ask_about_media(image, "q2")
    assert _models(backend) == ["m", "fallback", "m"]


def test_bound_question_finds_the_fallback_answer_in_the_cache(image, use_backend, retries):
    retries(1, model="fallback")
    backend = use_backend(text_script(REFUSAL), text_script("Yes"))
    with refusal_binding_scope():
        ask_about_media(image, "q1")
        again = ask_about_media(image, "q1")
    assert again.cached and again.bound and again.answer.answer is True
    assert len(backend.calls) == 2


def test_cached_fallback_answer_binds_in_a_later_scope(image, use_backend, retries):
    retries(1, model="fallback")
    backend = use_backend(text_script(REFUSAL), text_script("Yes"), text_script("No"))
    with refusal_binding_scope():
        ask_about_media(image, "q1")
    with refusal_binding_scope():
        assert ask_about_media(image, "q1").cached
        assert ask_about_media(image, "q2").bound
    assert _models(backend) == ["m", "fallback", "fallback"]


def test_pipeline_run_binds_and_reports_it(image, use_backend, retries):
    from Weidr.compare.action_callbacks import ActionCallbacks
    from Weidr.compare.classifier_pipeline import ClassifierPipeline, LLMQuestionCondition, NodeOutcome, PipelineNode
    from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context
    from Weidr.compare.pipeline_run_report import PipelineRunReport

    retries(1, model="fallback")
    backend = use_backend(text_script(REFUSAL), text_script("Yes"), text_script("No"))
    nodes = [PipelineNode(name=n, condition=LLMQuestionCondition(question=n),
                          on_match=NodeOutcome.continue_(), on_no_match=NodeOutcome.continue_())
             for n in ("q1", "q2")]
    report = PipelineRunReport()
    run_pipeline_with_context(ClassifierPipeline(name="p", nodes=nodes), image, ActionCallbacks(),
                              report=report)
    assert _models(backend) == ["m", "fallback", "fallback"]
    counts = {c["node"]: c for c in report.llm_answer_counts()}
    assert (counts["q1"]["bound"], counts["q2"]["bound"]) == (0, 1)


# -- Fallback model on a server of its own ---------------------------------------------

MAIN_URL = "http://127.0.0.1:9001/v1"
RETRY_URL = "http://127.0.0.1:11434"


@pytest.fixture
def two_servers(monkeypatch, retries):
    """Route the classifier and the refusal retry server to two FakeBackends;
    returns a function taking the scripts of each."""
    from Weidr.utils.llm_config import PURPOSE_CLASSIFIER, PURPOSE_REFUSAL_RETRY

    clear_llm_question_cache()
    retries(1, model="local")
    monkeypatch.setattr(config, "llm_refusal_retry_backend", "ollama", raising=False)
    monkeypatch.setattr(config, "llm_refusal_retry_base_url", "", raising=False)

    def install(main_scripts, retry_scripts):
        main = FakeBackend(*main_scripts)
        retry = FakeBackend(*retry_scripts)
        clients = {
            PURPOSE_CLASSIFIER: LLMClient(
                LLMSettings(base_url=MAIN_URL, model="m", state_key="classifier"), main),
            PURPOSE_REFUSAL_RETRY: LLMClient(
                LLMSettings(backend="ollama", model="local", state_key="refusal_retry"), retry),
        }
        monkeypatch.setattr(llm_question, "get_llm_client", lambda purpose: clients[purpose])
        return main, retry

    yield install
    clear_llm_question_cache()


def test_retry_goes_to_the_retry_server(image, two_servers):
    main, retry = two_servers([text_script(REFUSAL)], [text_script("Yes")])
    outcome = ask_about_media(image, "q")
    assert outcome.answer.answer is True
    assert outcome.attempt_kinds == ("refusal", "yes")
    assert _models(main) == ["m"]
    assert _models(retry) == ["local"]
    assert _temperatures(retry) == [0.7]


def test_answer_on_the_first_server_does_not_reach_the_retry_server(image, two_servers):
    main, retry = two_servers([text_script("No")], [])
    assert ask_about_media(image, "q").answer.answer is False
    assert len(main.calls) == 1 and not retry.calls


def test_refusal_binds_the_file_to_the_retry_server(image, two_servers):
    main, retry = two_servers([text_script(REFUSAL)], [text_script("Yes"), text_script("No")])
    with refusal_binding_scope():
        ask_about_media(image, "q1")
        second = ask_about_media(image, "q2")
        again = ask_about_media(image, "q1")
    assert second.bound and second.answer.answer is False
    assert again.cached and again.bound and again.answer.answer is True
    assert len(main.calls) == 1
    assert _temperatures(retry) == [0.7, 0]


def test_unavailable_retry_server_leaves_the_first_reply(image, two_servers, monkeypatch):
    from Weidr.utils.llm_config import PURPOSE_CLASSIFIER

    main, _retry = two_servers([text_script(REFUSAL)], [])
    main_client = llm_question.get_llm_client(PURPOSE_CLASSIFIER)

    def get_client(purpose):
        if purpose == PURPOSE_CLASSIFIER:
            return main_client
        raise LLMUnavailable("retry server misconfigured")

    monkeypatch.setattr(llm_question, "get_llm_client", get_client)
    with track_llm_calls() as tracker:
        outcome = ask_about_media(image, "q")
    assert outcome.answer.refused and outcome.attempts == 1
    assert tracker.unreadable == 1
    assert len(main.calls) == 1
