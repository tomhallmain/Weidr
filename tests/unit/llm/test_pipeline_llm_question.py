"""Tests for LLMQuestionCondition: model, serialization, validation, and its
evaluation by the pipeline runner."""

import pytest

from Weidr.compare import llm_question
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.classifier_pipeline import (
    ClassifierPipeline,
    ClassifierPipelines,
    CompositeCondition,
    FilenameContainsCondition,
    GroupCondition,
    LLMQuestionCondition,
    NodeOutcome,
    OutcomeType,
    PipelineNode,
    PrevalidationPipeline,
    _condition_from_dict,
)
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_pipeline_runner import (
    LLMQuestionUnanswered,
    _evaluate_condition,
    run_pipeline_with_context,
)
from Weidr.compare.llm_question import LLMQuestionOutcome
from Weidr.compare.pipeline_run_report import PipelineRunReport, PipelineRunStats
from extensions.llm import YesNo
from Weidr.utils.config import config
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

IMAGE = "/media/photo_001.jpg"


def _node(name, condition, on_match=None, on_no_match=None):
    return PipelineNode(
        name=name,
        condition=condition,
        on_match=on_match or NodeOutcome.continue_(),
        on_no_match=on_no_match or NodeOutcome.accept(),
    )


def _execute(action_type):
    return NodeOutcome(OutcomeType.EXECUTE, action_type=action_type)


@pytest.fixture
def answers(monkeypatch):
    calls = []
    queue = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        calls.append((media_path, question, model))
        return queue.pop(0)

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    return calls, queue


def _yes(confidence=None):
    return LLMQuestionOutcome(YesNo(True, confidence, "Yes"))


def _no():
    return LLMQuestionOutcome(YesNo(False, None, "No"))


def _evaluate(condition):
    return _evaluate_condition(condition, IMAGE, {}, {}, None, node_name="n1")


# -- Model ----------------------------------------------------------------------

def test_normalization_and_round_trip():
    c = LLMQuestionCondition(question="  Cat? ", trigger_on="NO", min_confidence="2", model=" m ")
    assert (c.question, c.trigger_on, c.min_confidence, c.model) == ("Cat?", "no", 1.0, "m")
    restored = _condition_from_dict(c.to_dict())
    assert restored == c


def test_defaults_from_sparse_dict():
    c = _condition_from_dict({"condition_type": "llm_question", "question": "q"})
    assert (c.trigger_on, c.min_confidence, c.model, c.on_refusal) == ("yes", None, "", "no_match")


def test_on_refusal_round_trips_and_is_left_out_at_its_default():
    assert "on_refusal" not in LLMQuestionCondition(question="q").to_dict()
    c = LLMQuestionCondition(question="q", on_refusal="end")
    assert _condition_from_dict(c.to_dict()) == c
    assert LLMQuestionCondition(question="q", on_refusal="bogus").on_refusal == "no_match"


def test_empty_question_fails_validation():
    empty = ClassifierPipeline(name="p", nodes=[_node("n1", LLMQuestionCondition())]).validate()
    asked = ClassifierPipeline(name="p", nodes=[_node("n1", LLMQuestionCondition(question="q"))]).validate()
    assert set(empty) - set(asked) == {_("Node {0}: LLM question is empty.").format("n1")}


def test_uses_llm_question_finds_nested_conditions():
    plain = FilenameContainsCondition(["x"])
    assert not ClassifierPipeline(name="p", nodes=[_node("n1", plain)]).uses_llm_question()
    nested = CompositeCondition("AND", [plain, LLMQuestionCondition(question="q")])
    assert ClassifierPipeline(name="p", nodes=[_node("n1", nested)]).uses_llm_question()
    group = GroupCondition("OR", [_node("c1", LLMQuestionCondition(question="q"))])
    assert ClassifierPipeline(name="p", nodes=[_node("n1", group)]).uses_llm_question()


def test_signature_follows_llm_config_for_prevalidation_pipelines(monkeypatch):
    pipeline = PrevalidationPipeline(name="pv", nodes=[_node("n1", LLMQuestionCondition(question="q"))])
    monkeypatch.setattr(ClassifierActionsManager, "prevalidations", [])
    monkeypatch.setattr(ClassifierActionsManager, "classifier_actions", [])
    monkeypatch.setattr(ClassifierPipelines, "get_prevalidation_pipelines", staticmethod(lambda: [pipeline]))
    before = ClassifierActionsManager._compute_prevalidation_signature()
    monkeypatch.setattr(config, "llm_model_name", "another-model", raising=False)
    assert ClassifierActionsManager._compute_prevalidation_signature() != before


# -- Evaluation -----------------------------------------------------------------

def test_matches_expected_answer_with_confidence_as_score(answers):
    calls, queue = answers
    queue.extend([_yes(0.9), _no()])
    condition = LLMQuestionCondition(question="Cat?", model="m")
    assert _evaluate(condition) == (True, 0.9)
    assert _evaluate(condition) == (False, None)
    assert calls[0] == (IMAGE, "Cat?", "m")


def test_trigger_on_no_and_min_confidence(answers):
    _calls, queue = answers
    queue.extend([_no(), _yes(0.5)])
    assert _evaluate(LLMQuestionCondition(question="q", trigger_on="no"))[0]
    assert not _evaluate(LLMQuestionCondition(question="q", min_confidence=0.8))[0]


def test_unclear_answer_does_not_match(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(YesNo(None, None, "Hard to say")))
    assert _evaluate(LLMQuestionCondition(question="q")) == (False, None)


def _refusal():
    return LLMQuestionOutcome(YesNo(None, None, "I can't help with that.", refused=True))


@pytest.mark.parametrize("on_refusal, expected", [("no_match", (False, None)), ("match", (True, None))])
def test_refusal_follows_on_refusal(answers, on_refusal, expected):
    _calls, queue = answers
    queue.append(_refusal())
    assert _evaluate(LLMQuestionCondition(question="q", on_refusal=on_refusal)) == expected


def test_refusal_can_end_the_file(answers):
    _calls, queue = answers
    queue.append(_refusal())
    hidden = []
    pipeline = ClassifierPipeline(name="p", nodes=[
        _node("n1", LLMQuestionCondition(question="q", on_refusal="end"),
              on_match=NodeOutcome.accept(),
              on_no_match=_execute(ClassifierActionType.HIDE)),
    ])
    outcome = run_pipeline_with_context(pipeline, IMAGE, ActionCallbacks(hide_callback=hidden.append))
    assert outcome.action is None and outcome.unanswered
    assert hidden == []


def test_report_counts_answers_and_the_record_carries_them(answers):
    _calls, queue = answers
    queue.extend([
        LLMQuestionOutcome(YesNo(True, None, "<think>hm</think>Yes"), model="m"),
        LLMQuestionOutcome(YesNo(None, None, "I can't help with that.", refused=True), model="m",
                           cached=False),
    ])
    pipeline = ClassifierPipeline(name="p", record_node_verdicts=True, nodes=[
        _node("n1", LLMQuestionCondition(question="q")),
        _node("n2", LLMQuestionCondition(question="r"), on_match=NodeOutcome.accept()),
    ])
    report = PipelineRunReport()
    run_pipeline_with_context(pipeline, IMAGE, ActionCallbacks(), report=report)

    counts = {c["node"]: c for c in report.llm_answer_counts()}
    assert (counts["n1"]["yes"], counts["n2"]["refusal"], counts["n2"]["model"]) == (1, 1, "m")
    assert report.llm_refusal_count() == 1
    llm = report.decisions()[0]["llm"]
    assert [(a["node"], a["kind"], a["attempts"]) for a in llm] == [("n1", "yes", 1), ("n2", "refusal", 1)]
    assert llm[0]["reply"] == "Yes"
    assert report.take_llm_answers(IMAGE) == []
    assert _("LLM answers:") in report.format_completion_report(PipelineRunStats(pipeline_name="p"))


def test_report_counts_retries(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(YesNo(True, None, "Yes"), model="m", attempts=2,
                                    attempt_kinds=("refusal", "yes")))
    pipeline = ClassifierPipeline(name="p", record_node_verdicts=True, nodes=[
        _node("n1", LLMQuestionCondition(question="q"), on_match=NodeOutcome.accept()),
    ])
    report = PipelineRunReport()
    run_pipeline_with_context(pipeline, IMAGE, ActionCallbacks(), report=report)
    counts = report.llm_answer_counts()[0]
    assert (counts["yes"], counts["retried"], counts["retry_answered"]) == (1, 1, 1)
    entry = report.decisions()[0]["llm"][0]
    assert (entry["attempts"], entry["attempt_kinds"]) == (2, ["refusal", "yes"])


def test_refusal_that_ends_the_file_is_recorded(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(YesNo(None, None, "I can't help with that.", refused=True), model="m"))
    pipeline = ClassifierPipeline(name="p", record_node_verdicts=True, nodes=[
        _node("n1", LLMQuestionCondition(question="q", on_refusal="end")),
    ])
    report = PipelineRunReport()
    run_pipeline_with_context(pipeline, IMAGE, ActionCallbacks(), report=report)
    record = report.decisions()[0]
    assert record["unanswered"] and record["action"] is None
    assert record["llm"][0]["kind"] == "refusal"


def test_unanswered_file_leaves_no_pending_answers(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(None, "server down"))
    pipeline = ClassifierPipeline(name="p", nodes=[_node("n1", LLMQuestionCondition(question="q"))])
    report = PipelineRunReport()
    run_pipeline_with_context(pipeline, IMAGE, ActionCallbacks(), report=report)
    assert report.llm_answer_counts()[0]["unanswered"] == 1
    assert report.take_llm_answers(IMAGE) == []


def test_no_answer_raises(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(None, "server down"))
    with pytest.raises(LLMQuestionUnanswered, match="server down"):
        _evaluate(LLMQuestionCondition(question="q"))


def test_no_answer_never_takes_the_no_match_branch(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(None, "server down"))
    hidden = []
    pipeline = ClassifierPipeline(name="p", nodes=[
        _node("n1", LLMQuestionCondition(question="q"),
              on_match=NodeOutcome.accept(),
              on_no_match=_execute(ClassifierActionType.HIDE)),
    ])
    report = PipelineRunReport()
    outcome = run_pipeline_with_context(
        pipeline, IMAGE, ActionCallbacks(hide_callback=hidden.append), report=report)
    assert outcome.action is None and outcome.unanswered
    assert hidden == []
    assert len(report.messages_by_severity("WARNING")) == 1


def test_no_answer_inside_a_group_ends_the_file(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(None, "server down"))
    hidden = []
    group = GroupCondition("OR", [_node("c1", LLMQuestionCondition(question="q"))])
    pipeline = ClassifierPipeline(name="p", nodes=[
        _node("n1", group, on_match=NodeOutcome.accept(),
              on_no_match=_execute(ClassifierActionType.HIDE)),
    ])
    outcome = run_pipeline_with_context(pipeline, IMAGE, ActionCallbacks(hide_callback=hidden.append))
    assert outcome.unanswered and hidden == []


def test_answer_runs_the_matching_branch(answers):
    _calls, queue = answers
    queue.append(_no())
    hidden = []
    pipeline = ClassifierPipeline(name="p", nodes=[
        _node("n1", LLMQuestionCondition(question="q"),
              on_match=NodeOutcome.accept(),
              on_no_match=_execute(ClassifierActionType.HIDE)),
    ])
    outcome = run_pipeline_with_context(pipeline, IMAGE, ActionCallbacks(hide_callback=hidden.append))
    assert outcome.action == ClassifierActionType.HIDE and not outcome.unanswered
    assert hidden == [IMAGE]
