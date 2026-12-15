"""Tests for LLMQuestionCondition: model, serialization, validation, and its
evaluation by the pipeline runner."""

import pytest

from compare import llm_question
from compare.classifier_actions_manager import ClassifierActionsManager
from compare.classifier_pipeline import (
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
from compare.action_callbacks import ActionCallbacks
from compare.classifier_pipeline_runner import (
    LLMQuestionUnanswered,
    _evaluate_condition,
    run_pipeline_with_context,
)
from compare.llm_question import LLMQuestionOutcome
from compare.pipeline_run_report import PipelineRunReport
from extensions.llm import YesNo
from utils.config import config
from utils.constants import ClassifierActionType
from utils.translations import _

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

    def fake_ask(media_path, question, model, cancel, use_cache):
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
    assert (c.trigger_on, c.min_confidence, c.model) == ("yes", None, "")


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
