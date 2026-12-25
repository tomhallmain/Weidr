"""LLM question nodes: answers without a confidence (require_confidence and
the run report's warning) and "unsure" as an allowed answer (allow_unsure)."""

from __future__ import annotations

import os

import pytest

from Weidr.compare import llm_question
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_pipeline import (
    ClassifierPipeline,
    LLMQuestionCondition,
    NodeOutcome,
    OutcomeType,
    PipelineNode,
    _condition_from_dict,
)
from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context
from Weidr.compare.llm_question import LLMQuestionOutcome
from Weidr.compare.pipeline_run_report import PipelineRunReport
from extensions.llm import YesNo
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

IMAGE = os.path.abspath("/media/photo_001.jpg")
OTHER_IMAGE = os.path.abspath("/media/photo_002.jpg")


@pytest.fixture
def answers(monkeypatch):
    """(allow_unsure of each question asked, queue of outcomes to answer with)."""
    calls = []
    queue = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        calls.append(allow_unsure)
        return queue.pop(0)

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    return calls, queue


def _answer(yes, confidence=None, unsure=False):
    return LLMQuestionOutcome(YesNo(None if unsure else yes, confidence,
                                    "unsure" if unsure else ("Yes" if yes else "No"), unsure=unsure))


def _run(condition, report=None, path=IMAGE):
    hidden = []
    pipeline = ClassifierPipeline(name="p", nodes=[PipelineNode(
        name="q", condition=condition,
        on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE),
        on_no_match=NodeOutcome.accept())])
    run_pipeline_with_context(pipeline, path, ActionCallbacks(hide_callback=hidden.append), report=report)
    return hidden


def _warnings(report):
    return [m.detail for m in report.messages_by_severity("WARNING")]


class TestWithoutConfidence:
    def test_counts_as_given_and_is_warned_about_once(self, answers):
        _calls, queue = answers
        queue.extend([_answer(True), _answer(True)])
        report = PipelineRunReport()
        condition = LLMQuestionCondition(question="Cat?", min_confidence=0.8)
        assert _run(condition, report) == [IMAGE]
        assert _run(condition, report, path=OTHER_IMAGE) == [OTHER_IMAGE]
        assert _warnings(report) == [_(
            "Node {0}: the server reports no confidence for the answer, so the minimum confidence "
            "does not apply and the answer counts as given (reported once per run).").format("q")]

    def test_no_warning_without_a_minimum(self, answers):
        _calls, queue = answers
        queue.append(_answer(True))
        report = PipelineRunReport()
        assert _run(LLMQuestionCondition(question="Cat?"), report) == [IMAGE]
        assert _warnings(report) == []

    def test_required_confidence_does_not_match_without_one(self, answers):
        _calls, queue = answers
        queue.append(_answer(True))
        report = PipelineRunReport()
        condition = LLMQuestionCondition(question="Cat?", min_confidence=0.8, require_confidence=True)
        assert _run(condition, report) == []
        assert _warnings(report) == [_(
            "Node {0}: the server reports no confidence for the answer, so the answer counts as "
            "unsure and the node does not match (reported once per run).").format("q")]

    def test_required_confidence_matches_with_one(self, answers):
        _calls, queue = answers
        queue.append(_answer(True, 0.9))
        report = PipelineRunReport()
        condition = LLMQuestionCondition(question="Cat?", min_confidence=0.8, require_confidence=True)
        assert _run(condition, report) == [IMAGE]
        assert _warnings(report) == []


class TestAllowUnsure:
    def test_is_passed_to_the_question(self, answers):
        calls, queue = answers
        queue.extend([_answer(True), _answer(True)])
        _run(LLMQuestionCondition(question="Cat?", allow_unsure=True))
        _run(LLMQuestionCondition(question="Cat?"))
        assert calls == [True, False]

    @pytest.mark.parametrize("trigger_on", ["yes", "no"])
    def test_unsure_never_matches(self, answers, trigger_on):
        _calls, queue = answers
        queue.append(_answer(None, unsure=True))
        assert _run(LLMQuestionCondition(question="Cat?", trigger_on=trigger_on, allow_unsure=True)) == []

    def test_report_counts_unsure(self, answers):
        _calls, queue = answers
        queue.append(_answer(None, unsure=True))
        report = PipelineRunReport()
        _run(LLMQuestionCondition(question="Cat?", allow_unsure=True), report)
        counts = report.llm_answer_counts()[0]
        assert (counts["unsure"], counts["unclear"]) == (1, 0)


class TestSerialization:
    def test_round_trip(self):
        condition = LLMQuestionCondition(question="Cat?", require_confidence=True, allow_unsure=True)
        assert _condition_from_dict(condition.to_dict()) == condition

    def test_defaults_are_left_out(self):
        d = LLMQuestionCondition(question="Cat?").to_dict()
        assert "require_confidence" not in d and "allow_unsure" not in d

    def test_display_summary_names_the_options(self):
        summary = LLMQuestionCondition(question="Cat?", require_confidence=True,
                                       allow_unsure=True).display_summary()
        assert _("unsure allowed") in summary and _("confidence required") in summary
