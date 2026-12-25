"""{node:Name} and {score:Name} placeholders in LLM questions: the results
and scores of earlier nodes in the same evaluation."""

from __future__ import annotations

import os

import pytest

from Weidr.compare import llm_question
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_pipeline import (
    AlwaysCondition,
    ClassifierPipeline,
    GroupCondition,
    LLMQuestionCondition,
    NodeOutcome,
    OutcomeType,
    PipelineNode,
)
from Weidr.compare.classifier_pipeline_conditions import node_reference, node_reference_value
from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context
from Weidr.compare.llm_question import LLMQuestionOutcome
from Weidr.compare.pipeline_run_report import PipelineRunReport
from Weidr.compare.record_values import track_record_use
from extensions.llm import YesNo
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

IMAGE = os.path.abspath("/media/photo_001.jpg")


@pytest.fixture
def answers(monkeypatch):
    """(questions asked, queue of outcomes to answer with)."""
    calls = []
    queue = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        calls.append(question)
        return queue.pop(0)

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    return calls, queue


def _answer(yes: bool, confidence=None):
    return LLMQuestionOutcome(YesNo(yes, confidence, "Yes" if yes else "No"))


def _verdict(name, condition):
    """Records a result and goes on either way."""
    return PipelineNode(name=name, condition=condition,
                        on_match=NodeOutcome.continue_(), on_no_match=NodeOutcome.continue_())


def _hiding(name, condition):
    return PipelineNode(name=name, condition=condition,
                        on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE),
                        on_no_match=NodeOutcome.accept())


def _run(nodes, report=None, **kwargs):
    hidden = []
    pipeline = ClassifierPipeline(name="p", nodes=nodes, **kwargs)
    outcome = run_pipeline_with_context(
        pipeline, IMAGE, ActionCallbacks(hide_callback=hidden.append), report=report)
    return outcome, hidden


class TestValues:
    @pytest.mark.parametrize("placeholder, expected", [
        ("node:a", ("node", "a")),
        ("score: g/c ", ("score", "g/c")),
        ("node:", ("node", "")),
        ("label", None),
        ("Node:a", None),
    ])
    def test_node_reference(self, placeholder, expected):
        assert node_reference(placeholder) == expected

    @pytest.mark.parametrize("kind, result, score, expected", [
        ("node", True, None, "yes"),
        ("node", False, 0.2, "no"),
        ("score", True, 0.876, "0.88"),
        ("score", True, 1, "1.00"),
        ("score", True, False, "no"),
        ("score", True, "cat", "cat"),
        ("score", True, None, None),
    ])
    def test_value(self, kind, result, score, expected):
        assert node_reference_value(kind, "a", {"a": result}, {"a": score}) == expected

    def test_node_without_result_has_no_value(self):
        assert node_reference_value("node", "a", {}, {}) is None
        assert node_reference_value("score", "a", {}, {"a": 0.5}) is None


class TestRunner:
    def test_question_takes_an_earlier_answer_and_its_confidence(self, answers):
        calls, queue = answers
        queue.extend([_answer(True, 0.873), _answer(True)])
        outcome, hidden = _run([
            _verdict("q1", LLMQuestionCondition(question="Cat?")),
            _hiding("q2", LLMQuestionCondition(question="First said {node:q1} ({score:q1}). Sure?")),
        ])
        assert calls == ["Cat?", "First said yes (0.87). Sure?"]
        assert hidden == [IMAGE]

    def test_a_chain_of_questions(self, answers):
        calls, queue = answers
        queue.extend([_answer(False, 0.6), _answer(True, 0.7), _answer(True)])
        _run([
            _verdict("q1", LLMQuestionCondition(question="A?")),
            _verdict("q2", LLMQuestionCondition(question="B after {node:q1}?")),
            _hiding("q3", LLMQuestionCondition(question="C after {node:q1} {score:q1}, {node:q2} {score:q2}?")),
        ])
        assert calls == ["A?", "B after no?", "C after no 0.60, yes 0.70?"]

    def test_several_questions_on_the_same_earlier_one(self, answers):
        calls, queue = answers
        queue.extend([_answer(True, 0.5), _answer(True), _answer(True)])
        _run([
            _verdict("q1", LLMQuestionCondition(question="A?")),
            _verdict("q2", LLMQuestionCondition(question="B {score:q1}?")),
            _hiding("q3", LLMQuestionCondition(question="C {score:q1}?")),
        ])
        assert calls == ["A?", "B 0.50?", "C 0.50?"]

    @pytest.mark.parametrize("when_missing, hides, ends", [
        ("no_match", False, False), ("match", True, False), ("end", False, True),
    ])
    def test_node_skipped_by_goto_asks_nothing(self, answers, when_missing, hides, ends):
        calls, _queue = answers
        outcome, hidden = _run([
            PipelineNode(name="start", condition=AlwaysCondition(),
                         on_match=NodeOutcome(OutcomeType.GOTO, target_node="q2"),
                         on_no_match=NodeOutcome.continue_()),
            _verdict("q1", LLMQuestionCondition(question="A?")),
            _hiding("q2", LLMQuestionCondition(question="{node:q1}?", when_missing=when_missing)),
        ])
        assert calls == []
        assert (hidden == [IMAGE]) is hides
        assert outcome.record_missing is ends

    def test_node_without_score_asks_nothing(self, answers):
        calls, _queue = answers
        _outcome, hidden = _run([
            _verdict("always", AlwaysCondition()),
            _hiding("q", LLMQuestionCondition(question="{score:always}?", when_missing="match")),
        ])
        assert calls == []
        assert hidden == [IMAGE]

    def test_group_child_and_earlier_sibling(self, answers):
        calls, queue = answers
        queue.extend([_answer(True, 0.9), _answer(False, 0.8), _answer(True)])
        _run([
            _verdict("g", GroupCondition("AND", [
                PipelineNode(name="c1", condition=LLMQuestionCondition(question="A?")),
                PipelineNode(name="c2", condition=LLMQuestionCondition(question="B {node:g/c1}?")),
            ])),
            _hiding("q", LLMQuestionCondition(question="C {score:g/c1} {node:g/c2}?")),
        ])
        assert calls == ["A?", "B yes?", "C 0.90 no?"]

    def test_needs_no_list_and_reads_no_row(self, answers):
        _calls, queue = answers
        queue.extend([_answer(True), _answer(True)])
        with track_record_use() as tracker:
            _outcome, hidden = _run([
                _verdict("q1", LLMQuestionCondition(question="A?")),
                _hiding("q2", LLMQuestionCondition(question="{node:q1}?")),
            ])
        assert hidden == [IMAGE]
        assert not tracker.used

    def test_dump_carries_the_filled_question(self, answers):
        _calls, queue = answers
        queue.extend([_answer(True, 0.75), _answer(True)])
        report = PipelineRunReport()
        _run([
            _verdict("q1", LLMQuestionCondition(question="A?")),
            _hiding("q2", LLMQuestionCondition(question="{score:q1}?")),
        ], report=report, record_node_verdicts=True)
        assert [a.get("question") for a in report.decisions()[0]["llm"]] == [None, "0.75?"]


def _pipeline(*nodes):
    return ClassifierPipeline(name="p", nodes=list(nodes))


class TestValidation:
    def _errors(self, *nodes):
        return _pipeline(*nodes).validate()

    def test_record_columns_leave_out_node_placeholders(self):
        pipeline = _pipeline(_verdict("q1", LLMQuestionCondition(question="A?")),
                             _hiding("q2", LLMQuestionCondition(question="{label} {node:q1} {score:q1}")))
        assert pipeline.record_columns() == ["label"]

    def test_earlier_nodes_are_valid(self):
        valid = self._errors(_verdict("q1", LLMQuestionCondition(question="A?")),
                             _hiding("q2", LLMQuestionCondition(question="B?")))
        assert self._errors(
            _verdict("q1", LLMQuestionCondition(question="A?")),
            _hiding("q2", LLMQuestionCondition(question="{node:q1} {score:q1}?")),
        ) == valid

    @pytest.mark.parametrize("question, named", [
        ("{node:q2}?", "q2"),      # a later node
        ("{node:q1}?", "q1"),      # the node itself
        ("{score:nope}?", "nope"),
    ])
    def test_names_that_are_not_earlier_nodes(self, question, named):
        errors = self._errors(_hiding("q1", LLMQuestionCondition(question=question)),
                              _hiding("q2", LLMQuestionCondition(question="B?")))
        assert _("Node {0}: the LLM question names {1}, which is not an earlier node.").format(
            "q1", named) in errors

    def test_a_placeholder_naming_no_node(self):
        errors = self._errors(_hiding("q1", LLMQuestionCondition(question="{node:}?")))
        assert _("Node {0}: an LLM question placeholder names no node.").format("q1") in errors

    def test_children_of_earlier_groups_and_earlier_siblings(self):
        group = GroupCondition("AND", [
            PipelineNode(name="c1", condition=LLMQuestionCondition(question="A?")),
            PipelineNode(name="c2", condition=LLMQuestionCondition(question="{node:g/c1}?")),
        ])
        errors = self._errors(_verdict("g", group),
                              _hiding("q", LLMQuestionCondition(question="{score:g/c2}?")))
        assert not [e for e in errors if "LLM question" in e]

    def test_a_later_sibling_is_not_earlier(self):
        group = GroupCondition("AND", [
            PipelineNode(name="c1", condition=LLMQuestionCondition(question="{node:g/c2}?")),
            PipelineNode(name="c2", condition=LLMQuestionCondition(question="A?")),
        ])
        errors = self._errors(_verdict("g", group))
        assert _("Node {0}: the LLM question names {1}, which is not an earlier node.").format(
            "g/c1", "g/c2") in errors

    def test_braced_names_are_explained(self):
        errors = self._errors(_verdict("a{b}", LLMQuestionCondition(question="A?")),
                              _hiding("q", LLMQuestionCondition(question="{node:a}?")))
        assert _("Node {0}: the LLM question names {1}, which is not an earlier node; "
                 "a node whose name has braces can't be named.").format("q", "a") in errors

    def test_fingerprint_unchanged_without_node_placeholders(self):
        condition = LLMQuestionCondition(question="{label}?")
        assert set(condition.to_dict()) == {"condition_type", "question", "trigger_on",
                                            "min_confidence", "model"}
