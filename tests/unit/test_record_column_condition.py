"""Conditions on the file's row in a file list: RecordColumnCondition and
{column} placeholders in LLM questions. Covers the operators, when_missing,
the score, the reached file's row, the prevalidation cache rule, validation,
serialization and the row data sources of list runs."""

from __future__ import annotations

import os

import pytest

from Weidr.compare import llm_question
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.classifier_pipeline import (
    ClassifierPipeline,
    ClassifierPipelines,
    CompositeCondition,
    GroupCondition,
    LLMQuestionCondition,
    NodeOutcome,
    OutcomeType,
    PipelineNode,
    PrevalidationPipeline,
    RecordColumnCondition,
    _condition_from_dict,
)
from Weidr.compare.classifier_pipeline_conditions import (
    PLACEHOLDER_MAX_CHARS,
    fill_question,
    parse_question_template,
)
from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context
from Weidr.compare.llm_question import LLMQuestionOutcome
from Weidr.compare.pipeline_file_list_run import FileListSnapshot
from Weidr.compare.pipeline_run_report import PipelineRunReport
from Weidr.compare.record_values import evaluate_record_column, parse_number, track_record_use
from extensions.llm import YesNo
from Weidr.files.file_list_source import FileList, path_key
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

IMAGE = os.path.abspath("/media/photo_001.jpg")


def _node(name, condition, on_match=None, on_no_match=None):
    return PipelineNode(
        name=name,
        condition=condition,
        on_match=on_match or NodeOutcome.continue_(),
        on_no_match=on_no_match or NodeOutcome.accept(),
    )


def _hide():
    return NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE)


def _matches(record, **kwargs):
    return evaluate_record_column(RecordColumnCondition(column="label", **kwargs), record)[0]


def _hiding_pipeline(condition, cls=ClassifierPipeline, **kwargs):
    """HIDE when *condition* matches, no action otherwise."""
    return cls(name="p", nodes=[_node("n1", condition, on_match=_hide(),
                                      on_no_match=NodeOutcome.accept())], **kwargs)


def _run(pipeline, record=None, path=IMAGE, report=None):
    hidden = []
    lookup = (lambda p: record) if record is not None else None
    kwargs = {"record_lookup": lookup} if lookup is not None else {}
    outcome = run_pipeline_with_context(
        pipeline, path, ActionCallbacks(hide_callback=hidden.append), report=report, **kwargs)
    return outcome, hidden


# -- Operators (S-1, S-2) ---------------------------------------------------------

class TestOperators:
    @pytest.mark.parametrize("operator, value, cell, expected", [
        ("equals", "gore", " Gore ", True),
        ("equals", "gore", "gory", False),
        ("not_equals", "gore", "GORE", False),
        ("not_equals", "gore", "cat", True),
        ("one_of", ["cat", " Dog "], "dog", True),
        ("one_of", ["cat", "dog"], "bird", False),
        ("contains", "OR", "gore", True),
        ("contains", "x", "gore", False),
        ("matches", r"^g.re$", "GORE", True),
        ("matches", r"^\d+$", "12a", False),
        ("empty", "", "  ", True),
        ("empty", "", "x", False),
        ("not_empty", "", "x", True),
        ("not_empty", "", "", False),
    ])
    def test_text_operators_ignore_case_by_default(self, operator, value, cell, expected):
        assert _matches({"label": cell}, operator=operator, value=value) is expected

    @pytest.mark.parametrize("operator, value, cell, expected", [
        ("equals", "gore", "Gore", False),
        ("not_equals", "gore", "Gore", True),
        ("one_of", ["cat"], "Cat", False),
        ("contains", "OR", "gore", False),
        ("matches", r"^g", "Gore", False),
    ])
    def test_case_sensitive(self, operator, value, cell, expected):
        assert _matches({"label": cell}, operator=operator, value=value, case_sensitive=True) is expected

    @pytest.mark.parametrize("operator, value, cell, expected", [
        ("less", "0.5", "0,4", True),
        ("less", "0,5", "0.5", False),
        ("less_equal", "0.5", " 0.5 ", True),
        ("greater", "10", "10.5", True),
        ("greater", "10", "9", False),
        ("greater_equal", "-1", "-1", True),
    ])
    def test_number_operators_read_dot_and_comma(self, operator, value, cell, expected):
        matched, score, problem = evaluate_record_column(
            RecordColumnCondition(column="label", operator=operator, value=value), {"label": cell})
        assert matched is expected and problem is None
        assert score == parse_number(cell)

    def test_a_cell_that_is_not_a_number_does_not_match(self):
        matched, score, problem = evaluate_record_column(
            RecordColumnCondition(column="label", operator="less", value="1"), {"label": "n/a"})
        assert (matched, score, problem) == (False, "n/a", "not_a_number")

    def test_parse_number(self):
        assert parse_number("1,5") == 1.5
        assert parse_number(" 2.25 ") == 2.25
        assert parse_number("1.000,5") is None
        assert parse_number("") is None
        assert parse_number("nan") is None

    def test_one_of_takes_a_single_value_as_a_list(self):
        assert RecordColumnCondition(column="c", operator="one_of", value="x").value == ["x"]


# -- when_missing, score, reached file (S-1, S-3, S-5) ---------------------------------

class TestRunner:
    @pytest.mark.parametrize("when_missing, hides, ends", [
        ("no_match", False, False),
        ("match", True, False),
        ("end", False, True),
    ])
    @pytest.mark.parametrize("record", [None, {"other": "x"}])
    def test_when_missing_for_missing_record_and_column(self, when_missing, hides, ends, record):
        condition = RecordColumnCondition(column="label", value="x", when_missing=when_missing)
        outcome, hidden = _run(_hiding_pipeline(condition), record)
        assert (hidden == [IMAGE]) is hides
        assert outcome.unanswered is ends and outcome.record_missing is ends

    def test_end_is_recorded_as_a_missing_value_not_as_an_unanswered_question(self):
        condition = RecordColumnCondition(column="label", value="x", when_missing="end")
        report = PipelineRunReport()
        _run(_hiding_pipeline(condition, record_node_verdicts=True), None, report=report)
        record = report.decisions()[0]
        assert record["record_missing"] and "unanswered" not in record

    @pytest.mark.parametrize("operator, value, cell, score", [
        ("greater", "0,5", "0,75", 0.75),
        ("equals", "gore", " gore ", "gore"),
    ])
    def test_score_in_the_decision_record(self, operator, value, cell, score):
        condition = RecordColumnCondition(column="label", operator=operator, value=value)
        report = PipelineRunReport()
        _run(_hiding_pipeline(condition, record_node_verdicts=True), {"label": cell}, report=report)
        assert report.decisions()[0]["node_verdicts"]["n1"]["score"] == score

    def test_not_a_number_is_reported_once_per_run_and_node(self):
        condition = RecordColumnCondition(column="label", operator="less", value="1")
        pipeline = _hiding_pipeline(condition)
        report = PipelineRunReport()
        for _i in range(3):
            _run(pipeline, {"label": "n/a"}, report=report)
        assert len(report.messages_by_severity("WARNING")) == 1

    def test_works_inside_group_and_composite(self):
        inner = RecordColumnCondition(column="label", value="cat")
        group = GroupCondition("OR", [_node("c1", inner)])
        _outcome, hidden = _run(_hiding_pipeline(group), {"label": "cat"})
        assert hidden == [IMAGE]
        composite = CompositeCondition(operator="NOT", sub_conditions=[inner])
        _outcome, hidden = _run(_hiding_pipeline(composite), {"label": "cat"})
        assert hidden == []

    def test_lookup_uses_the_reached_file(self, tmp_path, monkeypatch):
        """With preferred_target_category another file of the stem group is
        evaluated; the row is still the reached file's."""
        from Weidr.files.related_image import clear_base_stem_dir_cache, clear_generate_gate_cache
        from Weidr.utils.config import config

        base = "seed12345678901234"
        monkeypatch.setattr("Weidr.compare.classifier_pipeline_runner.extract_filename_base_stem",
                            lambda p: base)
        monkeypatch.setattr(config, "directories_to_search_for_related_images", [])
        clear_base_stem_dir_cache()
        clear_generate_gate_cache()
        seed, preferred = tmp_path / f"{base}.png", tmp_path / f"{base}_coherent.png"
        for f in (seed, preferred):
            f.write_bytes(b"x")
        rows = {path_key(str(seed)): {"label": "reached"}, path_key(str(preferred)): {"label": "evaluated"}}
        looked_up = []

        def lookup(path):
            looked_up.append(path)
            return rows.get(path_key(path))

        pipeline = ClassifierPipeline(
            name="p", category_map={"Coherent": "_coherent", "Inco": "_inco"},
            preferred_target_category="Coherent",
            nodes=[_node("n1", RecordColumnCondition(column="label", value="reached"),
                         on_match=_hide(), on_no_match=NodeOutcome.accept())],
        )
        hidden = []
        outcome = run_pipeline_with_context(
            pipeline, str(seed), ActionCallbacks(hide_callback=hidden.append),
            base_directory=str(tmp_path), processed_stems=set(), record_lookup=lookup)
        clear_base_stem_dir_cache()
        clear_generate_gate_cache()
        assert looked_up == [str(seed)]
        assert outcome.context.record == {"label": "reached"}
        assert outcome.context.evaluated_path == str(preferred)


# -- Validation and serialization (S-7, S-9) -----------------------------------------

class TestValidationAndSerialization:
    def test_round_trip(self):
        for condition in (
            RecordColumnCondition(column="label", operator="one_of", value=["a", "b"],
                                  case_sensitive=True, when_missing="end"),
            RecordColumnCondition(column="score", operator="less_equal", value="0,5"),
            LLMQuestionCondition(question='Label "{label}"?', when_missing="match"),
        ):
            assert _condition_from_dict(condition.to_dict()) == condition

    def test_when_missing_is_left_out_of_a_question_at_its_default(self):
        assert "when_missing" not in LLMQuestionCondition(question="q").to_dict()

    def test_unknown_when_missing_falls_back(self):
        assert RecordColumnCondition(column="c", when_missing="??").when_missing == "no_match"

    # Messages are lambdas so they are translated when the test runs, not at collection.
    @pytest.mark.parametrize("condition, message", [
        (RecordColumnCondition(column="", value="x"),
         lambda: _("Node {0}: the column condition names no column.").format("n1")),
        (RecordColumnCondition(column="c", value=" "),
         lambda: _("Node {0}: the column condition has no value.").format("n1")),
        (RecordColumnCondition(column="c", operator="one_of", value=[]),
         lambda: _("Node {0}: the column condition has no value.").format("n1")),
        (RecordColumnCondition(column="c", operator="greater", value="many"),
         lambda: _("Node {0}: {1} is not a number.").format("n1", "many")),
        (RecordColumnCondition(column="c", operator="bogus", value="x"),
         lambda: _("Node {0}: unknown column operator {1}.").format("n1", "bogus")),
    ], ids=["no_column", "blank_value", "empty_list", "not_a_number", "unknown_operator"])
    def test_validation_messages(self, condition, message):
        assert message() in _hiding_pipeline(condition).validate()

    def test_invalid_regex_is_reported(self):
        errors = _hiding_pipeline(RecordColumnCondition(column="c", operator="matches", value="(")).validate()
        assert any(e.startswith(_("Node {0}: invalid regular expression: {1}").format("n1", "")) for e in errors)

    def test_presence_operators_need_no_value(self):
        valid = _hiding_pipeline(RecordColumnCondition(column="c", value="x")).validate()
        assert _hiding_pipeline(RecordColumnCondition(column="c", operator="empty")).validate() == valid

    @pytest.mark.parametrize("question", ["Is it {label?", "Is it label}?", "Is it {}?", "{a{b}"])
    def test_bad_placeholders_are_reported(self, question):
        errors = _hiding_pipeline(LLMQuestionCondition(question=question)).validate()
        assert any(e.startswith(_("Node {0}: LLM question: {1}").format("n1", "")) for e in errors)

    def test_record_columns_lists_conditions_and_placeholders(self):
        pipeline = ClassifierPipeline(name="p", nodes=[
            _node("n1", RecordColumnCondition(column="label", value="x")),
            _node("n2", GroupCondition("OR", [_node("c", LLMQuestionCondition(question="{a} {label} {{b}}"))])),
        ])
        assert pipeline.record_columns() == ["label", "a"]

    def test_display_summary(self):
        condition = RecordColumnCondition(column="label", value="gore")
        assert condition.display_summary() == _("Column") + "(label = gore)"


# -- Placeholders (S-10) ------------------------------------------------------------

@pytest.fixture
def answers(monkeypatch):
    calls = []
    queue = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        calls.append((media_path, question))
        return queue.pop(0)

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    return calls, queue


def _yes():
    return LLMQuestionOutcome(YesNo(True, None, "Yes"))


class TestPlaceholders:
    def test_parse_and_fill(self):
        assert parse_question_template("a {x} {{b}}") == [("a ", None), (None, "x"), (" {b}", None)]
        assert fill_question('Is "{x}" right? {{y}}', {"x": " cat\nand dog "}.get) == \
            'Is "cat and dog" right? {y}'

    def test_values_are_cut(self):
        filled = fill_question("{x}", {"x": "y" * (PLACEHOLDER_MAX_CHARS + 50)}.get)
        assert len(filled) == PLACEHOLDER_MAX_CHARS

    @pytest.mark.parametrize("record", [{"x": "  "}, {"other": "v"}])
    def test_missing_or_empty_value_fills_nothing(self, record):
        assert fill_question("{x}", record.get) is None

    def test_question_is_asked_with_the_rows_values(self, answers):
        calls, queue = answers
        queue.extend([_yes(), _yes()])
        pipeline = _hiding_pipeline(LLMQuestionCondition(question='Labeled "{label}". Agree?'))
        _run(pipeline, {"label": "cat"}, path="/m/a.png")
        _run(pipeline, {"label": "dog"}, path="/m/a.png")
        # The answer cache keys on the question text, so these are separate entries.
        assert [q for _p, q in calls] == ['Labeled "cat". Agree?', 'Labeled "dog". Agree?']

    @pytest.mark.parametrize("when_missing, hides, ends", [
        ("no_match", False, False), ("match", True, False), ("end", False, True),
    ])
    def test_missing_value_asks_nothing(self, answers, when_missing, hides, ends):
        calls, _queue = answers
        pipeline = _hiding_pipeline(LLMQuestionCondition(question="{label}?", when_missing=when_missing))
        outcome, hidden = _run(pipeline, {"label": ""})
        assert calls == []
        assert (hidden == [IMAGE]) is hides and outcome.record_missing is ends

    def test_dump_carries_the_filled_question(self, answers):
        _calls, queue = answers
        queue.append(_yes())
        report = PipelineRunReport()
        pipeline = _hiding_pipeline(LLMQuestionCondition(question="{label}?"), record_node_verdicts=True)
        _run(pipeline, {"label": "cat"}, report=report)
        assert report.decisions()[0]["llm"][0]["question"] == "cat?"

    def test_question_without_placeholders_reads_no_row(self, answers):
        _calls, queue = answers
        queue.append(_yes())
        with track_record_use() as tracker:
            _run(_hiding_pipeline(LLMQuestionCondition(question="Cat?")), {"label": "x"})
        assert not tracker.used


# -- Prevalidation (S-4, S-6) -----------------------------------------------------------

class TestPrevalidation:
    @pytest.fixture(autouse=True)
    def _initialized(self, monkeypatch):
        monkeypatch.setattr(ClassifierActionsManager, "_prevalidations_initialized", True)

    @pytest.fixture
    def media(self, tmp_path):
        path = tmp_path / "a.jpg"
        path.write_bytes(b"x")
        return str(path)

    def _prevalidate(self, media, list_path=None, record=None):
        kwargs = {"get_list_path_func": lambda: list_path}
        if record is not None:
            kwargs["get_record_func"] = lambda p: record
        return ClassifierActionsManager.prevalidate_media(
            media, lambda: os.path.dirname(media), ActionCallbacks(hide_callback=lambda p: None), **kwargs)

    def test_same_file_in_two_lists_and_without_a_list(self, monkeypatch, media):
        pipeline = _hiding_pipeline(RecordColumnCondition(column="label", value="gore"),
                                    cls=PrevalidationPipeline)
        monkeypatch.setattr(ClassifierPipelines, "get_prevalidation_pipelines",
                            staticmethod(lambda: [pipeline]))
        a, b = os.path.abspath("/lists/a.csv"), os.path.abspath("/lists/b.csv")
        assert self._prevalidate(media, a, {"label": "gore"}) is ClassifierActionType.HIDE
        assert self._prevalidate(media, b, {"label": "cat"}) is None
        assert self._prevalidate(media) is None
        assert self._prevalidate(media, a, {"label": "gore"}) is ClassifierActionType.HIDE
        assert ClassifierActionsManager.list_prevalidated_cache == {}
        assert media not in ClassifierActionsManager.prevalidated_cache

    def test_placeholder_result_is_not_cached(self, monkeypatch, media, answers):
        _calls, queue = answers
        queue.append(_yes())
        pipeline = _hiding_pipeline(LLMQuestionCondition(question="{label}?"), cls=PrevalidationPipeline)
        monkeypatch.setattr(ClassifierPipelines, "get_prevalidation_pipelines",
                            staticmethod(lambda: [pipeline]))
        list_path = os.path.abspath("/lists/a.csv")
        assert self._prevalidate(media, list_path, {"label": "cat"}) is ClassifierActionType.HIDE
        assert ClassifierActionsManager.list_prevalidated_cache == {}


# -- List run data source (S-4, S-7) -------------------------------------------------------

class TestListSnapshot:
    def test_snapshot_keeps_rows_and_columns(self):
        file_list = FileList(list_path="/lists/l.csv", path_column="file", columns=["file", "label"],
                             paths=["/d/a.png"], records={path_key("/d/a.png"): {"file": "/d/a.png", "label": "x"}})
        snapshot = FileListSnapshot.of(file_list)
        assert snapshot.columns == ("file", "label")
        assert snapshot.record_for("/d/a.png")["label"] == "x"
        assert snapshot.record_for("/d/b.png") is None

    def test_missing_columns_are_warned_at_section_start(self):
        from Weidr.compare.classifier_pipeline_batch import _warn_missing_columns

        pipeline = _hiding_pipeline(RecordColumnCondition(column="label", value="x"))
        snapshot = FileListSnapshot(list_path="/lists/l.json", paths=("/d/a.png",))
        report = PipelineRunReport()
        _warn_missing_columns(pipeline, snapshot, report)
        assert len(report.messages_by_severity("WARNING")) == 1
        report = PipelineRunReport()
        _warn_missing_columns(pipeline, FileListSnapshot(list_path="/l.csv", paths=(), columns=("label",)), report)
        assert report.messages_by_severity("WARNING") == []
