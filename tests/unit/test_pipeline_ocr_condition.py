"""OcrTextCondition: model, criteria, dynamic media, failed recognition,
availability, and the shared recognition results. Surya itself is stubbed."""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import pytest

import extensions.surya_ocr_client as surya_client
import Weidr.image.ocr_results as ocr_results
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_pipeline import (
    ClassifierPipeline,
    CompositeCondition,
    FilenameContainsCondition,
    GroupCondition,
    NodeOutcome,
    OcrTextCondition,
    OutcomeType,
    PipelineNode,
    PrevalidationPipeline,
    _condition_from_dict,
)
from Weidr.compare.classifier_pipeline_batch import PipelineValidationError, run_pipeline_over_directories
from Weidr.compare.classifier_pipeline_runner import (
    OCRFailed,
    _evaluate_condition,
    run_pipeline_with_context,
    run_single_node,
)
from Weidr.compare.dynamic_media_sampling import FrameSampling
from Weidr.compare.llm_question import track_llm_calls
from Weidr.compare.pipeline_run_report import PipelineRunReport
from Weidr.image.image_ops import ImageOps
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

IMAGE = "/media/photo_001.jpg"
VIDEO = "/vid/a.mp4"
HALF = FrameSampling(sample_ratio=0.2, positive_ratio=0.5)  # 2 of 4 frames must match


def _result(text="", confidence=0.9):
    lines = text.splitlines()
    return SimpleNamespace(text=text, text_lines=lines, line_count=len(lines), has_text=bool(lines),
                           avg_confidence=confidence if lines else None)


@pytest.fixture
def ocr(monkeypatch):
    """ocr.texts[path] is a result or an exception; ocr.calls the paths recognized."""
    state = SimpleNamespace(texts={}, calls=[])

    def run_ocr(path):
        state.calls.append(path)
        outcome = state.texts.get(path, _result())
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(ImageOps, "run_ocr", staticmethod(run_ocr))
    return state


@pytest.fixture
def frames(monkeypatch):
    import Weidr.utils.media_utils as media_utils
    from Weidr.image.frame_cache import FrameCache
    monkeypatch.setattr(media_utils, "is_classifier_dynamic_media_path", lambda p: p.startswith("/vid/"))
    paths = [f"{VIDEO}#{i}" for i in range(4)]
    monkeypatch.setattr(FrameCache, "stream_frame_samples", lambda *_a, **_kw: (len(paths), iter(paths)))
    return paths


def _evaluate(condition, path=IMAGE, sampling=None):
    return _evaluate_condition(condition, path, {}, {}, None, node_name="ocr", sampling=sampling)


def _pipeline(condition, cls=ClassifierPipeline, on_no_match=None):
    pipeline = cls(name="Ocr", is_active=True)
    pipeline.nodes = [PipelineNode(
        name="ocr", condition=condition,
        on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE),
        on_no_match=on_no_match or NodeOutcome.accept(),
    )]
    return pipeline


class TestModel:
    def test_round_trip(self):
        condition = OcrTextCondition(min_characters=5, min_lines=2, min_confidence=0.6,
                                     patterns=["Rechnung"], max_distance=1, case_sensitive=True)
        assert _condition_from_dict(condition.to_dict()) == condition

    def test_missing_fields_get_defaults(self):
        assert _condition_from_dict({"condition_type": "ocr_text"}) == OcrTextCondition()

    def test_values_are_normalized(self):
        condition = OcrTextCondition(min_characters=0, min_lines="x", min_confidence=3,
                                     patterns=[" a ", "", "  "])
        assert (condition.min_characters, condition.min_lines) == (1, 1)
        assert condition.min_confidence == 1.0
        assert condition.patterns == ["a"]


class TestCriteria:
    @pytest.mark.parametrize("kwargs, text, matched", [
        ({}, "Hi", True),
        ({}, "", False),
        ({"min_characters": 4}, "a b c", False),
        ({"min_characters": 3}, "a b c", True),
        ({"min_lines": 2}, "one", False),
        ({"min_lines": 2}, "one\ntwo", True),
        ({"patterns": ["rechnung", "quittung"]}, "Ihre RECHNUNG", True),
        ({"patterns": ["rechnung"]}, "Lieferschein", False),
        ({"patterns": ["rechnung"], "case_sensitive": True, "max_distance": 0}, "Rechnung", False),
        ({"patterns": ["good morning"]}, "Good\nMorning", True),
        ({"patterns": ["abc"], "min_characters": 10}, "abc", False),
    ])
    def test_text(self, ocr, kwargs, text, matched):
        ocr.texts[IMAGE] = _result(text)
        assert _evaluate(OcrTextCondition(**kwargs))[0] is matched

    @pytest.mark.parametrize("confidence, matched", [(0.7, True), (0.69, False), (None, False)])
    def test_min_confidence(self, ocr, confidence, matched):
        ocr.texts[IMAGE] = _result("Hi", confidence)
        assert _evaluate(OcrTextCondition(min_confidence=0.7))[0] is matched

    def test_missing_confidence_is_no_obstacle_without_a_minimum(self, ocr):
        ocr.texts[IMAGE] = _result("Hi", None)
        assert _evaluate(OcrTextCondition())[0]

    def test_score_is_the_character_count(self, ocr):
        ocr.texts[IMAGE] = _result("a b\nc")
        assert _evaluate(OcrTextCondition(min_characters=10)) == (False, 3)

    def test_audio_is_not_recognized(self, ocr, monkeypatch):
        import Weidr.utils.media_utils as media_utils
        monkeypatch.setattr(media_utils, "is_audio_path_by_extension", lambda _p: True)
        assert _evaluate(OcrTextCondition(), "/media/a.mp3") == (False, None)
        assert ocr.calls == []


class TestCharacterDistance:
    @pytest.mark.parametrize("pattern, text, max_distance, matched", [
        ("Rechnung", "Ihre Rechnunq Nr. 5", 0, False),
        ("Rechnung", "Ihre Rechnunq Nr. 5", 1, True),
        ("Rechnung", "Ihre Rech nung", 1, True),
        ("Rechnung", "Ihre Rchnung", 1, True),
        ("Invoice", "lnv0ice total", 1, False),
        ("Invoice", "lnv0ice total", 2, True),
        ("Rechnung", "Lieferschein", 2, False),
        # At most one per three characters, whatever max_distance says.
        ("Haus", "Mais", 5, False),
        ("Haus", "Maus", 5, True),
        ("cat", "car", 5, False),
        ("cat", "a cat", 5, True),
    ])
    def test_pattern(self, ocr, pattern, text, max_distance, matched):
        ocr.texts[IMAGE] = _result(text)
        condition = OcrTextCondition(patterns=[pattern], max_distance=max_distance)
        assert _evaluate(condition)[0] is matched

    def test_errors_are_allowed_by_default(self, ocr):
        ocr.texts[IMAGE] = _result("Rechnunq")
        assert _evaluate(OcrTextCondition(patterns=["Rechnung"]))[0]

    def test_wrong_case_is_a_wrong_character(self, ocr):
        ocr.texts[IMAGE] = _result("Rechnung")
        condition = OcrTextCondition(patterns=["rechnung"], max_distance=1, case_sensitive=True)
        assert _evaluate(condition) == (True, 1 - 1 / 8)

    def test_score_shows_how_close_the_nearest_pattern_was(self, ocr):
        ocr.texts[IMAGE] = _result("Rechnunq")
        condition = OcrTextCondition(patterns=["Quittung", "Rechnung"], max_distance=0)
        assert _evaluate(condition) == (False, 1 - 1 / 8)

    def test_no_text(self, ocr):
        assert _evaluate(OcrTextCondition(patterns=["Rechnung"])) == (False, 0.0)

    def test_invalid_distance_gets_the_default(self):
        assert OcrTextCondition(max_distance="x") == OcrTextCondition()
        assert OcrTextCondition(max_distance=-1).max_distance == 0


class TestDynamicMedia:
    def test_enough_frames_with_text_match(self, ocr, frames):
        ocr.texts.update({frames[0]: _result("abc"), frames[2]: _result("abcde")})
        assert _evaluate(OcrTextCondition(), VIDEO, HALF) == (True, 5)

    def test_too_few_frames_with_text(self, ocr, frames):
        ocr.texts[frames[0]] = _result("abc")
        assert _evaluate(OcrTextCondition(), VIDEO, HALF)[0] is False

    def test_failed_frame_ends_the_evaluation(self, ocr, frames):
        ocr.texts[frames[1]] = RuntimeError("out of memory")
        with pytest.raises(OCRFailed, match="out of memory"):
            _evaluate(OcrTextCondition(), VIDEO, HALF)

    def test_failed_frame_does_not_undo_a_match(self, ocr, frames):
        ocr.texts.update({frames[0]: RuntimeError("x"), frames[1]: _result("a"), frames[2]: _result("b")})
        assert _evaluate(OcrTextCondition(), VIDEO, HALF)[0]


class TestFailure:
    @pytest.fixture(autouse=True)
    def _fails(self, ocr):
        ocr.texts[IMAGE] = RuntimeError("model missing")

    @pytest.mark.parametrize("condition", [
        OcrTextCondition(),
        CompositeCondition(operator="NOT", sub_conditions=[OcrTextCondition()]),
        GroupCondition(operator="OR", nodes=[PipelineNode(name="child", condition=OcrTextCondition())]),
    ])
    def test_ends_without_an_action(self, condition):
        hidden = []
        hide = NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE)
        report = PipelineRunReport()
        pipeline = _pipeline(condition, on_no_match=hide)
        pipeline.record_node_verdicts = True
        outcome = run_pipeline_with_context(
            pipeline, IMAGE, ActionCallbacks(hide_callback=hidden.append), report=report)
        assert outcome.action is None
        assert outcome.unanswered and outcome.ocr_failed
        assert hidden == []

    def test_is_not_cached_by_prevalidation(self):
        with track_llm_calls() as tracker:
            with pytest.raises(OCRFailed):
                _evaluate(OcrTextCondition())
        assert not tracker.cacheable

    def test_single_node_run_fires_no_action(self):
        hidden = []
        pipeline = _pipeline(OcrTextCondition(), on_no_match=NodeOutcome(
            OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE))
        with pytest.raises(OCRFailed):
            run_single_node(pipeline, pipeline.nodes[0], IMAGE, ActionCallbacks(hide_callback=hidden.append))
        assert hidden == []


class TestAvailability:
    @pytest.fixture
    def unavailable(self, monkeypatch):
        monkeypatch.setattr(ImageOps, "is_surya_ocr_available", staticmethod(lambda: False))
        monkeypatch.setattr(ocr_results, "surya_is_installed", lambda: False)
        return _("Node {0}: text can't be recognized: {1}.").format("ocr", _("Surya OCR is not installed"))

    def test_can_be_saved_with_a_warning_but_not_run(self, unavailable):
        pipeline = _pipeline(OcrTextCondition())
        assert pipeline.validate() == []
        assert pipeline.validate_warnings() == [unavailable]
        assert pipeline.run_errors() == [unavailable]

    def test_nested_condition_is_found(self, unavailable):
        condition = CompositeCondition(operator="NOT", sub_conditions=[OcrTextCondition()])
        assert _pipeline(condition).run_errors() == [unavailable]

    def test_disabled_node_does_not_keep_it_from_running(self, unavailable):
        pipeline = _pipeline(OcrTextCondition())
        pipeline.nodes[0].enabled = False
        assert pipeline.run_errors() == []

    def test_batch_run_is_refused(self, unavailable, tmp_path):
        with pytest.raises(PipelineValidationError) as info:
            run_pipeline_over_directories(_pipeline(OcrTextCondition()), [str(tmp_path)], write_dump=False)
        assert info.value.errors == [unavailable]

    def test_unsupported_version_is_told_apart(self, unavailable, monkeypatch):
        monkeypatch.setattr(ocr_results, "surya_is_installed", lambda: True)
        assert ocr_results.ocr_unavailable_reason() != _("Surya OCR is not installed")

    def test_available(self, monkeypatch):
        monkeypatch.setattr(ImageOps, "is_surya_ocr_available", staticmethod(lambda: True))
        assert _pipeline(OcrTextCondition()).run_errors() == []


class TestPrevalidationWarning:
    @pytest.fixture(autouse=True)
    def _available(self, monkeypatch):
        monkeypatch.setattr(ImageOps, "is_surya_ocr_available", staticmethod(lambda: True))

    def test_ocr_as_the_first_check(self):
        assert len(_pipeline(OcrTextCondition(), cls=PrevalidationPipeline).validate_warnings()) == 1

    def test_none_after_another_check(self):
        pipeline = _pipeline(OcrTextCondition(), cls=PrevalidationPipeline)
        pipeline.nodes.insert(0, PipelineNode(
            name="name", condition=FilenameContainsCondition(patterns=["scan"]),
            on_match=NodeOutcome.continue_(), on_no_match=NodeOutcome.accept()))
        assert pipeline.validate_warnings() == []

    def test_none_for_other_pipelines(self):
        assert _pipeline(OcrTextCondition()).validate_warnings() == []


class TestSharedResults:
    @pytest.fixture
    def calls(self, monkeypatch):
        ocr_results.clear_ocr_results()
        calls = []

        def run_ocr(path):
            calls.append(path)
            return _result("text")

        monkeypatch.setattr(surya_client, "run_ocr", run_ocr)
        yield calls
        ocr_results.clear_ocr_results()

    @pytest.fixture
    def image(self, tmp_path):
        path = tmp_path / "a.png"
        path.write_bytes(b"1")
        return str(path)

    def test_unchanged_file_is_recognized_once(self, calls, image):
        assert ImageOps.run_ocr(image) is ImageOps.run_ocr(image)
        assert calls == [image]

    def test_changed_file_is_recognized_again(self, calls, image):
        ImageOps.run_ocr(image)
        later = time.time() + 10
        os.utime(image, (later, later))
        ImageOps.run_ocr(image)
        assert len(calls) == 2

    def test_failure_is_not_kept(self, image, calls, monkeypatch):
        def fail(_path):
            raise RuntimeError("x")

        with monkeypatch.context() as m:
            m.setattr(surya_client, "run_ocr", fail)
            with pytest.raises(RuntimeError):
                ImageOps.run_ocr(image)
        assert ImageOps.run_ocr(image).text == "text"

    def test_rendered_frame_is_kept_while_its_source_is_unchanged(self, calls, image, tmp_path, monkeypatch):
        from Weidr.image.frame_cache import FrameCache
        frame = tmp_path / "frame.jpg"
        frame.write_bytes(b"1")
        monkeypatch.setattr(FrameCache, "source_and_frame_id",
                            classmethod(lambda _cls, _path: (image, "_sample_1.jpg")))
        ImageOps.run_ocr(str(frame))
        later = time.time() + 10
        os.utime(frame, (later, later))
        ImageOps.run_ocr(str(frame))
        assert len(calls) == 1

    def test_one_image_at_a_time(self, tmp_path, monkeypatch):
        ocr_results.clear_ocr_results()
        running = []
        most = []

        def run_ocr(_path):
            running.append(1)
            most.append(len(running))
            time.sleep(0.02)
            running.pop()
            return _result("text")

        monkeypatch.setattr(surya_client, "run_ocr", run_ocr)
        threads = []
        for i in range(4):
            path = tmp_path / f"{i}.png"
            path.write_bytes(b"1")
            threads.append(threading.Thread(target=ImageOps.run_ocr, args=(str(path),)))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ocr_results.clear_ocr_results()
        assert most == [1, 1, 1, 1]
