"""Tests for the LLM question judging dynamic media as a whole: one question
per file, combined with the frame-sampled result of the other types."""

import pytest

from Weidr.compare import llm_question
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import ClassifierAction, ValidationCombineMode
from Weidr.compare.classifier_pipeline import LLMQuestionCondition
from Weidr.compare.classifier_pipeline_runner import LLMQuestionUnanswered, _evaluate_condition
from Weidr.compare.dynamic_media_sampling import FrameSampling
from Weidr.compare.llm_question import LLMQuestionOutcome
from extensions.llm import YesNo
from Weidr.image.frame_cache import FrameCache
from Weidr.utils.constants import ClassifierActionType

VIDEO = "/media/clip.mp4"
NOOP = ActionCallbacks(hide_callback=lambda *a, **k: None,
                       notify_callback=lambda *a, **k: None,
                       add_mark_callback=lambda *a, **k: None)


@pytest.fixture
def answers(monkeypatch):
    calls = []
    queue = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        calls.append(media_path)
        return queue.pop(0)

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    return calls, queue


def _yes():
    return LLMQuestionOutcome(YesNo(True, None, "Yes"))


def _no():
    return LLMQuestionOutcome(YesNo(False, None, "No"))


@pytest.fixture
def video(monkeypatch):
    """VIDEO counts as dynamic media; frames() sets the sampled frame names.
    Sampling fails the test until frames() was called."""
    monkeypatch.setattr("Weidr.compare.classifier_action.is_classifier_dynamic_media_path", lambda p: True)
    monkeypatch.setattr(FrameCache, "is_pseudostatic_dynamic_media", classmethod(lambda cls, p: False))
    sampled = []

    def no_sampling(*args, **kwargs):
        raise AssertionError("frames were sampled")

    monkeypatch.setattr(FrameCache, "stream_frame_samples", classmethod(lambda cls, *a, **k: no_sampling()))

    def frames(*names):
        paths = [f"/tmp/{name}.jpg" for name in names]

        def stream(cls, media_path, *args, **kwargs):
            sampled.append(media_path)
            return len(paths), iter(paths)

        monkeypatch.setattr(FrameCache, "stream_frame_samples", classmethod(stream))

    return frames


def _action(**kwargs):
    defaults = dict(
        name="llm rule",
        action=ClassifierActionType.NOTIFY,
        use_embedding=False,
        use_llm_question=True,
        llm_question="Is there a cat?",
        dynamic_content_positive_ratio=0.5,
    )
    defaults.update(kwargs)
    return ClassifierAction(**defaults)


def _filename_rule(**kwargs):
    return _action(use_filename_contains=True, filename_contains_patterns=["cat"], **kwargs)


def _run(action):
    return action.run_on_media_path(VIDEO, NOOP, dry_run=True)


# -- ClassifierAction ------------------------------------------------------------

def test_question_alone_asks_once_about_the_file_without_sampling(answers, video):
    calls, queue = answers
    queue.append(_yes())
    assert _run(_action()) == ClassifierActionType.NOTIFY
    assert calls == [VIDEO]


def test_or_frames_match_so_the_question_is_not_asked(answers, video):
    calls, _queue = answers
    video("cat_1", "cat_2")
    assert _run(_filename_rule()) == ClassifierActionType.NOTIFY
    assert calls == []


def test_or_frames_do_not_match_so_the_question_decides(answers, video):
    calls, queue = answers
    video("dog_1", "dog_2")
    queue.append(_yes())
    assert _run(_filename_rule()) == ClassifierActionType.NOTIFY
    assert calls == [VIDEO]


def test_and_frames_do_not_match_so_the_question_is_not_asked(answers, video):
    calls, _queue = answers
    video("dog_1", "dog_2")
    assert _run(_filename_rule(validation_combine_mode=ValidationCombineMode.AND)) is None
    assert calls == []


def test_and_needs_frames_and_question(answers, video):
    calls, queue = answers
    video("cat_1", "cat_2")
    queue.append(_no())
    assert _run(_filename_rule(validation_combine_mode=ValidationCombineMode.AND)) is None
    video("cat_1", "cat_2")
    queue.append(_yes())
    assert _run(_filename_rule(validation_combine_mode=ValidationCombineMode.AND)) == ClassifierActionType.NOTIFY
    assert calls == [VIDEO, VIDEO]


def test_still_images_are_unchanged(answers, monkeypatch):
    monkeypatch.setattr("Weidr.compare.classifier_action.is_classifier_dynamic_media_path", lambda p: False)
    calls, queue = answers
    queue.append(_yes())
    assert _action().run_on_media_path("/media/a.png", NOOP, dry_run=True) == ClassifierActionType.NOTIFY
    assert calls == ["/media/a.png"]


# -- Seeking to a trigger ----------------------------------------------------------

def test_seek_match_by_question_alone_concerns_the_whole_file(answers, video):
    calls, queue = answers
    queue.append(_yes())
    result = _action().find_first_trigger_slot(VIDEO)
    assert result.whole_media
    assert (result.slot_index, result.frame_path) == (0, VIDEO)
    assert result.detail.trigger_type == "llm_question"
    # Cycling on finds nothing past it, so the caller wraps back to it.
    assert _action().find_first_trigger_slot(VIDEO, start_slot=1) is None
    assert calls == [VIDEO]


def test_seek_or_keeps_the_frame_position(answers, video):
    calls, _queue = answers
    video("dog_1", "cat_2")
    result = _filename_rule(dynamic_content_positive_ratio=0.1).find_first_trigger_slot(VIDEO)
    assert not result.whole_media
    assert result.slot_index == 1
    assert calls == []


def test_seek_and_keeps_the_frame_position_when_the_question_agrees(answers, video):
    calls, queue = answers
    video("dog_1", "cat_2")
    queue.append(_yes())
    action = _filename_rule(dynamic_content_positive_ratio=0.1,
                            validation_combine_mode=ValidationCombineMode.AND)
    result = action.find_first_trigger_slot(VIDEO)
    assert (result.whole_media, result.slot_index) == (False, 1)
    assert calls == [VIDEO]


# -- Pipeline condition -----------------------------------------------------------

def test_pipeline_condition_asks_once_about_the_file(answers, monkeypatch):
    def no_sampling(*args, **kwargs):
        raise AssertionError("frames were sampled")

    monkeypatch.setattr(FrameCache, "stream_frame_samples", classmethod(lambda cls, *a, **k: no_sampling()))
    calls, queue = answers
    queue.append(_yes())
    matched, _score = _evaluate_condition(
        LLMQuestionCondition(question="Is there a cat?"), VIDEO, {}, {}, None,
        node_name="n1", sampling=FrameSampling(),
    )
    assert matched
    assert calls == [VIDEO]


def test_pipeline_condition_without_answer_raises(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(None, "down"))
    with pytest.raises(LLMQuestionUnanswered):
        _evaluate_condition(LLMQuestionCondition(question="q"), VIDEO, {}, {}, None,
                            node_name="n1", sampling=FrameSampling())
