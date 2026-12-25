"""Tests for LLM classifiers at their callers (K-7, K-8, K-10): one request
per file for dynamic media, and no answer handled without inventing a
result, in rules, pipelines and compare filters."""

import pytest

from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import ClassifierAction, ValidationCombineMode
from Weidr.compare.classifier_pipeline_conditions import ClassifierRankCondition
from Weidr.compare.classifier_pipeline_runner import LLMQuestionUnanswered, _evaluate_condition
from Weidr.compare.compare_filters import ClassifierFilter, _apply_classifier
from Weidr.compare.dynamic_media_sampling import FrameSampling
from Weidr.image.frame_cache import FrameCache
from Weidr.image.image_classifier_manager import image_classifier_manager
from Weidr.image.llm_media_classifier import (
    LLMClassificationUnavailable,
    LLMClassificationUnclear,
    LLMMediaClassifier,
)
from Weidr.utils.constants import ClassifierActionType

NOOP = ActionCallbacks(hide_callback=lambda *a, **k: None,
                       notify_callback=lambda *a, **k: None,
                       add_mark_callback=lambda *a, **k: None)
CAT = {"cat": 1.0, "dog": 0.0}
DOG = {"cat": 0.0, "dog": 1.0}


@pytest.fixture
def answers(monkeypatch):
    """Registers the LLM classifier "pets"; each request takes the next
    queued scores, or raises a queued exception."""
    calls, queue = [], []

    def fake_classify(self, media_path):
        calls.append(media_path)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(LLMMediaClassifier, "classify", fake_classify)
    image_classifier_manager.add_classifier_metadata(
        {"model_name": "pets", "backend": "llm", "model_categories": ["cat", "dog"]})
    yield calls, queue
    image_classifier_manager.remove_classifier_metadata("pets")


@pytest.fixture
def video(tmp_path, monkeypatch):
    """A file that counts as dynamic media; sampling its frames fails the test."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x")
    monkeypatch.setattr("Weidr.compare.classifier_action.is_classifier_dynamic_media_path", lambda p: True)
    monkeypatch.setattr(FrameCache, "is_pseudostatic_dynamic_media", classmethod(lambda cls, p: False))

    def no_sampling(*args, **kwargs):
        raise AssertionError("frames were sampled")

    monkeypatch.setattr(FrameCache, "stream_frame_samples", classmethod(lambda cls, *a, **k: no_sampling()))
    return str(path)


def _action(**kwargs):
    defaults = dict(
        name="llm classifier rule",
        action=ClassifierActionType.NOTIFY,
        use_embedding=False,
        use_image_classifier=True,
        image_classifier_name="pets",
        image_classifier_selected_categories=["cat"],
    )
    defaults.update(kwargs)
    return ClassifierAction(**defaults)


# -- ClassifierAction ------------------------------------------------------------

def test_rule_with_an_llm_classifier_judges_the_whole_file(answers, video):
    calls, queue = answers
    queue.append(CAT)
    action = _action()
    assert action.uses_llm_classifier() and action.has_whole_media_validation()
    assert not action.has_frame_level_validation()
    assert action.run_on_media_path(video, NOOP, dry_run=True) == ClassifierActionType.NOTIFY
    assert calls == [video]


def test_or_frames_match_so_the_llm_is_not_asked(answers, video, monkeypatch):
    calls, _queue = answers
    paths = ["/tmp/cat_1.jpg", "/tmp/cat_2.jpg"]
    monkeypatch.setattr(FrameCache, "stream_frame_samples",
                        classmethod(lambda cls, *a, **k: (len(paths), iter(paths))))
    action = _action(use_filename_contains=True, filename_contains_patterns=["cat"],
                     dynamic_content_positive_ratio=0.5)
    assert action.run_on_media_path(video, NOOP, dry_run=True) == ClassifierActionType.NOTIFY
    assert calls == []


def test_and_needs_the_llm_category(answers, video, monkeypatch):
    calls, queue = answers
    paths = ["/tmp/cat_1.jpg"]
    monkeypatch.setattr(FrameCache, "stream_frame_samples",
                        classmethod(lambda cls, *a, **k: (len(paths), iter(list(paths)))))
    queue.append(DOG)
    action = _action(use_filename_contains=True, filename_contains_patterns=["cat"],
                     validation_combine_mode=ValidationCombineMode.AND)
    assert action.run_on_media_path(video, NOOP, dry_run=True) is None
    assert calls == [video]


@pytest.mark.parametrize("error", [LLMClassificationUnavailable("down"), LLMClassificationUnclear("?")])
def test_no_result_is_no_match(answers, video, error):
    _calls, queue = answers
    queue.append(error)
    assert _action().run_on_media_path(video, NOOP, dry_run=True) is None


def test_still_image_goes_as_the_file_itself(answers, tmp_path, monkeypatch):
    monkeypatch.setattr("Weidr.compare.classifier_action.is_classifier_dynamic_media_path", lambda p: False)
    path = tmp_path / "a.png"
    path.write_bytes(b"x")
    calls, queue = answers
    queue.append(CAT)
    assert _action().run_on_media_path(str(path), NOOP, dry_run=True) == ClassifierActionType.NOTIFY
    assert calls == [str(path)]


# -- Pipeline condition -----------------------------------------------------------

def _rank(**kwargs):
    return ClassifierRankCondition(classifier_name="pets", categories=["cat"], **kwargs)


def test_rank_condition_asks_once_about_the_file(answers, video):
    calls, queue = answers
    queue.append(CAT)
    matched, score = _evaluate_condition(_rank(), video, {}, {}, None, node_name="n1", sampling=FrameSampling())
    assert matched and score == 1.0
    assert calls == [video]


def test_rank_condition_without_answer_ends_the_file(answers, video):
    _calls, queue = answers
    queue.append(LLMClassificationUnavailable("down"))
    with pytest.raises(LLMQuestionUnanswered):
        _evaluate_condition(_rank(), video, {}, {}, None, node_name="n1", sampling=FrameSampling())


def test_unclear_answer_is_no_match_even_negated(answers, video):
    _calls, queue = answers
    queue.append(LLMClassificationUnclear("?"))
    assert _evaluate_condition(_rank(negate=True), video, {}, {}, None, node_name="n1") == (False, None)


# -- Compare filter ------------------------------------------------------------

def test_compare_filter_classifies_whole_files_and_drops_unanswered(answers, video, tmp_path):
    calls, queue = answers
    other = tmp_path / "other.mp4"
    other.write_bytes(b"y")
    queue.extend([CAT, LLMClassificationUnavailable("down")])
    f = ClassifierFilter(classifier_name="pets", categories=["cat"])
    wrapper = image_classifier_manager.get_classifier("pets")
    passed = _apply_classifier([video, str(other)], f, lambda _f: wrapper, None)
    assert passed == [video]
    assert calls == [video, str(other)]


# -- Through the real classify(): request faked one level lower ----------------------

@pytest.fixture
def replies(monkeypatch):
    """Registers "pets" (cat, dog, bird; positive group cat+dog). Each
    request takes the next queued reply text, or raises a queued exception,
    so classify() itself turns it into scores and counts it."""
    from extensions.llm import GenerationResult

    calls, queue = [], []

    def fake_ask(self, media_path, cancel, note_model_call):
        calls.append(media_path)
        note_model_call()
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return GenerationResult(item)

    monkeypatch.setattr(LLMMediaClassifier, "_ask", fake_ask)
    image_classifier_manager.add_classifier_metadata({
        "model_name": "pets", "backend": "llm", "model_categories": ["cat", "dog", "bird"],
        "positive_groups": [["cat", "dog"]],
    })
    yield calls, queue
    image_classifier_manager.remove_classifier_metadata("pets")


@pytest.fixture
def isolated_manager(monkeypatch):
    from Weidr.compare.classifier_actions_manager import ClassifierActionsManager

    monkeypatch.setattr(ClassifierActionsManager, "prevalidations", [])
    monkeypatch.setattr(ClassifierActionsManager, "classifier_actions", [])
    monkeypatch.setattr(ClassifierActionsManager, "_prevalidations_initialized", True)
    monkeypatch.setattr(ClassifierActionsManager, "directories_to_exclude", [])
    monkeypatch.setattr(ClassifierActionsManager, "user_prevalidation_overrides", set())
    ClassifierActionsManager.prevalidated_cache.clear()
    ClassifierActionsManager.invalidate_session_cache_only()
    yield ClassifierActionsManager
    ClassifierActionsManager.prevalidated_cache.clear()
    ClassifierActionsManager.invalidate_session_cache_only()


def test_unanswered_prevalidation_is_not_cached(replies, isolated_manager, tmp_path):
    from Weidr.compare.classifier_action import Prevalidation

    manager = isolated_manager
    calls, queue = replies
    media = tmp_path / "a.png"
    media.write_bytes(b"x")
    manager.prevalidations = [Prevalidation(
        name="llm pv", action=ClassifierActionType.HIDE, use_embedding=False, use_image_classifier=True,
        image_classifier_name="pets", image_classifier_selected_categories=["cat"])]
    queue.extend([LLMClassificationUnavailable("down"), "A"])

    def prevalidate():
        return manager.prevalidate_media(str(media), lambda: str(tmp_path), NOOP)

    assert prevalidate() is None
    assert str(media) not in manager.prevalidated_cache
    assert prevalidate() == ClassifierActionType.HIDE
    assert manager.prevalidated_cache[str(media)] == ClassifierActionType.HIDE
    assert len(calls) == 2


def test_unanswered_pipeline_takes_no_branch(answers, video):
    from Weidr.compare.classifier_pipeline import ClassifierPipeline, NodeOutcome, OutcomeType, PipelineNode
    from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context

    _calls, queue = answers
    queue.append(LLMClassificationUnavailable("down"))
    hidden = []
    pipeline = ClassifierPipeline(name="p", nodes=[PipelineNode(
        name="n1", condition=_rank(),
        on_match=NodeOutcome.accept(),
        on_no_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE),
    )])
    outcome = run_pipeline_with_context(pipeline, video, ActionCallbacks(hide_callback=hidden.append))
    assert outcome.action is None and outcome.unanswered
    assert hidden == []


@pytest.mark.parametrize("reply, matched", [("B", True), ("C", False)])
def test_model_strategy_uses_the_positive_groups(replies, video, reply, matched):
    from Weidr.compare.classifier_action import ClassifierClassificationMode

    _calls, queue = replies
    queue.append(reply)
    action = _action(classification_mode=ClassifierClassificationMode.MODEL_STRATEGY,
                     image_classifier_selected_categories=[])
    expected = ClassifierActionType.NOTIFY if matched else None
    assert action.run_on_media_path(video, NOOP, dry_run=True) == expected


def test_move_goes_to_the_folder_of_the_llm_category(replies, video, tmp_path, monkeypatch):
    _calls, queue = replies
    queue.append("B")
    action = _action(action=ClassifierActionType.MOVE, image_classifier_selected_categories=["cat", "dog"])
    moved = []

    def run_action(path, callbacks, base_directory=None, resolved_category=None):
        moved.append(action._resolve_action_target_directory(path, base_directory, resolved_category))
        return action.action

    monkeypatch.setattr(action, "run_action", run_action)
    assert action.run_on_media_path(video, NOOP) == ClassifierActionType.MOVE
    assert moved == [str(tmp_path / "dog")]


def test_switched_off_llm_keeps_the_classifier_runnable(monkeypatch, tmp_path):
    from Weidr.compare.llm_question import track_llm_calls
    from Weidr.utils.config import config

    monkeypatch.setattr(config, "llm_enabled", False, raising=False)
    image_classifier_manager.add_classifier_metadata(
        {"model_name": "pets", "backend": "llm", "model_categories": ["cat", "dog"]})
    try:
        media = tmp_path / "a.png"
        media.write_bytes(b"x")
        wrapper = image_classifier_manager.get_classifier("pets")
        assert wrapper.can_run
        with track_llm_calls() as tracker:
            with pytest.raises(LLMClassificationUnavailable):
                wrapper.predict_image_ranked(str(media))
        assert tracker.unanswered == 1
        assert _action().run_on_media_path(str(media), NOOP, dry_run=True) is None
    finally:
        image_classifier_manager.remove_classifier_metadata("pets")


# -- Order: the LLM classifier runs after the cheaper types ------------------------

def _still(tmp_path, name, monkeypatch):
    monkeypatch.setattr("Weidr.compare.classifier_action.is_classifier_dynamic_media_path", lambda p: False)
    path = tmp_path / name
    path.write_bytes(b"x")
    return str(path)


def test_or_a_cheaper_match_saves_the_request(answers, tmp_path, monkeypatch):
    calls, queue = answers
    action = _action(use_filename_contains=True, filename_contains_patterns=["cat"])
    assert action.run_on_media_path(_still(tmp_path, "cat.png", monkeypatch), NOOP, dry_run=True)
    assert calls == []
    queue.append(CAT)
    assert action.run_on_media_path(_still(tmp_path, "x.png", monkeypatch), NOOP, dry_run=True)
    assert len(calls) == 1


def test_and_a_cheaper_failure_saves_the_request(answers, tmp_path, monkeypatch):
    calls, queue = answers
    action = _action(use_filename_contains=True, filename_contains_patterns=["cat"],
                     validation_combine_mode=ValidationCombineMode.AND)
    assert action.run_on_media_path(_still(tmp_path, "x.png", monkeypatch), NOOP, dry_run=True) is None
    assert calls == []
    queue.append(CAT)
    path = _still(tmp_path, "cat.png", monkeypatch)
    assert action._evaluate_image_path_match_and(path) == (True, "cat")
    assert calls == [path]
