"""Tests for the LLM question validation of ClassifierAction/Prevalidation and
its effect on the prevalidation result cache."""

from unittest.mock import MagicMock

import pytest

from Weidr.compare import llm_question
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import ClassifierAction, Prevalidation, TriggerDetail, ValidationCombineMode
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.llm_question import LLMQuestionOutcome
from extensions.llm import YesNo
from Weidr.utils.config import config
from Weidr.utils.constants import ClassifierActionType, CompareMediaType
from Weidr.utils.translations import _


def _action(cls=ClassifierAction, **kwargs):
    defaults = dict(
        name="llm rule",
        action=ClassifierActionType.NOTIFY,
        use_embedding=False,
        use_llm_question=True,
        llm_question="Is there a cat?",
    )
    defaults.update(kwargs)
    return cls(**defaults)


@pytest.fixture
def answers(monkeypatch):
    """Replace the model call: each call takes the next outcome and records
    the question asked."""
    calls = []
    queue = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        calls.append((media_path, question, model))
        return queue.pop(0)

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    return calls, queue


def _yes(raw="Yes", confidence=None):
    return LLMQuestionOutcome(YesNo(True, confidence, raw))


def _no(raw="No"):
    return LLMQuestionOutcome(YesNo(False, None, raw))


# -- Fields and serialization -----------------------------------------------

def test_fields_are_normalized():
    ca = _action(llm_trigger_on=" NO ", llm_min_confidence="1.5", llm_question="  q  ")
    assert (ca.llm_trigger_on, ca.llm_min_confidence, ca.llm_question) == ("no", 1.0, "q")
    assert _action(llm_trigger_on="maybe").llm_trigger_on == "yes"
    assert _action(llm_min_confidence="abc").llm_min_confidence is None


def test_unused_question_is_not_serialized():
    d = _action(use_llm_question=False, llm_question="").to_dict()
    assert not any(key.startswith("llm_") or key == "use_llm_question" for key in d)


def test_round_trip():
    ca = _action(cls=Prevalidation, llm_trigger_on="no", llm_min_confidence=0.7, llm_model="small")
    restored = Prevalidation.from_dict(ca.to_dict())
    assert restored.use_llm_question
    assert (restored.llm_question, restored.llm_trigger_on, restored.llm_min_confidence, restored.llm_model) == (
        "Is there a cat?", "no", 0.7, "small"
    )


def test_rules_saved_before_the_feature_load_with_defaults():
    d = _action(use_llm_question=False, llm_question="").to_dict()
    restored = ClassifierAction.from_dict(d)
    assert not restored.use_llm_question and restored.llm_question == ""


def test_validate():
    _action().validate()
    with pytest.raises(Exception):
        _action(llm_question=" ").validate()
    with pytest.raises(Exception):
        _action(applies_to_media_types=[CompareMediaType.AUDIO]).validate()
    _action(applies_to_media_types=[CompareMediaType.AUDIO, CompareMediaType.IMAGE]).validate()


def test_counts_as_a_validation_type():
    assert _action().has_non_prototype_validation()
    assert _("LLM question") in str(_action())


# -- Evaluation ---------------------------------------------------------------

def test_matches_on_expected_answer(answers):
    calls, queue = answers
    queue.extend([_yes(), _no()])
    ca = _action()
    assert ca._evaluate_image_path_match("/m/a.png") == (True, None)
    assert ca._evaluate_image_path_match("/m/b.png") == (False, None)
    assert calls[0] == ("/m/a.png", "Is there a cat?", "")


def test_trigger_on_no(answers):
    _calls, queue = answers
    queue.append(_no())
    assert _action(llm_trigger_on="no")._evaluate_image_path_match("/m/a.png")[0]


def test_min_confidence(answers):
    _calls, queue = answers
    queue.extend([_yes(confidence=0.6), _yes(confidence=0.9)])
    ca = _action(llm_min_confidence=0.8)
    assert not ca._evaluate_image_path_match("/m/a.png")[0]
    assert ca._evaluate_image_path_match("/m/b.png")[0]


def test_no_answer_never_matches_and_warns_once(answers, monkeypatch):
    import Weidr.compare.classifier_action as classifier_action_module

    # Weidr loggers do not propagate, so caplog would see nothing.
    logger = MagicMock()
    monkeypatch.setattr(classifier_action_module, "logger", logger)
    _calls, queue = answers
    queue.extend([LLMQuestionOutcome(None, "down"), LLMQuestionOutcome(None, "down")])
    ca = _action(llm_trigger_on="no")
    assert not ca._evaluate_image_path_match("/m/a.png")[0]
    assert not ca._evaluate_image_path_match("/m/b.png")[0]
    assert logger.warning.call_count == 1
    assert "down" in logger.warning.call_args[0][0]


def test_unclear_answer_never_matches(answers):
    _calls, queue = answers
    queue.append(LLMQuestionOutcome(YesNo(None, None, "Hard to say")))
    assert not _action()._evaluate_image_path_match("/m/a.png")[0]


def test_refusal_never_matches_and_warns_once_as_a_refusal(answers, monkeypatch):
    import Weidr.compare.classifier_action as classifier_action_module

    logger = MagicMock()
    monkeypatch.setattr(classifier_action_module, "logger", logger)
    _calls, queue = answers
    refusal = LLMQuestionOutcome(YesNo(None, None, "I can't help with that.", refused=True))
    queue.extend([refusal, refusal])
    ca = _action(llm_trigger_on="no")
    assert not ca._evaluate_image_path_match("/m/a.png")[0]
    assert not ca._evaluate_image_path_match("/m/b.png")[0]
    assert logger.warning.call_count == 1
    assert logger.warning.call_args[0][0] == _("The model declined to answer the LLM question of \"{0}\": {1}").format(
        ca.name, "I can't help with that.")


def test_detail_carries_the_reply(answers):
    _calls, queue = answers
    queue.append(_yes(raw="Yes."))
    detail = [None]
    _action()._evaluate_image_path_match("/m/a.png", _detail_out=detail)
    assert detail[0] == TriggerDetail(trigger_type="llm_question", llm_answer="Yes.")


def test_or_mode_asks_only_when_cheaper_types_did_not_match(answers):
    calls, queue = answers
    queue.append(_yes())
    ca = _action(use_filename_contains=True, filename_contains_patterns=["cat"])
    assert ca._evaluate_image_path_match("/m/cat.png")[0]
    assert calls == []
    assert ca._evaluate_image_path_match("/m/dog.png")[0]
    assert len(calls) == 1


def test_and_mode_skips_the_question_when_a_cheaper_type_fails(answers):
    calls, queue = answers
    queue.append(_yes())
    ca = _action(
        use_filename_contains=True,
        filename_contains_patterns=["cat"],
        validation_combine_mode=ValidationCombineMode.AND,
    )
    assert not ca._evaluate_image_path_match_and("/m/dog.png")[0]
    assert calls == []
    assert ca._evaluate_image_path_match_and("/m/cat.png")[0]
    assert len(calls) == 1


# -- Prevalidation cache ------------------------------------------------------

@pytest.fixture
def isolated_manager(monkeypatch):
    monkeypatch.setattr(ClassifierActionsManager, "prevalidations", [])
    monkeypatch.setattr(ClassifierActionsManager, "classifier_actions", [])
    monkeypatch.setattr(ClassifierActionsManager, "_prevalidations_initialized", True)
    monkeypatch.setattr(ClassifierActionsManager, "directories_to_exclude", [])
    monkeypatch.setattr(ClassifierActionsManager, "user_prevalidation_overrides", set())
    ClassifierActionsManager.prevalidated_cache.clear()
    ClassifierActionsManager.invalidate_session_cache_only()
    yield
    ClassifierActionsManager.prevalidated_cache.clear()
    ClassifierActionsManager.invalidate_session_cache_only()


def _prevalidate(media_path, base_dir):
    noop = lambda *a, **k: None  # noqa: E731
    return ClassifierActionsManager.prevalidate_media(
        media_path, lambda: base_dir,
        ActionCallbacks(hide_callback=noop, notify_callback=noop, add_mark_callback=noop),
    )


def test_unanswered_question_leaves_the_result_uncached(tmp_path, answers, isolated_manager):
    calls, queue = answers
    media = tmp_path / "a.png"
    media.write_bytes(b"x")
    pv = _action(cls=Prevalidation, action=ClassifierActionType.HIDE)
    ClassifierActionsManager.prevalidations = [pv]
    queue.extend([LLMQuestionOutcome(None, "down"), _yes()])

    assert _prevalidate(str(media), str(tmp_path)) is None
    assert str(media) not in ClassifierActionsManager.prevalidated_cache
    assert _prevalidate(str(media), str(tmp_path)) == ClassifierActionType.HIDE
    assert ClassifierActionsManager.prevalidated_cache[str(media)] == ClassifierActionType.HIDE
    assert len(calls) == 2


@pytest.mark.parametrize("reply", [
    YesNo(None, None, "I can't help with that.", refused=True),
    YesNo(None, None, "Hard to say"),
])
def test_refused_or_unclear_question_leaves_the_result_uncached(tmp_path, answers, isolated_manager, reply):
    calls, queue = answers
    media = tmp_path / "a.png"
    media.write_bytes(b"x")
    ClassifierActionsManager.prevalidations = [_action(cls=Prevalidation, action=ClassifierActionType.HIDE)]
    queue.extend([LLMQuestionOutcome(reply), _yes()])

    assert _prevalidate(str(media), str(tmp_path)) is None
    assert str(media) not in ClassifierActionsManager.prevalidated_cache
    assert _prevalidate(str(media), str(tmp_path)) == ClassifierActionType.HIDE
    assert len(calls) == 2


def test_signature_follows_llm_config_only_when_a_rule_asks(monkeypatch, isolated_manager):
    ClassifierActionsManager.prevalidations = [_action(cls=Prevalidation, use_llm_question=False, llm_question="",
                                                       use_filename_contains=True, filename_contains_patterns=["x"])]
    before = ClassifierActionsManager._compute_prevalidation_signature()
    monkeypatch.setattr(config, "llm_model_name", "another-model", raising=False)
    assert ClassifierActionsManager._compute_prevalidation_signature() == before

    ClassifierActionsManager.prevalidations = [_action(cls=Prevalidation)]
    with_llm = ClassifierActionsManager._compute_prevalidation_signature()
    monkeypatch.setattr(config, "llm_model_name", "third-model", raising=False)
    assert ClassifierActionsManager._compute_prevalidation_signature() != with_llm
