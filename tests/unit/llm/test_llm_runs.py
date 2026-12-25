"""Cancellation and LLM request counting in batch runs, and early
prevalidation of files whose prevalidations ask the LLM."""

import pytest

import Weidr.compare.classifier_action as classifier_action_module
from Weidr.compare import llm_question
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import ClassifierAction, Prevalidation
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.early_prevalidation import is_costly_candidate
from Weidr.compare.llm_question import LLMQuestionOutcome, ask_about_media, cancel_scope, track_llm_calls
from Weidr.compare.pipeline_run_control import PipelineRunControl
from extensions.llm import CancelToken, YesNo
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _


@pytest.fixture
def synchronous_threads(monkeypatch):
    monkeypatch.setattr(classifier_action_module, "start_thread", lambda fn, use_asyncio=True: fn())


def _action(**kwargs):
    defaults = dict(
        name="llm rule",
        action=ClassifierActionType.NOTIFY,
        use_embedding=False,
        use_llm_question=True,
        llm_question="Is there a cat?",
    )
    defaults.update(kwargs)
    return ClassifierAction(**defaults)


# -- cancel_scope / track_llm_calls -----------------------------------------------

def test_scoped_token_reaches_the_question(monkeypatch):
    seen = []

    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        seen.append(cancel)
        return LLMQuestionOutcome(YesNo(True, None, "Yes"))

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    token = CancelToken()
    with cancel_scope(token):
        ask_about_media("/m/a.png", "q")
    ask_about_media("/m/a.png", "q")
    assert seen == [token, None]


def test_cancelled_scope_sends_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_question, "_ask", lambda *a: calls.append(a))
    token = CancelToken()
    token.cancel()
    with cancel_scope(token), track_llm_calls() as tracker:
        outcome = ask_about_media("/m/a.png", "q")
    assert outcome.answer is None and calls == []
    assert tracker.unanswered == 1 and tracker.model_calls == 0


def test_nested_trackers_each_count_requests(monkeypatch):
    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        llm_question._note_model_call()
        return LLMQuestionOutcome(YesNo(True, None, "Yes"))

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    with track_llm_calls() as outer:
        with track_llm_calls() as inner:
            ask_about_media("/m/a.png", "q")
        ask_about_media("/m/b.png", "q")
    assert (inner.model_calls, outer.model_calls) == (1, 2)


# -- Classifier action sweep ------------------------------------------------------

def test_sweep_reports_llm_requests(monkeypatch, synchronous_threads):
    def fake_ask(media_path, question, model, cancel, use_cache, allow_unsure=False):
        llm_question._note_model_call()
        return LLMQuestionOutcome(YesNo(False, None, "No"))

    monkeypatch.setattr(llm_question, "_ask", fake_ask)
    summaries = []
    ca = _action()
    ca._run_media_paths_sweep([("/m/a.png", "/m"), ("/m/b.png", "/m")], ActionCallbacks(),
                              on_complete=summaries.append)
    assert summaries[0]["files_checked"] == 2
    assert summaries[0]["llm_calls"] == 2
    assert summaries[0]["cancelled"] is False
    assert not ca.is_running


def test_cancel_stops_the_sweep_and_the_request_in_flight(monkeypatch, synchronous_threads):
    ca = _action()
    seen_tokens = []

    def fake_run(media_path, callbacks, base_directory=None):
        seen_tokens.append(llm_question.scoped_cancel_token())
        assert ca.is_running
        if media_path.endswith("b.png"):
            assert ca.cancel_run()
        return None

    monkeypatch.setattr(ca, "run_on_media_path", fake_run)
    summaries = []
    paths = [(f"/m/{name}.png", "/m") for name in "abcd"]
    ca._run_media_paths_sweep(paths, ActionCallbacks(), on_complete=summaries.append)
    assert summaries[0]["files_checked"] == 2
    assert summaries[0]["cancelled"] is True
    assert seen_tokens[0] is seen_tokens[1] and seen_tokens[1].is_cancelled
    assert not ca.is_running and not ca.cancel_run()


def test_second_run_is_refused_while_one_is_running(monkeypatch):
    ca = _action()
    sweeps = []
    monkeypatch.setattr(ca, "_run_media_paths_sweep", lambda *a, **k: sweeps.append(a))
    ca._run_cancel = CancelToken()
    ca.run(["/m"], ActionCallbacks(), media_paths=[("/m/a.png", "/m")])
    assert sweeps == []
    ca._run_cancel = None
    ca.run(["/m"], ActionCallbacks(), media_paths=[("/m/a.png", "/m")])
    assert len(sweeps) == 1


# -- Pipeline run control ---------------------------------------------------------

def test_cancel_listener_runs_on_cancel_or_at_once():
    control = PipelineRunControl("r", [])
    token = CancelToken()
    control.add_cancel_listener(token.cancel)
    assert not token.is_cancelled
    control.request_cancel()
    assert token.is_cancelled

    late = CancelToken()
    control.add_cancel_listener(late.cancel)
    assert late.is_cancelled


# -- Early prevalidation ----------------------------------------------------------

@pytest.fixture
def isolated_manager(monkeypatch):
    monkeypatch.setattr(ClassifierActionsManager, "prevalidations", [])
    monkeypatch.setattr(ClassifierActionsManager, "directories_to_exclude", [])
    monkeypatch.setattr(ClassifierActionsManager, "user_prevalidation_overrides", set())


def test_static_image_with_llm_prevalidation_is_costly(isolated_manager):
    ClassifierActionsManager.prevalidations = [
        Prevalidation(name="ask", action=ClassifierActionType.SKIP, use_embedding=False,
                      use_llm_question=True, llm_question="q"),
    ]
    assert is_costly_candidate("/m/a.jpg", "/m")


def test_static_image_without_llm_prevalidation_is_cheap(isolated_manager):
    ClassifierActionsManager.prevalidations = [
        Prevalidation(name="name", action=ClassifierActionType.SKIP, use_embedding=False,
                      use_filename_contains=True, filename_contains_patterns=["x"]),
    ]
    assert not is_costly_candidate("/m/a.jpg", "/m")


# -- Completion toast -------------------------------------------------------------

def _tab_with_fake_app_actions():
    from Weidr.ui.compare.classifier_actions_tab_qt import ClassifierActionsTab

    tab = ClassifierActionsTab.__new__(ClassifierActionsTab)
    messages = []
    tab._app_actions = type(
        "FakeAppActions", (), {"success": lambda self, msg, time_in_seconds=None: messages.append(msg)}
    )()
    return tab, messages


def test_toast_names_llm_requests_and_cancellation():
    tab, messages = _tab_with_fake_app_actions()
    tab._notify_classifier_action_complete({"action_name": "Ask", "llm_calls": 7, "cancelled": True})
    assert _("LLM requests: {0}").format(7) in messages[0]
    assert messages[0].startswith(_(
        "Classifier action '{0}' was cancelled.\n"
        "Files checked: {1} — outcomes: {2} — moves: {3} — copies: {4} — deletes: {5} — errors: {6}"
    ).format("Ask", 0, 0, 0, 0, 0, 0))


def test_toast_without_llm_requests_is_unchanged():
    tab, messages = _tab_with_fake_app_actions()
    tab._notify_classifier_action_complete({"action_name": "Ask"})
    assert messages[0] == _(
        "Classifier action '{0}' finished.\n"
        "Files checked: {1} — outcomes: {2} — moves: {3} — copies: {4} — deletes: {5} — errors: {6}"
    ).format("Ask", 0, 0, 0, 0, 0, 0)
