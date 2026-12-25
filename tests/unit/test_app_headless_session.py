"""Tests for HeadlessMCPSession against a real FileBrowser/CompareManager
over a small temp directory of generated PNGs.

Covers the hide_media/run_image_generation domain actions that
prevalidation/pipeline HIDE and GENERATE rules call through ActionCallbacks
(unsupplied, a rule firing either would raise HeadlessActionUnavailable
mid-navigation), navigation, marks, and compare-run orchestration. No model
is loaded and no network is used: CompareManager.run and TeikrClient are
patched where a test reaches them.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

import app_headless
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.compare_args import CompareArgs
from Weidr.files.marked_files import MarkedFiles
from Weidr.utils.constants import ClassifierActionType, CompareMode, Mode


def _png(path, color=(120, 120, 120)):
    Image.new("RGB", (8, 8), color).save(str(path), format="PNG")


def _session(tmp_path):
    _png(tmp_path / "a.png", (200, 30, 30))
    _png(tmp_path / "b.png", (30, 200, 30))
    return app_headless.HeadlessMCPSession(str(tmp_path))


def test_hide_callback_hides_the_matched_file_without_navigating(tmp_path):
    """hide_callback(image_path), as classifier_action.py calls it, through
    the real ActionCallbacks bundle."""
    session = _session(tmp_path)
    session.go_to_index(1)
    target = str(tmp_path / "b.png")
    session._actions.prevalidation_callbacks.hide_callback(target)
    assert target in session._compare_manager.hidden_media
    assert session.get_index() == (1, 2)


def test_generate_callback_generates_from_the_matched_file(tmp_path):
    """generate_callback(image_path, edit_suffix, target_dir=...), as
    classifier_action.py calls it, through the real ActionCallbacks bundle
    (whose wrapper adds suppress_toast=True). Must generate from the given
    path, not the session's current file."""
    session = _session(tmp_path)
    current = session.get_current_file()
    other = str(tmp_path / "b.png")
    assert other != current

    with patch("extensions.teikr_client.TeikrClient") as mock_client_cls:
        session._actions.prevalidation_callbacks.generate_callback(other, "suffix", target_dir="/out")

    mock_client_cls.return_value.run.assert_called_once()
    call_args = mock_client_cls.return_value.run.call_args
    assert call_args.args[1] == other
    assert call_args.kwargs["edit_suffix"] == "suffix"
    assert call_args.kwargs["target_dir"] == "/out"


def test_get_index_reports_position_and_count(tmp_path):
    session = _session(tmp_path)
    assert session.get_index() == (1, 2)


def test_previous_file_from_a_fresh_session_wraps_to_the_last_file(tmp_path):
    session = _session(tmp_path)
    session._compare_manager.set_prevalidations_running(False)
    assert os.path.basename(session.get_current_file()) == "a.png"
    assert os.path.basename(session.previous_file()) == "b.png"
    assert session.get_index() == (2, 2)


def test_clear_marks_returns_how_many_were_cleared(tmp_path):
    session = _session(tmp_path)
    MarkedFiles.file_marks = [str(tmp_path / "a.png"), str(tmp_path / "b.png")]
    assert session.clear_marks() == 2
    assert session.list_marks() == []


def test_clear_marks_raises_during_a_transfer(tmp_path):
    session = _session(tmp_path)
    MarkedFiles.file_marks = [str(tmp_path / "a.png")]
    MarkedFiles.is_performing_action = True
    try:
        with pytest.raises(ValueError):
            session.clear_marks()
        assert MarkedFiles.file_marks == [str(tmp_path / "a.png")]
    finally:
        MarkedFiles.is_performing_action = False


def _session_abc(tmp_path):
    for name, color in (("a.png", (200, 30, 30)), ("b.png", (30, 200, 30)), ("c.png", (30, 30, 200))):
        _png(tmp_path / name, color)
    return app_headless.HeadlessMCPSession(str(tmp_path))


def _fake_group_run(session, groups, scanned):
    """Stands in for CompareManager.run: leaves the primary wrapper as a
    GROUP run over *scanned* would, without loading a model."""
    def run(args):
        wrapper = session._compare_manager._primary_wrapper()
        wrapper._compare = SimpleNamespace(compare_data=SimpleNamespace(files_found=list(scanned)))
        wrapper.file_groups = groups
        session._actions.set_mode(Mode.GROUP, do_update=False)
    return run


def test_group_complement_lists_ungrouped_files_in_listing_order(tmp_path):
    session = _session_abc(tmp_path)
    a, b, c = session._file_browser.get_files()
    cm = session._compare_manager
    fake = _fake_group_run(session, groups={0: {b: 0.0}}, scanned=[c, b, a])
    with patch.object(cm, "run", fake):
        session._run_compare_task(cm.compare_mode, CompareArgs(), complement=True)

    results = session.compare_results()
    assert results["run_mode"] == "GROUP_COMPLEMENT"
    assert results["files_matched"] == [a, c]  # listing order, not scan order
    assert results["file_groups"] == {0: {b: 0.0}}


def test_group_complement_with_nothing_ungrouped_stays_in_group_mode(tmp_path):
    session = _session_abc(tmp_path)
    a, b, c = session._file_browser.get_files()
    cm = session._compare_manager
    fake = _fake_group_run(session, groups={0: {a: 0.0, b: 0.1, c: 0.2}}, scanned=[a, b, c])
    with patch.object(cm, "run", fake):
        session._run_compare_task(cm.compare_mode, CompareArgs(), complement=True)

    assert session.compare_results()["run_mode"] == "GROUP"


def test_plain_group_run_does_not_enter_complement_mode(tmp_path):
    session = _session_abc(tmp_path)
    a, b, c = session._file_browser.get_files()
    cm = session._compare_manager
    fake = _fake_group_run(session, groups={0: {b: 0.0}}, scanned=[a, b, c])
    with patch.object(cm, "run", fake):
        session._run_compare_task(cm.compare_mode, CompareArgs(), complement=False)

    assert session.compare_results()["run_mode"] == "GROUP"


def test_run_compare_task_switches_to_the_requested_compare_mode(tmp_path):
    session = _session(tmp_path)
    cm = session._compare_manager
    target = CompareMode.SIZE if cm.compare_mode != CompareMode.SIZE else CompareMode.COLOR_MATCHING
    with patch.object(cm, "run") as run:
        session._run_compare_task(target, CompareArgs(), complement=False)
    run.assert_called_once()
    assert cm.compare_mode == target


def test_run_compare_rejects_group_complement_with_find_duplicates(tmp_path):
    session = _session(tmp_path)
    with patch.object(session._runner, "start") as start:
        with pytest.raises(ValueError):
            session.run_compare("CLIP_EMBEDDING", True, run_mode="GROUP_COMPLEMENT")
    start.assert_not_called()


def test_run_compare_rejects_a_run_mode_other_than_group_or_complement(tmp_path):
    session = _session(tmp_path)
    with patch.object(session._runner, "start") as start:
        with pytest.raises(ValueError):
            session.run_compare("CLIP_EMBEDDING", False, run_mode="SEARCH")
    start.assert_not_called()


def test_run_compare_while_one_is_running_is_a_value_error(tmp_path):
    session = _session(tmp_path)
    with patch.object(session._runner, "start", side_effect=RuntimeError("busy")):
        with pytest.raises(ValueError):
            session.run_compare("CLIP_EMBEDDING", False)


def test_run_compare_task_applies_the_managers_compare_settings(tmp_path):
    session = _session(tmp_path)
    cm = session._compare_manager
    session.set_compare_settings({
        "threshold": 0.42, "threshold_mode": "CLIP_EMBEDDING",
        "counter_limit": 7, "store_checkpoints": True,
    })
    args = CompareArgs()
    with patch.object(cm, "run") as run:
        session._run_compare_task(CompareMode.CLIP_EMBEDDING, args, complement=False)
    run.assert_called_once_with(args)
    assert args.threshold == 0.42
    assert args.counter_limit == 7
    assert args.store_checkpoints is True


def test_run_compare_task_uses_the_mode_default_threshold_after_switching(tmp_path):
    """The default threshold is per mode, so it is applied after the switch."""
    from Weidr.utils.config import config
    session = _session(tmp_path)
    args = CompareArgs()
    with patch.object(session._compare_manager, "run"):
        session._run_compare_task(CompareMode.COLOR_MATCHING, args, complement=False)
    assert args.threshold == config.color_diff_threshold


def test_run_compare_task_does_not_apply_a_threshold_set_for_another_mode(tmp_path):
    from Weidr.utils.config import config
    session = _session(tmp_path)
    session.set_compare_settings({"threshold": 0.42, "threshold_mode": "CLIP_EMBEDDING"})
    args = CompareArgs()
    with patch.object(session._compare_manager, "run"):
        session._run_compare_task(CompareMode.COLOR_MATCHING, args, complement=False)
    assert args.threshold == config.color_diff_threshold


def _composite(session, *instances):
    session.set_compare_settings({"instances": [{"compare_mode": m, **extra} for m, extra in instances]})


def test_run_compare_refuses_a_mode_for_a_composite_setup(tmp_path):
    session = _session(tmp_path)
    _composite(session, ("CLIP_EMBEDDING", {}), ("SIZE", {}))
    with patch.object(session._runner, "start") as start:
        with pytest.raises(ValueError):
            session.run_compare("CLIP_EMBEDDING", False)
    start.assert_not_called()


def test_run_compare_without_mode_runs_the_composite_setup_as_it_stands(tmp_path):
    session = _session(tmp_path)
    cm = session._compare_manager
    _composite(session, ("CLIP_EMBEDDING", {}), ("COLOR_MATCHING", {}))
    with patch.object(session._runner, "start") as start:
        session.run_compare(None, False)
    task, (compare_mode, args, _complement) = start.call_args.args
    assert compare_mode == CompareMode.CLIP_EMBEDDING
    with patch.object(cm, "run") as run:
        task(compare_mode, args, False)
    run.assert_called_once_with(args)
    assert cm.is_composite_mode()


def test_run_compare_refuses_a_composite_setup_with_instance_search_texts(tmp_path):
    session = _session(tmp_path)
    _composite(session, ("CLIP_EMBEDDING", {"search_text": "cat"}), ("SIZE", {}))
    with patch.object(session._runner, "start") as start:
        with pytest.raises(ValueError):
            session.run_compare(None, False)
        session.run_search(None, search_text="dog")
    start.assert_called_once()


def test_set_compare_settings_returns_the_resulting_settings(tmp_path):
    session = _session(tmp_path)
    result = session.set_compare_settings({"threshold": 0.5})
    assert result["threshold"] == 0.5
    assert session.get_compare_settings() == result


def test_set_compare_settings_refused_while_a_compare_runs(tmp_path):
    session = _session(tmp_path)
    with patch.object(session._runner, "is_running", return_value=True):
        with pytest.raises(ValueError):
            session.set_compare_settings({"threshold": 0.5})
    assert session._compare_manager.get_threshold() is None


def _session_abcd(tmp_path):
    for i, name in enumerate(("a.png", "b.png", "c.png", "d.png")):
        _png(tmp_path / name, (40 * i, 100, 100))
    return app_headless.HeadlessMCPSession(str(tmp_path))


def test_hide_rule_during_next_file_stops_on_the_file_after_it(tmp_path):
    """A HIDE match on b while stepping from a must land on c: the skip loop
    steps past b once, and the HIDE callback itself must not step again."""
    session = _session_abcd(tmp_path)
    a, b, c, d = session._file_browser.get_files()
    session.go_to_index(1)

    def prevalidate(media_path, get_base_dir, callbacks, force=False, get_list_path_func=None,
                    get_record_func=None):
        if media_path == b:
            callbacks.hide_callback(media_path)
            return ClassifierActionType.HIDE
        return None

    with patch.object(ClassifierActionsManager, "prevalidate_media", prevalidate):
        assert session.next_file() == c
    assert b in session._compare_manager.hidden_media


def test_compare_results_leave_out_files_that_no_longer_exist(tmp_path):
    session = _session_abcd(tmp_path)
    a, b, c, d = session._file_browser.get_files()
    cm = session._compare_manager
    groups = {0: {a: 0.0, b: 0.1}, 1: {c: 0.0, d: 0.2}, 2: {a: 0.0}}
    with patch.object(cm, "run", _fake_group_run(session, groups=groups, scanned=[a, b, c, d])):
        session._run_compare_task(cm.compare_mode, CompareArgs(), complement=False)
    cm._primary_wrapper().files_matched = [a, b]

    os.remove(b)
    results = session.compare_results()
    # Group 0 fell to one member through the removal and is dropped; group 2
    # was a one-member group as the engine returned it and is kept.
    assert results["file_groups"] == {1: {c: 0.0, d: 0.2}, 2: {a: 0.0}}
    assert results["files_matched"] == [a]


def test_load_persisted_classifier_state_restores_saved_rules():
    from Weidr.compare.classifier_action import ClassifierAction, Prevalidation

    ClassifierActionsManager.prevalidations = [Prevalidation(name="HeadlessPv", positives=["cat"])]
    ClassifierActionsManager.classifier_actions = [ClassifierAction(name="HeadlessCa", positives=["dog"])]
    ClassifierActionsManager.store_prevalidations()
    ClassifierActionsManager.store_classifier_actions()
    ClassifierActionsManager.prevalidations = []
    ClassifierActionsManager.classifier_actions = []
    try:
        app_headless.load_persisted_classifier_state()
        assert [p.name for p in ClassifierActionsManager.prevalidations] == ["HeadlessPv"]
        assert [a.name for a in ClassifierActionsManager.classifier_actions] == ["HeadlessCa"]
    finally:
        ClassifierActionsManager.classifier_actions = []


def test_prevalidations_running_follows_the_saved_directory_setting(tmp_path):
    from Weidr.utils.app_info_cache import app_info_cache

    on_dir, off_dir = tmp_path / "on", tmp_path / "off"
    for directory in (on_dir, off_dir):
        directory.mkdir()
        _png(directory / "a.png")
    app_info_cache.set(str(on_dir), "prevalidations_running", True)
    app_info_cache.set(str(off_dir), "prevalidations_running", False)

    session = app_headless.HeadlessMCPSession(str(off_dir))
    assert session.get_prevalidations_running() is False
    session.set_base_dir(str(on_dir))
    assert session.get_prevalidations_running() is True


def test_go_to_file_does_not_land_on_a_vetoed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(app_headless.config, "prevalidate_on_direct_media_display", True)
    session = _session(tmp_path)
    session._compare_manager.set_prevalidations_running(False)  # the hidden list alone vetoes
    a, b = session._file_browser.get_files()
    session.go_to_index(1)
    session._compare_manager.hidden_media.append(b)

    assert session.go_to_file(b) == a
    assert session.go_to_index(2) == a
    assert session.get_current_file() == a


def test_go_to_file_lands_on_a_vetoed_file_when_direct_display_checks_are_off(tmp_path, monkeypatch):
    monkeypatch.setattr(app_headless.config, "prevalidate_on_direct_media_display", False)
    session = _session(tmp_path)
    a, b = session._file_browser.get_files()
    session._compare_manager.hidden_media.append(b)

    assert session.go_to_file(b) == b
    assert session.get_current_file() == b


def test_set_prevalidations_running_is_remembered_for_the_directory(tmp_path):
    from Weidr.utils.app_info_cache import app_info_cache

    session = _session(tmp_path)
    session.set_prevalidations_running(False)
    assert session.get_prevalidations_running() is False
    assert app_info_cache.get(str(tmp_path), "prevalidations_running") is False
    session.set_base_dir(str(tmp_path))  # restores the directory's saved setting
    assert session.get_prevalidations_running() is False


def test_password_blocked_names_the_blocking_action(tmp_path, monkeypatch):
    from Weidr.ui.auth import password_core
    from Weidr.utils.constants import ProtectedActions

    session = _session(tmp_path)
    monkeypatch.setattr(password_core, "first_password_protected",
                        lambda actions: ProtectedActions.DELETE_MEDIA)
    assert session.password_blocked(["delete_media"]) == "delete_media"
    monkeypatch.setattr(password_core, "first_password_protected", lambda actions: None)
    assert session.password_blocked(["delete_media"]) is None


def test_run_pipeline_uses_the_non_navigating_hide_and_the_persisted_generation_type(tmp_path, monkeypatch):
    from Weidr.compare import pipeline_profile_run
    from Weidr.utils.app_info_cache import app_info_cache
    from Weidr.utils.constants import ImageGenerationType

    app_info_cache.set_meta("image_generation_mode", ImageGenerationType.IP_ADAPTER.value)
    session = _session(tmp_path)
    captured = {}
    monkeypatch.setattr(pipeline_profile_run.pipeline_runs, "start",
                        lambda name, profile, **kwargs: captured.update(kwargs, name=name, profile=profile))

    session.run_pipeline("Sorter", "Photos", continue_without_teikr=True)

    assert captured["name"] == "Sorter" and captured["profile"] == "Photos"
    assert captured["continue_without_teikr"] is True
    assert captured["fallback_generation_type"] == ImageGenerationType.IP_ADAPTER
    assert captured["hide_callback"] == session._hide_media


def test_resume_pipeline_uses_the_same_callbacks_as_run_pipeline(tmp_path, monkeypatch):
    from Weidr.compare import pipeline_profile_run
    from Weidr.utils.app_info_cache import app_info_cache
    from Weidr.utils.constants import ImageGenerationType

    app_info_cache.set_meta("image_generation_mode", ImageGenerationType.IP_ADAPTER.value)
    session = _session(tmp_path)
    captured = {}
    monkeypatch.setattr(pipeline_profile_run.pipeline_runs, "resume",
                        lambda run_id, **kwargs: captured.update(kwargs, run_id=run_id))

    session.resume_pipeline("r1", continue_without_teikr=True)

    assert captured["run_id"] == "r1"
    assert captured["continue_without_teikr"] is True
    assert captured["fallback_generation_type"] == ImageGenerationType.IP_ADAPTER
    assert captured["hide_callback"] == session._hide_media


def test_stop_pipeline_and_history_delegate(tmp_path, monkeypatch):
    from Weidr.compare import pipeline_profile_run

    session = _session(tmp_path)
    monkeypatch.setattr(pipeline_profile_run.pipeline_runs, "stop",
                        lambda run_id=None: {"status": "stopping", "run_id": run_id})
    monkeypatch.setattr(pipeline_profile_run.pipeline_runs, "history",
                        lambda limit=50: {"runs": []})

    assert session.stop_pipeline("r1") == {"status": "stopping", "run_id": "r1"}
    assert session.pipeline_history() == {"runs": []}


def test_persisted_generation_type_falls_back_to_control_net():
    from Weidr.utils.app_info_cache import app_info_cache
    from Weidr.utils.constants import ImageGenerationType

    app_info_cache.set_meta("image_generation_mode", ImageGenerationType.RENOISER.value)
    assert app_headless._persisted_image_generation_type() == ImageGenerationType.CONTROL_NET
    app_info_cache.set_meta("image_generation_mode", "not a mode")
    assert app_headless._persisted_image_generation_type() == ImageGenerationType.CONTROL_NET


# -- File list of the headless browser -------------------------------------------

def _open_csv_list(session, tmp_path):
    from Weidr.files.file_list_source import build_file_list
    from Weidr.utils.config import config

    list_path = tmp_path / "list.csv"
    a, b = str(tmp_path / "a.png"), str(tmp_path / "b.png")
    list_path.write_text(f"file,label\n{b},dog\n{a},cat\n", encoding="utf-8")
    file_list = build_file_list(str(list_path), config.file_types, path_column="file")
    session._file_browser.enable_file_list(file_list)
    return str(list_path), a, b


def test_list_lookups_without_a_list(tmp_path):
    session = _session(tmp_path)
    assert session._actions.get_open_list_path() is None
    assert session._actions.get_open_list_record(str(tmp_path / "a.png")) is None
    assert session._actions.get_open_file_list() == (None, [])
    assert session._open_list_snapshot() is None


def test_list_lookups_read_the_browsed_list(tmp_path):
    session = _session(tmp_path)
    list_path, a, b = _open_csv_list(session, tmp_path)
    assert session._actions.get_open_list_path() == list_path
    assert session._actions.get_open_list_record(a)["label"] == "cat"
    snapshot = session._open_list_snapshot()
    assert list(snapshot.paths) == [b, a]
    assert snapshot.record_for(b)["label"] == "dog"


def test_run_pipeline_passes_the_list_through(tmp_path, monkeypatch):
    from Weidr.compare import pipeline_profile_run

    seen = {}

    def fake_start(pipeline_name, profile_name, **kwargs):
        seen.update(kwargs, pipeline_name=pipeline_name, profile_name=profile_name)
        return {"status": "started"}

    monkeypatch.setattr(pipeline_profile_run.pipeline_runs, "start", fake_start)
    session = _session(tmp_path)
    session.run_pipeline("Sorter", list_path="/l.csv", filter_column="label", filter_value="cat")
    assert (seen["list_path"], seen["filter_column"], seen["filter_value"]) == ("/l.csv", "label", "cat")
    assert seen["use_open_list"] is False
    assert seen["open_list"] == session._open_list_snapshot
    assert seen["follow_moves"] == session._follow_file_list_moves


# -- File list tools (open / record / move / close / export) ---------------------

def _write_csv_list(tmp_path):
    a, b = str(tmp_path / "a.png"), str(tmp_path / "b.png")
    list_path = tmp_path / "tools.csv"
    list_path.write_text(f"file,label\n{b},dog\n{a},cat\n", encoding="utf-8")
    return str(list_path), a, b


def test_open_file_list_browses_in_list_order(tmp_path):
    session = _session(tmp_path)
    list_path, a, b = _write_csv_list(tmp_path)
    summary = session.open_file_list(list_path, path_column="file")
    assert (summary["files"], summary["path_column"]) == (2, "file")
    assert session.get_current_file() == b
    assert session.get_index() == (1, 2)
    assert session.next_file() == a
    state = session.get_file_list()
    assert state["kind"] == "file_list" and state["can_close"] is True


def test_delete_file_drops_it_from_the_open_list(tmp_path, monkeypatch):
    from Weidr.utils.config import config

    monkeypatch.setattr(config, "delete_instantly", True)
    session = _session(tmp_path)
    list_path, a, b = _write_csv_list(tmp_path)
    session.open_file_list(list_path, path_column="file")
    assert session.get_current_file() == b
    session.delete_file(b)
    assert session._file_browser.get_files() == [a]
    assert session.get_current_file() == a


def test_moved_marks_leave_the_open_list(tmp_path, monkeypatch):
    from Weidr.files.file_action import FileAction

    for name, value in (("file_marks", []), ("previous_marks", []), ("previous_action", None),
                        ("last_set_target_dir", MarkedFiles.last_set_target_dir)):
        monkeypatch.setattr(MarkedFiles, name, value)
    monkeypatch.setattr(FileAction, "action_history", FileAction.action_history[:])
    session = _session(tmp_path)
    list_path, a, b = _write_csv_list(tmp_path)
    session.open_file_list(list_path, path_column="file")
    target = tmp_path / "sorted"
    target.mkdir()
    MarkedFiles.file_marks = [b]

    session.move_marks(str(target), copy=False)

    assert (target / "b.png").is_file()
    assert session._file_browser.get_files() == [a]
    assert session.get_current_file() == a


def test_compares_run_over_the_open_list(tmp_path):
    from Weidr.utils.utils import Utils

    session = _session(tmp_path)
    _png(tmp_path / "c.png")
    list_path, a, b = _write_csv_list(tmp_path)
    session.open_file_list(list_path, path_column="file")
    with patch.object(session._runner, "start") as start:
        session.run_compare("CLIP_EMBEDDING", False)
        session.run_search("CLIP_EMBEDDING", search_text="cat")
    for call in start.call_args_list:
        args = call.args[1][1]
        assert sorted(args.file_list) == sorted([a, b])
        assert args.base_dir == Utils.get_no_directory_compare_cache_dir()


def test_compare_without_a_list_scans_the_directory(tmp_path):
    session = _session(tmp_path)
    with patch.object(session._runner, "start") as start:
        session.run_compare("CLIP_EMBEDDING", False)
    args = start.call_args.args[1][1]
    assert args.file_list == []
    assert args.base_dir == session._base_dir


def test_compare_over_a_list_without_files_is_refused(tmp_path):
    session = _session(tmp_path)
    list_path, _a, _b = _write_csv_list(tmp_path)
    session.open_file_list(list_path, path_column="file")
    with patch.object(session._file_browser, "listed_files", return_value=[]), \
            patch.object(session._runner, "start") as start:
        with pytest.raises(ValueError):
            session.run_compare("CLIP_EMBEDDING", False)
    start.assert_not_called()


def test_open_file_list_refusal(tmp_path):
    session = _session(tmp_path)
    with pytest.raises(ValueError):
        session.open_file_list(str(tmp_path / "none.csv"))
    assert session.get_file_list()["kind"] == "directory"


def test_file_record_and_close(tmp_path):
    session = _session(tmp_path)
    list_path, a, b = _write_csv_list(tmp_path)
    session.open_file_list(list_path, path_column="file")
    assert session.get_file_record()["record"] == {"label": "dog"}
    assert session.get_file_record(a)["record"] == {"label": "cat"}
    assert session.close_file_list()["kind"] == "directory"
    assert session.get_file_record(a) is None
    with pytest.raises(ValueError):
        session.close_file_list()


def test_export_file_list(tmp_path):
    session = _session(tmp_path)
    list_path, a, b = _write_csv_list(tmp_path)
    session.open_file_list(list_path, path_column="file")
    out = tmp_path / "export.csv"
    assert session.export_file_list(str(out))["rows"] == 2
    assert out.read_text(encoding="utf-8").splitlines()[0] == "current_path,file,label"
