"""SearchController: a window browsing a list compares the listed files
(mocked CompareManager.run)."""

import os

from Weidr.utils.utils import Utils


def _capture_runs(win, monkeypatch):
    run_calls = []
    monkeypatch.setattr(win.search_ctrl._cm, "run", lambda args: run_calls.append(args))
    return run_calls


class TestFileListCompare:
    def test_group_run_from_the_sidebar_uses_the_list(
        self, window_with_dir, qtbot, bypass_password, immediate_compare_debounce, monkeypatch
    ):
        win, media_dir = window_with_dir
        immediate_compare_debounce(win.search_ctrl)
        run_calls = _capture_runs(win, monkeypatch)
        listed = [os.path.join(media_dir, "img03.png"), os.path.join(media_dir, "img01.png")]
        win.file_browser.enable_explicit_file_list(listed)

        win.search_ctrl.run_compare()

        qtbot.waitUntil(lambda: len(run_calls) == 1, timeout=5000)
        assert sorted(run_calls[0].file_list) == sorted(listed)
        assert run_calls[0].base_dir == Utils.get_no_directory_compare_cache_dir()
        qtbot.waitUntil(lambda: not win.search_ctrl.is_compare_running(), timeout=5000)

    def test_directory_compare_is_unchanged(
        self, window_with_dir, qtbot, bypass_password, immediate_compare_debounce, monkeypatch
    ):
        win, media_dir = window_with_dir
        immediate_compare_debounce(win.search_ctrl)
        run_calls = _capture_runs(win, monkeypatch)

        win.search_ctrl.run_compare()

        qtbot.waitUntil(lambda: len(run_calls) == 1, timeout=5000)
        assert run_calls[0].file_list == []
        assert run_calls[0].base_dir == win.get_base_dir()
        qtbot.waitUntil(lambda: not win.search_ctrl.is_compare_running(), timeout=5000)

    def test_list_without_files_is_refused(
        self, window_with_dir, bypass_password, immediate_compare_debounce, monkeypatch
    ):
        win, media_dir = window_with_dir
        immediate_compare_debounce(win.search_ctrl)
        run_calls = _capture_runs(win, monkeypatch)
        alerts = []
        monkeypatch.setattr(win.notification_ctrl, "alert", lambda *a, **k: alerts.append(a))
        win.file_browser.enable_explicit_file_list([os.path.join(media_dir, "img01.png")])
        monkeypatch.setattr(win.search_ctrl._fb, "listed_files", lambda: [])

        win.search_ctrl.run_compare()

        assert len(alerts) == 1
        assert run_calls == []
        assert not win.search_ctrl.is_compare_running()
