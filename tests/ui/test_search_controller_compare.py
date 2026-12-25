"""SearchController compare scheduling and mode switches (mocked CompareManager.run)."""

from Weidr.utils.constants import Mode


class TestSearchControllerCompare:
    def test_set_search_with_text_enters_search_mode(
        self, window_with_dir, bypass_password, immediate_compare_debounce, monkeypatch
    ):
        win, _ = window_with_dir
        immediate_compare_debounce(win.search_ctrl)
        monkeypatch.setattr(win.search_ctrl._cm, "validate_compare_mode", lambda *a, **k: None)
        monkeypatch.setattr(win.media_navigator, "show_searched_media", lambda: None)
        monkeypatch.setattr(win.media_frame, "setFocus", lambda: None)
        monkeypatch.setattr(win.search_ctrl._cm, "run", lambda _args: None)

        win.sidebar_panel.search_text_box.setText("cat")
        win.search_ctrl.set_search()

        assert win.mode == Mode.SEARCH

    def test_set_search_empty_keeps_browse_mode(
        self, window_with_dir, bypass_password, immediate_compare_debounce, monkeypatch
    ):
        win, _ = window_with_dir
        immediate_compare_debounce(win.search_ctrl)
        monkeypatch.setattr(win.search_ctrl._cm, "validate_compare_mode", lambda *a, **k: None)
        monkeypatch.setattr(win.media_frame, "setFocus", lambda: None)
        monkeypatch.setattr(win.search_ctrl._cm, "run", lambda _args: None)

        win.sidebar_panel.search_text_box.clear()
        win.sidebar_panel.search_text_negative_box.clear()
        win.sidebar_panel.search_media_path_box.clear()
        win.set_mode(Mode.BROWSE)
        win.search_ctrl.set_search()

        assert win.mode == Mode.BROWSE

    def test_debounced_compare_calls_compare_manager_run(
        self, window_with_dir, qtbot, bypass_password, immediate_compare_debounce, monkeypatch
    ):
        win, media_dir = window_with_dir
        immediate_compare_debounce(win.search_ctrl)
        run_calls = []
        monkeypatch.setattr(
            win.search_ctrl._cm,
            "run",
            lambda args: run_calls.append(args),
        )
        monkeypatch.setattr(win.search_ctrl._cm, "validate_compare_mode", lambda *a, **k: None)
        monkeypatch.setattr(win.media_navigator, "show_searched_media", lambda: None)
        monkeypatch.setattr(win.media_frame, "setFocus", lambda: None)

        win.sidebar_panel.search_text_box.setText("cat")
        win.search_ctrl.set_search()

        qtbot.waitUntil(lambda: len(run_calls) == 1, timeout=5000)
        assert run_calls[0].search_text == "cat"
        assert run_calls[0].base_dir == media_dir
        qtbot.waitUntil(lambda: not win.search_ctrl.is_compare_running(), timeout=5000)

    def test_sidebar_file_filter_reaches_compare_args(
        self, window_with_dir, qtbot, bypass_password, immediate_compare_debounce, monkeypatch
    ):
        """Regression: the sidebar filter field must reach CompareArgs.file_filter
        for a search the same way it does for a GROUP run -- this is the field
        Utils.is_invalid_file actually reads during get_data(); a gap here (e.g.
        it only being copied onto args after CompareManager already logged/used
        the args) would silently detach the filter box from search results."""
        win, _ = window_with_dir
        immediate_compare_debounce(win.search_ctrl)
        run_calls = []
        monkeypatch.setattr(
            win.search_ctrl._cm,
            "run",
            lambda args: run_calls.append(args),
        )
        monkeypatch.setattr(win.search_ctrl._cm, "validate_compare_mode", lambda *a, **k: None)
        monkeypatch.setattr(win.media_navigator, "show_searched_media", lambda: None)
        monkeypatch.setattr(win.media_frame, "setFocus", lambda: None)

        win.sidebar_panel.file_filter_entry.setText("*_d.*")
        win.sidebar_panel.search_text_box.setText("cat")
        win.search_ctrl.set_search()

        qtbot.waitUntil(lambda: len(run_calls) == 1, timeout=5000)
        assert run_calls[0].file_filter == "*_d.*"
        qtbot.waitUntil(lambda: not win.search_ctrl.is_compare_running(), timeout=5000)

    def test_is_compare_running_while_worker_active(
        self, window_with_dir, qtbot, bypass_password, monkeypatch
    ):
        win, _ = window_with_dir
        started = []

        def slow_run(_args):
            started.append(True)

        monkeypatch.setattr(win.search_ctrl._cm, "run", slow_run)
        monkeypatch.setattr(win.search_ctrl, "_validate_run", lambda: True)

        from Weidr.compare.compare_args import CompareArgs

        win.search_ctrl._run_with_progress(win.search_ctrl._run_compare, args=[CompareArgs()])
        qtbot.waitUntil(lambda: win.search_ctrl.is_compare_running(), timeout=2000)
        qtbot.waitUntil(
            lambda: len(started) > 0 and not win.search_ctrl.is_compare_running(),
            timeout=5000,
        )

    def test_on_success_runs_after_a_clean_run(
        self, window_with_dir, qtbot, bypass_password, monkeypatch
    ):
        from Weidr.compare.compare_args import CompareArgs

        win, _ = window_with_dir
        monkeypatch.setattr(win.search_ctrl._cm, "run", lambda _args: None)
        succeeded = []

        win.search_ctrl._run_with_progress(
            win.search_ctrl._run_compare, args=[CompareArgs()],
            on_success=lambda: succeeded.append(True),
        )
        qtbot.waitUntil(lambda: succeeded == [True], timeout=5000)
        assert not win.search_ctrl.is_compare_running()

    def test_on_success_does_not_run_after_a_failed_run(
        self, window_with_dir, qtbot, bypass_password, monkeypatch
    ):
        from Weidr.compare.compare_args import CompareArgs

        win, _ = window_with_dir

        def failing_run(_args):
            raise RuntimeError("compare failed")

        monkeypatch.setattr(win.search_ctrl._cm, "run", failing_run)
        errors = []
        monkeypatch.setattr(win.search_ctrl, "_on_worker_error", errors.append)
        succeeded = []

        win.search_ctrl._run_with_progress(
            win.search_ctrl._run_compare, args=[CompareArgs()],
            on_success=lambda: succeeded.append(True),
        )
        qtbot.waitUntil(lambda: bool(errors) and not win.search_ctrl.is_compare_running(), timeout=5000)
        assert succeeded == []
