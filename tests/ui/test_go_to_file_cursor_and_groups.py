"""UI tests for MediaNavigator.go_to_file: group hits in compare modes, and
restoring a searched window's file cursor when the file is not shown there.

Other open windows are stand-ins (SimpleNamespace around a real FileBrowser)
returned by a patched WindowManager.get_open_windows. That patch lives in a
pytest.MonkeyPatch.context() inside the test body so it is undone before the
AppWindow teardown, which iterates open windows and would trip over the
stand-ins.
"""
import os
from types import SimpleNamespace

import pytest

from Weidr.compare.compare_manager import CompareManager
from Weidr.files.file_browser import FileBrowser
from tests.ui.app_window_fixtures import _teardown_app_window, make_png
from Weidr.ui.app_window.app_window import AppWindow
from Weidr.ui.app_window.window_manager import WindowManager
from Weidr.utils.constants import CompareMode, Mode


@pytest.fixture
def no_prevalidation(monkeypatch):
    monkeypatch.setattr(CompareManager, "skip_media", lambda self, p: False)


@pytest.fixture
def temp_canvas_calls(monkeypatch):
    opened = []
    monkeypatch.setattr(
        "Weidr.ui.image.media_details.MediaDetails.open_temp_media_canvas",
        lambda **kwargs: opened.append(kwargs.get("media_path")),
    )
    return opened


@pytest.fixture
def other_dir_browser(tmp_path_factory, qtbot):
    """A real FileBrowser on a separate directory of three PNGs."""
    other_dir = tmp_path_factory.mktemp("other_window_media")
    for i, color in enumerate([(9, 9, 9), (99, 99, 99), (199, 199, 199)], start=1):
        make_png(str(other_dir / f"other{i:02d}.png"), color)
    fb = FileBrowser(directory=str(other_dir))
    fb.refresh()
    qtbot.waitUntil(
        lambda: not fb.is_incremental_loading and len(fb.get_files()) == 3,
        timeout=3000,
    )
    return fb


def _stand_in_window(file_browser, mode, find_in_groups=lambda *a, **k: (None, None)):
    return SimpleNamespace(
        window_id=object(),
        mode=mode,
        file_browser=file_browser,
        compare_manager=SimpleNamespace(
            find_file_after_comparison=find_in_groups,
            skip_media=lambda p: False,
        ),
        raise_=lambda: None,
        activateWindow=lambda: None,
        media_navigator=SimpleNamespace(create_media=lambda p: None),
    )


# ---------------------------------------------------------------------------
# Group hits
# ---------------------------------------------------------------------------

class TestGoToFileGroupHit:
    def test_group_mode_hit_shows_file_in_its_group(
        self, qtbot, compare_colors_dir, bypass_password, immediate_compare_debounce,
        no_prevalidation, temp_canvas_calls,
    ):
        win = AppWindow()
        qtbot.addWidget(win)
        win.show()
        qtbot.waitExposed(win)
        try:
            win.set_base_dir(compare_colors_dir["dir"])
            qtbot.waitUntil(lambda: win.base_dir == compare_colors_dir["dir"], timeout=3000)
            cm = win.compare_manager
            cm.set_compare_mode(CompareMode.COLOR_MATCHING)
            cm.set_threshold(15)
            immediate_compare_debounce(win.search_ctrl)
            win.sidebar_panel.search_media_path_box.clear()
            win.sidebar_panel.search_text_box.clear()
            win.search_ctrl.set_search()
            qtbot.waitUntil(lambda: not win.search_ctrl.is_compare_running(), timeout=20000)
            qtbot.waitUntil(lambda: win.mode == Mode.GROUP, timeout=2000)

            grouped = {p for group in cm.file_groups.values() for p in group}
            outside_current = sorted(grouped - set(cm.files_matched))
            assert outside_current, "fixture assumption broken: only one group"
            target = outside_current[0]
            group_before = cm.current_group_index

            result = win.media_navigator.go_to_file(search_text=os.path.basename(target))

            assert result is True
            assert temp_canvas_calls == []
            assert cm.current_group_index != group_before
            assert target in cm.files_matched
            assert cm.current_match() == target
            qtbot.waitUntil(lambda: win.media_path == target, timeout=3000)
        finally:
            _teardown_app_window(win)

    def test_group_lookup_receives_window_mode(
        self, window_with_dir, monkeypatch, temp_canvas_calls
    ):
        win, media_dir = window_with_dir
        calls = []
        monkeypatch.setattr(
            win.compare_manager, "find_file_after_comparison",
            lambda *args, **kwargs: calls.append(args) or (None, None),
        )
        win.set_mode(Mode.GROUP)

        win.media_navigator.go_to_file(search_text=os.path.join(media_dir, "img01.png"))

        assert calls and calls[0][0] == Mode.GROUP
        assert calls[0][1] == os.path.join(media_dir, "img01.png")

    def test_group_complement_skips_group_lookup(
        self, window_with_dir, monkeypatch, temp_canvas_calls
    ):
        """A group hit would load a real group into files_matched while the
        window stays in GROUP_COMPLEMENT, so the lookup is skipped and the
        file falls through to the temp canvas."""
        win, media_dir = window_with_dir
        lookups = []
        monkeypatch.setattr(
            win.compare_manager, "find_file_after_comparison",
            lambda *args, **kwargs: lookups.append(args) or (None, None),
        )
        set_group_calls = []
        monkeypatch.setattr(
            win.compare_manager, "set_current_group",
            lambda **k: set_group_calls.append(k),
        )
        win.set_mode(Mode.GROUP_COMPLEMENT)
        target = os.path.join(media_dir, "img01.png")

        result = win.media_navigator.go_to_file(search_text=target)

        assert result is True
        assert lookups == []
        assert set_group_calls == []
        assert [os.path.normpath(p) for p in temp_canvas_calls] == [os.path.normpath(target)]


# ---------------------------------------------------------------------------
# Cursor restore
# ---------------------------------------------------------------------------

class TestGoToFileCursorRestore:
    def test_not_found_anywhere_keeps_current_window_cursor(self, window_with_dir):
        win, _media_dir = window_with_dir
        fb = win.file_browser
        start_file = fb.get_files()[1]
        fb.go_to_file(start_file)

        result = win.media_navigator.go_to_file(search_text="no_such_file_anywhere.png")

        assert result is False
        assert fb.current_file() == start_file

    def test_unset_cursor_stays_unset(self, window_with_dir, tmp_path_factory, temp_canvas_calls):
        win, _media_dir = window_with_dir
        fb = win.file_browser
        with fb.cursor_lock:
            fb.file_cursor = -1
        external = str(tmp_path_factory.mktemp("external_media") / "external.png")
        make_png(external)

        win.media_navigator.go_to_file(search_text=external)

        assert fb.get_cursor() == -1

    def test_cursor_follows_file_when_list_shifts(
        self, window_with_dir, tmp_path_factory, temp_canvas_calls
    ):
        """refresh() inside go_to_file picks up a file sorted before the
        current one; the cursor is restored to the same file, not the same
        number."""
        win, media_dir = window_with_dir
        fb = win.file_browser
        start_file = next(f for f in fb.get_files() if f.endswith("img02.png"))
        fb.go_to_file(start_file)
        make_png(os.path.join(media_dir, "img00.png"))
        external = str(tmp_path_factory.mktemp("external_media") / "external.png")
        make_png(external)

        win.media_navigator.go_to_file(search_text=external)

        assert fb.current_file() == start_file

    def test_other_browse_window_cursor_kept_when_file_not_there(
        self, window_with_dir, other_dir_browser, tmp_path_factory, temp_canvas_calls
    ):
        win, _media_dir = window_with_dir
        start_file = other_dir_browser.get_files()[1]
        other_dir_browser.go_to_file(start_file)
        other = _stand_in_window(other_dir_browser, Mode.BROWSE)
        external = str(tmp_path_factory.mktemp("external_media") / "external.png")
        make_png(external)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                WindowManager, "get_open_windows", classmethod(lambda cls: [win, other])
            )
            win.media_navigator.go_to_file(search_text=external)

        assert [os.path.normpath(p) for p in temp_canvas_calls] == [os.path.normpath(external)]
        assert other_dir_browser.current_file() == start_file

    def test_other_compare_window_cursor_kept_when_file_opens_in_temp_canvas(
        self, window_with_dir, other_dir_browser, temp_canvas_calls
    ):
        win, _media_dir = window_with_dir
        files = other_dir_browser.get_files()
        start_file, target = files[0], files[2]
        other_dir_browser.go_to_file(start_file)
        other = _stand_in_window(other_dir_browser, Mode.GROUP)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                WindowManager, "get_open_windows", classmethod(lambda cls: [win, other])
            )
            result = win.media_navigator.go_to_file(search_text=os.path.basename(target))

        assert result is True
        assert temp_canvas_calls == [target]
        assert other_dir_browser.current_file() == start_file
