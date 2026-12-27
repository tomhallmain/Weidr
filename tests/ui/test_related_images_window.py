"""UI tests for RelatedImagesWindow and the all-windows downstream search.

Covers the all-windows downstream search: window construction with all
nine actions, result reporting into the persistent result area (including
stopping after close), the FileMarksController all-windows aggregation
(de-duplication, oversized-window skip, no-result path), and marking files
in the current directory that have no related image in either direction.

IMPORTANT — patch scoping: the controller tests patch
WindowManager.get_open_windows with fakes. The shared `monkeypatch` fixture
is instantiated before window_with_dir (isolated_singletons requests it), so
it undoes AFTER the AppWindow teardown — leaving the fakes visible to
AppWindow.closeEvent, which iterates open windows and accesses attributes
the fakes don't have (historically: a teardown AttributeError wrapped in a
recursive Qt eventFilter traceback whose formatting crashed the GC). All
window-level patches therefore live in a pytest.MonkeyPatch.context() inside
the test body, restored before teardown runs.
"""

import os
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QPushButton

from Weidr.files.marked_files import MarkedFiles
from Weidr.ui.app_window.window_manager import WindowManager
from Weidr.ui.files.related_images_window_qt import RelatedImagesWindow
from Weidr.utils.translations import _


def _find_related_images_window() -> RelatedImagesWindow | None:
    for w in QApplication.topLevelWidgets():
        if isinstance(w, RelatedImagesWindow) and w.isVisible():
            return w
    return None


def _close_all_related_images_windows() -> None:
    app = QApplication.instance()
    if app is None:
        return
    for widget in list(app.topLevelWidgets()):
        if isinstance(widget, RelatedImagesWindow):
            widget.close()
            widget.deleteLater()
    app.processEvents()


@pytest.fixture(autouse=True)
def _related_images_window_cleanup():
    """Delete dialogs while the parent AppWindow is still alive (same pattern
    as test_favorites_window)."""
    yield
    _close_all_related_images_windows()


def _open_window(win, qtbot) -> RelatedImagesWindow:
    win.window_launcher.open_related_images_window()
    qtbot.waitUntil(lambda: _find_related_images_window() is not None, timeout=5000)
    # Deliberately NOT qtbot.addWidget: the window is WA_DeleteOnClose, so
    # the in-test close() destroys it and qtbot's finalizer would then call
    # close() on a dead wrapper. The autouse cleanup fixture handles strays.
    return _find_related_images_window()


class TestRelatedImagesWindow:
    def test_open_lists_all_actions(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        texts = [b.text() for b in rw.findChildren(QPushButton)]
        rw.close()
        assert len(texts) == 19
        assert _("Correct references to the current directory") in texts
        assert _("Report for current stem group") in texts
        assert _("Report for all stem groups") in texts
        assert _("Mark files referring to this directory") in texts
        assert _("Mark files whose related image is not at the stored path") in texts
        assert _("Mark the largest group whose originals are now here") in texts
        assert _("Move marked files…") in texts
        assert _("Change references of marked files…") in texts
        assert _("Search all open windows for downstream images") in texts
        assert _("Mark related image family of current image") in texts
        assert _("Mark families with a missing seed in current directory") in texts
        assert _("Mark files without a related image in current directory") in texts
        assert _("Mark families with all suffixes") in texts

    def test_suffix_entry_feeds_family_action(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        calls: list = []
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                win.file_marks_ctrl, "mark_families_with_all_suffixes_in_dir",
                lambda suffixes_text="": calls.append(suffixes_text),
            )
            rw = _open_window(win, qtbot)
            rw._suffix_entry.setText("edit, up")
            rw._suffix_entry.returnPressed.emit()
            btn = next(b for b in rw.findChildren(QPushButton)
                       if b.text() == _("Mark families with all suffixes"))
            btn.click()
            rw.close()
        assert calls == ["edit, up", "edit, up"]

    def test_shows_source_window_directory(self, window_with_dir, qtbot):
        """The opener's directory is displayed — that window's current media
        is what every action sources from."""
        win, media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        text = rw._source_label.text()
        rw.close()
        assert media_dir in text

    def test_result_area_shows_reported_results(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        win.app_actions.notify_related_images_result(
            "downstream test result 123", action_label="Test Action"
        )
        text = rw._result_label.text()
        rw.close()
        assert "downstream test result 123" in text
        assert "Test Action" in text

    # The message and action_label an action reports are passed through the
    # window verbatim, so these tests hand in obviously-synthetic text and
    # assert on it literally. Only text the window itself generates from the
    # payload (outcome labels, detail lines) goes through _().
    def test_result_area_renders_payload_detail(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        win.app_actions.report_related_images(
            "detail payload result 456", action_label="Detail Test Action",
            found=14, source="/x/IMG_2201.png",
            found_by_dir={media_dir: 8}, skipped_dirs=["/x/big"],
        )
        text = rw._result_label.text()
        rw.close()
        # Detail comes from the payload, not from the message text.
        assert "detail payload result 456" in text
        assert "IMG_2201.png" in text
        assert ": 8" in text
        assert _("large unconfirmed directories skipped: {0}").format(1) in text

    def test_result_area_renders_match_provenance(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        win.app_actions.report_related_images(
            "provenance result 321", action_label="Provenance Test Action",
            found=4, base_dir=media_dir,
            by_mechanism={"metadata": 3, "stem": 1}, cached=True,
        )
        text = rw._result_label.text()
        rw.close()
        # Heuristic matches are distinguished from metadata-backed ones.
        assert _("metadata") in text and _("name prefix") in text
        assert _("from a cached scan") in text

    def test_result_area_renders_cycle_position(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        win.app_actions.report_related_images(
            "cycle result 654", action_label="Cycle Test Action",
            found=1, base_dir=media_dir, position=3, total=7,
        )
        text = rw._result_label.text()
        rw.close()
        assert _("{0} of {1} in cycle").format(3, 7) in text

    def test_result_area_labels_silent_outcome(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        win.app_actions.report_related_images(
            "silent outcome result 789", action_label="Silent Test Action",
            outcome="blocked",
        )
        text = rw._result_label.text()
        rw.close()
        # An action that ends without doing anything still leaves a line.
        assert _("cancelled") in text
        assert "Silent Test Action" in text

    def test_result_area_stops_after_close(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        rw = _open_window(win, qtbot)
        results = rw._results  # plain list, survives widget destruction
        win.app_actions.notify_related_images_result("before close message")
        assert len(results) == 1
        rw.close()  # WA_DeleteOnClose → destroyed; Qt auto-disconnects
        QApplication.processEvents()
        win.app_actions.notify_related_images_result("after close message")
        QApplication.processEvents()
        assert len(results) == 1


class TestAllWindowsDownstreamSearch:
    @staticmethod
    def _fake_secondary_window(base_dir: str, slow: bool = False):
        return SimpleNamespace(
            base_dir=base_dir,
            is_secondary=True,  # closeEvent iterates windows and reads this
            file_browser=SimpleNamespace(
                has_confirmed_dir=lambda: not slow,
                is_slow_total_files=lambda threshold=2000: slow,
            ),
            file_marks_ctrl=SimpleNamespace(go_to_mark=lambda: None),
            media_frame=SimpleNamespace(setFocus=lambda: None),
        )

    @staticmethod
    def _prepare(win, mp, results, windows, toasts):
        """Apply the window-level patches to *mp* — a MonkeyPatch.context()
        instance scoped to the test body, so everything is undone before the
        AppWindow teardown (see module docstring)."""
        mp.setattr(
            "Weidr.ui.app_window.file_marks_controller.get_downstream_related_images",
            lambda media, base_dir, aa, force_refresh=False, quiet=False:
                results.get(base_dir),
        )
        mp.setattr(
            WindowManager, "get_open_windows", classmethod(lambda cls: windows)
        )
        mp.setattr(
            win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg)
        )
        win.media_path = win.file_browser.get_files()[0]
        MarkedFiles.file_marks = []

    def test_aggregates_and_dedupes_across_windows(
        self, window_with_dir, qtbot, tmp_path
    ):
        win, media_dir = window_with_dir
        other_dir = str(tmp_path / "other")
        os.makedirs(other_dir, exist_ok=True)
        fake2 = self._fake_secondary_window(other_dir)
        toasts: list = []
        goto_calls: list = []
        reports: list = []

        def _capture(message, action_label, data):
            reports.append((message, data))

        with pytest.MonkeyPatch.context() as mp:
            self._prepare(
                win, mp,
                results={
                    media_dir: ["/x/a.png", "/x/b.png"],
                    other_dir: ["/x/b.png", "/x/c.png"],
                },
                windows=[win, fake2],
                toasts=toasts,
            )
            mp.setattr(
                win.file_marks_ctrl, "go_to_mark", lambda: goto_calls.append(True)
            )
            win.app_actions.related_images_signals().result.connect(_capture)
            try:
                win.file_marks_ctrl.set_marks_from_downstream_related_images_all_windows()
            finally:
                win.app_actions.related_images_signals().result.disconnect(_capture)

        marks = MarkedFiles.file_marks[:]
        MarkedFiles.file_marks = []  # don't leak fake paths into teardown
        assert marks == ["/x/a.png", "/x/b.png", "/x/c.png"]
        assert goto_calls  # first-result owner is the real window
        expected_window_frag = _("{0} file marks set from {1} window(s)").format(3, 2)
        assert any(expected_window_frag in t for t in toasts)
        # The structured report reaches the listener with the payload data.
        # The report message is a bare headline -- detail belongs in the
        # payload, for the window to render; the toast, which has no
        # structured rendering, still carries the detail as text.
        assert len(reports) == 1
        message, data = reports[0]
        assert expected_window_frag in message
        assert data["found"] == 3
        assert data["skipped_dirs"] == []
        # Per-directory breakdown: post-dedup contributions sum to the total
        # ("/x/b.png" counts for the first directory that yielded it).
        assert data["found_by_dir"] == {media_dir: 2, other_dir: 1}
        assert any(": 2" in t and ": 1" in t for t in toasts)
        # The source image that started the search is reported.
        assert data["source"] == win.media_path
        assert any(os.path.basename(win.media_path) in t for t in toasts)

    def test_oversized_window_skipped_not_fatal(
        self, window_with_dir, qtbot, tmp_path
    ):
        win, media_dir = window_with_dir
        other_dir = str(tmp_path / "other")
        os.makedirs(other_dir, exist_ok=True)
        fake2 = self._fake_secondary_window(other_dir, slow=True)
        toasts: list = []
        queried: list = []
        reports: list = []

        def _fake_get(media, base_dir, aa, force_refresh=False, quiet=False):
            queried.append(base_dir)
            return {media_dir: ["/x/a.png"]}.get(base_dir)

        def _capture(message, action_label, data):
            reports.append(data)

        with pytest.MonkeyPatch.context() as mp:
            self._prepare(
                win, mp, results={}, windows=[win, fake2], toasts=toasts
            )
            mp.setattr(
                "Weidr.ui.app_window.file_marks_controller.get_downstream_related_images",
                _fake_get,
            )
            mp.setattr(win.file_marks_ctrl, "go_to_mark", lambda: None)
            win.app_actions.related_images_signals().result.connect(_capture)
            try:
                win.file_marks_ctrl.set_marks_from_downstream_related_images_all_windows()
            finally:
                win.app_actions.related_images_signals().result.disconnect(_capture)

        marks = MarkedFiles.file_marks[:]
        MarkedFiles.file_marks = []  # don't leak fake paths into teardown
        assert other_dir not in queried
        assert marks == ["/x/a.png"]
        expected_skip_frag = _("Skipped large unconfirmed directories: {0}.").format(1)
        assert any(expected_skip_frag in t for t in toasts)
        # Breakdown: a skipped directory is absent from found_by_dir entirely
        # (0 would mean "searched, nothing found"), and appears in skipped_dirs.
        assert len(reports) == 1
        assert reports[0]["found_by_dir"] == {media_dir: 1}
        assert reports[0]["skipped_dirs"] == [other_dir]
        assert reports[0]["source"] == win.media_path

    def test_no_results_leaves_marks_unchanged(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        toasts: list = []

        with pytest.MonkeyPatch.context() as mp:
            self._prepare(win, mp, results={}, windows=[win], toasts=toasts)

            win.file_marks_ctrl.set_marks_from_downstream_related_images_all_windows()

        assert MarkedFiles.file_marks == []
        expected = _("No downstream related images found across {0} open window(s).").format(1)
        assert any(expected in t for t in toasts)


class TestMarkFilesWithoutRelatedImages:
    """mark_files_without_related_images_in_dir: union of
    get_sources_with_downstream_in_dir and get_downstream_files_for_sources
    (both directions of "related", searched against the current directory
    itself) gives every connected file; the complement is what gets marked.
    The two helpers are exercised against real files elsewhere
    (test_downstream_image_matching.py) -- these tests pin the controller's
    own logic: complement computation, empty-result messaging, marks
    mutation, and result reporting.
    """

    def test_marks_files_with_no_related_image_in_either_direction(
        self, window_with_dir, qtbot
    ):
        win, media_dir = window_with_dir
        files = win.file_browser.get_files()
        assert len(files) == 3
        source_related, downstream_related, isolated = files
        goto_calls: list = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "Weidr.ui.app_window.file_marks_controller.get_sources_with_downstream_in_dir",
                lambda paths, base_dir: [source_related],
            )
            mp.setattr(
                "Weidr.ui.app_window.file_marks_controller.get_downstream_files_for_sources",
                lambda paths, base_dir: [downstream_related],
            )
            mp.setattr(
                win.file_marks_ctrl, "go_to_mark", lambda: goto_calls.append(True)
            )
            MarkedFiles.file_marks = []
            win.file_marks_ctrl.mark_files_without_related_images_in_dir()
            marks = MarkedFiles.file_marks[:]
            MarkedFiles.file_marks = []

        assert marks == [isolated]
        assert goto_calls

    def test_no_unrelated_files_leaves_marks_unchanged_and_toasts(
        self, window_with_dir, qtbot
    ):
        win, media_dir = window_with_dir
        files = win.file_browser.get_files()
        toasts: list = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "Weidr.ui.app_window.file_marks_controller.get_sources_with_downstream_in_dir",
                lambda paths, base_dir: files,
            )
            mp.setattr(
                "Weidr.ui.app_window.file_marks_controller.get_downstream_files_for_sources",
                lambda paths, base_dir: [],
            )
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            MarkedFiles.file_marks = []
            win.file_marks_ctrl.mark_files_without_related_images_in_dir()
            marks = MarkedFiles.file_marks[:]

        assert marks == []
        assert toasts == [_("Every file in the current directory has a related image.")]

    def test_reports_result_with_base_dir_and_found_count(
        self, window_with_dir, qtbot
    ):
        win, media_dir = window_with_dir
        files = win.file_browser.get_files()
        reports: list = []

        def _capture(message, action_label, data):
            reports.append((message, action_label, data))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "Weidr.ui.app_window.file_marks_controller.get_sources_with_downstream_in_dir",
                lambda paths, base_dir: [],
            )
            mp.setattr(
                "Weidr.ui.app_window.file_marks_controller.get_downstream_files_for_sources",
                lambda paths, base_dir: [],
            )
            mp.setattr(win.file_marks_ctrl, "go_to_mark", lambda: None)
            MarkedFiles.file_marks = []
            win.app_actions.related_images_signals().result.connect(_capture)
            try:
                win.file_marks_ctrl.mark_files_without_related_images_in_dir()
            finally:
                win.app_actions.related_images_signals().result.disconnect(_capture)
            MarkedFiles.file_marks = []

        assert len(reports) == 1
        message, action_label, data = reports[0]
        assert action_label == _("Mark files without related images")
        assert data["found"] == len(files)
        assert data["base_dir"] == media_dir
        assert str(len(files)) in message

    def test_no_files_in_directory_toasts_and_returns(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        toasts: list = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(win.file_browser, "filepaths", [])
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            win.file_marks_ctrl.mark_files_without_related_images_in_dir()

        assert toasts == [_("No files in current directory.")]


class TestMarkFamiliesWithAllSuffixes:
    """mark_families_with_all_suffixes_in_dir: suffix parsing/validation,
    marks mutation and reporting. Family grouping itself is covered against
    real files in test_related_families.py."""

    _TARGET = "Weidr.ui.app_window.file_marks_controller.get_families_with_all_suffixes"

    def test_marks_returned_family_files_and_reports(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        files = win.file_browser.get_files()
        seen_suffixes: list = []
        reports: list = []

        def _fake(paths, suffixes, stats=None):
            seen_suffixes.append(suffixes)
            stats.update(families=3, matched_families=1)
            return files[:2]

        def _capture(message, action_label, data):
            reports.append((action_label, data))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, _fake)
            mp.setattr(win.file_marks_ctrl, "go_to_mark", lambda: None)
            MarkedFiles.file_marks = []
            win.app_actions.related_images_signals().result.connect(_capture)
            try:
                win.file_marks_ctrl.mark_families_with_all_suffixes_in_dir(
                    suffixes_text="_edit, up EDIT")
            finally:
                win.app_actions.related_images_signals().result.disconnect(_capture)
            marks = MarkedFiles.file_marks[:]
            MarkedFiles.file_marks = []

        assert seen_suffixes == [["edit", "up"]]
        assert marks == files[:2]
        assert len(reports) == 1
        action_label, data = reports[0]
        assert action_label == _("Mark families with all suffixes")
        assert data["found"] == 2
        assert data["base_dir"] == media_dir

    @pytest.mark.parametrize("text", ["", "  ,  ", "ab-c", "123"])
    def test_invalid_or_empty_suffixes_do_not_search(self, window_with_dir, qtbot, text):
        win, _media_dir = window_with_dir
        searched: list = []
        toasts: list = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, lambda *a, **kw: searched.append(True) or [])
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            MarkedFiles.file_marks = []
            win.file_marks_ctrl.mark_families_with_all_suffixes_in_dir(suffixes_text=text)

        assert searched == []
        assert MarkedFiles.file_marks == []
        assert len(toasts) == 1

    def test_no_matching_families_leaves_marks_unchanged(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        toasts: list = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, lambda paths, suffixes, stats=None: [])
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            MarkedFiles.file_marks = []
            win.file_marks_ctrl.mark_families_with_all_suffixes_in_dir(suffixes_text="edit")

        assert MarkedFiles.file_marks == []
        assert toasts == [
            _("No image families with all of these suffixes found: {0}").format("edit")]


class TestMarkFamiliesWithMissingSeed:
    """mark_families_with_missing_seed_in_dir: marks mutation and reporting.
    The selection itself is covered in test_related_families.py."""

    _TARGET = "Weidr.ui.app_window.file_marks_controller.get_families_with_missing_seed"

    def test_marks_returned_files_and_reports(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        files = win.file_browser.get_files()
        reports: list = []

        calls: list = []

        def _fake(paths, min_members=2, max_members=None, stats=None):
            calls.append((min_members, max_members))
            stats.update(families=4, matched_families=1)
            return files[:2]

        def _capture(message, action_label, data):
            reports.append((message, action_label, data))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, _fake)
            mp.setattr(win.file_marks_ctrl, "go_to_mark", lambda: None)
            MarkedFiles.file_marks = []
            win.app_actions.related_images_signals().result.connect(_capture)
            try:
                win.file_marks_ctrl.mark_families_with_missing_seed_in_dir()
            finally:
                win.app_actions.related_images_signals().result.disconnect(_capture)
            marks = MarkedFiles.file_marks[:]
            MarkedFiles.file_marks = []

        assert marks == files[:2]
        assert calls == [(2, None)]
        assert len(reports) == 1
        message, action_label, data = reports[0]
        assert action_label == _("Mark families with a missing seed")
        assert message == _(
            "{0} file(s) in {1} of {2} image families with a missing seed marked"
        ).format(2, 1, 4)
        assert data["found"] == 2
        assert data["base_dir"] == media_dir

    def test_nothing_found_leaves_marks_unchanged(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        toasts: list = []
        existing = win.file_browser.get_files()[:1]

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, lambda paths, **kwargs: [])
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            MarkedFiles.file_marks = existing[:]
            win.file_marks_ctrl.mark_families_with_missing_seed_in_dir()
            marks = MarkedFiles.file_marks[:]
            MarkedFiles.file_marks = []

        assert marks == existing
        assert toasts == [
            _("No image families with a missing seed and {0} found in the current directory.").format(
                _("at least {0} images").format(2))]

    def test_range_is_passed_and_named_when_nothing_found(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        toasts: list = []
        calls: list = []

        def _fake(paths, min_members=2, max_members=None, stats=None):
            calls.append((min_members, max_members))
            return []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, _fake)
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            win.file_marks_ctrl.mark_families_with_missing_seed_in_dir(
                min_members=3, max_members=5)

        assert calls == [(3, 5)]
        assert toasts == [
            _("No image families with a missing seed and {0} found in the current directory.").format(
                _("{0} to {1} images").format(3, 5))]

    @pytest.mark.parametrize("min_members, max_members", [(0, None), (4, 3)])
    def test_invalid_range_is_refused(self, window_with_dir, qtbot, min_members, max_members):
        win, _media_dir = window_with_dir
        toasts: list = []
        calls: list = []
        existing = win.file_browser.get_files()[:1]

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, lambda paths, **kwargs: calls.append(kwargs) or [])
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            MarkedFiles.file_marks = existing[:]
            win.file_marks_ctrl.mark_families_with_missing_seed_in_dir(
                min_members=min_members, max_members=max_members)
            marks = MarkedFiles.file_marks[:]
            MarkedFiles.file_marks = []

        assert calls == []
        assert marks == existing
        range_text = (
            _("at least {0} images").format(min_members) if max_members is None
            else _("{0} to {1} images").format(min_members, max_members))
        assert toasts == [_("Invalid image count range: {0}.").format(range_text)]

    def test_window_spin_boxes_feed_the_action(self, window_with_dir, qtbot, monkeypatch):
        win, _media_dir = window_with_dir
        monkeypatch.setattr(RelatedImagesWindow, "_missing_seed_min_value", 2)
        monkeypatch.setattr(RelatedImagesWindow, "_missing_seed_max_value", 0)
        calls: list = []
        rw = _open_window(win, qtbot)
        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(
                    win.file_marks_ctrl, "mark_families_with_missing_seed_in_dir",
                    lambda **kwargs: calls.append(kwargs))
                button = next(
                    b for b in rw.findChildren(QPushButton)
                    if b.text() == _("Mark families with a missing seed in current directory"))
                button.click()
                rw._missing_seed_min.setValue(3)
                rw._missing_seed_max.setValue(6)
                button.click()
        finally:
            rw.close()

        assert calls == [
            {"min_members": 2, "max_members": None},
            {"min_members": 3, "max_members": 6},
        ]
        # Kept for the next open of the window in this session.
        assert RelatedImagesWindow._missing_seed_min_value == 3
        assert RelatedImagesWindow._missing_seed_max_value == 6


class TestMarkRelatedFamilyOfCurrent:
    """mark_related_family_of_current: marks mutation and reporting. Family
    resolution is covered in test_related_families.py."""

    _TARGET = "Weidr.ui.app_window.file_marks_controller.get_related_family"

    def test_marks_family_of_current_media_and_stays(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        files = win.file_browser.get_files()
        calls: list = []
        reports: list = []

        def _fake(path, paths):
            calls.append(path)
            return files[:2]

        def _capture(message, action_label, data):
            reports.append((action_label, data))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, _fake)
            navigated: list = []
            mp.setattr(win.file_marks_ctrl, "go_to_mark", lambda: navigated.append(True))
            win.media_path = files[1]
            MarkedFiles.file_marks = [files[-1]]
            win.app_actions.related_images_signals().result.connect(_capture)
            try:
                win.file_marks_ctrl.mark_related_family_of_current()
            finally:
                win.app_actions.related_images_signals().result.disconnect(_capture)
            marks = MarkedFiles.file_marks[:]
            MarkedFiles.file_marks = []

        assert calls == [files[1]]
        assert marks == files[:2]
        assert navigated == []
        action_label, data = reports[0]
        assert action_label == _("Mark related image family")
        assert data["found"] == 2
        assert data["source"] == files[1]

    def test_single_member_family_leaves_marks_unchanged(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        files = win.file_browser.get_files()
        toasts: list = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(self._TARGET, lambda path, paths: [path])
            mp.setattr(win.notification_ctrl, "toast", lambda msg, **kw: toasts.append(msg))
            win.media_path = files[0]
            MarkedFiles.file_marks = []
            win.file_marks_ctrl.mark_related_family_of_current()
            marks = MarkedFiles.file_marks[:]

        assert marks == []
        assert toasts == [
            _("The current image has no related images in the current directory.")]
