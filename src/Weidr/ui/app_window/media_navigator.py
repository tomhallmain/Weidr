"""
MediaNavigator -- media browsing logic controller.

Decides which file or page to show next (full ``MediaFrame`` viewer or
``MasonryBrowser`` grid) and coordinates slideshow timing; rendering stays
in the view widgets.
"""

from __future__ import annotations

import os
import time
import traceback
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QTimer

from Weidr.files.skip_aware_navigation import advance_past_skipped
from Weidr.ui.app_window.early_prevalidation_runner import EarlyPrevalidationRunner
from Weidr.ui.app_window.slideshow_dynamic_policy import (
    should_advance_slideshow_poll,
    skip_classic_slideshow_primary_tick,
    slideshow_poll_should_run,
)
from Weidr.utils.config import config
from Weidr.utils.constants import Direction, Mode, ViewMode
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils

if TYPE_CHECKING:
    from Weidr.compare.compare_manager import CompareManager
    from Weidr.files.file_browser import FileBrowser, SortBy
    from Weidr.ui.app_window.app_window import AppWindow
    from Weidr.ui.app_window.media_frame import MediaFrame
logger = get_logger("media_navigator")


class MediaNavigator:
    """
    Controls which media file is displayed and provides navigation
    (prev, next, home, page up/down, go-to-file, etc.).
    """

    def __init__(
        self,
        app_window: AppWindow,
        file_browser: FileBrowser,
        compare_manager: CompareManager,
        media_frame: MediaFrame,
    ):
        self._app = app_window
        self._fb = file_browser
        self._cm = compare_manager
        self._mf = media_frame
        self._slideshow_timer = QTimer(self._app)
        self._slideshow_timer.timeout.connect(self._on_slideshow_tick)
        self._slideshow_dynamic_poll_timer = QTimer(self._app)
        self._slideshow_dynamic_poll_timer.setInterval(250)
        self._slideshow_dynamic_poll_timer.timeout.connect(self._on_slideshow_dynamic_poll_tick)
        self._slideshow_media_started_monotonic: Optional[float] = None
        self._early_prevalidation = EarlyPrevalidationRunner(
            app_window, file_browser, compare_manager
        )

    # ==================================================================
    # Navigation
    # ==================================================================
    def show_prev_media(self, event=None, show_alert: bool = True) -> bool:
        """
        Navigate to the previous media file.

        In BROWSE mode, walks backward through the file browser, skipping
        files the compare manager says to skip. In compare modes, delegates
        to ``CompareManager.show_prev_media``.
        """
        self._app.direction = Direction.BACKWARD

        if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
            start_media = self._fb.current_file()
            previous_media = self._fb.previous_file()
            if self._app.media_path == previous_media and os.path.isfile(previous_media):
                return True  # already at this file (refresh case)
            # A stale directory-listing cache can momentarily still contain a
            # file that was just moved/deleted; skip past it rather than
            # trying to display something that's gone.
            previous_media = advance_past_skipped(
                self._fb, self._cm.skip_media, backward=True,
                start=start_media, current=previous_media,
            )
            try:
                self.create_media(previous_media)
                return True
            except Exception as e:
                self._app.notification_ctrl.handle_error(str(e), title=_("Exception"))
                return False

        return self._cm.show_prev_media(show_alert=show_alert)

    def show_next_media(self, event=None, show_alert: bool = True) -> bool:
        """Navigate to the next media file."""
        self._app.direction = Direction.FORWARD

        if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
            start_media = self._fb.current_file()
            next_media = self._fb.next_file()
            if self._app.media_path == next_media and os.path.isfile(next_media):
                return True  # already at this file (refresh case)
            # A stale directory-listing cache can momentarily still contain a
            # file that was just moved/deleted; skip past it rather than
            # trying to display something that's gone.
            next_media = advance_past_skipped(
                self._fb, self._cm.skip_media, backward=False,
                start=start_media, current=next_media,
            )
            try:
                self.create_media(next_media)
                return True
            except Exception as e:
                traceback.print_exc()
                self._app.notification_ctrl.handle_error(str(e), title=_("Exception"))
                return False

        return self._cm.show_next_media(show_alert=show_alert)

    def last_chosen_direction_func(self) -> None:
        """Repeat the last navigation direction."""
        if self._app.direction == Direction.BACKWARD:
            self.show_prev_media()
        elif self._app.direction == Direction.FORWARD:
            self.show_next_media()
        else:
            raise Exception(f"Direction was improperly set. Direction was {self._app.direction}")

    def home(self, event=None, last_file: bool = False) -> None:
        """Jump to the first or last file."""
        from Weidr.ui.files.marked_file_mover_qt import MarkedFiles

        if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
            current_media = self.get_active_media_filepath()
            if not self._fb.is_incremental_loading:
                self._fb.refresh()
            elif not self._fb.has_files():
                if self._fb.is_incremental_loading:
                    self._app.notification_ctrl.toast(
                        _("Directory is still loading; no files available yet.")
                    )
                else:
                    recursive_str = "" if self._fb.recursive else _(" (try setting recursive to True)")
                    self._app.notification_ctrl.toast(
                        _("No files found for current browsing settings.") + recursive_str
                    )
                return
            if current_media is None:
                if self._fb.has_files():
                    if self._fb.is_incremental_loading:
                        # NOTE: no skip/prevalidation check here — during
                        # incremental load the file list and cursor are still
                        # in flux, so direct-display prevalidation
                        # (prevalidate_on_direct_media_display) is not applied
                        # to this bootstrap display yet.
                        self.create_media(self._fb.get_files()[0])
                        current_media = self.get_active_media_filepath()
                        if current_media is None:
                            self._app.notification_ctrl.toast(
                                _("Directory is still loading; no files available yet.")
                            )
                            return
                    else:
                        raise Exception("No active media file found.")
                else:
                    raise Exception("No active media file found.")

            try:
                if last_file:
                    target = self._fb.last_file()
                    while self._cm.skip_media(target) and target != current_media:
                        target = self._fb.previous_file()
                    self.create_media(target)
                    if (len(MarkedFiles.file_marks) == 1
                            and self._fb.has_file(MarkedFiles.file_marks[0])):
                        self._app.file_marks_ctrl.add_all_marks_from_last_or_current_group()
                    self._app.direction = Direction.BACKWARD
                else:
                    target = self._fb.next_file()
                    while self._cm.skip_media(target) and target != current_media:
                        target = self._fb.next_file()
                    self.create_media(target)
            except Exception:
                traceback.print_exc()
                if self._fb.is_incremental_loading:
                    self._app.notification_ctrl.toast(
                        _("Directory is still loading; try again in a moment.")
                    )
                    return
                if not self._fb.has_files():
                    recursive_str = "" if self._fb.recursive else _(" (try setting recursive to True)")
                    self._app.notification_ctrl.toast(
                        _("No files found for current browsing settings.") + recursive_str
                    )
                    return
                raise

        elif self._cm.has_compare():
            self._app.direction = Direction.BACKWARD if last_file else Direction.FORWARD
            self._cm.show_boundary_match(last_file=last_file)

    def page_up(self, event=None) -> None:
        """Jump backward by a page of files.

        In masonry view, steps to the previous page of thumbnails instead of
        navigating the file cursor — the grid has its own page concept.
        """
        if self._app.view_mode == ViewMode.MASONRY:
            self._app.masonry_browser.prev_page()
            return

        current_media = self.get_active_media_filepath()
        if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
            prev_media = self._fb.page_up()
        else:
            prev_media = self._cm.page_up()

        while self._cm.skip_media(prev_media) and prev_media != current_media:
            if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
                prev_media = self._fb.previous_file()
            else:
                prev_media = self._cm._get_prev_media()

        self.create_media(prev_media)
        self._app.direction = Direction.BACKWARD

    def page_down(self, event=None) -> None:
        """Jump forward by a page of files.

        In masonry view, steps to the next page of thumbnails instead of
        navigating the file cursor — the grid has its own page concept.
        """
        if self._app.view_mode == ViewMode.MASONRY:
            self._app.masonry_browser.next_page()
            return

        current_media = self.get_active_media_filepath()
        if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
            next_media = self._fb.page_down()
        else:
            next_media = self._cm.page_down()

        while self._cm.skip_media(next_media) and next_media != current_media:
            if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
                next_media = self._fb.next_file()
            else:
                next_media = self._cm._get_next_media()

        self.create_media(next_media)
        self._app.direction = Direction.FORWARD

    # ==================================================================
    # Go-to-file
    # ==================================================================
    def _suppress_direct_display(self, media_path, compare_manager=None) -> bool:
        """Run prevalidations for a directly-requested file (config-gated).

        Returns True when the file must not be displayed. A matched
        prevalidation notifies through its own normal callbacks (the real
        skip_media pipeline runs, side effects included); the generic toast
        here only covers suppressions that emit nothing of their own (e.g.
        hidden files).
        """
        if not config.prevalidate_on_direct_media_display:
            return False
        cm = compare_manager if compare_manager is not None else self._cm
        if not cm.skip_media(media_path):
            return False
        self._app.notification_ctrl.toast(
            _("Not shown (prevalidation or hidden): {0}").format(
                os.path.basename(media_path)
            )
        )
        return True

    @staticmethod
    def _snapshot_cursor(file_browser: FileBrowser) -> tuple[int, Optional[str]]:
        """Capture a browser's cursor and the file at it, for _restore_cursor."""
        cursor = file_browser.get_cursor()
        current = file_browser.current_file() if cursor >= 0 else None
        return cursor, current

    @staticmethod
    def _restore_cursor(
        file_browser: FileBrowser, snapshot: tuple[int, Optional[str]]
    ) -> None:
        """Put a browser's cursor back where _snapshot_cursor found it.

        go_to_file's refresh() resets the cursor and find() moves it to the
        hit, so a window that searched but doesn't display the result would
        otherwise page on from the wrong file. The saved path is preferred
        over the saved index since refresh() can shift positions.
        """
        cursor, path = snapshot
        files = file_browser.get_files()
        with file_browser.cursor_lock:
            if path is not None and path in files:
                file_browser.file_cursor = files.index(path)
            elif cursor < 0 or not files:
                file_browser.file_cursor = cursor
            else:
                file_browser.file_cursor = min(cursor, len(files) - 1)

    def go_to_file(
        self,
        event=None,
        search_text: str = "",
        retry_with_delay: int = 0,
        exact_match: bool = True,
        closest_sort_by: Optional[SortBy] = None,
        prompt_if_filtered: bool = False,
    ) -> bool:
        """
        Navigate to a specific file by name or path.

        Searches the current window first, then other open windows. If the
        file is not found anywhere and ``search_text`` is a valid file path,
        opens it in a temporary canvas.

        *prompt_if_filtered* (set for user requests from the Go To File
        window): when ``search_text`` names an existing file that this
        window's file filter alone hides, see _go_to_filtered_out_file. The
        name-prefix, substring and closest fallbacks are not tried for it.
        """
        from Weidr.ui.image.media_details import MediaDetails
        from Weidr.ui.app_window.window_manager import WindowManager

        original_search_text = search_text
        resolved_path = Utils.get_valid_file(self._app.get_base_dir(), original_search_text)
        original_search_text_is_file = resolved_path and os.path.isfile(resolved_path)
        exact_match = exact_match or original_search_text_is_file
        if not exact_match:
            search_text = os.path.basename(search_text)

        # --- Search in current window ---
        if self._app.mode == Mode.BROWSE or self._app.search_ctrl.is_compare_running():
            cursor_snapshot = self._snapshot_cursor(self._fb)
            if not self._fb.is_incremental_loading:
                self._fb.refresh()
            if prompt_if_filtered:
                hidden = self._fb.filtered_out_path(original_search_text)
                if hidden is not None:
                    self._restore_cursor(self._fb, cursor_snapshot)
                    return self._go_to_filtered_out_file(hidden)
            if config.debug:
                logger.debug(f"Finding file in current window: {search_text}, closest sort by: {closest_sort_by}")
            media_path = self._fb.find(
                search_text=search_text,
                retry_with_delay=retry_with_delay,
                exact_match=exact_match,
                closest_sort_by=closest_sort_by,
            )
            if media_path:
                if self._suppress_direct_display(media_path):
                    self._restore_cursor(self._fb, cursor_snapshot)
                    return True
                self.create_media(media_path)
                return True
            self._restore_cursor(self._fb, cursor_snapshot)
        elif self._app.mode != Mode.GROUP_COMPLEMENT:
            media_path, group_indexes = self._cm.find_file_after_comparison(
                self._app.mode, search_text, exact_match=exact_match
            )
            if group_indexes:
                if self._suppress_direct_display(media_path):
                    return True
                self._cm.current_group_index = group_indexes[0]
                self._cm.set_current_group(start_match_index=group_indexes[1])
                return True

        # --- Search in other open windows ---
        for window in WindowManager.get_open_windows():
            if window.window_id == self._app.window_id:
                continue

            if window.mode == Mode.BROWSE:
                cursor_snapshot = self._snapshot_cursor(window.file_browser)
                if not window.file_browser.is_incremental_loading:
                    window.file_browser.refresh()
                found_path = window.file_browser.find(
                    search_text=search_text,
                    retry_with_delay=retry_with_delay,
                    exact_match=exact_match,
                    closest_sort_by=closest_sort_by,
                )
                if found_path:
                    if self._suppress_direct_display(
                        found_path, compare_manager=window.compare_manager
                    ):
                        self._restore_cursor(window.file_browser, cursor_snapshot)
                        return True
                    window.raise_()
                    window.activateWindow()
                    window.media_navigator.create_media(found_path)
                    return True
                self._restore_cursor(window.file_browser, cursor_snapshot)
            else:
                found_path, group_indexes = (None, None)
                if window.mode != Mode.GROUP_COMPLEMENT:
                    found_path, group_indexes = window.compare_manager.find_file_after_comparison(
                        window.mode, search_text, exact_match=exact_match
                    )
                if found_path and group_indexes:
                    if self._suppress_direct_display(
                        found_path, compare_manager=window.compare_manager
                    ):
                        return True
                    window.compare_manager.current_group_index = group_indexes[0]
                    window.compare_manager.set_current_group(start_match_index=group_indexes[1])
                    window.raise_()
                    window.activateWindow()
                    return True
                # If not found in compare results, search the full directory.
                # The file opens in the temp canvas, so this window's cursor
                # goes back to where it was.
                cursor_snapshot = self._snapshot_cursor(window.file_browser)
                if not window.file_browser.is_incremental_loading:
                    window.file_browser.refresh()
                found_path = window.file_browser.find(
                    search_text=search_text,
                    retry_with_delay=retry_with_delay,
                    exact_match=exact_match,
                    closest_sort_by=closest_sort_by,
                )
                self._restore_cursor(window.file_browser, cursor_snapshot)
                if found_path:
                    MediaDetails.open_temp_media_canvas(
                        master=self._app, media_path=found_path,
                        app_actions=self._app.app_actions, skip_get_window_check=True,
                    )
                    return True

        # --- File is a valid path on disk → open in temp canvas ---
        if original_search_text_is_file:
            MediaDetails.open_temp_media_canvas(
                master=self._app, media_path=resolved_path,
                app_actions=self._app.app_actions, skip_get_window_check=True,
            )
            return True

        # --- Not found anywhere ---
        self._app.notification_ctrl.alert(
            _("File not found"),
            _('No file was found for the search text: "{0}"').format(search_text),
        )
        return False

    def file_filter_hiding(self, search_text: str) -> Optional[str]:
        """This window's file filter when it alone hides the existing file
        *search_text* names, else None; the non-interactive counterpart of
        go_to_file(prompt_if_filtered=True), for MCP. A hit on the current
        list is confirmed against a fresh scan, so a file added since the
        last refresh isn't reported as hidden."""
        if self._app.mode != Mode.BROWSE and not self._app.search_ctrl.is_compare_running():
            return None
        if self._fb.filtered_out_path(search_text) is None:
            return None
        cursor_snapshot = self._snapshot_cursor(self._fb)
        self._fb.refresh()
        self._restore_cursor(self._fb, cursor_snapshot)
        if self._fb.filtered_out_path(search_text) is None:
            return None
        return self._fb.filter

    def _go_to_filtered_out_file(self, hidden: str) -> bool:
        """Show *hidden*, an existing file this window's file filter excludes.

        Another browsing window that lists the file shows it, as for any hit
        there. Otherwise the user chooses: clear the filter and go to the
        file here, open it in the temporary canvas, or cancel (returns False).
        """
        from PySide6.QtWidgets import QMessageBox
        from Weidr.ui.app_window.window_manager import WindowManager
        from Weidr.ui.image.media_details import MediaDetails

        for window in WindowManager.get_open_windows():
            if window.window_id == self._app.window_id or window.mode != Mode.BROWSE:
                continue
            browser = window.file_browser
            cursor_snapshot = self._snapshot_cursor(browser)
            if not browser.is_incremental_loading:
                browser.refresh()
            listed = browser.listed_path(hidden)
            if listed is None:
                self._restore_cursor(browser, cursor_snapshot)
                continue
            browser.go_to_file(listed)
            if self._suppress_direct_display(listed, compare_manager=window.compare_manager):
                self._restore_cursor(browser, cursor_snapshot)
                return True
            window.raise_()
            window.activateWindow()
            window.media_navigator.create_media(listed)
            return True

        choice = self._app.notification_ctrl.alert(
            _("File hidden by filter"),
            _('{0} is hidden by the current file filter "{1}".').format(
                os.path.basename(hidden), self._fb.filter
            ),
            kind="askyesnocancel",
            yes_text=_("Clear filter and go to it"),
            no_text=_("Open in viewer window"),
        )
        if choice == QMessageBox.StandardButton.Yes:
            self._app.sidebar_panel.clear_file_filter()
            listed = self._fb.listed_path(hidden)
            if listed is not None:
                self._fb.go_to_file(listed)
                if not self._suppress_direct_display(listed):
                    self.create_media(listed)
                return True
        elif choice != QMessageBox.StandardButton.No:
            return False
        MediaDetails.open_temp_media_canvas(
            master=self._app, media_path=hidden,
            app_actions=self._app.app_actions, skip_get_window_check=True,
        )
        return True

    def go_to_file_by_index(self, index: int) -> bool:
        """Navigate to a file by its index (1-based) in the file browser."""
        if self._app.mode != Mode.BROWSE:
            self._app.notification_ctrl.alert(
                _("Index navigation not available"),
                _("Index navigation is only available in BROWSE mode."),
            )
            return False

        try:
            if not self._fb.is_incremental_loading:
                self._fb.refresh()
            file_path = self._fb.go_to_index(index)
            if file_path:
                if self._suppress_direct_display(file_path):
                    return True
                self.create_media(file_path)
                return True
        except ValueError as e:
            self._app.notification_ctrl.alert(_("Invalid index"), str(e))
            return False
        except Exception as e:
            self._app.notification_ctrl.handle_error(str(e), title=_("Go To Index Error"))
            return False

        return False

    def go_to_page(self, page: int) -> bool:
        """Show the 1-based *page* of the displayed PDF/ePub."""
        page_count = self._mf.pdf_page_count()
        if page_count == 0:
            self._app.app_actions.warn(
                _("No PDF or ePub with rendered pages is displayed.")
            )
            return False
        if not 1 <= page <= page_count:
            self._app.app_actions.warn(
                _("Please enter a page number from 1 to {0}.").format(page_count)
            )
            return False
        if not self._mf.pdf_go_to_page(page - 1):
            self._app.app_actions.warn(_("Page {0} could not be displayed.").format(page))
            return False
        return True

    def go_to_previous_media(self, event=None) -> None:
        """Navigate back to the previously viewed media file."""
        if self._app.prev_media_path is not None:
            self.go_to_file(event=event, search_text=self._app.prev_media_path)

    # ==================================================================
    # Display
    # ==================================================================
    def create_media(self, media_path: str, extra_text: Optional[str] = None) -> None:
        """
        Show a media file in the main content pane of the UI.

        Updates the sidebar label, the internal path state, and refreshes
        the media-details window if open.
        """
        if not media_path:
            return
        self._mf.show_media(media_path)
        self._mf.apply_pending_blur(media_path)

        self._app.prev_media_path = self._app.media_path
        self._app.media_path = media_path
        self._slideshow_media_started_monotonic = time.monotonic()
        self._sync_slideshow_dynamic_poll_timer()
        self._restart_classic_slideshow_primary_timer_if_running()
        self._early_prevalidation.on_media_shown(media_path)
        self._show_media_name(media_path, extra_text)

        # Auto-refresh the media details window if it is open
        if self._app.app_actions.media_details_window() is not None:
            self._app.window_launcher.open_media_details(manually_keyed=False)

    def _show_media_name(self, media_path: str, extra_text: Optional[str] = None) -> None:
        relative_filepath, basename = Utils.get_relative_dirpath_split(
            self._app.base_dir, media_path
        )
        text = basename if relative_filepath == "" else relative_filepath + "\n" + basename
        if extra_text is not None:
            text += "\n" + extra_text
        self._app.sidebar_panel.update_current_media_label(text)

    def redisplay_media(self) -> None:
        """Show the current media again after release_media_canvas(), as the
        same media: not a navigation step, and a blur stays."""
        media_path = self._app.media_path
        if not media_path:
            return
        if self._mf.is_blurred():
            self._mf.request_blur(media_path)
        self._mf.show_media(media_path)
        self._mf.apply_pending_blur(media_path)

    def follow_rename(self, rename: PathRename) -> None:
        """Show the displayed file under its new name, if it was renamed."""
        self._app.prev_media_path = rename.apply(self._app.prev_media_path)
        if not rename.matches(self._app.media_path):
            return
        self._app.media_path = rename.apply(self._app.media_path)
        self.redisplay_media()
        self._show_media_name(self._app.media_path)
        if self._app.app_actions.media_details_window() is not None:
            self._app.window_launcher.open_media_details(manually_keyed=False)

    def clear_media(self) -> None:
        """Clear the currently displayed media."""
        self._mf.clear()
        self._app.sidebar_panel.update_current_media_label("")
        self._app.media_path = None
        self._slideshow_media_started_monotonic = None
        self._slideshow_dynamic_poll_timer.stop()
        self._early_prevalidation.cancel()

    def show_searched_media(self) -> None:
        """Display the media file found by the last search."""
        search_path = self._cm.search_media_path
        if config.debug:
            logger.debug(f"Search file path: {search_path}")
        if search_path is not None and search_path.strip() != "":
            if os.path.isfile(search_path):
                self.create_media(search_path, extra_text=_("(search media)"))
            else:
                logger.warning(_("Search file not found: {0}").format(search_path))
                self._app.notification_ctrl.handle_error(
                    _("Somehow, the search file is invalid")
                )

    def toggle_media_view(self) -> None:
        """While in search mode, toggle between the search media and the results."""
        if self._app.mode != Mode.SEARCH:
            return

        if self._app.is_toggled_view_matches:
            self.show_searched_media()
        else:
            self.create_media(self._cm.current_match())

        self._app.is_toggled_view_matches = not self._app.is_toggled_view_matches

    def set_toggled_view_matches(self) -> None:
        """Set the toggled view to show matches."""
        self._app.is_toggled_view_matches = True

    # ==================================================================
    # Slideshow
    # ==================================================================
    def _restart_classic_slideshow_primary_timer_if_running(self) -> None:
        """Reset the main interval so the next auto-advance is a full interval away."""
        if not self._app.slideshow_config.slideshow_running:
            return
        interval_sec = float(self._app.slideshow_config.interval_seconds)
        if interval_sec <= 0:
            interval_sec = 7.0
        interval_ms = max(1, int(interval_sec * 1000))
        self._slideshow_timer.start(interval_ms)

    def restart_slideshow_timer_after_interaction(self) -> None:
        """Give the classic slideshow interval a fresh countdown after a
        non-navigational interaction (e.g. marking/moving files) that didn't
        touch the currently displayed media.

        The interval timer runs continuously in the background and is only
        ever reset by ``create_media()``. Without this, a mark/move action on
        a *different* file still lets that ambient countdown expire while the
        user is busy, so the slideshow appears to "randomly" advance right as
        (or shortly after) they finish -- even though the file they acted on
        was never the one being displayed.
        """
        self._restart_classic_slideshow_primary_timer_if_running()

    def toggle_slideshow(self, event=None) -> None:
        """
        Toggle the slideshow on or off.

        Uses an internal QTimer for the classic slideshow mode and the
        file-check timer for "new media" mode.
        """
        self._app.slideshow_config.toggle_slideshow()
        if self._app.slideshow_config.show_new_media:
            message = _("Slideshow for new media started")
            self.stop_slideshow_timers()
        elif self._app.slideshow_config.slideshow_running:
            message = _("Slideshow started")
            self._slideshow_media_started_monotonic = time.monotonic()
            self._restart_classic_slideshow_primary_timer_if_running()
            self._sync_slideshow_dynamic_poll_timer()
            self._early_prevalidation.on_media_shown(self._app.media_path)
        else:
            message = _("Slideshows ended")
            self.stop_slideshow_timers()
            self._app.clear_new_media_queue()
        self._app.notification_ctrl.toast(message)

    def stop_slideshow_timers(self) -> None:
        """Stop classic slideshow timers (e.g. when slideshow ends from sidebar or window close)."""
        self._slideshow_timer.stop()
        self._slideshow_dynamic_poll_timer.stop()
        self._early_prevalidation.cancel()

    def shutdown_early_prevalidation(self) -> None:
        """Stop early prevalidation for good (window closing)."""
        self._early_prevalidation.shutdown()

    def _sync_slideshow_dynamic_poll_timer(self) -> None:
        if not self._app.slideshow_config.slideshow_running:
            self._slideshow_dynamic_poll_timer.stop()
            return
        path = self._app.media_path
        if slideshow_poll_should_run(self._mf, path):
            if not self._slideshow_dynamic_poll_timer.isActive():
                self._slideshow_dynamic_poll_timer.start()
        else:
            self._slideshow_dynamic_poll_timer.stop()

    def _on_slideshow_dynamic_poll_tick(self) -> None:
        if not self._app.slideshow_config.slideshow_running:
            self._slideshow_dynamic_poll_timer.stop()
            return
        path = self._app.media_path
        if not path:
            return
        if should_advance_slideshow_poll(self._mf, path, self._slideshow_media_started_monotonic):
            self.show_next_media()

    def _on_slideshow_tick(self) -> None:
        """Advance slideshow when classic slideshow mode is active."""
        if not self._app.slideshow_config.slideshow_running:
            self.stop_slideshow_timers()
            return
        base_dir = self._app.get_base_dir()
        if not base_dir or base_dir == "":
            return
        path = self._app.media_path
        if skip_classic_slideshow_primary_tick(self._mf, path):
            return
        self.show_next_media()

    # ==================================================================
    # Queries
    # ==================================================================
    def get_active_media_filepath(self) -> Optional[str]:
        """Return the path of the currently displayed media file."""
        # In browse mode, prefer the file_browser cursor
        if self._app.mode == Mode.BROWSE:
            return self._fb.current_file()

        if self.is_toggled_search_media():
            filepath = self._cm.search_media_path
        else:
            filepath = self._cm.current_match()

        return Utils.get_valid_file(self._app.get_base_dir(), filepath)

    def is_toggled_search_media(self) -> bool:
        """Return True if the toggled view is showing the search media."""
        return self._app.mode == Mode.SEARCH and not self._app.is_toggled_view_matches
