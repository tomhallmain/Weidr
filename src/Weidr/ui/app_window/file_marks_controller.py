"""FileMarksController -- mark-related operations."""

from __future__ import annotations

import os
from functools import partial
from typing import TYPE_CHECKING, Optional

from PySide6.QtWidgets import QApplication

from Weidr.files.file_action import FileAction
from Weidr.files.file_browser import FileBrowser
from Weidr.files.related_image import (
    get_downstream_related_images,
    get_downstream_files_for_sources,
    get_families_with_all_suffixes,
    get_families_with_missing_seed,
    get_related_family,
    get_sources_with_downstream_in_dir,
    parse_suffix_list,
    validate_related_image_suffix,
)
from Weidr.files.marked_files import MarkedFiles
from Weidr.ui.files.marked_file_mover_qt import MarkedFileMover
from Weidr.ui.auth.password_utils import require_password
from Weidr.utils.config import config
from Weidr.utils.constants import Mode, ProtectedActions
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _, marks_transfer_running_warn
from Weidr.utils.utils import ModifierKey, Utils

if TYPE_CHECKING:
    from Weidr.compare.compare_manager import CompareManager
    from Weidr.files.file_browser import FileBrowser
    from Weidr.ui.app_window.app_window import AppWindow
    from Weidr.ui.app_window.media_navigator import MediaNavigator
logger = get_logger("file_marks_controller")


class FileMarksController:
    """
    Owns all mark-related operations: adding/removing marks, navigating
    to marked files, copying marks, opening the move-marks window,
    and running previous/permanent mark actions.
    """

    def __init__(
        self,
        app_window: AppWindow,
        file_browser: FileBrowser,
        compare_manager: CompareManager,
        media_navigator: MediaNavigator,
    ):
        self._app = app_window
        self._fb = file_browser
        self._cm = compare_manager
        self._nav = media_navigator

    # ==================================================================
    # Mark operations
    # ==================================================================
    def add_or_remove_mark(
        self, event=None, show_toast: bool = True, filepath: Optional[str] = None
    ) -> None:
        """Toggle a mark on the current (or specified) file."""
        if not MarkedFiles.guard_mark_mutation(
            self._app.app_actions, _("Add or remove a mark")
        ):
            return
        if filepath is None:
            filepath = self._app.media_path
        if self._app.delete_lock:
            warning = _("DELETE_LOCK_MARK_STOP")
            self._app.app_actions.warn(warning)
            raise Exception(warning)
            # NOTE: Exception prevents downstream events from using empty marks

        self._check_marks(min_mark_size=0)

        if filepath in MarkedFiles.file_marks:
            MarkedFiles.file_marks.remove(filepath)
            remaining = len(MarkedFiles.file_marks)
            if MarkedFiles.mark_cursor >= remaining:
                MarkedFiles.mark_cursor = -1
            if show_toast:
                self._app.notification_ctrl.toast(
                    _("Mark removed. Remaining: {0}").format(remaining)
                )
        else:
            MarkedFiles.file_marks.append(filepath)
            if show_toast:
                self._app.notification_ctrl.toast(
                    _("Mark added. Total set: {0}").format(len(MarkedFiles.file_marks))
                )

    def add_all_marks_from_last_or_current_group(self, event=None) -> None:
        """
        Add all files from the last or current group/series to the mark list.

        In BROWSE mode, selects files between the last mark and the current media file.
        In compare modes, Alt selects all matches; otherwise selects series.
        """
        if not MarkedFiles.guard_mark_mutation(
            self._app.app_actions, _("Add marks from group")
        ):
            return
        if self._app.mode == Mode.BROWSE:
            if self._app.media_path in MarkedFiles.file_marks:
                return
            self._check_marks()
            files = self._fb.select_series(
                start_file=MarkedFiles.file_marks[-1], end_file=self._app.media_path
            )
        else:
            alt_pressed = (
                Utils.modifier_key_pressed(event, keys_to_check=[ModifierKey.ALT])
                if event is not None
                else False
            )
            if alt_pressed:
                files = list(self._cm.files_matched)
            else:
                files = self._cm.select_series(
                    start_file=MarkedFiles.file_marks[-1], end_file=self._app.media_path
                )

        MarkedFiles.add_series(files, self._app.app_actions)

        self._app.notification_ctrl.toast(
            _("Marks added. Total set: {0}").format(len(MarkedFiles.file_marks))
        )

    def go_to_mark(self, event=None) -> None:
        """Navigate to the next (or previous, if Alt is held) marked file."""
        self._check_marks()

        alt_pressed = (
            Utils.modifier_key_pressed(event, keys_to_check=[ModifierKey.ALT])
            if event is not None
            else False
        )
        marked_file, wrapped = MarkedFiles.advance_mark_cursor(backward=alt_pressed)
        if wrapped and len(MarkedFiles.file_marks) > 1:
            self._app.notification_ctrl.toast(_("First sorted mark"))

        if self._app.mode == Mode.BROWSE:
            self._fb.go_to_file(marked_file)
            self._nav.create_media(marked_file)
            if len(MarkedFiles.file_marks) == 1:
                self._app.notification_ctrl.toast(_("Only one marked file set."))
        else:
            self._nav.go_to_file(search_text=os.path.basename(marked_file))

    def copy_marks_list(self, event=None) -> None:
        """Copy the list of marked files to the clipboard."""
        clipboard = QApplication.clipboard()
        clipboard.setText(str(MarkedFiles.file_marks))

    # ==================================================================
    # Move marks window
    # ==================================================================
    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def open_move_marks_window(
        self,
        event=None,
        open_gui: bool = True,
        override_marks: Optional[list[str]] = None,
        filepath: Optional[str] = None,
    ) -> None:
        """Open the move-marks window."""
        if override_marks is None:
            override_marks = []

        self._check_marks(min_mark_size=0)

        if filepath:
            if not os.path.exists(filepath):
                self._app.notification_ctrl.alert(
                    _("Invalid file path"),
                    _("The file path {0} is invalid.").format(filepath),
                    kind="error",
                )
                return
            if not MarkedFiles.add_mark_if_not_present(
                filepath, app_actions=self._app.app_actions
            ):
                return
        else:
            filepath = self._nav.get_active_media_filepath()

        if len(override_marks) > 0:
            if not MarkedFiles.guard_mark_mutation(
                self._app.app_actions, _("Add marks")
            ):
                return
            if config.debug:
                logger.debug(_("Including marks: {0}").format(override_marks))
            MarkedFiles.file_marks.extend(override_marks)

        current_media = filepath
        single_media = False
        if len(MarkedFiles.file_marks) == 0:
            self.add_or_remove_mark(filepath=filepath)
            single_media = True

        try:
            MarkedFileMover.show_window(
                self._app,  # parent widget for the window
                open_gui,
                single_media,
                current_media,
                self._app.mode,
                self._app.app_actions,
                base_dir=self._app.get_base_dir(),
            )
        except Exception as e:
            self._app.notification_ctrl.handle_error(
                str(e), title=_("Marked Files Window Error")
            )

    # ==================================================================
    # Quick-action mark operations
    # ==================================================================
    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def run_previous_marks_action(self, event=None) -> None:
        """Re-run the previously used marks action."""
        if len(MarkedFiles.file_marks) == 0:
            self.add_or_remove_mark(show_toast=False)
        prev = FileAction.get_history_action(start_index=0)
        MarkedFileMover.run_marks_action_with_progress(
            self._app, self._nav.get_active_media_filepath(),
            MarkedFiles.run_previous_action, prev.action if prev else None,
        )

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def run_penultimate_marks_action(self, event=None) -> None:
        """Re-run the second-to-last marks action."""
        if len(MarkedFiles.file_marks) == 0:
            self.add_or_remove_mark(show_toast=False)
        prev = FileAction.get_history_action(start_index=1)
        MarkedFileMover.run_marks_action_with_progress(
            self._app, self._nav.get_active_media_filepath(),
            MarkedFiles.run_penultimate_action, prev.action if prev else None,
        )

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def run_antepenultimate_marks_action(self, event=None) -> None:
        """Re-run the third-to-last marks action."""
        if len(MarkedFiles.file_marks) == 0:
            self.add_or_remove_mark(show_toast=False)
        prev = FileAction.get_history_action(start_index=2)
        MarkedFileMover.run_marks_action_with_progress(
            self._app, self._nav.get_active_media_filepath(),
            MarkedFiles.run_antepenultimate_action, prev.action if prev else None,
        )

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def run_permanent_marks_action(self, event=None) -> None:
        """Run the permanently-configured marks action."""
        if len(MarkedFiles.file_marks) == 0:
            self.add_or_remove_mark(show_toast=False)
        perm = FileAction.permanent_action
        MarkedFileMover.run_marks_action_with_progress(
            self._app, self._nav.get_active_media_filepath(),
            MarkedFiles.run_permanent_action, perm.action if perm else None,
        )

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def run_hotkey_marks_action(
        self, number: int, shift_pressed: bool = False
    ) -> None:
        """
        Run the hotkey-bound marks action for the given digit.

        The digit and shift state are captured by the ``KeyBindingManager``
        closure rather than extracted from a UI event.
        """
        if len(MarkedFiles.file_marks) == 0:
            self.add_or_remove_mark(show_toast=False)
        hotkey = FileAction.hotkey_actions.get(number)
        move_func = hotkey.get_action(do_flip=shift_pressed) if hotkey else None
        MarkedFileMover.run_marks_action_with_progress(
            self._app, self._nav.get_active_media_filepath(),
            partial(MarkedFiles.run_hotkey_action, number=number, shift_key_pressed=shift_pressed),
            move_func,
        )

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def run_file_action_set(self, event=None) -> None:
        """Execute the currently selected file action set on the current file."""
        from Weidr.files.file_action_set import FileActionSets
        if MarkedFiles.is_transfer_running():
            self._app.app_actions.warn(
                marks_transfer_running_warn(_("Run file action set"))
            )
            return
        selected = FileActionSets.get_selected_actions()
        if not selected:
            self._app.app_actions.warn(_("No file action set actions selected."))
            return
        if len(MarkedFiles.file_marks) == 0:
            self.add_or_remove_mark(show_toast=False)
        marks_snapshot = list(MarkedFiles.file_marks)
        current_media = self._nav.get_active_media_filepath()
        copy_actions = [s for s in selected if not s.is_move()]
        move_actions = [s for s in selected if s.is_move()]
        total = len(marks_snapshot)
        with MarkedFiles.processing_marks():
            for step in copy_actions:
                progress, callback = MarkedFileMover.build_marks_progress(
                    self._app, total, Utils.copy_file
                )
                MarkedFiles.move_marks_to_dir_static(
                    self._app.app_actions,
                    target_dir=step.target,
                    move_func=Utils.copy_file,
                    files=marks_snapshot,
                    single_image=(len(marks_snapshot) == 1),
                    current_media=current_media,
                    get_target_dir_callback=MarkedFileMover.get_target_directory,
                    progress_callback=callback,
                )
                if progress is not None:
                    progress.setValue(total)
            for step in move_actions:
                progress, callback = MarkedFileMover.build_marks_progress(
                    self._app, total, Utils.move_file
                )
                MarkedFiles.move_marks_to_dir_static(
                    self._app.app_actions,
                    target_dir=step.target,
                    move_func=Utils.move_file,
                    files=marks_snapshot,
                    single_image=(len(marks_snapshot) == 1),
                    current_media=current_media,
                    get_target_dir_callback=MarkedFileMover.get_target_directory,
                    progress_callback=callback,
                )
                if progress is not None:
                    progress.setValue(total)

    def create_interpolation_gif(self, event=None) -> None:
        """Create a smooth optical-flow interpolation GIF from exactly 2 marked files."""
        MarkedFileMover.create_interpolation_gif_from_marks(self._app.app_actions)

    def _check_marks(self, min_mark_size: int = 1) -> None:
        """Validate that enough marks exist for the intended operation."""
        if len(MarkedFiles.file_marks) < min_mark_size:
            exception_text = _("NO_MARKS_SET").format(
                len(MarkedFiles.file_marks), min_mark_size
            )
            self._app.app_actions.warn(exception_text)
            raise Exception(exception_text)

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def move_to_record_folder(self, event=None, media_path: Optional[str] = None) -> None:
        """Move the current (or given) file to the folder its file list row
        names through the list's folder columns (FolderSwap). Marks are kept;
        Ctrl+Z moves the file back."""
        from Weidr.files.file_list_source import plan_folder_swap

        app_actions = self._app.app_actions
        file_list = self._app.file_browser.file_list
        if file_list is None:
            app_actions.warn(_("No file list is open."))
            return
        current_media = self._nav.get_active_media_filepath()
        path = media_path or current_media
        if not path:
            return
        plan = plan_folder_swap(file_list, path)
        if plan.refusal:
            app_actions.warn(plan.refusal)
            return
        MarkedFiles.move_file_keeping_marks(
            app_actions, path, plan.target_dir, current_media=current_media)

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def revert_last_marks_change(self, event=None) -> None:
        """Undo the last marks change."""
        if not config.use_file_paths_json:
            MarkedFileMover.undo_move_marks(self._app.app_actions)

    # ==================================================================
    # Related media / downstream marks
    # ==================================================================
    def _notify_related_result(self, message: str, action_label: str, **data) -> None:
        """Surface a related-image action outcome to the related images
        window's result area (no-op when it isn't open).

        See AppActions.report_related_images for the recognised data keys.
        """
        self._app.app_actions.report_related_images(
            message, action_label=action_label, **data
        )

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def set_marks_from_downstream_related_images(
        self,
        event=None,
        base_dir: Optional[str] = None,
        media_to_use: Optional[str] = None,
    ) -> None:
        """Set marks from downstream related images found in another directory."""
        from Weidr.ui.image.media_details import MediaDetails
        from Weidr.ui.app_window.window_manager import WindowManager

        label = _("Set marks from downstream images")

        if base_dir is None:
            window, dirs = WindowManager.get_other_window_or_self_dir(
                self._app, allow_current_window=True
            )
            if window is None:
                self._app.window_launcher.open_recent_directory_window(
                    extra_callback_args=(self.set_marks_from_downstream_related_images, dirs)
                )
                self._notify_related_result(
                    _("Waiting for a directory selection."), label, outcome="deferred")
                return
            base_dir = dirs[0]
        else:
            window = WindowManager.get_window(base_dir=base_dir)

        if media_to_use is None:
            media_to_use = (
                self._app.media_path
                if len(MarkedFiles.file_marks) != 1
                else MarkedFiles.file_marks[0]
            )

        if self._app.check_many_files(window, action=_("find related media")):
            self._notify_related_result(
                _("Cancelled: that directory has too many files."), label,
                outcome="too_many_files", source=media_to_use, base_dir=base_dir)
            return

        downstream_related_images, marks_set = MarkedFiles.set_marks_from_downstream_related_images(
            media_to_use, base_dir, self._app.app_actions, _("Set marks from related media")
        )
        if downstream_related_images is None:
            self._notify_related_result(
                _("No downstream related images found in") + f"\n{base_dir}",
                label, found=0, source=media_to_use, base_dir=base_dir,
            )
        elif not marks_set:
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", source=media_to_use, base_dir=base_dir)
        else:
            message = _("{0} file marks set").format(len(downstream_related_images))
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(
                message, label,
                found=len(downstream_related_images), source=media_to_use,
                base_dir=base_dir, files=downstream_related_images,
            )
            window.file_marks_ctrl.go_to_mark()
            window.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def set_marks_from_downstream_related_images_all_windows(self, event=None) -> None:
        """Set marks from downstream related images across all open windows.

        Multi-target generalization of set_marks_from_downstream_related_images:
        every open window's base directory (current window included,
        de-duplicated) is searched and the results are unioned. Oversized
        unconfirmed directories are skipped with a note in the summary rather
        than aborting the whole search.
        """
        from Weidr.ui.app_window.window_manager import WindowManager

        label = _("Search all open windows")
        media_to_use = (
            self._app.media_path
            if len(MarkedFiles.file_marks) != 1
            else MarkedFiles.file_marks[0]
        )
        if not media_to_use:
            message = _("No active media to search from.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_media")
            return

        searched_dirs: list[str] = []
        skipped_dirs: list[str] = []
        seen_dirs: set = set()
        found: list[str] = []
        # Post-dedup contribution per directory, so per-dir counts sum to
        # len(found) even when the same file is reachable from two windows.
        found_by_dir: dict[str, int] = {}
        seen_files: set = set()
        first_owner_window = None
        for window in WindowManager.get_open_windows():
            base_dir = getattr(window, "base_dir", None)
            if not base_dir or not os.path.isdir(base_dir):
                continue
            norm_dir = os.path.normpath(os.path.abspath(base_dir))
            if norm_dir in seen_dirs:
                continue
            seen_dirs.add(norm_dir)
            # Same size condition as check_many_files, but non-interactive:
            # skip-with-note instead of prompting/aborting per window.
            if (not window.file_browser.has_confirmed_dir()
                    and window.file_browser.is_slow_total_files(threshold=2000)):
                skipped_dirs.append(base_dir)
                continue
            downstream = get_downstream_related_images(
                media_to_use, base_dir, self._app.app_actions,
                force_refresh=True, quiet=True,
            )
            searched_dirs.append(base_dir)
            new_in_dir = 0
            for f in downstream or []:
                if f not in seen_files:
                    seen_files.add(f)
                    found.append(f)
                    new_in_dir += 1
            found_by_dir[base_dir] = new_in_dir
            if downstream and first_owner_window is None:
                first_owner_window = window

        # The headline goes to the report as-is; the detail lines are rebuilt
        # there from the payload data, so they're only assembled here for the
        # toast, which has no structured rendering of its own.
        def _detail_lines() -> list:
            lines = [_("Source: {0}").format(os.path.basename(media_to_use))]
            lines.extend(
                "  {0}: {1}".format(Utils.get_relative_dirpath(d, levels=2), count)
                for d, count in found_by_dir.items()
            )
            if skipped_dirs:
                lines.append(_("Skipped large unconfirmed directories: {0}.").format(
                    len(skipped_dirs)))
            return lines

        if not found:
            headline = _("No downstream related images found across {0} open window(s).").format(
                len(searched_dirs))
            self._app.notification_ctrl.toast("\n".join([headline] + _detail_lines()))
            self._notify_related_result(
                headline, label,
                found=0, source=media_to_use,
                searched_dirs=searched_dirs, skipped_dirs=skipped_dirs,
                found_by_dir=found_by_dir,
            )
            return

        if not MarkedFiles.guard_mark_mutation(
            self._app.app_actions, _("Set marks from related media (all windows)")
        ):
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", source=media_to_use, searched_dirs=searched_dirs)
            return
        MarkedFiles.file_marks = found
        headline = _("{0} file marks set from {1} window(s)").format(
            len(found), len(searched_dirs))
        self._app.notification_ctrl.toast("\n".join([headline] + _detail_lines()))
        self._notify_related_result(
            headline, label,
            found=len(found), source=media_to_use,
            searched_dirs=searched_dirs, skipped_dirs=skipped_dirs,
            found_by_dir=found_by_dir, files=found,
        )
        if first_owner_window is not None:
            first_owner_window.file_marks_ctrl.go_to_mark()
            first_owner_window.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_sources_with_downstream_in_dir(
        self,
        event=None,
        base_dir: Optional[str] = None,
    ) -> None:
        """Mark all files in the current dir that have a downstream image in base_dir."""
        from Weidr.ui.image.media_details import MediaDetails

        label = _("Mark sources with downstream")

        if base_dir is None:
            self._app.window_launcher.open_recent_directory_window(
                extra_callback_args=(self.mark_sources_with_downstream_in_dir, [])
            )
            self._notify_related_result(
                _("Waiting for a directory selection."), label, outcome="deferred")
            return

        source_paths = self._fb.filepaths
        if not source_paths:
            message = _("No files in current directory.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_files")
            return

        stats: dict = {}
        sources = get_sources_with_downstream_in_dir(source_paths, base_dir, stats=stats)

        if not sources:
            message = _("No source files with downstream images found in\n{0}").format(base_dir)
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(
                message, label, found=0, base_dir=base_dir,
                scanned=len(source_paths))
            return

        if not MarkedFiles.guard_mark_mutation(
            self._app.app_actions, _("Mark sources with downstream images")
        ):
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", base_dir=base_dir)
            return

        MarkedFiles.file_marks = sources
        message = _("{0} source file(s) marked").format(len(sources))
        self._app.notification_ctrl.toast(message)
        self._notify_related_result(
            message, label, found=len(sources), base_dir=base_dir,
            scanned=len(source_paths), files=sources, **stats)
        self.go_to_mark()
        self._app.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_downstream_files_in_dir(
        self,
        event=None,
        base_dir: Optional[str] = None,
    ) -> None:
        """Mark all files in base_dir that are downstream of any file in the current dir."""
        from Weidr.ui.image.media_details import MediaDetails
        from Weidr.ui.app_window.window_manager import WindowManager

        label = _("Mark downstream files")

        if base_dir is None:
            self._app.window_launcher.open_recent_directory_window(
                extra_callback_args=(self.mark_downstream_files_in_dir, [])
            )
            self._notify_related_result(
                _("Waiting for a directory selection."), label, outcome="deferred")
            return

        source_paths = self._fb.filepaths
        if not source_paths:
            message = _("No files in current directory.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_files")
            return

        stats: dict = {}
        downstream = get_downstream_files_for_sources(source_paths, base_dir, stats=stats)

        if not downstream:
            message = _("No downstream files found in\n{0}").format(base_dir)
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(
                message, label, found=0, base_dir=base_dir,
                scanned=len(source_paths))
            return

        if not MarkedFiles.guard_mark_mutation(
            self._app.app_actions, _("Mark downstream files")
        ):
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", base_dir=base_dir)
            return

        MarkedFiles.file_marks = downstream
        message = _("{0} downstream file(s) marked").format(len(downstream))
        self._app.notification_ctrl.toast(message)
        self._notify_related_result(
            message, label, found=len(downstream), base_dir=base_dir,
            scanned=len(source_paths), files=downstream, **stats)
        window = WindowManager.get_window(base_dir=base_dir)
        if window is not None:
            window.file_marks_ctrl.go_to_mark()
            window.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_files_without_related_images_in_dir(self, event=None) -> None:
        """Mark every file in the current directory that has no related image
        (as a source or as a downstream derivative) elsewhere in that same
        directory.

        Reuses get_sources_with_downstream_in_dir / get_downstream_files_for_sources
        with the current directory passed as both sides of the comparison --
        together they cover both directions of the relationship, so their
        union is every file connected to at least one other file in the dir;
        the complement is what this marks.
        """
        label = _("Mark files without related images")
        base_dir = self._app.get_base_dir()
        source_paths = self._fb.filepaths
        if not source_paths:
            message = _("No files in current directory.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_files")
            return

        related = set(get_sources_with_downstream_in_dir(source_paths, base_dir))
        related.update(get_downstream_files_for_sources(source_paths, base_dir))
        unrelated = [p for p in source_paths if p not in related]

        if not unrelated:
            message = _("Every file in the current directory has a related image.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(
                message, label, found=0, base_dir=base_dir,
                scanned=len(source_paths))
            return

        if not MarkedFiles.guard_mark_mutation(
            self._app.app_actions, _("Mark files without related images")
        ):
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", base_dir=base_dir)
            return

        MarkedFiles.file_marks = unrelated
        message = _("{0} file(s) without a related image marked").format(len(unrelated))
        self._app.notification_ctrl.toast(message)
        self._notify_related_result(
            message, label, found=len(unrelated), base_dir=base_dir,
            scanned=len(source_paths), files=unrelated)
        self.go_to_mark()
        self._app.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_families_with_all_suffixes_in_dir(
        self, event=None, suffixes_text: str = ""
    ) -> None:
        """Mark every image family in the current directory that has at least
        one related image for each suffix in *suffixes_text*.

        The whole family is marked: the seed and every related image, including
        repeats of a required suffix and members carrying other suffixes.
        """
        label = _("Mark families with all suffixes")
        suffixes, errors = parse_suffix_list(suffixes_text)
        if errors or not suffixes:
            message = "\n".join(errors) if errors else _("Enter at least one suffix.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="blocked")
            return

        base_dir = self._app.get_base_dir()
        source_paths = self._fb.filepaths
        if not source_paths:
            message = _("No files in current directory.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_files")
            return

        stats: dict = {}
        family_files = get_families_with_all_suffixes(source_paths, suffixes, stats=stats)
        suffix_list = ", ".join(suffixes)

        if not family_files:
            message = _("No image families with all of these suffixes found: {0}").format(
                suffix_list)
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(
                message, label, found=0, base_dir=base_dir,
                scanned=len(source_paths))
            return

        if not MarkedFiles.guard_mark_mutation(self._app.app_actions, label):
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", base_dir=base_dir)
            return

        MarkedFiles.file_marks = family_files
        message = _("{0} file(s) in {1} of {2} image families marked ({3})").format(
            len(family_files), stats["matched_families"], stats["families"], suffix_list)
        self._app.notification_ctrl.toast(message)
        self._notify_related_result(
            message, label, found=len(family_files), base_dir=base_dir,
            scanned=len(source_paths), files=family_files)
        self.go_to_mark()
        self._app.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_families_with_missing_seed_in_dir(
        self, event=None, min_members: int = 2, max_members: int | None = None
    ) -> None:
        """Mark every image family in the current directory whose seed is
        referenced by metadata but not in the directory, when the family
        (without the seed) has *min_members* to *max_members* images; no upper
        bound when *max_members* is None."""
        label = _("Mark families with a missing seed")
        if max_members is None:
            range_text = _("at least {0} images").format(min_members)
        else:
            range_text = _("{0} to {1} images").format(min_members, max_members)
        if min_members < 1 or (max_members is not None and max_members < min_members):
            message = _("Invalid image count range: {0}.").format(range_text)
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="blocked")
            return
        base_dir = self._app.get_base_dir()
        source_paths = self._fb.filepaths
        if not source_paths:
            message = _("No files in current directory.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_files")
            return

        stats: dict = {}
        family_files = get_families_with_missing_seed(
            source_paths, min_members=min_members, max_members=max_members, stats=stats)

        if not family_files:
            message = _(
                "No image families with a missing seed and {0} found in the current directory."
            ).format(range_text)
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(
                message, label, found=0, base_dir=base_dir,
                scanned=len(source_paths))
            return

        if not MarkedFiles.guard_mark_mutation(self._app.app_actions, label):
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", base_dir=base_dir)
            return

        MarkedFiles.file_marks = family_files
        message = _("{0} file(s) in {1} of {2} image families with a missing seed marked").format(
            len(family_files), stats["matched_families"], stats["families"])
        self._app.notification_ctrl.toast(message)
        self._notify_related_result(
            message, label, found=len(family_files), base_dir=base_dir,
            scanned=len(source_paths), files=family_files)
        self.go_to_mark()
        self._app.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_related_family_of_current(self, event=None) -> None:
        """Mark the whole related-image family of the current media within the
        current directory, whichever member is shown. Marks are replaced and
        the current media stays displayed."""
        label = _("Mark related image family")
        media_path = self._app.media_path
        if not media_path:
            message = _("No valid current media file.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_media")
            return

        base_dir = self._app.get_base_dir()
        source_paths = self._fb.filepaths
        if not source_paths:
            message = _("No files in current directory.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(message, label, outcome="no_files")
            return

        family = get_related_family(media_path, source_paths)
        if len(family) < 2:
            message = _("The current image has no related images in the current directory.")
            self._app.notification_ctrl.toast(message)
            self._notify_related_result(
                message, label, found=0, source=media_path, base_dir=base_dir,
                scanned=len(source_paths))
            return

        if not MarkedFiles.guard_mark_mutation(self._app.app_actions, label):
            self._notify_related_result(
                _("Cancelled: marks were not changed."), label,
                outcome="blocked", source=media_path, base_dir=base_dir)
            return

        MarkedFiles.file_marks = family
        message = _("{0} file(s) of the related image family marked").format(len(family))
        self._app.notification_ctrl.toast(message)
        self._notify_related_result(
            message, label, found=len(family), source=media_path,
            base_dir=base_dir, scanned=len(source_paths), files=family)
        self._app.media_frame.setFocus()

    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def set_marked_file_as_related_to_current(self, event=None) -> None:
        """Rename the single marked file to make it a named derivative of the current media.

        The marked file is renamed to <current_stem>_<suffix><marked_ext>, which
        is sufficient for the filename-pattern fallback in get_origin_basename() to
        resolve the relationship without any metadata rewrite.
        """
        from PySide6.QtWidgets import QInputDialog

        if not MarkedFiles.guard_mark_mutation(
            self._app.app_actions, _("Set related image")
        ):
            return

        if len(MarkedFiles.file_marks) != 1:
            self._app.notification_ctrl.toast(
                _("Exactly one file must be marked for this operation.")
            )
            return

        marked_path = MarkedFiles.file_marks[0]
        current_media = self._app.media_path

        if not current_media or not os.path.isfile(current_media):
            self._app.notification_ctrl.toast(_("No valid current media file."))
            return
        if not os.path.isfile(marked_path):
            self._app.notification_ctrl.toast(_("Marked file no longer exists."))
            return

        current_stem = os.path.splitext(os.path.basename(current_media))[0]
        marked_ext = os.path.splitext(marked_path)[1]
        marked_dir = os.path.dirname(marked_path)

        suffix, ok = QInputDialog.getText(
            self._app,
            _("Set as Related Image"),
            _(
                "Enter a suffix (1–8 alphanumeric characters, not purely numeric).\n"
                "The marked file will be renamed to:\n"
                "{0}_<suffix>{1}"
            ).format(current_stem, marked_ext),
        )
        if not ok:
            return

        suffix = suffix.strip()
        error = validate_related_image_suffix(suffix)
        if error:
            self._app.notification_ctrl.alert(
                _("Invalid Suffix"), error, kind="error"
            )
            return

        new_basename = f"{current_stem}_{suffix}{marked_ext}"
        new_path = os.path.join(marked_dir, new_basename)

        if os.path.exists(new_path):
            self._app.notification_ctrl.alert(
                _("File Already Exists"),
                _("A file named {0} already exists in that directory.").format(new_basename),
                kind="error",
            )
            return

        try:
            with Utils.file_operation_lock:
                os.rename(marked_path, new_path)
        except OSError as e:
            self._app.notification_ctrl.alert(
                _("Rename Failed"), str(e), kind="error"
            )
            return

        MarkedFiles.file_marks[0] = new_path
        self._app.notification_ctrl.toast(_("Renamed to {0}").format(new_basename))
        with FileBrowser.noting_moves([(marked_path, new_path)]):
            self._app.app_actions.refresh(removed_files=[marked_path])
