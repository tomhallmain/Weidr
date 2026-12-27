"""
RenameController -- renames the displayed media file, and undoes a rename.

The rename itself is files/file_rename.py. This class refuses it while other
work holds file paths, releases and redisplays the file in every open window,
and runs the reference update of related images in the background.
"""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Callable, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QProgressDialog, QWidget

from Weidr.compare import pipeline_run_service
from Weidr.files.file_action import FileAction
from Weidr.files.file_browser import count_matching_files
from Weidr.files.file_rename import (
    RenameError, check_can_rename, existing_target, forget_replaced_file, name_error,
    rename_media_file, undo_rename,
)
from Weidr.files.marked_files import MarkedFiles
from Weidr.files.related_image_references import (
    ReferenceUpdate, reference_candidates, update_references,
)
from Weidr.ui.auth.password_utils import check_password_required, require_password
from Weidr.utils.config import config
from Weidr.utils.constants import Mode, ProtectedActions
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename, paths_overlap
from Weidr.utils.translations import _, compare_running_warn, marks_transfer_running_warn

if TYPE_CHECKING:
    from Weidr.ui.app_window.app_window import AppWindow
logger = get_logger("rename_controller")

_SHUTDOWN_WAIT_MS = 5000


class _ReferenceWorker(QThread):
    """Runs one update_references() call off the UI thread."""

    succeeded = Signal(object)
    failed = Signal(str)
    progress = Signal(int)

    def __init__(self, run: Callable[[Callable[[int], None]], ReferenceUpdate], parent=None):
        super().__init__(parent)
        self._run = run

    def run(self) -> None:
        try:
            result = self._run(self.progress.emit)
        except Exception as e:
            logger.exception(_("Updating related image references failed"))
            self.failed.emit(str(e))
            return
        self.succeeded.emit(result)


class RenameController:
    # Shared by all windows: a rename in one must not overlap an update
    # started in another.
    _worker: Optional[_ReferenceWorker] = None

    def __init__(self, app_window: AppWindow):
        self._app = app_window
        self._progress: Optional[QProgressDialog] = None
        self._cancelled = threading.Event()

    def shutdown(self) -> None:
        """Stop this window's reference update before the window goes away.
        The image being written is finished first."""
        worker = RenameController._worker
        if self._progress is None or worker is None:
            return
        self._cancelled.set()
        worker.wait(_SHUTDOWN_WAIT_MS)
        self._close_progress()

    # ==================================================================
    # Entry points
    # ==================================================================
    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def rename_current_media(self, event=None) -> None:
        """Ask for a new name for the displayed file and rename it."""
        from Weidr.ui.files.rename_file_dialog_qt import RenameFileDialog

        media_path = self._displayed_file()
        if media_path is None:
            self._app.app_actions.warn(_("No media file to rename."))
            return
        refusal = self._refusal(media_path)
        if refusal:
            self._app.app_actions.warn(refusal)
            return

        done: List[tuple] = []

        def _rename(stem: str, with_references: bool) -> Optional[str]:
            extension = os.path.splitext(media_path)[1]
            error = name_error(stem, extension)
            if error:
                return error
            existing = existing_target(media_path, stem + extension)
            if existing is not None:
                error = self._replace(media_path, existing, dialog)
                if error:
                    return error
            return self._run(
                media_path,
                lambda sessions: rename_media_file(media_path, stem + extension, sessions),
                lambda action: done.append((action, with_references)),
            )

        dialog = RenameFileDialog(
            self._app, media_path, count_matching_files(os.path.dirname(media_path) or "."), _rename)
        dialog.exec()
        dialog.deleteLater()
        self._app.media_frame.setFocus()
        # After the dialog has closed, which is modal over the progress dialog.
        for action, with_references in done:
            self._announce(action)
            if with_references:
                self._update_references(action, reference_candidates(action.new_files[0]))

    def undo_rename(self, action: FileAction) -> Optional[str]:
        """Undo a rename from the action history, including the references
        changed with it. Returns why it was refused, None when it is done."""
        if not action.new_files:
            return _("Images not found")
        reversed_actions: List[FileAction] = []
        error = self._run(
            action.new_files[0],
            lambda sessions: undo_rename(action, sessions),
            reversed_actions.append,
        )
        if error:
            return error
        self._announce(reversed_actions[0])
        if action.reference_files:
            self._update_references(reversed_actions[0], list(action.reference_files))
        return None

    # ==================================================================
    # Rename
    # ==================================================================
    def _displayed_file(self) -> Optional[str]:
        navigator = self._app.media_navigator
        if (self._app.mode != Mode.BROWSE and not navigator.is_toggled_search_media()
                and not self._app.compare_manager.files_matched):
            return None
        media_path = navigator.get_active_media_filepath()
        return media_path if media_path and os.path.isfile(media_path) else None

    def _refusal(self, media_path: str) -> Optional[str]:
        """Why nothing can be renamed now: other work holds collected paths."""
        action = _("rename file")
        if MarkedFiles.is_transfer_running():
            return marks_transfer_running_warn(action)
        if MarkedFiles.is_processing_marks:
            return _("Marked files are still being processed, action not available: {0}").format(action)
        windows = self._windows()
        if any(window.is_compare_running() for window in windows):
            return compare_running_warn(action)
        if pipeline_run_service.active_run_ids():
            return _("A pipeline run is active, action not available: {0}").format(action)
        directory = os.path.dirname(os.path.abspath(media_path))
        if any(window.file_browser.is_incremental_loading
               and paths_overlap(window.file_browser.directory, directory) for window in windows):
            return _("The directory is still loading, action not available: {0}").format(action)
        if RenameController._worker is not None:
            return _("Related images are still being updated, action not available: {0}").format(action)
        return None

    def _replace(self, media_path: str, existing: str, dialog: QWidget) -> Optional[str]:
        """Delete *existing*, whose name *media_path* is to take, if the user
        agrees. It goes where the app's other deletions go. Returns why the
        name is not free, None when it is."""
        name = os.path.basename(existing)
        taken = _("A file named {0} already exists in that directory.").format(name)
        if not os.path.isfile(existing) or os.path.islink(existing):
            return taken
        refusal = self._refusal(media_path)
        if refusal:
            return refusal
        if self._app.delete_lock:
            return _("DELETE_LOCK")
        if config.delete_instantly:
            consequence = _("The existing file will be deleted permanently.")
        else:
            consequence = _("The existing file will be moved to the trash.")
        if not self._app.notification_ctrl.alert(
            _("Replace File?"),
            taken + "\n\n" + consequence + "\n" + _("Undoing the rename does not bring it back."),
            kind="askyesno", master=dialog, yes_text=_("Replace"), no_text=_("Cancel"),
        ):
            return taken
        if not check_password_required(
                [ProtectedActions.DELETE_MEDIA], dialog, app_actions=self._app.app_actions):
            return taken

        windows = self._windows()
        affected = [PathRename(path, path) for path in (media_path, existing)]
        showing = [w for w in windows if any(f.matches(w.media_path) for f in affected)]
        for window in showing:
            window.release_media_canvas()
        error = None
        try:
            check_can_rename(media_path)
        except RenameError as e:
            error = str(e)
        else:
            if not MarkedFiles.delete_file_static(existing, self._app.app_actions):
                error = _("The existing file could not be deleted: {0}").format(name)
        if error:
            for window in showing:
                window.media_navigator.redisplay_media()
            return error

        forget_replaced_file(existing)
        for window in windows:
            self._remove_deleted_file(window, existing)
        return None

    @staticmethod
    def _remove_deleted_file(window: AppWindow, path: str) -> None:
        """Take a deleted file out of the file list and groups of *window*."""
        listed = window.file_browser.listed_path(path)
        if listed is not None:
            window.refresh(removed_files=[listed])
        elif window.mode != Mode.BROWSE:
            window.file_ops_ctrl.handle_remove_files_from_groups([path])
            if window.compare_manager.has_compare():
                window.compare_manager.compare().remove_from_groups([path])
        # Removing from groups notes how to restore them, for an undone move.
        window.compare_manager.invalidate_removal_undo_snapshot()

    def _windows(self) -> List[AppWindow]:
        from Weidr.ui.app_window.window_manager import WindowManager
        windows = WindowManager.get_open_windows()
        return windows if self._app in windows else [self._app] + windows

    def _run(
        self,
        media_path: str,
        operation: Callable[[list], FileAction],
        on_renamed: Callable[[FileAction], None],
    ) -> Optional[str]:
        """Run *operation* with the file released in every window showing it.
        Returns the error; the windows then show the file as before."""
        refusal = self._refusal(media_path)
        if refusal:
            return refusal
        windows = self._windows()
        current = PathRename(media_path, media_path)
        showing = [w for w in windows if current.matches(w.media_path)]
        for window in showing:
            window.release_media_canvas()
        try:
            action = operation([(w.file_browser, w.compare_manager) for w in windows])
        except RenameError as e:
            for window in showing:
                window.media_navigator.redisplay_media()
            return str(e)

        rename = PathRename(action.original_marks[0], action.new_files[0])
        for window in windows:
            window.follow_rename(rename)
        self._follow_in_move_marks_dialog(rename)
        self._app.app_actions.store_info_cache()
        on_renamed(action)
        return None

    @staticmethod
    def _follow_in_move_marks_dialog(rename: PathRename) -> None:
        from Weidr.ui.files.marked_file_mover_qt import MarkedFileMover
        dialog = MarkedFileMover._current_window
        if dialog is not None:
            dialog._current_media = rename.apply(dialog._current_media)

    def _announce(self, action: FileAction) -> None:
        message = _("Renamed to {0}").format(os.path.basename(action.new_files[0]))
        if self._app.mode == Mode.BROWSE and self._app.file_browser.is_kept_despite_filter():
            message += "\n" + _("The file filter excludes this name, so the file is hidden once you leave it.")
        self._app.notification_ctrl.toast(message)

    # ==================================================================
    # References in related images
    # ==================================================================
    def _update_references(self, action: FileAction, candidates: List[str]) -> None:
        """Change references in *candidates*, recording the changed files on
        *action* so its undo can change them back."""
        if not candidates:
            return
        rename = PathRename(action.original_marks[0], action.new_files[0])
        # One event per run: a finished progress dialog can still report cancel.
        cancelled = self._cancelled = threading.Event()

        self._progress = QProgressDialog(
            _("Updating references in related images…"), _("Cancel"), 0, len(candidates), self._app)
        self._progress.setWindowTitle(_("Rename File"))
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setMinimumDuration(500)
        self._progress.canceled.connect(cancelled.set)

        worker = _ReferenceWorker(
            lambda report: update_references(
                rename, candidates, changed_files=action.reference_files,
                progress=report, is_cancelled=cancelled.is_set),
        )
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(self._on_references_updated)
        worker.failed.connect(self._on_references_failed)
        worker.finished.connect(RenameController._forget_worker)
        RenameController._worker = worker
        worker.start()

    @staticmethod
    def _forget_worker() -> None:
        worker, RenameController._worker = RenameController._worker, None
        if worker is not None:
            worker.deleteLater()

    def _on_progress(self, files_done: int) -> None:
        if self._progress is not None and not self._progress.wasCanceled():
            self._progress.setValue(files_done)

    def _close_progress(self) -> None:
        if self._progress is not None:
            self._progress.close()
            self._progress.deleteLater()
            self._progress = None

    def _on_references_failed(self, message: str) -> None:
        self._close_progress()
        self._app.app_actions.warn(_("The references could not be updated: {0}").format(message))

    def _on_references_updated(self, result: ReferenceUpdate) -> None:
        self._close_progress()
        for window in self._windows():
            window.file_browser.forget_file_info(result.changed)
        self._app.app_actions.store_info_cache()

        message = _("References to the file changed in {0} image(s).").format(len(result.changed))
        if result.failed:
            message += "\n" + _("{0} image(s) could not be changed, see the log.").format(len(result.failed))
        if result.cancelled:
            message += "\n" + _("Cancelled before all images were checked.")
        if result.failed or result.cancelled:
            self._app.app_actions.warn(message)
        else:
            self._app.notification_ctrl.toast(message)
