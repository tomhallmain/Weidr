"""
Background passes over files that hold collected paths, one at a time for all
windows, and the check for other work that a change of paths must not overlap.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Callable, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QProgressDialog

from Weidr.compare import pipeline_run_service
from Weidr.files.marked_files import MarkedFiles
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import paths_overlap
from Weidr.utils.translations import _, compare_running_warn, marks_transfer_running_warn

if TYPE_CHECKING:
    from Weidr.ui.app_window.app_window import AppWindow
logger = get_logger("file_task")

_SHUTDOWN_WAIT_MS = 5000

# run(progress, is_cancelled): progress takes the files done and, where the
# total becomes known only during the run, the total.
TaskFunction = Callable[[Callable[..., None], Callable[[], bool]], Any]


class _Worker(QThread):
    progress = Signal(int, int)

    def __init__(self, run: TaskFunction, is_cancelled: Callable[[], bool]):
        super().__init__()
        self._run = run
        self._is_cancelled = is_cancelled
        self.result: Any = None
        self.error: Optional[str] = None

    def run(self) -> None:
        try:
            self.result = self._run(
                lambda done, total=-1: self.progress.emit(done, total), self._is_cancelled)
        except Exception as e:
            logger.exception(_("Background file task failed"))
            self.error = str(e) or type(e).__name__


class FileTask:
    """One function run off the UI thread behind a cancellable progress dialog."""

    _current: Optional[FileTask] = None

    @staticmethod
    def is_running() -> bool:
        return FileTask._current is not None

    @staticmethod
    def start(
        window: AppWindow,
        title: str,
        label: str,
        run: TaskFunction,
        on_done: Callable[[Any], None],
        on_failed: Callable[[str], None],
        total: int = 0,
        after_close: bool = False,
    ) -> None:
        """Run *run*; then *on_done* with its result or *on_failed* with the
        error text, on the UI thread and after the task has ended, so either
        may start the next one. When the window was closed meanwhile, they are
        called only with *after_close*, for results that concern other windows
        too. The caller checks is_running() first."""
        FileTask._current = FileTask(window, title, label, run, on_done, on_failed, total, after_close)
        FileTask._current._worker.start()

    @staticmethod
    def shutdown(window: AppWindow) -> None:
        """Stop *window*'s task before the window goes away. The file being
        worked on is finished first."""
        task = FileTask._current
        if task is None or task._window is not window:
            return
        task._cancelled.set()
        task._call_back = task._after_close
        task._worker.wait(_SHUTDOWN_WAIT_MS)
        task._close_progress()

    def __init__(self, window, title, label, run, on_done, on_failed, total, after_close) -> None:
        self._window = window
        self._on_done = on_done
        self._on_failed = on_failed
        self._after_close = after_close
        self._call_back = True
        # One event per task: a finished progress dialog can still report cancel.
        self._cancelled = threading.Event()

        self._progress: Optional[QProgressDialog] = QProgressDialog(
            label, _("Cancel"), 0, total, window)
        self._progress.setWindowTitle(title)
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setMinimumDuration(500)
        # Reaching the maximum must not hide the dialog before the task ends.
        self._progress.setAutoClose(False)
        self._progress.setAutoReset(False)
        self._progress.canceled.connect(self._cancelled.set)

        self._worker = _Worker(run, self._cancelled.is_set)
        self._worker.progress.connect(self._show_progress)
        self._worker.finished.connect(self._finish)

    def _show_progress(self, done: int, total: int) -> None:
        if self._progress is not None and not self._progress.wasCanceled():
            if total >= 0:
                self._progress.setMaximum(total)
            self._progress.setValue(done)

    def _close_progress(self) -> None:
        if self._progress is not None:
            self._progress.close()
            self._progress.deleteLater()
            self._progress = None

    def _finish(self) -> None:
        worker = self._worker
        self._close_progress()
        FileTask._current = None
        worker.deleteLater()
        if not self._call_back:
            return
        if worker.error is not None:
            self._on_failed(worker.error)
        else:
            self._on_done(worker.result)


def open_windows(app_window: AppWindow) -> List[AppWindow]:
    """Every open window, *app_window* included."""
    from Weidr.ui.app_window.window_manager import WindowManager
    windows = WindowManager.get_open_windows()
    return windows if app_window in windows else [app_window] + windows


def scan_refusal(action: str) -> Optional[str]:
    """Why *action*, which only reads files but shares the pipelines' directory
    caches or the background task, can't start now; None when it can."""
    if pipeline_run_service.active_run_ids():
        return _("A pipeline run is active, action not available: {0}").format(action)
    if FileTask.is_running():
        return _("Files are still being processed in the background, action not available: {0}").format(action)
    return None


def path_change_refusal(app_window: AppWindow, directory: str, action: str) -> Optional[str]:
    """Why *action*, which changes files in *directory*, can't start now: other
    work holds collected paths. None when it can."""
    if MarkedFiles.is_transfer_running():
        return marks_transfer_running_warn(action)
    if MarkedFiles.is_processing_marks:
        return _("Marked files are still being processed, action not available: {0}").format(action)
    windows = open_windows(app_window)
    if any(window.is_compare_running() for window in windows):
        return compare_running_warn(action)
    if any(window.file_browser.is_incremental_loading
           and paths_overlap(window.file_browser.directory, directory) for window in windows):
        return _("The directory is still loading, action not available: {0}").format(action)
    return scan_refusal(action)
