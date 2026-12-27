"""
SearchController -- search and comparison execution logic.
"""

from __future__ import annotations

import os
import traceback
from typing import TYPE_CHECKING, Any, Callable, Optional

from PySide6.QtCore import QThread, Signal, QObject
from PySide6.QtWidgets import QFileDialog

from Weidr.compare.compare_args import CompareArgs
from Weidr.files.related_image import next_downstream_related_image
from lib.debounce_qt import QtDebouncer
from Weidr.ui.auth.password_utils import require_password
from Weidr.utils.config import config
from Weidr.utils.constants import CompareMode, ImageGenerationType, Mode, ProtectedActions, SortBy
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils

if TYPE_CHECKING:
    from Weidr.compare.compare_manager import CompareManager
    from Weidr.files.file_browser import FileBrowser
    from Weidr.ui.app_window.app_window import AppWindow
    from Weidr.ui.app_window.sidebar_panel import SidebarPanel
logger = get_logger("search_controller")


class ProgressListener:
    """Adapter that the compare engine calls to report progress."""

    def __init__(self, update_func: Callable[[str, Optional[int]], None]):
        self.update_func = update_func

    def update(self, context: str, percent_complete: Optional[int] = None) -> None:
        self.update_func(context, percent_complete)


class _CompareWorkerSignals(QObject):
    """Signals emitted by the background compare worker."""
    finished = Signal()
    error = Signal(str)
    progress = Signal(str, int)  # context, percent (-1 means indeterminate)


class _CompareWorker(QThread):
    """Runs the actual compare function in a background thread."""

    signals = _CompareWorkerSignals()

    def __init__(self, exec_func: Callable, args: list[Any], cancelled_exceptions=None):
        super().__init__()
        self._exec_func = exec_func
        self._args = args
        self.signals = _CompareWorkerSignals()
        # None keeps the long-standing behaviour of treating a cancelled
        # compare as a normal outcome. A caller running something else names
        # its own cancellation types, or passes () for none.
        self._cancelled_exceptions = cancelled_exceptions

    def run(self):
        cancelled = self._cancelled_exceptions
        if cancelled is None:
            from Weidr.compare.base_compare import CompareCancelled
            cancelled = (CompareCancelled,)
        try:
            self._exec_func(*self._args)
        except cancelled:
            pass
        except Exception as e:
            traceback.print_exc()
            self.signals.error.emit(str(e))
        finally:
            self.signals.finished.emit()


class QtTaskRunner:
    """Execution strategy backed by a QThread, for use with an event loop.

    Mirrors Weidr.utils.background_runner.ThreadedTaskRunner so the two are
    interchangeable. The difference that matters is delivery: here the
    callbacks are Qt signal connections, so they run on the GUI thread no
    matter which thread reported them -- which is exactly what the headless
    strategy has no need of, and no way to provide.

    Owns the worker's lifetime, including deleteLater(); the caller's
    on_finished is left to deal only with its own concerns.
    """

    def __init__(self) -> None:
        self._worker: Optional[_CompareWorker] = None
        self._on_finished: Optional[Callable[[], None]] = None

    def start(
        self,
        func: Callable,
        args: list[Any] = (),
        *,
        on_finished: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[str, int], None]] = None,
        cancelled_exceptions: tuple = (),
    ) -> None:
        if self._worker is not None:
            raise RuntimeError("A task is already running on this runner.")
        worker = _CompareWorker(func, list(args), cancelled_exceptions)
        if on_progress is not None:
            worker.signals.progress.connect(on_progress)
        if on_error is not None:
            worker.signals.error.connect(on_error)
        worker.signals.finished.connect(self._handle_finished)
        self._on_finished = on_finished
        self._worker = worker
        worker.start()

    def _handle_finished(self) -> None:
        worker = self._worker
        callback = self._on_finished
        # Cleared before the callback so is_running() reports False for its
        # duration, matching the threaded strategy.
        self._worker = None
        self._on_finished = None
        if worker is not None:
            worker.deleteLater()
        if callback is not None:
            callback()

    def is_running(self) -> bool:
        return self._worker is not None

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Present for interface parity; a caller with an event loop does not block.

        Waiting here would stall the GUI thread the finished signal has to be
        delivered on, so this reports whether the task is already done instead
        of blocking.
        """
        return self._worker is None

    def report_progress(self, context: str, percent_complete: Optional[int] = None) -> None:
        if self._worker is None:
            return
        self._worker.signals.progress.emit(
            context, int(percent_complete) if percent_complete is not None else -1
        )


class SearchController:
    """
    Owns everything related to search and comparison execution.
    Reads search parameters from the SidebarPanel widgets and
    delegates compare execution to CompareManager.
    """

    def __init__(
        self,
        app_window: AppWindow,
        file_browser: FileBrowser,
        compare_manager: CompareManager,
        sidebar_panel: SidebarPanel,
        task_runner=None,
    ):
        self._app = app_window
        self._fb = file_browser
        self._cm = compare_manager
        self._sidebar = sidebar_panel
        # Execution strategy for the compare run. Defaults to the QThread one
        # because this controller only exists with an event loop; injectable so
        # the same compare function can be driven without one.
        self._runner = task_runner if task_runner is not None else QtTaskRunner()
        self._pending_compare: Optional[Callable] = None
        self._debouncer = QtDebouncer(
            parent=app_window,
            delay_seconds=0.3,
            callback=self._fire_pending_compare,
        )
        self._img_gen_workers: list[_CompareWorker] = []

    def _fire_pending_compare(self) -> None:
        """Callback for the debouncer — invokes whatever compare was last scheduled."""
        fn = self._pending_compare
        self._pending_compare = None
        if fn is not None:
            fn()

    # ==================================================================
    # Search setup
    # ==================================================================
    @require_password(ProtectedActions.RUN_SEARCH)
    def set_search_for_media(self, event=None) -> None:
        """Set search mode to media search."""
        media_path = self.get_search_media_path()
        if media_path is None or media_path == "":
            if self._app.media_path is None:
                self._app.notification_ctrl.handle_error(
                    _("No media file selected."), title=_("Invalid Setting")
                )
            self._sidebar.search_media_path_box.clear()
            self._sidebar.search_media_path_box.setText(str(self._app.media_path))
        self.set_search()

    @require_password(ProtectedActions.RUN_SEARCH)
    def set_search_for_text(self, event=None) -> None:
        """Set search mode to text search."""
        search_text = self._sidebar.search_text_box.text()
        search_text_negative = self._sidebar.search_text_negative_box.text()
        if search_text.strip() == "" and search_text_negative.strip() == "":
            self._sidebar.search_text_box.setText("cat")
        self.set_search()

    @require_password(ProtectedActions.RUN_SEARCH)
    def set_negative_search_for_media(self, event=None) -> None:
        """
        Set search mode to include a negative search media file.

        Mirrors ``set_search_for_media`` behavior for the negative media input.
        """
        media_path = self.get_negative_search_media_path()
        if media_path is None or media_path == "":
            if self._app.media_path is None:
                self._app.notification_ctrl.handle_error(
                    _("No media file selected."), title=_("Invalid Setting")
                )
            self._sidebar.search_media_negative_path_box.clear()
            self._sidebar.search_media_negative_path_box.setText(str(self._app.media_path))
        self.set_search()

    def set_search(self, event=None, file_list: Optional[list] = None) -> None:
        """
        Set the search media or text using the provided UI values.
        Set the mode based on the result.

        file_list, if given, is an explicit search corpus (e.g.
        FileActionsWindow's "Search in New Window") that bypasses the usual
        directory scan -- see BaseCompare.get_files() and
        Utils.get_no_directory_compare_cache_dir(), which _run_compare()
        substitutes for base_dir in that case.
        """
        args = CompareArgs()
        if file_list:
            args.file_list = list(file_list)
        media_path = self.get_search_media_path()
        negative_media_path = self.get_negative_search_media_path()
        search_text = self._sidebar.search_text_box.text()
        search_text_negative = self._sidebar.search_text_negative_box.text()

        if search_text.strip() == "":
            search_text = None
        if search_text_negative.strip() == "":
            search_text_negative = None
        args.search_text = search_text
        args.search_text_negative = search_text_negative
        args.negative_search_media_path = negative_media_path

        if (
            args.search_text is not None
            or args.search_text_negative is not None
            or args.negative_search_media_path is not None
        ):
            self._cm.validate_compare_mode(
                CompareMode.text_search_modes(),
                _("Compare mode must be set to an embedding mode to search text embeddings"),
            )

        if media_path is not None and not os.path.isfile(media_path):
            media_path, _filter = QFileDialog.getOpenFileName(
                self._app,
                _("Select media file"),
                self._app.get_search_dir(),
                _("Media files") + " (*.jpg *.jpeg *.png *.tiff *.gif)",
            )

        if media_path is not None and media_path.strip() != "":
            base_dir = self._app.get_base_dir()
            if base_dir and media_path.startswith(base_dir):
                self._sidebar.search_media_path_box.setText(os.path.basename(media_path))
            self._app.search_dir = os.path.dirname(media_path)
            args.search_media_path = media_path
            self._cm.search_media_path = media_path
            self._app.media_navigator.show_searched_media()

        if args.not_searching():
            if self._app.mode != Mode.BROWSE:
                self._app.set_mode(Mode.GROUP)
        else:
            self._app.set_mode(Mode.SEARCH)

        self._app.media_frame.setFocus()
        self.run_compare(compare_args=args)

    # ==================================================================
    # Compare execution
    # ==================================================================
    @require_password(ProtectedActions.RUN_COMPARES)
    def run_compare(
        self,
        compare_args: Optional[CompareArgs] = None,
        find_duplicates: bool = False,
        on_success: Optional[Callable[[], None]] = None,
    ) -> None:
        """Entry point for running a comparison (debounced).

        *on_success* runs on the GUI thread once the run has finished without
        raising or being cancelled.
        """
        # A fresh CompareArgs per run: the compare engine keeps the previous
        # run's args and diffs them against the new ones to decide whether to
        # re-gather files, which a shared default instance would defeat.
        if compare_args is None:
            compare_args = CompareArgs()
        self._pending_compare = lambda: self._debounced_run_compare(
            compare_args, find_duplicates, on_success
        )
        self._debouncer.schedule()

    def refresh_compare(self, compare_args: Optional[CompareArgs] = None) -> None:
        """Re-run comparison for windows with an active compare (see WindowManager)."""
        self.run_compare(compare_args=compare_args)

    def _debounced_run_compare(
        self, compare_args: CompareArgs, find_duplicates: bool,
        on_success: Optional[Callable[[], None]] = None,
    ) -> None:
        """Actually enqueue the compare after debounce. A window browsing a
        list compares the listed files, however the compare was started."""
        if not self._validate_run():
            return
        compare_args.use_browsed_list(self._fb.listed_files(), self._fb.list_setup())
        compare_args.find_duplicates = find_duplicates
        self._run_with_progress(self._run_compare, args=[compare_args], on_success=on_success)

    def _run_with_progress(
        self, exec_func: Callable, args: list[Any] = [],
        on_success: Optional[Callable[[], None]] = None,
    ) -> None:
        """Run *exec_func* in the background while showing a progress bar.

        The runner's finished signal fires after errors and cancellations
        too, so *on_success* is gated on *exec_func* having returned.
        """
        from Weidr.compare.base_compare import CompareCancelled

        task, on_finished = exec_func, self._on_worker_finished
        if on_success is not None:
            returned = []

            def task(*task_args):
                exec_func(*task_args)
                returned.append(True)

            def on_finished():
                self._on_worker_finished()
                if returned:
                    on_success()

        self._sidebar.start_progress_bar()
        self._runner.start(
            task,
            args,
            on_finished=on_finished,
            on_error=self._on_worker_error,
            on_progress=self._on_progress,
            cancelled_exceptions=(CompareCancelled,),
        )

    def is_compare_running(self) -> bool:
        """Return True while a compare worker is active in the background."""
        return self._runner.is_running()

    def _on_worker_finished(self) -> None:
        # Worker lifetime belongs to the runner; only the progress bar is this
        # controller's to clean up.
        self._sidebar.stop_progress_bar()

    def _on_worker_error(self, error_text: str) -> None:
        self._app.notification_ctrl.alert(_("Error running compare"), error_text, kind="error")

    def _on_progress(self, context: str, percent: int) -> None:
        """Main-thread handler for progress updates from the worker."""
        if percent < 0:
            self._app.notification_ctrl.set_label_state(context)
        else:
            self._app.notification_ctrl.set_label_state(
                _("{0}: {1}% complete").format(context, percent)
            )

    def _on_img_gen_finished(self, worker: "_CompareWorker") -> None:
        try:
            self._img_gen_workers.remove(worker)
        except ValueError:
            pass
        worker.deleteLater()

    def _run_compare(self, args: CompareArgs = CompareArgs()) -> None:
        """Execute the comparison logic."""
        args.base_dir = self._app.get_base_dir()
        args.mode = self._app.mode
        args.recursive = self._fb.recursive

        if args.file_list:
            # A list compare has no base directory: its files can be anywhere.
            # The compare engine uses base_dir as a real path for its caches,
            # so list compares share a designated one; AppWindow.get_base_dir()
            # stays as it is for prevalidation's profile matching.
            args.base_dir = Utils.get_no_directory_compare_cache_dir()

        # Settings still on the controller / sidebar -- set before
        # apply_settings_to_args() below, since it logs the final args
        # (including file_filter) as part of applying its own settings.
        args.file_filter = self.get_file_filter()
        args.include_videos = config.enable_videos
        args.include_gifs = config.enable_gifs
        args.include_pdfs = config.enable_pdfs
        args.include_epubs = config.enable_epubs
        args.listener = ProgressListener(update_func=self.display_progress)
        args.app_actions = self._app.app_actions

        # Apply all compare settings from CompareManager
        self._cm.apply_settings_to_args(args)

        self._cm.run(args)

    def _validate_run(self) -> bool:
        """Validate that the current state allows running a compare."""
        listed = self._fb.listed_files()
        if listed is not None:
            if listed:
                return True
            self._app.notification_ctrl.alert(
                _("No files to compare"), _("The list this window browses has no files."), kind="error")
            return False
        base_dir = self._app.get_base_dir()
        if not base_dir or base_dir == "" or base_dir == ".":
            ok = self._app.notification_ctrl.alert(
                _("Confirm comparison"),
                _("No base directory has been set, will use current base directory of ")
                + f"{base_dir}\n\n" + _("Are you sure you want to proceed?"),
                kind="askokcancel",
            )
            return ok
        return True

    def display_progress(self, context: str, percent_complete: Optional[int] = None) -> None:
        """
        Thread-safe progress callback invoked by the compare engine.

        Emits the worker's progress signal so the update happens on the main thread.
        """
        if self._runner.is_running():
            self._runner.report_progress(context, percent_complete)
        else:
            # Fallback: called outside a worker (not expected)
            self._app.notification_ctrl.set_label_state(context)

    # ==================================================================
    # Search helpers
    # ==================================================================
    def get_search_media_path(self) -> Optional[str]:
        """Read the search media path from the sidebar entry."""
        media_path = self._sidebar.search_media_path_box.text().strip()
        if not media_path:
            self._cm.search_media_path = None
            return None
        search_file = Utils.get_valid_file(self._app.get_base_dir(), media_path)
        if search_file is None:
            search_file = Utils.get_valid_file(self._app.get_search_dir(), media_path)
            if search_file is None:
                self._app.notification_ctrl.handle_error(
                    _("Search file is not a valid file for base dir."),
                    title=_("Invalid search file"),
                )
                raise AssertionError("Search file is not a valid file.")
        return search_file

    def get_negative_search_media_path(self) -> Optional[str]:
        """Read the negative-search media path from the dedicated sidebar entry."""
        media_path = self._sidebar.search_media_negative_path_box.text().strip()
        if not media_path:
            return None
        search_file = Utils.get_valid_file(self._app.get_base_dir(), media_path)
        if search_file is None:
            search_file = Utils.get_valid_file(self._app.get_search_dir(), media_path)
            if search_file is None:
                self._app.notification_ctrl.handle_error(
                    _("Negative search file is not a valid file for base dir."),
                    title=_("Invalid negative search file"),
                )
                raise AssertionError("Negative search file is not a valid file.")
        return search_file

    def follow_rename(self, rename: PathRename) -> None:
        """Keep the search path entries on a renamed file. They hold a full
        path, or one relative to the base or search directory."""
        directories = [d for d in (self._app.get_base_dir(), self._app.get_search_dir()) if d]
        for box in (self._sidebar.search_media_path_box, self._sidebar.search_media_negative_path_box):
            text = box.text().strip()
            if text and any(rename.matches(os.path.join(d, text)) for d in directories or [""]):
                box.setText(rename.with_new_name(text))

    def get_file_filter(self) -> Optional[str]:
        """Read the file filter from the sidebar entry."""
        text = self._sidebar.file_filter_entry.text().strip()
        return text if text else None

    @require_password(ProtectedActions.RUN_SEARCH)
    def set_current_media_run_search(self, event=None, base_dir: Optional[str] = None) -> None:
        """Use the current media file as the search target and run search."""
        from Weidr.ui.app_window.window_manager import WindowManager

        if base_dir is None:
            window, dirs = WindowManager.get_other_window_or_self_dir(
                self._app, allow_current_window=True, prefer_compare_window=True
            )
            if window is None:
                self._app.window_launcher.open_recent_directory_window(
                    extra_callback_args=(self.set_current_media_run_search, dirs)
                )
                return
            base_dir = dirs[0]
        else:
            window = WindowManager.get_window(base_dir=base_dir)

        if self._app.mode == Mode.BROWSE:
            pass

        filepath = self._app.media_navigator.get_active_media_filepath()
        if filepath:
            window.search_ctrl._set_media_run_search(filepath)
        else:
            self._app.notification_ctrl.handle_error(_("Failed to get active media filepath"))

    def _set_media_run_search(self, filepath: str) -> None:
        """Set the search media path and trigger the search."""
        base_dir = self._app.get_base_dir()
        if base_dir and filepath.startswith(base_dir):
            filepath = filepath[len(base_dir) + 1 :]
        self._sidebar.search_media_path_box.setText(filepath)
        self.set_search()

    @require_password(ProtectedActions.RUN_SEARCH)
    def add_current_media_to_negative_search(self, event=None, base_dir: Optional[str] = None) -> None:
        """Add the current media file to the negative search list."""
        from Weidr.ui.app_window.window_manager import WindowManager

        filepath = self._app.media_navigator.get_active_media_filepath()
        if filepath:
            if base_dir is None:
                window, dirs = WindowManager.get_other_window_or_self_dir(
                    self._app, allow_current_window=True, prefer_compare_window=True
                )
                if window is None:
                    self._app.window_launcher.open_recent_directory_window(
                        extra_callback_args=(self.add_current_media_to_negative_search, dirs)
                    )
                    return
                base_dir = dirs[0]
            else:
                window = WindowManager.get_window(base_dir=base_dir)
            window.search_ctrl.negative_media_search(filepath)
        else:
            self._app.notification_ctrl.handle_error(_("Failed to get active media filepath"))

    def negative_media_search(self, filepath: str) -> None:
        """Set up a negative media search."""
        base_dir = self._app.get_base_dir()
        display_path = filepath
        if base_dir and filepath.startswith(base_dir):
            display_path = filepath[len(base_dir) + 1 :]
        self._sidebar.search_media_negative_path_box.clear()
        self._sidebar.search_media_negative_path_box.setText(display_path)
        self.set_search()

    def next_text_embedding_preset(self, event=None) -> None:
        """Cycle to the next text embedding search preset."""
        preset = config.next_text_embedding_search_preset()
        if preset is None:
            self._app.notification_ctrl.alert(
                _("No Text Search Presets Found"),
                _("No text embedding search presets found. Set them in the config.json file."),
            )
            return

        self._sidebar.search_media_path_box.clear()
        self._sidebar.search_media_negative_path_box.clear()
        self._sidebar.search_text_box.clear()
        self._sidebar.search_text_negative_box.clear()

        if isinstance(preset, dict):
            if "negative" in preset:
                self._sidebar.search_text_negative_box.setText(preset["negative"])
            if "positive" in preset:
                self._sidebar.search_text_box.setText(preset["positive"])
        elif isinstance(preset, str):
            self._sidebar.search_text_box.setText(preset)

        self.set_search()

    # ==================================================================
    # Image generation
    # ==================================================================
    def _prompt_for_redo_prompt_adjustment(self, media_path: str) -> Optional[tuple[str, str]]:
        """Show the rerun prompt editor; returns ``(positive, negative)`` or ``None`` on cancel."""
        from Weidr.ui.image.rerun_prompt_adjustment_window_qt import RerunPromptAdjustmentWindow

        return RerunPromptAdjustmentWindow.prompt_adjustment(self._app, media_path)

    def trigger_image_generation(self, event=None) -> None:
        """Open the image generation dialog."""
        from Weidr.ui.image.media_details import MediaDetails

        # In Tkinter, shift state was checked from event; in Qt we don't
        # have the event from QShortcut, so always pass False here.
        # A separate Shift-keyed binding can be added if needed.
        MediaDetails.run_image_generation_static(self._app.app_actions, modify_call=False)

    @require_password(ProtectedActions.RUN_IMAGE_GENERATION)
    def run_image_generation(
        self,
        event=None,
        _type: Optional[str] = None,
        media_path: Optional[str] = None,
        modify_call: bool = False,
        edit_suffix: Optional[str] = None,
        suppress_toast: bool = False,
        target_dir: Optional[str] = None,
    ) -> None:
        """Trigger image generation via Teikr.

        suppress_toast=True skips the completion toast; use for automated/batch
        contexts where title_notify already provides per-action feedback.
        """
        from Weidr.files.image_generation import request_image_generation
        from Weidr.ui.image.media_details import MediaDetails

        if media_path is None:
            media_path = self._get_media_path()
        if media_path is None:
            return
        if _type is None:
            _type = MediaDetails.get_image_specific_generation_mode()

        prompt_overrides = None
        if _type == ImageGenerationType.REDO_PROMPT:
            prompt_overrides = self._prompt_for_redo_prompt_adjustment(media_path)
            if prompt_overrides is None:
                return

        def _do_run() -> None:
            request_image_generation(
                _type, media_path, append=modify_call, prompt_overrides=prompt_overrides,
                edit_suffix=edit_suffix, target_dir=target_dir,
            )
            MediaDetails.previous_image_generation_adapter_path = media_path

        worker = _CompareWorker(_do_run, [])
        if not suppress_toast:
            worker.signals.finished.connect(
                lambda: self._app.notification_ctrl.toast(_("Running image gen: ") + str(_type))
            )
        worker.signals.error.connect(
            lambda msg: self._app.notification_ctrl.handle_error(
                _("Error running image generation:") + "\n" + msg, title=_("Warning")
            )
        )
        worker.signals.finished.connect(lambda w=worker: self._on_img_gen_finished(w))
        self._img_gen_workers.append(worker)
        worker.start()

    @require_password(ProtectedActions.RUN_IMAGE_GENERATION)
    def redo_image_edit_from_suffix(self, event=None) -> None:
        """Re-send the source image to Teikr as an IMAGE_EDIT with the same suffix."""
        from Weidr.files.related_image import get_image_edit_redo_params

        media_path = self._get_media_path()
        if media_path is None:
            return
        related_path, edit_suffix = get_image_edit_redo_params(media_path)
        if related_path is None:
            self._app.notification_ctrl.toast(
                _("Not a valid image edit — no related image reference or suffix found.")
            )
            return
        self.run_image_generation(
            _type=ImageGenerationType.IMAGE_EDIT,
            media_path=related_path,
            edit_suffix=edit_suffix or None,
        )

    @require_password(ProtectedActions.RUN_IMAGE_GENERATION)
    def redo_image_edit_from_suffix_on_self(self, event=None) -> None:
        """Send the current image itself to Teikr as an IMAGE_EDIT with its own
        suffix, producing a further derivative of it. Its seed need not exist."""
        from Weidr.files.related_image import get_image_edit_redo_params

        media_path = self._get_media_path()
        if media_path is None:
            return
        _related_path, edit_suffix = get_image_edit_redo_params(
            media_path, require_related=False
        )
        if not edit_suffix:
            self._app.notification_ctrl.toast(
                _("Not a valid image edit — no edit suffix found in the file name.")
            )
            return
        self.run_image_generation(
            _type=ImageGenerationType.IMAGE_EDIT,
            media_path=media_path,
            edit_suffix=edit_suffix,
        )

    @require_password(ProtectedActions.RUN_IMAGE_GENERATION)
    def run_image_generation_on_directory(
        self, event=None, _type: Optional[str] = None, media_path: Optional[str] = None
    ) -> None:
        """Run image generation on all files in the directory."""
        from extensions.teikr_client import TeikrClient
        from Weidr.ui.image.media_details import MediaDetails

        if media_path is None:
            media_path = self._get_media_path()
        if media_path is None:
            return
        directory_path = os.path.dirname(media_path)
        if _type is None:
            _type = MediaDetails.get_image_specific_generation_mode()

        sd_client = TeikrClient()

        def _do_run() -> None:
            sd_client.run_on_directory(_type, directory_path)
            # Keep last-generation target path for Ctrl+Enter/Cancel/Revert flows.
            # This may be either a single file path or a directory path.
            MediaDetails.previous_image_generation_adapter_path = directory_path

        worker = _CompareWorker(_do_run, [])
        worker.signals.finished.connect(
            lambda: self._app.notification_ctrl.toast(
                _("Running image gen on directory: ") + str(_type)
            )
        )
        worker.signals.error.connect(
            lambda msg: self._app.notification_ctrl.handle_error(
                _("Error running image generation:") + "\n" + msg, title=_("Warning")
            )
        )
        worker.signals.finished.connect(lambda w=worker: self._on_img_gen_finished(w))
        self._img_gen_workers.append(worker)
        worker.start()

    # ==================================================================
    # Related images (cross-window)
    # ==================================================================
    def find_related_media_in_open_window(self, event=None, base_dir: Optional[str] = None) -> None:
        """Navigate to the next downstream related media file in another window."""
        from Weidr.ui.files.marked_file_mover_qt import MarkedFiles
        from Weidr.ui.image.media_details import MediaDetails
        from Weidr.ui.app_window.window_manager import WindowManager

        label = _("Next downstream image")

        if base_dir is None:
            window, dirs = WindowManager.get_other_window_or_self_dir(self._app)
            if window is None:
                self._app.window_launcher.open_recent_directory_window(
                    extra_callback_args=(self.find_related_media_in_open_window, dirs)
                )
                self._app.app_actions.report_related_images(
                    _("Waiting for a directory selection."), action_label=label,
                    outcome="deferred")
                return
            base_dir = dirs[0]
        else:
            window = WindowManager.get_window(base_dir=base_dir)

        media_to_use = (
            self._app.media_path
            if len(MarkedFiles.file_marks) != 1
            else MarkedFiles.file_marks[0]
        )

        if self._app.check_many_files(window, action=_("find related media")):
            self._app.app_actions.report_related_images(
                _("Cancelled: that directory has too many files."), action_label=label,
                outcome="too_many_files", source=media_to_use, base_dir=base_dir)
            return

        # Unlike the mark actions, this one doesn't force a refresh, so whether
        # the candidate list came from cache is real information here.
        stats: dict = {}
        next_related_image = next_downstream_related_image(
            media_to_use, base_dir, self._app.app_actions, stats=stats
        )
        if next_related_image is not None:
            window.media_navigator.go_to_file(search_text=next_related_image)
            window.media_frame.setFocus()
            self._app.app_actions.report_related_images(
                _("Navigated to {0}").format(os.path.basename(next_related_image)),
                action_label=label, found=1, source=media_to_use,
                base_dir=base_dir, files=[next_related_image], **stats,
            )
        else:
            message = _("No downstream related image(s) found in {0}").format(base_dir)
            self._app.notification_ctrl.toast(message)
            self._app.app_actions.report_related_images(
                message, action_label=label, found=0,
                source=media_to_use, base_dir=base_dir, **stats,
            )

    # ==================================================================
    # Private helpers
    # ==================================================================
    def _get_media_path(self) -> Optional[str]:
        """Get the current media path, falling back to prev if delete-locked."""
        if self._app.delete_lock:
            media_path = self._app.prev_media_path
        else:
            media_path = self._app.media_navigator.get_active_media_filepath()
        if not media_path:
            self._app.notification_ctrl.handle_error(
                _("Failed to get active media filepath"), title=_("Warning")
            )
        return media_path
