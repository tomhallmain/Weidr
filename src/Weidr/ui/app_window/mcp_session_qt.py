"""Adapts a live AppWindow to the session interface extensions/mcp_server.py
calls through.

Every method here is a thin call through the window's existing
``app_actions`` -- already wrapped onto the GUI thread by
``AppWindow._build_app_actions()`` -- so this file does no thread-marshaling
of its own. Kept out of extensions/mcp_server.py so that module stays free
of any Qt dependency; app_headless.py provides the other implementation of
the same session interface, against a Qt-free FileBrowser/CompareManager
pair instead of a live window.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from Weidr.compare.compare_args import CompareArgs
from Weidr.utils.constants import CompareMode, Mode

if TYPE_CHECKING:
    from Weidr.ui.app_window.app_window import AppWindow


class QtWindowMCPSession:
    """Session backed by one open ``AppWindow``."""

    def __init__(self, window: "AppWindow"):
        self._window = window
        self._actions = window.app_actions

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def get_current_file(self) -> Optional[str]:
        return self._actions.get_active_media_filepath()

    # The window's alerts are modal: one opened by an MCP call blocks that call
    # until a person dismisses it, so these avoid the paths that open one.

    def next_file(self) -> Optional[str]:
        self._actions.show_next_media(show_alert=False)
        return self.get_current_file()

    def previous_file(self) -> Optional[str]:
        self._actions.show_prev_media(show_alert=False)
        return self.get_current_file()

    def get_index(self) -> "tuple[Optional[int], int]":
        files = self._window.file_browser.get_files()
        current = self.get_current_file()
        index = files.index(current) + 1 if current in files else None
        return index, len(files)

    def go_to_file(self, path: str) -> Optional[str]:
        found = self._actions.go_to_file(search_text=path)
        return self.get_current_file() if found else None

    def file_filter_hiding(self, path: str) -> Optional[str]:
        return self._actions.file_filter_hiding(path)

    def go_to_index(self, index: int) -> Optional[str]:
        # MediaNavigator.go_to_file_by_index alerts on both of these.
        if self._window.mode != Mode.BROWSE:
            raise ValueError("go_to_index only works while browsing, not in compare results")
        if not 1 <= index <= len(self._window.file_browser.get_files()):
            return None
        found = self._actions.go_to_file_by_index(index)
        return self.get_current_file() if found else None

    # ------------------------------------------------------------------
    # Directory
    # ------------------------------------------------------------------
    def get_base_dir(self) -> Optional[str]:
        return self._actions.get_base_dir()

    def set_base_dir(self, path: str) -> None:
        self._actions.set_base_dir(path)

    # ------------------------------------------------------------------
    # File lists (always this session's window)
    # ------------------------------------------------------------------
    def open_file_list(
        self, list_path: str, path_column: Optional[str] = None,
        filter_column: Optional[str] = None, filter_value: Optional[str] = None,
        sort_column: Optional[str] = None, descending: Optional[bool] = None,
    ) -> dict:
        from Weidr.files import file_list_session
        from Weidr.utils.config import config

        draft = file_list_session.load_list(
            list_path, config.file_types, path_column=path_column,
            filter_column=filter_column, filter_value=filter_value,
            sort_column=sort_column, descending=descending)
        draft.remember()
        self._actions.open_file_list(draft.file_list, draft.list_sort)
        return file_list_session.load_summary(draft)

    def close_file_list(self) -> dict:
        from Weidr.files import file_list_session

        refusal = file_list_session.close_refusal(self._window.file_browser, self._window.base_dir)
        if refusal:
            raise ValueError(refusal)
        self._actions.close_file_list()
        return self.get_file_list()

    def get_file_record(self, path: Optional[str] = None) -> Optional[dict]:
        from Weidr.files import file_list_session

        browser = self._window.file_browser
        if path is None:
            path = self.get_current_file()
        return file_list_session.file_record(browser, path)

    def get_file_list(self) -> dict:
        from Weidr.files import file_list_session
        return file_list_session.browser_state(self._window.file_browser, self._window.base_dir)

    def export_file_list(self, out_path: str) -> dict:
        from Weidr.files import file_list_session
        return file_list_session.export_browsed(self._window.file_browser, out_path)

    # ------------------------------------------------------------------
    # Marks / file operations
    # ------------------------------------------------------------------
    def list_marks(self) -> list:
        from Weidr.files.marked_files import MarkedFiles
        return list(MarkedFiles.file_marks)

    def toggle_mark(self, path: Optional[str]) -> "tuple[bool, str]":
        from Weidr.files.marked_files import MarkedFiles

        filepath = path if path is not None else self.get_current_file()
        if not filepath:
            raise ValueError("no file to mark")
        try:
            marked = MarkedFiles.toggle_mark(filepath, self._actions)
        except Exception as e:
            raise ValueError(str(e))
        return marked, filepath

    def go_to_mark(self, backward: bool) -> Optional[str]:
        from Weidr.files.marked_files import MarkedFiles

        try:
            marked_file, _wrapped = MarkedFiles.advance_mark_cursor(backward=backward)
        except Exception as e:
            raise ValueError(str(e))
        return self.go_to_file(marked_file)

    def clear_marks(self) -> int:
        from Weidr.files.marked_files import MarkedFiles

        cleared = len(MarkedFiles.file_marks)
        if not MarkedFiles.clear_file_marks(self._actions):
            raise ValueError("marks are locked while a transfer is in progress")
        return cleared

    def add_marks_series(self) -> dict:
        """Mark the run of files between the last existing mark and the
        current file, in file-listing order.

        Deliberately narrower than the Qt hotkey this is drawn from
        (`FileMarksController.add_all_marks_from_last_or_current_group`),
        which also has a compare-mode variant (series within the current
        compare group, or -- Alt held -- every matched file). This always
        uses `FileBrowser.select_series`, browse-listing order, regardless
        of what mode the window is actually in.
        """
        from Weidr.files.marked_files import MarkedFiles

        if not MarkedFiles.file_marks:
            raise ValueError("no existing mark to start the series from")
        current = self.get_current_file()
        if not current:
            raise ValueError("no current file")
        if current in MarkedFiles.file_marks:
            return {"added": 0, "marks": list(MarkedFiles.file_marks)}
        files = self._window.file_browser.select_series(MarkedFiles.file_marks[-1], current)
        try:
            added = MarkedFiles.add_series(files, self._actions)
        except Exception as e:
            raise ValueError(str(e))
        return {"added": added, "marks": list(MarkedFiles.file_marks)}

    def move_marks(self, target_dir: str, copy: bool) -> dict:
        from Weidr.files.marked_files import MarkedFiles
        from Weidr.utils.utils import Utils

        if not copy and self.is_compare_running():
            raise ValueError("cannot move marks while a compare is running")
        if MarkedFiles.is_performing_action:
            raise ValueError("a marks transfer is already in progress")

        already_present, had_errors = MarkedFiles.move_marks_to_dir_static(
            self._actions, target_dir=target_dir,
            move_func=Utils.copy_file if copy else Utils.move_file,
        )
        return {
            "already_present": already_present,
            "had_errors": had_errors,
            "marks_remaining": list(MarkedFiles.file_marks),
        }

    def delete_file(self, path: str) -> None:
        self._actions.delete(path)

    def hide_current_file(self, path: Optional[str]) -> None:
        self._actions.hide_current_media(media_path=path)

    # ------------------------------------------------------------------
    # Directory-wide operations
    #
    # Each wraps an existing survey/execute pair from image/directory_ops.py
    # -- already Qt-free, already taking an explicit decision (overwrite or
    # not) instead of reading one from a dialog -- so no new logic here
    # beyond picking the file scope and calling it. Mirrors the shape
    # scripts/agent_headless_demo.py's demo_directory_ops already uses.
    # ------------------------------------------------------------------
    def convert_to_jpg(self, overwrite_existing: bool) -> dict:
        from Weidr.image import directory_ops

        files = self._window.file_browser.get_files()
        survey = directory_ops.survey_jpg_conversion(files)
        result = directory_ops.convert_files_to_jpg(survey, overwrite_existing=overwrite_existing)
        if result.converted > 0:
            self._actions.refresh()
        return {"converted": result.converted, "failed": result.failed, "skipped_existing": result.skipped_existing}

    def convert_svg_to_png(self, overwrite_existing: bool) -> dict:
        from Weidr.image import directory_ops

        files = self._window.file_browser.get_files()
        survey = directory_ops.survey_svg_conversion(files)
        result = directory_ops.convert_svgs_to_png(survey, overwrite_existing=overwrite_existing)
        if result.converted > 0:
            self._actions.refresh()
        return {"converted": result.converted, "failed": result.failed, "skipped_existing": result.skipped_existing}

    def scale_images(self, target_side: int) -> dict:
        from Weidr.image import directory_ops

        files = self._window.file_browser.get_files()
        survey = directory_ops.survey_image_scaling(files, target_side)
        result = directory_ops.scale_images(survey)
        if result.scaled > 0:
            self._actions.refresh()
        return {"scaled": result.scaled, "skipped": result.skipped, "failed": result.failed}

    def strip_video_metadata(self) -> dict:
        from Weidr.image import directory_ops

        files = self._window.file_browser.get_files()
        survey = directory_ops.survey_video_metadata_strip(files)
        result = directory_ops.strip_video_metadata(survey)
        if result.written > 0:
            self._actions.refresh()
        return {"written": result.written, "failed": result.failed}

    def extract_frames(
        self, strategy: Optional[str] = None, media_path: Optional[str] = None,
        k: Optional[int] = None, fps: Optional[float] = None,
        target_dir: Optional[str] = None, action_name: Optional[str] = None,
        kind: Optional[str] = None, start_slot: int = 0,
        sample_ratio: Optional[float] = None,
    ) -> dict:
        """*strategy* left out runs every enabled strategy in one pass."""
        from Weidr.image.frame_extraction import extract_frames, extract_frames_all

        path = media_path or self.get_current_file()
        if not path:
            raise ValueError("no current file to extract frames from")
        try:
            if strategy is None:
                outcome = extract_frames_all(
                    path, k=k, fps=fps, target_dir=target_dir,
                    action_name=action_name, kind=kind,
                    start_slot=start_slot, sample_ratio=sample_ratio,
                )
            else:
                outcome = extract_frames(
                    path, strategy, k=k, fps=fps, target_dir=target_dir,
                    action_name=action_name, kind=kind or "classifier_action",
                    start_slot=start_slot, sample_ratio=sample_ratio,
                )
        except RuntimeError as e:
            raise ValueError(str(e))
        if outcome.frames_written:
            self._actions.refresh()
        return {
            "media_path": path,
            "frames_written": outcome.frames_written,
            "duplicates_skipped": outcome.duplicates_skipped,
            "errors": outcome.errors,
        }

    def extract_frames_batch(
        self, strategy: Optional[str] = None, k: Optional[int] = None,
        fps: Optional[float] = None, target_dir: Optional[str] = None,
        action_name: Optional[str] = None, kind: Optional[str] = None,
        start_slot: int = 0, sample_ratio: Optional[float] = None,
    ) -> dict:
        from Weidr.image import directory_ops

        files = self._window.file_browser.get_files()
        survey = directory_ops.survey_frame_extraction(files)
        result = directory_ops.extract_frames_for_directory(
            survey, strategy, k=k, fps=fps, target_dir=target_dir,
            action_name=action_name, kind=kind,
            start_slot=start_slot, sample_ratio=sample_ratio,
        )
        if result.frames_written > 0:
            self._actions.refresh()
        return {
            "extracted": result.extracted,
            "frames_written": result.frames_written,
            "failed": result.failed,
            "skipped": result.skipped,
            "duplicates_skipped": result.duplicates_skipped,
        }

    # The PEEK-only names the tool surface started with, kept working.
    def extract_peek_frames(
        self, media_path: Optional[str] = None, k: Optional[int] = None,
        fps: Optional[float] = None, target_dir: Optional[str] = None,
    ) -> dict:
        return self.extract_frames(
            "peek", media_path=media_path, k=k, fps=fps, target_dir=target_dir,
        )

    def extract_peek_frames_batch(
        self, k: Optional[int] = None, fps: Optional[float] = None,
        target_dir: Optional[str] = None,
    ) -> dict:
        return self.extract_frames_batch("peek", k=k, fps=fps, target_dir=target_dir)

    # ------------------------------------------------------------------
    # Seek to Trigger
    #
    # Report only: unlike the Seek to Trigger tab, this never moves the
    # window's player, so both sessions give the same result for the same call.
    # ------------------------------------------------------------------
    def find_trigger(
        self, action_name: str, kind: str = "classifier_action",
        media_path: Optional[str] = None, start_slot: int = 0,
        sample_ratio: Optional[float] = None,
    ) -> dict:
        from Weidr.compare.trigger_scan import find_trigger

        path = media_path or self.get_current_file()
        if not path:
            raise ValueError("no current file to scan")
        return find_trigger(action_name, kind, path, start_slot=start_slot, sample_ratio=sample_ratio)

    def list_trigger_actions(self) -> dict:
        from Weidr.compare.trigger_scan import list_trigger_actions
        return list_trigger_actions()

    def ask_llm_question(
        self, question: str, media_path: Optional[str] = None,
        model: Optional[str] = None, use_cache: bool = True,
    ) -> dict:
        from Weidr.utils.llm_media_query import ask_yes_no

        path = media_path or self.get_current_file()
        if not path:
            raise ValueError("no current file to ask about")
        return ask_yes_no(path, question, model=model or "", use_cache=use_cache)

    def ask_llm_about_media(
        self, prompt: str, media_path: Optional[str] = None, model: Optional[str] = None,
        include_metadata: bool = False, include_reasoning: bool = False,
    ) -> dict:
        from Weidr.utils.llm_media_query import ask_free_text

        path = media_path or self.get_current_file()
        if not path:
            raise ValueError("no current file to ask about")
        return ask_free_text(path, prompt, model=model or "", include_metadata=include_metadata,
                             include_reasoning=include_reasoning)

    # ------------------------------------------------------------------
    # Compare
    # ------------------------------------------------------------------
    def _prepare_compare(self, mode: Optional[str], searching: bool) -> CompareMode:
        """Point the window's CompareManager at *mode* before a run and return
        the compare mode the run uses (see resolve_run_compare_mode).

        CompareManager.run compares with its configured mode, not
        CompareArgs.compare_mode. A single-mode window is switched the way
        restoring a directory's saved compare mode switches it (and the window
        saves it for the directory in turn).
        """
        from Weidr.compare.compare_settings import resolve_run_compare_mode

        if self.is_compare_running():
            raise ValueError("a compare is already running")
        cm = self._window.compare_manager
        compare_mode = resolve_run_compare_mode(cm, mode, searching)
        if compare_mode != cm.compare_mode:
            self._actions.set_compare_mode(compare_mode)
        return compare_mode

    def _enter_complement_if_grouped(self) -> None:
        # Runs on the GUI thread after a clean run. The mode check skips a run
        # that ended outside GROUP mode.
        if self._window.mode == Mode.GROUP:
            self._window.compare_manager.enter_complement_mode()

    def run_compare(self, mode: Optional[str], find_duplicates: bool, run_mode: str = "GROUP") -> None:
        """*run_mode* GROUP_COMPLEMENT runs the same GROUP compare, then
        enters the complement as the window's View ungrouped files button
        does. That button exists only after a plain GROUP run, so
        find_duplicates is refused with it.
        """
        complement = run_mode == Mode.GROUP_COMPLEMENT.name
        if run_mode != Mode.GROUP.name and not complement:
            raise ValueError(f"run_mode must be GROUP or GROUP_COMPLEMENT, not {run_mode}")
        if complement and find_duplicates:
            raise ValueError("run_mode GROUP_COMPLEMENT cannot be combined with find_duplicates")
        compare_mode = self._prepare_compare(mode, searching=False)
        # SearchController._run_compare overwrites CompareArgs.mode with the
        # window's own mode, so set it here too: a stale SEARCH mode from
        # earlier UI activity must not leak into this run.
        self._actions.set_mode(Mode.GROUP)
        self._actions.run_compare(
            CompareArgs(
                base_dir=self.get_base_dir(),
                mode=Mode.GROUP,
                compare_mode=compare_mode,
                app_actions=self._actions,
            ),
            find_duplicates=find_duplicates,
            on_success=self._enter_complement_if_grouped if complement else None,
        )

    def run_search(
        self,
        mode: Optional[str],
        search_text: Optional[str] = None,
        search_text_negative: Optional[str] = None,
        search_media_path: Optional[str] = None,
        negative_search_media_path: Optional[str] = None,
    ) -> None:
        if not any([search_text, search_text_negative, search_media_path, negative_search_media_path]):
            raise ValueError(
                "run_search needs at least one of search_text, search_text_negative, "
                "search_media_path, negative_search_media_path"
            )
        compare_mode = self._prepare_compare(mode, searching=True)
        compare_args = CompareArgs(
            base_dir=self.get_base_dir(),
            mode=Mode.SEARCH,
            compare_mode=compare_mode,
            app_actions=self._actions,
            search_text=search_text,
            search_text_negative=search_text_negative,
            search_media_path=search_media_path,
        )
        # Not a CompareArgs constructor parameter -- only settable as an
        # attribute after construction.
        compare_args.negative_search_media_path = negative_search_media_path
        # See run_compare's note: SearchController._run_compare reads the
        # window's own mode rather than trusting compare_args.mode, so it has
        # to be set here too.
        self._actions.set_mode(Mode.SEARCH)
        self._actions.run_compare(compare_args, find_duplicates=False)

    def get_compare_settings(self) -> dict:
        from Weidr.compare.compare_settings import describe_compare_settings
        return describe_compare_settings(self._window.compare_manager)

    def set_compare_settings(self, changes) -> dict:
        # A running compare syncs its own args back into the manager when it
        # finishes, which would undo these changes.
        if self.is_compare_running():
            raise ValueError("a compare is running; change settings once it has finished")
        self._actions.apply_compare_settings(changes)
        return self.get_compare_settings()

    def list_classifiers(self) -> dict:
        from Weidr.compare.compare_settings import list_classifier_models
        return list_classifier_models()

    def get_prevalidations_running(self) -> bool:
        return self._window.compare_manager.prevalidations_running

    def set_prevalidations_running(self, enabled: bool) -> None:
        self._actions.set_prevalidations_running(enabled)

    # ------------------------------------------------------------------
    # Passwords
    # ------------------------------------------------------------------
    def password_blocked(self, action_names) -> Optional[str]:
        from Weidr.ui.auth.password_core import first_password_protected
        from Weidr.utils.constants import ProtectedActions

        blocked = first_password_protected([ProtectedActions(name) for name in action_names])
        return blocked.value if blocked is not None else None

    # ------------------------------------------------------------------
    # Classifier pipelines
    # ------------------------------------------------------------------
    def run_pipeline(
        self, pipeline_name: str, profile_name: Optional[str] = None,
        continue_without_teikr: bool = False, *,
        list_path: Optional[str] = None, path_column: Optional[str] = None,
        filter_column: Optional[str] = None, filter_value: Optional[str] = None,
        open_list: bool = False,
    ) -> dict:
        from Weidr.compare.pipeline_profile_run import pipeline_runs
        from Weidr.ui.image.media_details import MediaDetails

        return pipeline_runs.start(
            pipeline_name, profile_name,
            continue_without_teikr=continue_without_teikr,
            fallback_generation_type=MediaDetails.get_image_specific_generation_mode(),
            hide_callback=self._actions.hide_media,
            notify_callback=self._actions.title_notify,
            blur_callback=self._actions.request_media_blur,
            list_path=list_path, path_column=path_column,
            filter_column=filter_column, filter_value=filter_value,
            use_open_list=open_list, open_list=self._open_list_snapshot,
            follow_moves=self._actions.follow_file_list_moves,
        )

    def _open_list_snapshot(self):
        """The window's open file list as browsed, or None."""
        from Weidr.compare.pipeline_file_list_run import FileListSnapshot

        file_list, paths = self._window.open_file_list_and_order()
        return FileListSnapshot.of(file_list, paths) if file_list is not None else None

    def pipeline_status(self) -> dict:
        from Weidr.compare.pipeline_profile_run import pipeline_runs
        return pipeline_runs.status()

    def stop_pipeline(self, run_id: Optional[str] = None) -> dict:
        from Weidr.compare.pipeline_profile_run import pipeline_runs
        return pipeline_runs.stop(run_id)

    def resume_pipeline(
        self, run_id: Optional[str] = None, continue_without_teikr: bool = False,
    ) -> dict:
        from Weidr.compare.pipeline_profile_run import pipeline_runs
        from Weidr.ui.image.media_details import MediaDetails

        return pipeline_runs.resume(
            run_id,
            continue_without_teikr=continue_without_teikr,
            fallback_generation_type=MediaDetails.get_image_specific_generation_mode(),
            hide_callback=self._actions.hide_media,
            notify_callback=self._actions.title_notify,
            blur_callback=self._actions.request_media_blur,
            open_list=self._open_list_snapshot,
            follow_moves=self._actions.follow_file_list_moves,
        )

    def pipeline_history(self) -> dict:
        from Weidr.compare.pipeline_profile_run import pipeline_runs
        return pipeline_runs.history()

    def list_pipelines(self) -> dict:
        from Weidr.compare.pipeline_profile_run import list_pipelines
        return list_pipelines()

    def list_directory_profiles(self) -> dict:
        from Weidr.compare.pipeline_profile_run import list_directory_profiles
        return list_directory_profiles()

    def is_compare_running(self) -> bool:
        return self._actions.is_compare_running()

    def get_compare_mode(self) -> str:
        return self._actions.get_compare_mode().name

    def compare_results(self) -> dict:
        cm = self._window.compare_manager
        return {
            "has_compare": cm.has_compare(),
            "run_mode": self._window.mode.name,
            "file_groups": dict(cm.file_groups),
            "files_matched": list(cm.files_matched),
        }

    # ------------------------------------------------------------------
    # Image generation
    # ------------------------------------------------------------------
    def run_image_generation(self, edit_suffix: Optional[str], target_dir: Optional[str]) -> None:
        self._actions.run_image_generation(
            edit_suffix=edit_suffix, suppress_toast=True, target_dir=target_dir,
        )
