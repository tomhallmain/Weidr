#!/usr/bin/env python3
"""Weidr -- persistent headless entry point.

No QApplication, no window: this process holds one browsing/comparison
session open for its lifetime and serves it over MCP
(extensions/mcp_server.py), for an agent to drive with no GUI involved.

This is the persistent counterpart to scripts/agent_headless_demo.py, which
builds the same kind of session but throws it away after one script run.
Both rest on the same Qt-free layer: files/file_browser.py,
compare/compare_manager.py, files/marked_files.py, and
utils/headless_app_actions.py.

Run it:
    python app_headless.py --base-dir /path/to/media --port 6200

``--smoke-test [--expect-oqs]`` checks that a build of it starts, and
serves nothing.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.compare_args import CompareArgs
from Weidr.compare.compare_manager import CompareManager
from Weidr.compare.compare_settings import (
    apply_compare_settings, describe_compare_settings, list_classifier_models,
    resolve_run_compare_mode,
)
from Weidr.compare import pipeline_run_service
from Weidr.compare.pipeline_run_history import pipeline_run_history
from extensions.mcp_server import MCPServerExtension
from Weidr.files.file_browser import FileBrowser
from Weidr.files.file_metadata_cache import file_metadata_cache
from Weidr.files.image_generation import request_image_generation
from Weidr.files.marked_files import MarkedFiles
from Weidr.files.skip_aware_navigation import advance_past_skipped
from Weidr.image.classifier_prediction_cache import classifier_prediction_cache
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.background_runner import ThreadedTaskRunner
from Weidr.utils.config import config
from Weidr.utils.constants import CompareMode, ImageGenerationType, Mode
from Weidr.utils import smoke_test
from Weidr.utils.headless_app_actions import build_headless_app_actions
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import I18N, _
from Weidr.utils.ui_responsiveness import NullResponsiveness
from Weidr.utils.unpack_cleanup import HEADLESS_UNPACK_DIR_PREFIX, remove_stale_unpack_dirs
from Weidr.utils.version import describe as describe_version

logger = get_logger("app_headless")

# Mirrors ui/image/media_details.py's MediaDetails.get_image_specific_generation_mode()
# fallback for a type that isn't one of the four "sticky" ones a Qt session
# can select interactively. There's no interactive selection here, so this is
# the only type headless generation requests use.
_DEFAULT_IMAGE_GENERATION_TYPE = ImageGenerationType.CONTROL_NET


def load_persisted_classifier_state() -> None:
    """Load the saved prevalidation rules (with their lookaheads and directory
    profiles), classifier actions, prevalidation result cache and classifier
    prediction cache, in the order the Qt app loads them at startup
    (CacheController.load_info_cache).

    This is process-wide ClassifierActionsManager state shared by every
    session, so main() calls it once rather than each session constructor.
    Without it a headless process has no Prevalidation rules to run; only
    prevalidation pipelines, which load lazily on first use.
    """
    ClassifierActionsManager.load_prevalidations()
    ClassifierActionsManager.load_classifier_actions()
    ClassifierActionsManager.load_prevalidation_file_cache_from_disk()
    classifier_prediction_cache.load()
    pipeline_run_history.load()


def _persisted_image_generation_type() -> ImageGenerationType:
    """The GUI's generation mode (persisted under "image_generation_mode",
    as MediaDetails.load_image_generation_mode reads it), narrowed the way
    MediaDetails.get_image_specific_generation_mode() narrows it."""
    try:
        mode = ImageGenerationType.get(app_info_cache.get_meta(
            "image_generation_mode", default_val=ImageGenerationType.CONTROL_NET.value,
        ))
    except Exception:
        mode = ImageGenerationType.CONTROL_NET
    return ImageGenerationType.image_specific(mode)


class _CompareMaster:
    """The part of an AppWindow that CompareWrapper reads off its master:
    the app mode (kept current through the set_mode action), the file
    browser whose sort orders a group complement, and a repaint hook.
    """

    def __init__(self, file_browser: FileBrowser):
        self.file_browser = file_browser
        self.mode = Mode.BROWSE

    def set_mode(self, mode: Mode, do_update: bool = True) -> None:
        self.mode = mode

    def update(self) -> None:
        pass


class HeadlessMCPSession:
    """Session backed by one Qt-free FileBrowser/CompareManager pair.

    Implements the same interface extensions/mcp_server.py calls through for
    a live AppWindow (ui/app_window/mcp_session_qt.py), but directly against
    the Qt-free layer -- there is no display to update, so none of these
    methods do anything beyond the underlying state change.
    """

    def __init__(self, base_dir: str):
        self._base_dir = base_dir
        self._runner = ThreadedTaskRunner()
        self._file_browser = FileBrowser(base_dir)
        self._file_browser.set_directory(base_dir)
        self._compare_master = _CompareMaster(self._file_browser)
        self._actions = build_headless_app_actions({
            "get_base_dir": lambda: self._base_dir,
            "is_compare_running": lambda: self._runner.is_running(),
            "set_mode": self._compare_master.set_mode,
            # Reached by prevalidation/pipeline HIDE and GENERATE rules through
            # AppActions._build_callbacks; unsupplied, a matching rule would
            # raise HeadlessActionUnavailable out of skip_media() mid-next_file.
            "hide_media": self._hide_media,
            "run_image_generation": self._generate_for_callback,
            # The browser's file list, if it browses one: prevalidation reads
            # the list context and rows from these.
            "get_open_list_path": self._open_list_path,
            "get_open_list_record": self._open_list_record,
            "get_open_file_list": self._open_file_list_and_order,
        })
        self._compare_manager = CompareManager(
            master=self._compare_master, app_actions=self._actions,
            get_base_dir=lambda: self._base_dir,
            responsiveness=NullResponsiveness(),
        )
        self._restore_prevalidations_running()

    def _restore_prevalidations_running(self) -> None:
        # The per-directory flag the Qt window's prevalidation toggle saves,
        # restored the way AppWindow.set_base_dir restores it. Without this a
        # directory where prevalidations were switched off in the GUI would
        # run its MOVE/COPY/DELETE rules here.
        self._compare_manager.set_prevalidations_running(app_info_cache.get(
            self._base_dir, "prevalidations_running",
            default_val=config.enable_prevalidations,
        ))

    def get_prevalidations_running(self) -> bool:
        return self._compare_manager.prevalidations_running

    def set_prevalidations_running(self, enabled: bool) -> None:
        # Saved for the directory as WindowLauncher.set_prevalidations_running
        # saves it, though only in this process's in-memory app_info_cache:
        # the headless process doesn't write the cache back to disk.
        app_info_cache.set(self._base_dir, "prevalidations_running", enabled)
        self._compare_manager.set_prevalidations_running(enabled)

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

        return pipeline_runs.start(
            pipeline_name, profile_name,
            continue_without_teikr=continue_without_teikr,
            fallback_generation_type=_persisted_image_generation_type(),
            hide_callback=self._hide_media,
            notify_callback=self._actions.title_notify,
            blur_callback=self._actions.request_media_blur,
            list_path=list_path, path_column=path_column,
            filter_column=filter_column, filter_value=filter_value,
            use_open_list=open_list, open_list=self._open_list_snapshot,
            follow_moves=self._follow_file_list_moves,
        )

    # ------------------------------------------------------------------
    # The browser's file list
    # ------------------------------------------------------------------
    def _open_file_list_and_order(self) -> tuple:
        file_list = self._file_browser.file_list
        if file_list is None:
            return None, []
        return file_list, list(self._file_browser.get_files())

    def _open_list_path(self) -> Optional[str]:
        file_list = self._file_browser.file_list
        return file_list.list_path if file_list is not None else None

    def _open_list_record(self, path: str) -> Optional[dict]:
        file_list = self._file_browser.file_list
        return file_list.record_for(path) if file_list is not None else None

    def _open_list_snapshot(self):
        from Weidr.compare.pipeline_file_list_run import FileListSnapshot

        file_list, paths = self._open_file_list_and_order()
        return FileListSnapshot.of(file_list, paths) if file_list is not None else None

    def _follow_file_list_moves(self, list_path: str, moves) -> None:
        """The browsed list drops the files a run over it moved, as
        AppWindow.follow_file_list_moves does for a window."""
        from Weidr.utils.path_utils import canonical_path

        file_list = self._file_browser.file_list
        if file_list is None or canonical_path(file_list.list_path) != canonical_path(list_path):
            return
        self._refresh_without([old for old, _new in moves])

    def _refresh_without(self, removed) -> None:
        """Refresh the browser with *removed* (files moved or deleted) dropped
        from its list, staying on the current file, or on the one now at its
        place when it was removed."""
        current = self._file_browser.current_file()
        files = self._file_browser.get_files()
        index = files.index(current) if current in files else 0
        self._file_browser.refresh(removed_files=list(removed))
        files = self._file_browser.get_files()
        if current in files:
            self._file_browser.go_to_file(current)
        elif files:
            self._file_browser.go_to_file(files[min(index, len(files) - 1)])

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

        return pipeline_runs.resume(
            run_id,
            continue_without_teikr=continue_without_teikr,
            fallback_generation_type=_persisted_image_generation_type(),
            hide_callback=self._hide_media,
            notify_callback=self._actions.title_notify,
            blur_callback=self._actions.request_media_blur,
            open_list=self._open_list_snapshot,
            follow_moves=self._follow_file_list_moves,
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

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def get_current_file(self) -> Optional[str]:
        return self._file_browser.current_file()

    def next_file(self) -> Optional[str]:
        start = self._file_browser.current_file()
        candidate = self._file_browser.next_file()
        return advance_past_skipped(
            self._file_browser, self._compare_manager.skip_media,
            backward=False, start=start, current=candidate,
        )

    def previous_file(self) -> Optional[str]:
        start = self._file_browser.current_file()
        candidate = self._file_browser.previous_file()
        return advance_past_skipped(
            self._file_browser, self._compare_manager.skip_media,
            backward=True, start=start, current=candidate,
        )

    def get_index(self) -> "tuple[Optional[int], int]":
        files = self._file_browser.get_files()
        current = self.get_current_file()
        index = files.index(current) + 1 if current in files else None
        return index, len(files)

    def go_to_file(self, path: str) -> Optional[str]:
        previous = self.get_current_file()
        found = self._file_browser.find(search_text=path, exact_match=True)
        return self._land_unless_suppressed(found, previous)

    def file_filter_hiding(self, path: str) -> Optional[str]:
        if self._file_browser.filtered_out_path(path) is None:
            return None
        return self._file_browser.filter

    def go_to_index(self, index: int) -> Optional[str]:
        previous = self.get_current_file()
        try:
            found = self._file_browser.go_to_index(index)
        except ValueError:
            return None
        return self._land_unless_suppressed(found, previous)

    def _land_unless_suppressed(self, found: Optional[str], previous: Optional[str]) -> Optional[str]:
        """Apply MediaNavigator._suppress_direct_display to a direct jump.

        When prevalidate_on_direct_media_display is set, the requested file
        goes through skip_media (rule side effects included). A vetoed file
        isn't landed on: the cursor goes back and the previous file is
        returned, the way the Qt window keeps showing the previous file.
        """
        if found is None or not config.prevalidate_on_direct_media_display:
            return found
        if not self._compare_manager.skip_media(found):
            return found
        if previous is not None:
            self._file_browser.go_to_file(previous)
        return previous

    # ------------------------------------------------------------------
    # Directory
    # ------------------------------------------------------------------
    def get_base_dir(self) -> Optional[str]:
        return self._base_dir

    def set_base_dir(self, path: str) -> None:
        self._base_dir = path
        self._file_browser.set_directory(path)
        self._restore_prevalidations_running()

    # ------------------------------------------------------------------
    # File lists
    # ------------------------------------------------------------------
    def open_file_list(
        self, list_path: str, path_column: Optional[str] = None,
        filter_column: Optional[str] = None, filter_value: Optional[str] = None,
        sort_column: Optional[str] = None, descending: Optional[bool] = None,
    ) -> dict:
        from Weidr.files import file_list_session

        draft = file_list_session.load_list(
            list_path, config.file_types, path_column=path_column,
            filter_column=filter_column, filter_value=filter_value,
            sort_column=sort_column, descending=descending)
        draft.remember()
        self._file_browser.enable_file_list(draft.file_list, draft.list_sort)
        # The refresh leaves the cursor before the first file; land on it, as
        # the window does with show_next_media (skipping as navigation does).
        self.next_file()
        return file_list_session.load_summary(draft)

    def close_file_list(self) -> dict:
        from Weidr.files import file_list_session

        refusal = file_list_session.close_refusal(self._file_browser, self._base_dir)
        if refusal:
            raise ValueError(refusal)
        self._file_browser.disable_file_list()
        return self.get_file_list()

    def get_file_record(self, path: Optional[str] = None) -> Optional[dict]:
        from Weidr.files import file_list_session
        return file_list_session.file_record(self._file_browser, path)

    def get_file_list(self) -> dict:
        from Weidr.files import file_list_session
        return file_list_session.browser_state(self._file_browser, self._base_dir)

    def export_file_list(self, out_path: str) -> dict:
        from Weidr.files import file_list_session
        return file_list_session.export_browsed(self._file_browser, out_path)

    # ------------------------------------------------------------------
    # Marks / file operations
    # ------------------------------------------------------------------
    def list_marks(self) -> list:
        return list(MarkedFiles.file_marks)

    def toggle_mark(self, path: Optional[str]) -> "tuple[bool, str]":
        filepath = path if path is not None else self.get_current_file()
        if not filepath:
            raise ValueError("no file to mark")
        try:
            marked = MarkedFiles.toggle_mark(filepath, self._actions)
        except Exception as e:
            raise ValueError(str(e))
        return marked, filepath

    def go_to_mark(self, backward: bool) -> Optional[str]:
        try:
            marked_file, _wrapped = MarkedFiles.advance_mark_cursor(backward=backward)
        except Exception as e:
            raise ValueError(str(e))
        return self.go_to_file(marked_file)

    def clear_marks(self) -> int:
        cleared = len(MarkedFiles.file_marks)
        if not MarkedFiles.clear_file_marks(self._actions):
            raise ValueError("marks are locked while a transfer is in progress")
        return cleared

    def add_marks_series(self) -> dict:
        """Mark the run of files between the last existing mark and the
        current file, in file-listing order (`FileBrowser.select_series`).

        There is no headless equivalent of the Qt hotkey's compare-mode
        variants (series within the current compare group, or every
        matched file) -- headless has no "mode" concept to branch on, so
        this only ever does the browse-listing version.
        """
        if not MarkedFiles.file_marks:
            raise ValueError("no existing mark to start the series from")
        current = self.get_current_file()
        if not current:
            raise ValueError("no current file")
        if current in MarkedFiles.file_marks:
            return {"added": 0, "marks": list(MarkedFiles.file_marks)}
        files = self._file_browser.select_series(MarkedFiles.file_marks[-1], current)
        try:
            added = MarkedFiles.add_series(files, self._actions)
        except Exception as e:
            raise ValueError(str(e))
        return {"added": added, "marks": list(MarkedFiles.file_marks)}

    def move_marks(self, target_dir: str, copy: bool) -> dict:
        from Weidr.utils.utils import Utils

        if not copy and self.is_compare_running():
            raise ValueError("cannot move marks while a compare is running")
        if MarkedFiles.is_performing_action:
            raise ValueError("a marks transfer is already in progress")

        already_present, had_errors = MarkedFiles.move_marks_to_dir_static(
            self._actions, target_dir=target_dir,
            move_func=Utils.copy_file if copy else Utils.move_file,
        )
        if not copy and self._file_browser.file_list is not None:
            # The transfer refreshes through app_actions.refresh, which does
            # nothing here; this refresh drops the moved files from the list.
            action = MarkedFiles.previous_action
            moves = MarkedFiles._moved_pairs(action) if action is not None else []
            if moves:
                self._refresh_without([old for old, _new in moves])
        return {
            "already_present": already_present,
            "had_errors": had_errors,
            "marks_remaining": list(MarkedFiles.file_marks),
        }

    def delete_file(self, path: str) -> None:
        deleted = MarkedFiles.delete_file_static(path, self._actions, toast=False, manual_delete=True)
        # A file list keeps its entries across refreshes.
        if deleted and self._file_browser.forget_listed_files([path]):
            self._refresh_without([path])

    def hide_current_file(self, path: Optional[str]) -> None:
        filepath = path if path is not None else self.get_current_file()
        if filepath is not None:
            self._hide_media(filepath)
        self.next_file()

    def _hide_media(self, media_path: str) -> None:
        # No navigation: the HIDE callback's caller is a skip loop that
        # already steps past the file, or a batch run that shouldn't move.
        if media_path not in self._compare_manager.hidden_media:
            self._compare_manager.hidden_media.append(media_path)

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

        files = self._file_browser.get_files()
        survey = directory_ops.survey_jpg_conversion(files)
        result = directory_ops.convert_files_to_jpg(survey, overwrite_existing=overwrite_existing)
        if result.converted > 0:
            self._file_browser.refresh()
        return {"converted": result.converted, "failed": result.failed, "skipped_existing": result.skipped_existing}

    def convert_svg_to_png(self, overwrite_existing: bool) -> dict:
        from Weidr.image import directory_ops

        files = self._file_browser.get_files()
        survey = directory_ops.survey_svg_conversion(files)
        result = directory_ops.convert_svgs_to_png(survey, overwrite_existing=overwrite_existing)
        if result.converted > 0:
            self._file_browser.refresh()
        return {"converted": result.converted, "failed": result.failed, "skipped_existing": result.skipped_existing}

    def scale_images(self, target_side: int) -> dict:
        from Weidr.image import directory_ops

        files = self._file_browser.get_files()
        survey = directory_ops.survey_image_scaling(files, target_side)
        result = directory_ops.scale_images(survey)
        if result.scaled > 0:
            self._file_browser.refresh()
        return {"scaled": result.scaled, "skipped": result.skipped, "failed": result.failed}

    def strip_video_metadata(self) -> dict:
        from Weidr.image import directory_ops

        files = self._file_browser.get_files()
        survey = directory_ops.survey_video_metadata_strip(files)
        result = directory_ops.strip_video_metadata(survey)
        if result.written > 0:
            self._file_browser.refresh()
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
            self._file_browser.refresh()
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

        files = self._file_browser.get_files()
        survey = directory_ops.survey_frame_extraction(files)
        result = directory_ops.extract_frames_for_directory(
            survey, strategy, k=k, fps=fps, target_dir=target_dir,
            action_name=action_name, kind=kind,
            start_slot=start_slot, sample_ratio=sample_ratio,
        )
        if result.frames_written > 0:
            self._file_browser.refresh()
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
    # Seek to Trigger (report only; there is no player to move)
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
    def _resolve_run_mode(self, run_mode: str) -> Mode:
        resolved = Mode.__members__.get(run_mode)
        if resolved not in (Mode.GROUP, Mode.GROUP_COMPLEMENT):
            raise ValueError(f"run_mode must be GROUP or GROUP_COMPLEMENT, not {run_mode}")
        return resolved

    def _start_compare(self, compare_mode: CompareMode, compare_args: CompareArgs,
                       complement: bool = False) -> None:
        """With a file list open, the compare runs over the listed files, in
        the cache directory all list compares share."""
        from Weidr.utils.utils import Utils

        listed = self._file_browser.listed_files()
        if listed is not None:
            if not listed:
                raise ValueError("the open file list has no files to compare")
            compare_args.use_browsed_list(listed, self._file_browser.list_setup())
            compare_args.base_dir = Utils.get_no_directory_compare_cache_dir()
        try:
            self._runner.start(
                self._run_compare_task, [compare_mode, compare_args, complement],
                on_error=lambda msg: logger.error(_("Compare run failed: {0}").format(msg)),
            )
        except RuntimeError:
            raise ValueError("a compare is already running")

    def _run_compare_task(self, compare_mode: CompareMode, compare_args: CompareArgs,
                          complement: bool) -> None:
        # CompareManager.run compares with its own primary mode and ignores
        # compare_args.compare_mode. resolve_run_compare_mode returns the
        # primary mode for a composite setup, so it is never collapsed here.
        # Switched here, on the runner thread, so a
        # start refused because a run is in flight leaves that run's mode alone.
        if compare_mode != self._compare_manager.compare_mode:
            self._compare_manager.set_compare_mode(compare_mode)
        # Threshold, file limit and run flags from the manager's settings
        # (set_compare_settings), as the Qt window's SearchController applies
        # them; after the mode switch, since the default threshold is per mode.
        self._compare_manager.apply_settings_to_args(compare_args)
        self._compare_manager.run(compare_args)
        if complement:
            self._compare_manager.enter_complement_mode()

    def run_compare(self, mode: Optional[str], find_duplicates: bool, run_mode: str = "GROUP") -> None:
        """*run_mode* GROUP_COMPLEMENT runs the same GROUP compare, then
        switches to the files it left ungrouped, as the GUI's "View ungrouped
        files" button does. That button exists only after a plain GROUP run,
        so find_duplicates is refused with it. If every file was grouped the
        session stays in GROUP mode (compare_results' run_mode says which).
        """
        complement = self._resolve_run_mode(run_mode) == Mode.GROUP_COMPLEMENT
        if complement and find_duplicates:
            raise ValueError("run_mode GROUP_COMPLEMENT cannot be combined with find_duplicates")
        compare_mode = resolve_run_compare_mode(self._compare_manager, mode, searching=False)
        compare_args = CompareArgs(
            base_dir=self._base_dir,
            mode=Mode.GROUP,
            compare_mode=compare_mode,
            recursive=False,
            app_actions=self._actions,
        )
        compare_args.find_duplicates = find_duplicates
        self._start_compare(compare_mode, compare_args, complement=complement)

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
        compare_mode = resolve_run_compare_mode(self._compare_manager, mode, searching=True)
        compare_args = CompareArgs(
            base_dir=self._base_dir,
            mode=Mode.SEARCH,
            compare_mode=compare_mode,
            recursive=False,
            app_actions=self._actions,
            search_text=search_text,
            search_text_negative=search_text_negative,
            search_media_path=search_media_path,
        )
        # Not a CompareArgs constructor parameter -- only settable as an
        # attribute after construction.
        compare_args.negative_search_media_path = negative_search_media_path
        self._start_compare(compare_mode, compare_args)

    def is_compare_running(self) -> bool:
        return self._runner.is_running()

    def get_compare_settings(self) -> dict:
        return describe_compare_settings(self._compare_manager)

    def set_compare_settings(self, changes) -> dict:
        # A running compare syncs its own args back into the manager when it
        # finishes, which would undo these changes.
        if self.is_compare_running():
            raise ValueError("a compare is running; change settings once it has finished")
        apply_compare_settings(self._compare_manager, changes)
        return self.get_compare_settings()

    def list_classifiers(self) -> dict:
        return list_classifier_models()

    def get_compare_mode(self) -> str:
        return self._compare_manager.compare_mode.name

    def compare_results(self) -> dict:
        """Results with files that no longer exist left out.

        Nothing here updates the compare state when files are deleted or
        moved -- the Qt window does that through its refresh/delete handlers,
        and headless has neither -- so gone files are filtered at read time
        (one stat per listed path). As on a Qt delete, a group that losing
        members leaves with fewer than two is dropped; a group the engine
        itself returned with one member is kept.
        """
        cm = self._compare_manager
        file_groups = {}
        for index, group in cm.file_groups.items():
            present = {path: score for path, score in group.items() if os.path.exists(path)}
            if len(present) == len(group) or len(present) > 1:
                file_groups[index] = present
        return {
            "has_compare": cm.has_compare(),
            "run_mode": self._compare_master.mode.name,
            "file_groups": file_groups,
            "files_matched": [path for path in cm.files_matched if os.path.exists(path)],
        }

    # ------------------------------------------------------------------
    # Image generation
    # ------------------------------------------------------------------
    def run_image_generation(
        self, edit_suffix: Optional[str], target_dir: Optional[str],
        media_path: Optional[str] = None,
    ) -> None:
        """*media_path* defaults to the current file -- the MCP tool never
        passes it explicitly. The prevalidation GENERATE callback does: the
        file a prevalidation rule matched is not necessarily the file
        currently displayed (or, headlessly, the file browser's current
        cursor position), so it has to be threaded through rather than
        assumed.
        """
        if media_path is None:
            media_path = self.get_current_file()
        if media_path is None:
            raise ValueError("no current file to generate from")
        request_image_generation(
            _DEFAULT_IMAGE_GENERATION_TYPE, media_path,
            edit_suffix=edit_suffix, target_dir=target_dir,
        )

    def _generate_for_callback(
        self, media_path: Optional[str] = None, edit_suffix: Optional[str] = None,
        suppress_toast: bool = False, target_dir: Optional[str] = None,
    ) -> None:
        """The run_image_generation action, in the keyword shape
        AppActions._build_callbacks calls it with. suppress_toast is
        display-only; there is no toast to suppress here."""
        self.run_image_generation(edit_suffix, target_dir, media_path=media_path)


def run_smoke_test(expect_oqs: bool = False) -> int:
    """Check that a build starts: Weidr.utils.smoke_test's checks, the compare
    engines' imports and a CLIP embedding. Builds no session and starts no
    server. Returns the process exit code."""
    return smoke_test.run(
        lambda: smoke_test.startup_checks(expect_oqs) + smoke_test.compare_engine_checks()
        + smoke_test.embedding_checks())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve a Weidr browsing/comparison session over MCP, with no GUI.",
    )
    parser.add_argument("--base-dir", required=True, help="directory to browse")
    parser.add_argument("--host", default=None, help="default: config.mcp_server_host")
    parser.add_argument("--port", type=int, default=None, help="default: config.mcp_server_port")
    parser.add_argument("--token", default=None, help="default: config.mcp_server_token")
    args = parser.parse_args(argv)

    if not os.path.isdir(args.base_dir):
        parser.error(f"not a directory: {args.base_dir}")

    I18N.install_locale(config.locale, verbose=False)
    logger.info(describe_version())
    threading.Thread(target=remove_stale_unpack_dirs, args=(HEADLESS_UNPACK_DIR_PREFIX,),
                     name="unpack-cleanup", daemon=True).start()

    # Before the session builds a FileBrowser, which starts constructing
    # SortableFile objects against this cache immediately.
    file_metadata_cache.load()
    load_persisted_classifier_state()
    session = HeadlessMCPSession(args.base_dir)
    server = MCPServerExtension(
        session_resolver=lambda: session,
        host=args.host, port=args.port, token=args.token,
    )
    refusal = server.refuses_to_start()
    if refusal:
        logger.error(_("MCP server not started: {0}").format(refusal))
        return 1

    logger.info(_("Serving MCP for {0}").format(args.base_dir))
    try:
        started = server.start()
    finally:
        # Stopped runs are recorded as interrupted, resumable on the next start.
        pipeline_run_service.shutdown(timeout=3.0)
        pipeline_run_history.store()
        file_metadata_cache.store()
        classifier_prediction_cache.store()
        app_info_cache.store()
    return 0 if started else 1


if __name__ == "__main__":
    if "--smoke-test" in sys.argv[1:]:
        sys.exit(run_smoke_test(expect_oqs="--expect-oqs" in sys.argv[1:]))
    sys.exit(main())
