"""Run a classifier pipeline over a directory profile, the way the Pipelines
tab's "Run on Profile" button does, or over a file list as its "Run on
List…" does, without their dialogs.

The tab asks two questions before a run: a confirmation, which a caller
here has already answered by asking for the run, and "Teikr is not
reachable, continue anyway?", which the caller answers up front with
continue_without_teikr. Everything else follows the tab: the same
profile, directories, last-profile record, generation type fallback, batch
call and completion notification.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Callable, Optional

from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare.classifier_pipeline import ClassifierPipelines, PrevalidationPipeline
from Weidr.files.directory_profile import DirectoryProfile
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.background_runner import ThreadedTaskRunner
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("pipeline_profile_run")

# The profile selected in the Pipelines tab's "Run on profile" combo.
SELECTED_PROFILE_META_KEY = "classifier_pipelines_profile"


def last_profile_meta_key(pipeline_name: str) -> str:
    """Where the profile a pipeline was last run on is recorded."""
    return f"pipeline_last_profile:{pipeline_name}"


def ensure_pipelines_loaded() -> None:
    """Load pipelines only if none are loaded yet.

    A loaded list is already current (edits in the GUI update it and store
    right away), and ClassifierPipelines.load() replaces every object in it,
    including ones the GUI holds references to.
    """
    if not ClassifierPipelines.get_all_pipelines():
        ClassifierPipelines.load()


def list_pipelines() -> dict:
    ensure_pipelines_loaded()
    return {
        "pipelines": [
            {
                "name": p.name,
                "is_active": p.is_active,
                "kind": "prevalidation" if isinstance(p, PrevalidationPipeline) else "action",
                "last_profile": app_info_cache.get_meta(last_profile_meta_key(p.name), "") or None,
            }
            for p in ClassifierPipelines.get_all_pipelines()
        ],
        "selected_profile": app_info_cache.get_meta(SELECTED_PROFILE_META_KEY, "") or None,
    }


def list_directory_profiles() -> dict:
    """Profiles with their directories, and their file lists when they have
    any (a run on the profile goes over those after the directories)."""
    profiles = []
    for p in DirectoryProfile.directory_profiles:
        entry = {"name": p.name, "directories": list(p.directories)}
        if p.file_lists:
            entry["file_lists"] = list(p.file_lists)
        profiles.append(entry)
    return {"profiles": profiles}


def history_warnings(pipeline_name: str, directories) -> list:
    """English notes on earlier and running runs that touch *directories*."""
    from Weidr.compare import pipeline_run_service
    from Weidr.compare.pipeline_run_history import format_run_time

    plan = pipeline_run_service.plan_run(pipeline_name, directories)
    notes = []
    last = plan.last_run
    if last is not None:
        where = "these directories" if plan.last_run_same_set else "overlapping directories"
        notes.append(
            f"pipeline {pipeline_name!r} last ran on {where} at {format_run_time(last.started_at)} "
            f"({last.status.value}, profile {last.profile_name!r}, run {last.run_id})"
        )
    for r in plan.running:
        notes.append(
            f"pipeline {r.pipeline_name!r} is running on overlapping directories "
            f"(run {r.run_id}, started {format_run_time(r.started_at)})"
        )
    if plan.resumable is not None:
        notes.append(
            f"run {plan.resumable.run_id} on these directories did not finish "
            f"({plan.resumable.status.value}); resume_pipeline can continue it"
        )
    return notes


def list_run_warnings(pipeline_name: str, snapshot) -> list:
    """English notes on earlier and running runs over the list *snapshot*
    (a FileListSnapshot) or its files' folders."""
    from Weidr.compare import pipeline_run_service
    from Weidr.compare.pipeline_run_history import format_run_time

    plan = pipeline_run_service.plan_run(pipeline_name, (), file_list=snapshot)
    notes = []
    for r in plan.running:
        notes.append(
            f"pipeline {r.pipeline_name!r} is running on folders of this list's files "
            f"(run {r.run_id}, started {format_run_time(r.started_at)})"
        )
    if plan.resumable is not None:
        notes.append(
            f"run {plan.resumable.run_id} over this list did not finish "
            f"({plan.resumable.status.value}); resume_pipeline can continue it"
        )
    if snapshot.missing_at_start:
        notes.append(f"{snapshot.missing_at_start} listed file(s) do not exist and are skipped")
    return notes


def read_run_list(list_path: str, *, path_column: Optional[str] = None,
                  filter_column: Optional[str] = None, filter_value: Optional[str] = None):
    """Snapshot of the list file *list_path* for a run. Raises ValueError
    with the reason when it can't be read."""
    from Weidr.compare.pipeline_file_list_run import read_list_snapshot
    from Weidr.files.file_list_source import FileListError

    try:
        return read_list_snapshot(list_path, path_column=path_column,
                                  filter_column=filter_column, filter_value=filter_value)
    except (FileListError, OSError) as e:
        raise ValueError(f"cannot read file list {list_path!r}: {e}") from e


class PipelineProfileRuns:
    """At most one pipeline run started this way at a time, and the latest
    run's outcome. Runs go through pipeline_run_service like the Pipelines
    tab's, so they share one history and refuse to start on directories a
    running run (from either) overlaps."""

    def __init__(self) -> None:
        self._runner = ThreadedTaskRunner()
        self._lock = threading.Lock()          # guards _status
        self._start_lock = threading.Lock()    # makes check-then-start atomic
        self._status: dict = {"running": False, "pipeline": None, "run_id": None}

    def status(self) -> dict:
        with self._lock:
            status = {**self._status, "running": self._runner.is_running()}
        run_id = status.get("run_id")
        if run_id:
            from Weidr.compare.pipeline_run_history import pipeline_run_history
            record = pipeline_run_history.get(run_id)
            status["progress"] = record.to_public_dict() if record is not None else None
        return status

    def start(
        self, pipeline_name: str, profile_name: Optional[str], *,
        continue_without_teikr: bool,
        fallback_generation_type,
        hide_callback: Optional[Callable],
        notify_callback: Optional[Callable],
        blur_callback: Optional[Callable],
        list_path: Optional[str] = None,
        path_column: Optional[str] = None,
        filter_column: Optional[str] = None,
        filter_value: Optional[str] = None,
        use_open_list: bool = False,
        open_list: Optional[Callable] = None,
        follow_moves: Optional[Callable] = None,
    ) -> dict:
        """Start the run on a background thread and return what was started.

        Over a profile: *profile_name* defaults to the Pipelines tab's
        selected profile. Over a file list instead: the list file *list_path*
        (read with *path_column*, *filter_column* and *filter_value*, in list
        order), or with *use_open_list* the list the session browses, in its
        browsing order; *open_list* returns that as a FileListSnapshot, or
        None without one. *follow_moves(list_path, moves)* is called after
        the run for each list it went over, so a browsed list can drop the
        files the run moved. *fallback_generation_type* is used when the
        pipeline has none of its own; the caller resolves it
        (MediaDetails.get_image_specific_generation_mode() in the GUI).
        Raises ValueError when the run can't start.
        """
        with self._start_lock:
            return self._start(
                pipeline_name, profile_name,
                continue_without_teikr=continue_without_teikr,
                fallback_generation_type=fallback_generation_type,
                hide_callback=hide_callback, notify_callback=notify_callback,
                blur_callback=blur_callback,
                list_path=list_path, path_column=path_column,
                filter_column=filter_column, filter_value=filter_value,
                use_open_list=use_open_list, open_list=open_list, follow_moves=follow_moves,
            )

    def resume(
        self, run_id: Optional[str], *,
        continue_without_teikr: bool,
        fallback_generation_type,
        hide_callback: Optional[Callable],
        notify_callback: Optional[Callable],
        blur_callback: Optional[Callable],
        open_list: Optional[Callable] = None,
        follow_moves: Optional[Callable] = None,
    ) -> dict:
        """Continue the unfinished run *run_id* (default: the newest
        resumable one) over its recorded directories, skipping the files it
        already processed. A run over a file list continues over the list
        read again: the session's open list (*open_list*, as for start) when
        it is the same list read the same way, else the list file. Raises
        ValueError when it can't be resumed."""
        from Weidr.compare import pipeline_run_service
        from Weidr.compare.pipeline_run_history import pipeline_run_history

        with self._start_lock:
            if self._runner.is_running():
                raise ValueError("a pipeline run is already in progress")
            ensure_pipelines_loaded()
            pipeline_run_history.sync_from_disk()
            if not run_id:
                latest = pipeline_run_history.latest_resumable()
                if latest is None:
                    raise ValueError("no unfinished run to resume")
                run_id = latest.run_id
            check = pipeline_run_service.check_resume(run_id)
            if check.problem:
                raise ValueError(f"run {run_id!r} cannot be resumed: {check.problem}")
            if check.pipeline_changed:
                raise ValueError(
                    f"pipeline {check.record.pipeline_name!r} was edited since run {run_id!r}; "
                    "start a new run instead"
                )
            pipeline = check.pipeline
            errors = pipeline.run_errors()
            if errors:
                raise pipeline_batch.PipelineValidationError(pipeline.name, errors)
            record = check.record
            if record.is_file_list_run:
                snapshot = self._resume_snapshot(record.run_source, open_list)
                return self._launch(
                    pipeline, None, snapshot.parent_directories(),
                    warnings=[], resume_from=run_id, file_list=snapshot,
                    continue_without_teikr=continue_without_teikr,
                    fallback_generation_type=fallback_generation_type,
                    hide_callback=hide_callback, notify_callback=notify_callback,
                    blur_callback=blur_callback, follow_moves=follow_moves,
                )
            warnings = [f"directory no longer exists: {d}" for d in check.missing_directories]
            warnings += [f"file list no longer exists and is skipped: {p}" for p in check.missing_lists]
            return self._launch(
                pipeline, record.profile_name, list(record.directories),
                warnings=warnings, resume_from=run_id,
                continue_without_teikr=continue_without_teikr,
                fallback_generation_type=fallback_generation_type,
                hide_callback=hide_callback, notify_callback=notify_callback,
                blur_callback=blur_callback, follow_moves=follow_moves,
            )

    @staticmethod
    def _resume_snapshot(source, open_list: Optional[Callable]):
        """The list a resumed list run goes over: the session's open list if
        it is the recorded one, read the same way, else the list file."""
        opened = open_list() if open_list is not None else None
        if opened is not None and source.same_list(opened.run_source()):
            return opened
        return read_run_list(source.list_path or "", path_column=source.path_column,
                             filter_column=source.filter_column, filter_value=source.filter_value)

    def stop(self, run_id: Optional[str] = None) -> dict:
        """Ask a run active in this process to stop after its current file.
        *run_id* defaults to the run started here last, else the only
        active run. Raises ValueError when there is nothing to stop."""
        from Weidr.compare import pipeline_run_service

        if not run_id:
            with self._lock:
                run_id = self._status.get("run_id") if self._runner.is_running() else None
            if not run_id:
                active = pipeline_run_service.active_run_ids()
                if len(active) != 1:
                    raise ValueError(
                        "no pipeline run is active" if not active
                        else "several pipeline runs are active; pass run_id"
                    )
                run_id = active[0]
        if not pipeline_run_service.request_stop(run_id):
            raise ValueError(f"run {run_id!r} is not active in this process")
        return {"status": "stopping", "run_id": run_id}

    def history(self, limit: int = 50) -> dict:
        from Weidr.compare.pipeline_run_history import pipeline_run_history

        pipeline_run_history.sync_from_disk()
        records = pipeline_run_history.records()[:max(0, int(limit))]
        return {"runs": [r.to_public_dict() for r in records]}

    def _start(
        self, pipeline_name, profile_name, *, continue_without_teikr,
        fallback_generation_type, hide_callback, notify_callback, blur_callback,
        list_path=None, path_column=None, filter_column=None, filter_value=None,
        use_open_list=False, open_list=None, follow_moves=None,
    ) -> dict:
        if self._runner.is_running():
            raise ValueError("a pipeline run is already in progress")
        ensure_pipelines_loaded()
        pipeline = ClassifierPipelines.get_pipeline_by_name(pipeline_name)
        if pipeline is None:
            raise ValueError(f"no pipeline named {pipeline_name!r}")
        # Checked here too so the caller hears of it, not only the run thread.
        errors = pipeline.run_errors()
        if errors:
            raise pipeline_batch.PipelineValidationError(pipeline.name, errors)
        launch_kwargs = dict(
            continue_without_teikr=continue_without_teikr,
            fallback_generation_type=fallback_generation_type,
            hide_callback=hide_callback, notify_callback=notify_callback,
            blur_callback=blur_callback, follow_moves=follow_moves,
        )
        if list_path or use_open_list:
            snapshot = self._list_to_run(
                profile_name, list_path, use_open_list, open_list,
                path_column=path_column, filter_column=filter_column, filter_value=filter_value)
            return self._launch(
                pipeline, None, snapshot.parent_directories(),
                warnings=list_run_warnings(pipeline.name, snapshot), resume_from=None,
                file_list=snapshot, **launch_kwargs,
            )
        if path_column or filter_column or filter_value:
            raise ValueError("path_column, filter_column and filter_value need a list_path")
        if not profile_name:
            profile_name = app_info_cache.get_meta(SELECTED_PROFILE_META_KEY, "") or None
            if not profile_name:
                raise ValueError("no profile_name given and none is selected in the Pipelines tab")
        profile = DirectoryProfile.get_profile_by_name(profile_name)
        if profile is None:
            raise ValueError(f"no directory profile named {profile_name!r}")
        directories = list(profile.directories)
        warnings = history_warnings(pipeline.name, directories)
        if profile.file_lists:
            warnings.append(f"the profile's file lists are run after its directories: "
                            f"{', '.join(profile.file_lists)}")
        return self._launch(
            pipeline, profile_name, directories,
            warnings=warnings, resume_from=None, **launch_kwargs,
        )

    @staticmethod
    def _list_to_run(profile_name, list_path, use_open_list, open_list, *,
                     path_column, filter_column, filter_value):
        """The FileListSnapshot a list run goes over; raises ValueError when
        the request is contradictory, no list is open or the list is empty."""
        if profile_name:
            raise ValueError("pass either profile_name or a file list (list_path / open_list), not both")
        if use_open_list:
            if list_path or path_column or filter_column or filter_value:
                raise ValueError("open_list runs the open list as browsed; "
                                 "list_path, path_column and filter settings do not apply")
            snapshot = open_list() if open_list is not None else None
            if snapshot is None:
                raise ValueError("no file list is open in this session")
        else:
            snapshot = read_run_list(list_path, path_column=path_column,
                                     filter_column=filter_column, filter_value=filter_value)
        if not snapshot.paths:
            raise ValueError(f"the file list {snapshot.list_path!r} holds no files to run on")
        return snapshot

    def _launch(
        self, pipeline, profile_name, directories, *, warnings, resume_from,
        continue_without_teikr, fallback_generation_type,
        hide_callback, notify_callback, blur_callback,
        file_list=None, follow_moves: Optional[Callable] = None,
    ) -> dict:
        from Weidr.compare import pipeline_run_service
        from Weidr.files.marked_files import MarkedFiles

        warnings = list(warnings)
        if pipeline.has_generate_action():
            from extensions.teikr_client import TeikrClient
            if not TeikrClient.is_reachable():
                if not continue_without_teikr:
                    raise ValueError(
                        f"pipeline {pipeline.name!r} has GENERATE actions but Teikr is not "
                        "reachable; pass continue_without_teikr=true to run anyway"
                    )
                warnings.append(
                    "Teikr is not reachable: generated images won't be produced "
                    "unless it starts before the run completes"
                )

        generation_type = (
            pipeline.generation_type if pipeline.generation_type is not None
            else fallback_generation_type
        )
        # RunRefused is a ValueError: overlap with a running run.
        if file_list is not None:
            active = pipeline_run_service.begin_file_list_run(
                pipeline, file_list, source="mcp", resume_from=resume_from)
        else:
            active = pipeline_run_service.begin_run(
                pipeline, directories, profile_name=profile_name, source="mcp",
                resume_from=resume_from,
            )
        run_lists = (
            [file_list.list_path] if file_list is not None
            else [s.list_path for s in active.profile_lists]
        )
        if profile_name:
            app_info_cache.set_meta(last_profile_meta_key(pipeline.name), profile_name)

        def run() -> None:
            outcome = pipeline_run_service.execute_run(
                active,
                generation_type=generation_type,
                hide_callback=hide_callback,
                notify_callback=notify_callback,
                add_mark_callback=MarkedFiles.add_mark_if_not_present,
                blur_callback=blur_callback,
            )
            with self._lock:
                self._status["stats"] = dataclasses.asdict(outcome.stats)
                self._status["summary"] = outcome.summary
                self._status["cancelled"] = getattr(outcome, "cancelled", False)
                self._status["post_mortem"] = getattr(outcome, "post_mortem", None)
            moves = getattr(outcome, "moves", None)
            if follow_moves is not None and moves:
                for list_path in run_lists:
                    try:
                        follow_moves(list_path, moves)
                    except Exception:
                        logger.exception(
                            _("File list {0} could not follow the run's moves").format(list_path)
                        )
            if notify_callback is not None:
                try:
                    notify_callback(outcome.summary)
                except Exception:
                    logger.exception(_("Pipeline completion notification failed"))

        def on_error(message: str) -> None:
            with self._lock:
                self._status["error"] = message

        def on_finished() -> None:
            with self._lock:
                self._status["finished_at"] = time.time()

        started = {
            "run_id": active.run_id,
            "pipeline": pipeline.name,
            "profile": profile_name,
            "directories": directories,
            "warnings": warnings,
        }
        if file_list is not None:
            started["file_list"] = file_list.list_path
            started["files"] = len(file_list.paths)
        elif run_lists:
            started["file_lists"] = run_lists
        if active.unreadable_lists:
            started["warnings"] = warnings + [
                f"file list could not be read and is skipped: {path} ({reason})"
                for path, reason in active.unreadable_lists
            ]
        if resume_from:
            started["resumed_from"] = resume_from
        with self._lock:
            self._status = {
                **started, "started_at": time.time(), "finished_at": None,
                "stats": None, "summary": None, "error": None, "cancelled": False,
                "post_mortem": None,
            }
        try:
            self._runner.start(run, on_error=on_error, on_finished=on_finished)
        except Exception as e:
            pipeline_run_service.abandon(active, str(e))
            raise
        return {"status": "started", **started}


# One per process: pipelines and profiles are process-wide, so is the run.
pipeline_runs = PipelineProfileRuns()
