"""Start, stop and resume batch pipeline runs, for the GUI and MCP alike.

Every batch run goes through begin_run() and execute_run(), so each one is
recorded in pipeline_run_history and can be stopped from anywhere in this
process. The caller owns the worker thread: begin_run() registers the run
synchronously (and may refuse it), execute_run() is the blocking body the
caller's thread runs.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare import pipeline_run_history as prh
from Weidr.compare.pipeline_run_control import (
    CANCEL_SHUTDOWN,
    CANCEL_USER,
    PipelineRunControl,
)
from Weidr.compare.pipeline_run_history import PipelineRunRecord, RunStatus, pipeline_fingerprint
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import overlapping_pairs, same_directory_set
from Weidr.utils.translations import _

logger = get_logger("pipeline_run_service")


class RunRefused(ValueError):
    """A run that must not start (overlap with a running run, nothing to
    resume, ...). The message is English, like the MCP layer's errors."""


@dataclass
class RunPlan:
    """What the history says about running *pipeline* on some directories."""

    last_run: Optional[PipelineRunRecord] = None
    last_run_same_set: bool = False
    last_run_overlap: List[Tuple[str, str]] = field(default_factory=list)
    running: List[PipelineRunRecord] = field(default_factory=list)
    resumable: Optional[PipelineRunRecord] = None


@dataclass
class ResumeCheck:
    record: Optional[PipelineRunRecord]
    pipeline: object = None
    pipeline_changed: bool = False
    missing_directories: List[str] = field(default_factory=list)
    # The profile of that name is gone or now lists other directories; the
    # run's recorded directories are used either way.
    profile_changed: bool = False
    # Recorded file lists of a profile run whose list file is gone; resuming
    # skips them.
    missing_lists: List[str] = field(default_factory=list)
    problem: Optional[str] = None


@dataclass
class ActiveRun:
    run_id: str
    pipeline: object
    directories: List[str]
    profile_name: Optional[str]
    control: PipelineRunControl
    done: threading.Event = field(default_factory=threading.Event)
    # A run over a file list: its snapshot (Weidr.compare.pipeline_file_list_run),
    # and whether to order it by the pipeline's run_sort_by.
    file_list: object = None
    sort_by_pipeline: bool = False
    # A profile run's file lists (snapshots, run after the directories) and
    # (list path, reason) for each that could not be read.
    profile_lists: list = field(default_factory=list)
    unreadable_lists: list = field(default_factory=list)


_registry_lock = threading.RLock()
_active: Dict[str, ActiveRun] = {}


def _history():
    # Looked up per call so a test can swap the singleton.
    return prh.pipeline_run_history


def plan_run(pipeline_name: str, directories: Sequence[str], *, file_list=None) -> RunPlan:
    """With *file_list* (a FileListSnapshot), *directories* are ignored: the
    run is over its files, overlapping runs on their folders, and only a
    run over the same list counts as resumable."""
    history = _history()
    history.sync_from_disk()
    if file_list is not None:
        directories = file_list.parent_directories()
        resumable = history.latest_resumable(pipeline_name, run_source=file_list.run_source())
    else:
        directories = list(directories)
        resumable = history.latest_resumable(pipeline_name, directories)
    plan = RunPlan(
        running=history.running_overlapping(directories),
        resumable=resumable,
    )
    last = history.last_overlapping(pipeline_name, directories)
    if last is not None:
        plan.last_run = last
        plan.last_run_same_set = same_directory_set(last.directories, directories)
        if not plan.last_run_same_set:
            plan.last_run_overlap = overlapping_pairs(directories, last.directories)
    return plan


def begin_file_list_run(
    pipeline,
    file_list,
    *,
    source: str,
    resume_from: Optional[str] = None,
    allow_running_overlap: bool = False,
    sort_by_pipeline: bool = False,
) -> ActiveRun:
    """Record and register a run of *pipeline* over the files of *file_list*
    (a FileListSnapshot). It overlaps a running run when the folders of its
    files overlap that run's directories. With *resume_from*, the snapshot
    must be of the same list, read the same way, with the same files or
    fewer only by files that run processed. Raises RunRefused otherwise.
    """
    return begin_run(
        pipeline, file_list.parent_directories(), profile_name=None, source=source,
        resume_from=resume_from, allow_running_overlap=allow_running_overlap,
        file_list=file_list, sort_by_pipeline=sort_by_pipeline,
    )


def begin_run(
    pipeline,
    directories: Sequence[str],
    *,
    profile_name: Optional[str],
    source: str,
    resume_from: Optional[str] = None,
    allow_running_overlap: bool = False,
    file_list=None,
    sort_by_pipeline: bool = False,
) -> ActiveRun:
    """Record and register a run of *pipeline* over *directories*, or over
    *file_list* (see begin_file_list_run).

    A run on a profile (*profile_name*) also goes over the profile's file
    lists, after the directories, each read now; a list that can't be read
    is skipped and reported. With *resume_from*, the new run continues that
    run's checkpoint; pass that run's recorded directories. Its recorded
    lists are read again, and the list it stopped in must still fit what it
    processed (as for a file list run). Raises RunRefused when the
    directories or the lists' folders overlap a running run (unless
    *allow_running_overlap*) or when *resume_from* can't be resumed.
    """
    from Weidr.compare.pipeline_file_list_run import resume_problem

    history = _history()
    directories = [str(d) for d in directories]
    run_source = file_list.run_source() if file_list is not None else None
    with _registry_lock:
        history.sync_from_disk()
        original = history.get(resume_from) if resume_from is not None else None
        profile_lists, unreadable_lists, list_sources = _read_profile_lists(
            profile_name if file_list is None else None, original)
        list_directories = _list_directories(profile_lists)
        if not allow_running_overlap:
            running = history.running_overlapping(directories + list_directories)
            if running:
                r = running[0]
                raise RunRefused(
                    f"pipeline {r.pipeline_name!r} is already running on overlapping "
                    f"directories (run {r.run_id})"
                )
        seed = None
        if resume_from is not None:
            if original is None or not original.is_resumable:
                raise RunRefused(f"run {resume_from!r} cannot be resumed")
            seed = history.read_checkpoint(resume_from)
            if seed is None:
                raise RunRefused(f"run {resume_from!r} has no checkpoint to resume from")
            if original.is_file_list_run != (file_list is not None):
                raise RunRefused(f"run {resume_from!r} went over "
                                 f"{'a file list' if original.is_file_list_run else 'directories'}")
            if file_list is not None:
                problem = resume_problem(original.run_source, file_list, seed.processed_files)
                if problem is not None:
                    raise RunRefused(problem)
            problem = _stopped_list_problem(original, profile_lists, seed)
            if problem is not None:
                raise RunRefused(problem)

        record = PipelineRunRecord.new(
            pipeline.name, directories,
            profile_name=profile_name, source=source, owner=history.owner,
            pipeline_fingerprint=pipeline_fingerprint(pipeline),
            resumed_from=resume_from,
            run_source=run_source,
            list_sources=list_sources,
            list_directories=list_directories,
        )
        if seed is not None:
            record.files_evaluated = seed.files_evaluated
            record.files_skipped = seed.files_skipped
            record.errors = seed.errors
            record.action_counts = dict(seed.action_counts)
            record.directories_done = len(seed.completed_directories)
        run_id = record.run_id
        control = PipelineRunControl(
            run_id, directories + [s.list_path for s in profile_lists], seed=seed,
            checkpoint_sink=lambda cp: history.write_checkpoint(run_id, cp),
            progress_sink=lambda progress: history.update_progress(run_id, progress),
            started_at=record.started_at,
            resumed_from=resume_from,
        )
        history.add_run(record)
        if seed is not None:
            # The new run holds the checkpoint before the original lets go of it.
            history.write_checkpoint(run_id, seed)
            history.link_resume(resume_from, run_id)
        active = ActiveRun(run_id=run_id, pipeline=pipeline, directories=directories,
                           profile_name=profile_name, control=control,
                           file_list=file_list, sort_by_pipeline=sort_by_pipeline,
                           profile_lists=profile_lists, unreadable_lists=unreadable_lists)
        _active[run_id] = active
    if resume_from:
        logger.info(_("Pipeline {0!r}: run {1} started, resuming {2}; directories: {3}").format(
            pipeline.name, run_id, resume_from, len(directories)))
    else:
        logger.info(_("Pipeline {0!r}: run {1} started; directories: {2}").format(
            pipeline.name, run_id, len(directories)))
    return active


def _read_profile_lists(profile_name: Optional[str], original) -> tuple:
    """(snapshots, unreadable (path, reason), RunSources to record) of the
    file lists a run on *profile_name* goes over: a resumed run's recorded
    lists (*original*), else the profile's current ones."""
    from Weidr.compare.pipeline_file_list_run import profile_list_snapshots
    from Weidr.files.directory_profile import DirectoryProfile

    if original is not None:
        sources = list(original.list_sources)
        if not sources:
            return [], [], []
        snapshots, unreadable = profile_list_snapshots(sources)
        recorded = sources
    else:
        profile = DirectoryProfile.get_profile_by_name(profile_name) if profile_name else None
        if profile is None or not profile.file_lists:
            return [], [], []
        snapshots, unreadable = profile_list_snapshots(list(profile.file_lists))
        recorded = [snapshot.run_source() for snapshot in snapshots]
    for list_path, reason in unreadable:
        logger.warning(_("File list {0} of profile {1} could not be read and is skipped: {2}").format(
            list_path, profile_name or (original.profile_name if original else ""), reason))
    return snapshots, unreadable, recorded


def _list_directories(snapshots) -> List[str]:
    folders: List[str] = []
    seen = set()
    for snapshot in snapshots:
        for folder in snapshot.parent_directories():
            key = os.path.normcase(os.path.normpath(folder))
            if key not in seen:
                seen.add(key)
                folders.append(folder)
    return folders


def _stopped_list_problem(original, snapshots, seed) -> Optional[str]:
    """Why a profile run can't continue in the file list it stopped in, or
    None: that list must still fit the files the run processed in it."""
    from Weidr.compare.pipeline_file_list_run import resume_problem
    from Weidr.utils.path_utils import canonical_path

    current = seed.current_directory
    if not current or not original.list_sources:
        return None
    for source in original.list_sources:
        if canonical_path(source.list_path or "") != current:
            continue
        for snapshot in snapshots:
            if canonical_path(snapshot.list_path) == current:
                problem = resume_problem(source, snapshot, seed.processed_files)
                return None if problem is None else _("File list {0}: {1}").format(source.list_path, problem)
        return None  # unreadable now: skipped and reported
    return None


def execute_run(
    active: ActiveRun,
    *,
    generation_type=None,
    hide_callback: Optional[Callable] = None,
    notify_callback: Optional[Callable] = None,
    add_mark_callback: Optional[Callable] = None,
    blur_callback: Optional[Callable] = None,
):
    """Run the batch for *active* and record how it ended. Blocking.
    Returns the batch outcome; re-raises what the batch raised."""
    history = _history()
    control = active.control
    try:
        if active.file_list is not None:
            outcome = pipeline_batch.run_pipeline_over_file_list(
                active.pipeline, active.file_list,
                sort_by_pipeline=active.sort_by_pipeline,
                generation_type=generation_type,
                hide_callback=hide_callback,
                notify_callback=notify_callback,
                add_mark_callback=add_mark_callback,
                blur_callback=blur_callback,
                run_control=control,
            )
        else:
            outcome = pipeline_batch.run_pipeline_over_directories(
                active.pipeline, active.directories,
                file_lists=active.profile_lists,
                unreadable_lists=active.unreadable_lists,
                generation_type=generation_type,
                profile_name=active.profile_name,
                hide_callback=hide_callback,
                notify_callback=notify_callback,
                add_mark_callback=add_mark_callback,
                blur_callback=blur_callback,
                run_control=control,
            )
    except Exception as e:
        history.finish_run(active.run_id, RunStatus.FAILED,
                           error=str(e) or type(e).__name__, counters=control.snapshot())
        raise
    else:
        status = _record_outcome(active, outcome)
        logger.info(
            _("Pipeline {0!r}: run {1} ended: {2}").format(getattr(active.pipeline, "name", "?"), active.run_id, status.value)
        )
        return outcome
    finally:
        with _registry_lock:
            _active.pop(active.run_id, None)
        active.done.set()


def _record_outcome(active: ActiveRun, outcome) -> RunStatus:
    control = active.control
    # The batch's stats are the authority for the counters; a test double
    # for the batch may return an outcome without the newer fields.
    stats = getattr(outcome, "stats", None)
    counters = control.snapshot()
    if stats is not None:
        counters.files_evaluated = getattr(stats, "files_evaluated", counters.files_evaluated)
        counters.errors = getattr(stats, "errors", counters.errors)
        counters.action_counts = dict(getattr(stats, "action_counts", counters.action_counts))
    if getattr(outcome, "cancelled", False):
        status = RunStatus.INTERRUPTED if control.cancel_reason == CANCEL_SHUTDOWN else RunStatus.CANCELLED
    elif counters.errors:
        status = RunStatus.COMPLETED_WITH_ERRORS
    else:
        status = RunStatus.COMPLETED
    _history().finish_run(active.run_id, status,
                          summary=getattr(outcome, "summary", None),
                          dump_path=getattr(outcome, "dump_path", None),
                          counters=counters)
    return status


def abandon(active: ActiveRun, error: str) -> None:
    """Record a registered run whose worker never started as failed."""
    with _registry_lock:
        _active.pop(active.run_id, None)
    active.done.set()
    _history().finish_run(active.run_id, RunStatus.FAILED, error=error)


def check_resume(run_id: str) -> ResumeCheck:
    """Whether the run *run_id* can be resumed, and what changed since."""
    from Weidr.compare.classifier_pipeline import ClassifierPipelines
    from Weidr.files.directory_profile import DirectoryProfile

    record = _history().get(run_id)
    if record is None:
        return ResumeCheck(record=None, problem=_("This run is no longer in the history."))
    check = ResumeCheck(record=record)
    if record.resumed_by is not None:
        check.problem = _("This run was already resumed.")
        return check
    if not record.is_resumable:
        check.problem = _("Only cancelled, failed or interrupted runs with saved progress can be resumed.")
        return check
    pipeline = ClassifierPipelines.get_pipeline_by_name(record.pipeline_name)
    if pipeline is None:
        check.problem = _("Pipeline '{0}' no longer exists.").format(record.pipeline_name)
        return check
    check.pipeline = pipeline
    current = pipeline_fingerprint(pipeline)
    check.pipeline_changed = (
        current is not None and record.pipeline_fingerprint is not None
        and current != record.pipeline_fingerprint
    )
    if record.is_file_list_run:
        # The folders of the listed files; the list itself is checked when
        # the run is resumed with a new snapshot of it.
        if not os.path.isfile(record.run_source.list_path or ""):
            check.problem = _("The file list {0} no longer exists.").format(record.run_source.list_path)
        return check
    check.missing_directories = [d for d in record.directories if not os.path.isdir(d)]
    check.missing_lists = [s.list_path for s in record.list_sources
                           if not os.path.isfile(s.list_path or "")]
    if record.profile_name:
        profile = DirectoryProfile.get_profile_by_name(record.profile_name)
        check.profile_changed = (
            profile is None or not same_directory_set(profile.directories, record.directories)
        )
    return check


def request_stop(run_id: str) -> bool:
    """Ask the run *run_id* to stop after its current file. False when it
    isn't a run active in this process."""
    with _registry_lock:
        active = _active.get(run_id)
    if active is None:
        return False
    active.control.request_cancel(CANCEL_USER)
    _history().mark_stop_requested(run_id)
    return True


def active_run_ids() -> List[str]:
    with _registry_lock:
        return list(_active)


def is_active(run_id: str) -> bool:
    with _registry_lock:
        return run_id in _active


def shutdown(timeout: float = 3.0) -> None:
    """Stop every active run for process exit and wait up to *timeout*
    seconds in total. A run that doesn't end in time is left to the next
    start's reconciliation, which records it as interrupted."""
    with _registry_lock:
        actives = list(_active.values())
    for active in actives:
        active.control.request_cancel(CANCEL_SHUTDOWN)
    deadline = time.monotonic() + timeout
    for active in actives:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not active.done.wait(remaining):
            logger.warning(_("Pipeline run {0} still running at shutdown").format(active.run_id))


def reset() -> None:
    """Cancel and forget every active run (tests)."""
    with _registry_lock:
        actives = list(_active.values())
        _active.clear()
    for active in actives:
        active.control.request_cancel(CANCEL_SHUTDOWN)
