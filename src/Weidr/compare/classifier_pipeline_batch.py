"""Qt-free execution of a classifier pipeline over whole directories or the
files of a file list.

run_pipeline_over_directories() and run_pipeline_over_file_list() are the
entry points, sharing one file loop; the rest are the pieces it assembles -- generate/scramble dispatch state, and the run dump written
afterwards. Nothing here is presentation or Qt, so the GUI and a headless
caller share one implementation: the file ordering, the cross-directory
stem-group gate and the reporting rules exist once, not per caller.

run_one_scramble is looked up as a module global at dispatch time rather than
captured, so patching it on this module affects work already queued.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

if TYPE_CHECKING:
    from Weidr.compare.classifier_pipeline import ClassifierPipeline
    from Weidr.compare.pipeline_run_control import PipelineRunControl

logger = get_logger("classifier_pipeline_batch")


class PipelineValidationError(ValueError):
    """A batch run refused because the pipeline fails validate(); *errors*
    are validate()'s messages."""

    def __init__(self, pipeline_name: str, errors: list[str]):
        self.errors = list(errors)
        super().__init__(
            _("Pipeline {0} cannot run until these are fixed:\n{1}").format(
                pipeline_name, "\n".join(self.errors)
            )
        )


@dataclass
class PipelineRunOutcome:
    """What a finished (completed or cancelled) batch run produced."""

    stats: Any
    report: Any
    summary: str
    generates: list
    scrambles: list
    cancelled: bool = False
    dump_path: Optional[str] = None
    # The stem-group post-mortem's bucket index (Weidr.compare.pipeline_post_mortem.
    # status_summary) when it is presented, else None; the full post-mortem
    # is the dump's "post_mortem" block.
    post_mortem: Optional[dict] = None
    # (old path, new path) of each file a MOVE action moved, for a run over
    # a file list (so a list shown in a window can follow); else empty.
    moves: list = field(default_factory=list)


@dataclass
class _RunSection:
    """One part of a run's file loop: a directory, or a file list's snapshot.
    *key* identifies it in the checkpoint and the counts by section."""

    key: str
    directory: Optional[str] = None
    snapshot: Any = None
    sort_by_pipeline: bool = False


def run_one_scramble(
    path: str, modifier: str | None, skip_existing: bool = False
) -> None:
    from Weidr.image.image_ops import ImageOps
    ImageOps.scramble_by_modifier(path, modifier, skip_existing=skip_existing)


def make_scramble_batch_state(
    scramble_batch_size: int | None,
    on_flush: Optional[Callable[[], None]] = None,
    on_result: Optional[Callable[[dict], None]] = None,
) -> tuple[list, object, object]:
    """Build the scramble-execution state for a pipeline run.

    Returns (all_scrambles, on_scramble, execute_batch) where:
      all_scrambles   – grows with every call to on_scramble; written to the dump.
      on_scramble     – use as ActionCallbacks.scramble_callback.
      execute_batch   – call at end-of-run to flush any remainder; also called
                        automatically at each intermediate BATCH_SIZE threshold.

    scramble_batch_size=None means no intermediate flushes; one flush at end-of-run.
    Setting pipeline_scramble_batch_size=0 in config produces None (inline-like behaviour).
    on_flush, if given, is called after each non-empty flush. on_result, if
    given, is called before it with {path: error text} for the items that failed.
    """
    all_scrambles: list[tuple[str, str | None]] = []
    flush_scrambles: list[tuple[str, str | None]] = []

    def execute_batch() -> None:
        if not flush_scrambles:
            return
        batch = list(flush_scrambles)
        flush_scrambles.clear()
        from concurrent.futures import ThreadPoolExecutor
        # 4 workers: modest parallelism without saturating I/O alongside the scan loop.
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                (path, pool.submit(run_one_scramble, path, modifier))
                for path, modifier in batch
            ]
            failures: dict = {}
            for path, f in futures:
                try:
                    f.result()
                except Exception as e:
                    logger.exception(_("Scramble batch item failed"))
                    failures[path] = f"{type(e).__name__}: {e}"
        if on_result is not None:
            on_result(failures)
        if on_flush is not None:
            on_flush()

    def on_scramble(path: str, modifier: str | None = None) -> None:
        all_scrambles.append((path, modifier))
        flush_scrambles.append((path, modifier))
        if scramble_batch_size is not None and len(flush_scrambles) >= scramble_batch_size:
            execute_batch()

    return all_scrambles, on_scramble, execute_batch


def make_generate_batch_state(
    generation_type,
    generate_batch_size: int | None,
    on_flush: Optional[Callable[[], None]] = None,
    on_result: Optional[Callable[[bool, Optional[str]], None]] = None,
) -> tuple[list, object, object]:
    """Build the generate-dispatch state for a pipeline run.

    Returns (all_generates, on_generate, dispatch_batch) where:
      all_generates   – grows with every call to on_generate; written to the dump.
      on_generate     – use as ActionCallbacks.generate_callback.
      dispatch_batch  – call at the end-of-run to flush any remainder; also
                        called automatically at each intermediate BATCH_SIZE threshold.

    generate_batch_size=None disables intermediate flushes; one dispatch happens
    at end-of-run.  Setting pipeline_generate_batch_size=0 in config produces None.
    on_flush, if given, is called after each non-empty dispatch, failed or not.
    on_result, if given, is called before it with (succeeded, error text).
    """
    all_generates: list[tuple[str, str | None]] = []
    flush_generates: list[tuple[str, str | None, str | None]] = []

    def dispatch_batch() -> None:
        if not flush_generates:
            return
        batch = list(flush_generates)
        flush_generates.clear()
        batch_args = [
            {
                'image': path,
                'append': False,
                **({'edit_suffix': suffix} if suffix else {}),
                **({'target_dir': tdir} if tdir else {}),
            }
            for path, suffix, tdir in batch
        ]
        error = None
        try:
            from extensions.teikr_client import TeikrClient
            TeikrClient().run_batch(generation_type, batch_args)
        except Exception as e:
            logger.exception(
                _("Intermediate generate batch failed; items in all_generates for rerun")
            )
            error = f"{type(e).__name__}: {e}"
        if on_result is not None:
            on_result(error is None, error)
        if on_flush is not None:
            on_flush()

    def on_generate(path: str, edit_suffix: str | None = None, target_dir: str | None = None) -> None:
        all_generates.append((path, edit_suffix))
        flush_generates.append((path, edit_suffix, target_dir))
        if generate_batch_size is not None and len(flush_generates) >= generate_batch_size:
            dispatch_batch()

    return all_generates, on_generate, dispatch_batch


def find_latest_dump(pipeline: "ClassifierPipeline"):
    """Return the most recent dump Path for *pipeline*, or None if absent."""
    try:
        from Weidr.utils.logging_setup import get_log_dir
        safe_name = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in pipeline.name
        )
        return max(get_log_dir().glob(f"pipeline_run_*_{safe_name}.json"), default=None)
    except Exception:
        return None


def write_pipeline_run_dump(
    pipeline, stats, report,
    all_generates=(), all_scrambles=(),
    run_info: Optional[dict] = None,
    post_mortem: Optional[dict] = None,
) -> Optional[Path]:
    """Write the run's JSON dump to the log directory and return its path,
    or None if writing failed. *run_info* (run id, status, start time, ...)
    is written as the dump's "run" block when given, *post_mortem*
    (Weidr.compare.pipeline_post_mortem) as its "post_mortem" block."""
    try:
        import json
        from datetime import datetime
        from Weidr.utils.logging_setup import get_log_dir
        dump = {
            "timestamp": datetime.now().isoformat(),
            "pipeline": pipeline.to_dict(),
            "stats": {
                "pipeline_name": stats.pipeline_name,
                "profile_name": stats.profile_name,
                "directories": stats.directories,
                "files_by_directory": stats.files_by_directory,
                "files_evaluated": stats.files_evaluated,
                "errors": stats.errors,
                "action_counts": stats.action_counts,
                "generates_queued": stats.generates_queued,
                "generation_type_label": stats.generation_type_label,
                "generation_type_value": stats.generation_type_value,
                "category_map": stats.category_map,
                "cancelled": getattr(stats, "cancelled", False),
                "run_id": getattr(stats, "run_id", None),
                "resumed_from": getattr(stats, "resumed_from", None),
                "files_skipped": getattr(stats, "files_skipped", 0),
                "source": getattr(stats, "source", None),
                "files_missing": getattr(stats, "files_missing", 0),
                "file_lists": getattr(stats, "file_lists", []),
                "file_lists_unreadable": getattr(stats, "file_lists_unreadable", []),
                "files_excluded": getattr(stats, "files_excluded", 0),
            },
            "generates": [
                {"path": path, "modifier": modifier}
                for path, modifier in all_generates
            ],
            "scrambles": [
                {"path": path, "modifier": modifier}
                for path, modifier in all_scrambles
            ],
            "messages": [
                {
                    "severity": m.severity,
                    "node": m.node,
                    "image_path": m.image_path,
                    "detail": m.detail,
                    "data": m.data,
                }
                for m in report.messages()
            ],
            # Per LLM question node and model: answers by kind.
            "llm_answers": report.llm_answer_counts(),
            # Empty unless the pipeline sets record_node_verdicts; one entry
            # per evaluated file, already JSON-ready (see
            # Weidr.compare.pipeline_decision_record).
            "decisions": report.decisions(),
        }
        if run_info is not None:
            dump["run"] = dict(run_info)
        if post_mortem is not None:
            dump["post_mortem"] = post_mortem
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in pipeline.name)
        dump_path = get_log_dir() / f"pipeline_run_{ts}_{safe_name}.json"
        dump_path.write_text(json.dumps(dump, indent=2, default=str), encoding="utf-8")
        logger.info(_("Pipeline run data written to {0}").format(dump_path))
        return dump_path
    except Exception:
        logger.exception(_("Failed to write pipeline run dump"))
        return None


def _seed_summary(
    report, image_path: str, outcome, messages_since: int, substitution_enabled: bool,
) -> Optional[str]:
    """One summary per stem group the run handled, or None for this file.

    With a preferred source file configured (*substitution_enabled*), a group
    is handled by whichever member the run reaches first: summarize when its
    nodes ran on the preferred file (naming the seed too), when it was skipped,
    or when the missing preferred file was requested. Members skipped by the
    group's done mark carry no context and get none, even the seed. Without
    it, the seed's own run stands for the group.
    """
    context = outcome.context
    if substitution_enabled:
        if context is None:
            return None
        if outcome.evaluated:
            return report.format_seed_summary(
                context.evaluated_path, outcome.action, messages_since,
                seed_path=context.seed_path,
            )
        if context.skip_reason is not None or context.preferred_to_generate is not None:
            return report.format_seed_summary(image_path, outcome.action, messages_since)
        return None
    from Weidr.files.related_image import extract_filename_base_stem
    base_stem = extract_filename_base_stem(image_path)
    file_stem = os.path.splitext(os.path.basename(image_path))[0]
    if base_stem and file_stem.lower() == base_stem.lower():
        return report.format_seed_summary(image_path, outcome.action, messages_since)
    return None


def run_pipeline_over_file_list(
    pipeline: "ClassifierPipeline",
    snapshot,
    *,
    sort_by_pipeline: bool = False,
    generation_type=None,
    hide_callback: Optional[Callable] = None,
    notify_callback: Optional[Callable] = None,
    add_mark_callback: Optional[Callable] = None,
    blur_callback: Optional[Callable] = None,
    write_dump: bool = True,
    run_control: Optional["PipelineRunControl"] = None,
) -> PipelineRunOutcome:
    """Evaluate *pipeline* against the files of a file list, in the order of
    *snapshot* (Weidr.compare.pipeline_file_list_run.FileListSnapshot), or ordered
    by the pipeline's run_sort_by with *sort_by_pipeline*.

    Like run_pipeline_over_directories, with these differences: the files
    are the snapshot's, of the types a directory run gathers; a file missing
    at the start or when its turn comes is counted, not evaluated; each file
    is evaluated with its own folder as base directory; there is no profile.
    Stem groups still look for related files in the files' folders, so a
    seed that is not listed is found but not evaluated as an entry itself.
    outcome.moves lists the files MOVE actions moved.
    """
    return _run_batch(
        pipeline,
        [_RunSection(key=snapshot.list_path, snapshot=snapshot, sort_by_pipeline=sort_by_pipeline)],
        generation_type=generation_type, profile_name=None,
        hide_callback=hide_callback, notify_callback=notify_callback,
        add_mark_callback=add_mark_callback, blur_callback=blur_callback,
        write_dump=write_dump, run_control=run_control,
        run_source=snapshot.run_source(),
    )


def run_pipeline_over_directories(
    pipeline: "ClassifierPipeline",
    directories: Sequence[str],
    *,
    file_lists: Sequence = (),
    unreadable_lists: Sequence = (),
    generation_type=None,
    profile_name: Optional[str] = None,
    hide_callback: Optional[Callable] = None,
    notify_callback: Optional[Callable] = None,
    add_mark_callback: Optional[Callable] = None,
    blur_callback: Optional[Callable] = None,
    write_dump: bool = True,
    run_control: Optional["PipelineRunControl"] = None,
) -> PipelineRunOutcome:
    """Evaluate *pipeline* against every file in *directories*.

    This is the whole batch run: it builds the generate/scramble dispatch state
    from config, assembles ActionCallbacks around the caller's presentation
    callbacks, walks the directories, flushes both batches at the end, and
    writes the run dump. Callers supply only what differs between them -- the
    GUI its notification callbacks, a headless caller none or its own -- so the
    ordering, stem-group and reporting rules exist once rather than per caller.

    generation_type is resolved by the caller because the GUI falls back to an
    application-wide setting the pipeline itself does not know about.

    Blocking and single-threaded; run it on a worker thread if the caller must
    stay responsive. Raises PipelineValidationError, before touching any file,
    when the pipeline fails validate().

    *run_control* makes the run stoppable and resumable: it is checked for
    cancellation before every file, told about each processed file and each
    finished directory, and, when seeded from an earlier run's checkpoint,
    supplies the directories and files to skip plus the counters, stem-group
    gate and undispatched generate/scramble work to carry over. A cancelled
    run still dispatches the work its processed files decided on and writes
    its dump; outcome.cancelled tells it apart.

    *file_lists* (FileListSnapshots, a profile run's lists) are run after
    the directories, each as a section of its own, like
    run_pipeline_over_file_list's; *unreadable_lists* ((list path, reason))
    are only reported.
    """
    sections = [_RunSection(key=d, directory=d) for d in directories]
    sections += [_RunSection(key=snapshot.list_path, snapshot=snapshot) for snapshot in file_lists]
    return _run_batch(
        pipeline, sections,
        generation_type=generation_type, profile_name=profile_name,
        hide_callback=hide_callback, notify_callback=notify_callback,
        add_mark_callback=add_mark_callback, blur_callback=blur_callback,
        write_dump=write_dump, run_control=run_control,
        unreadable_lists=unreadable_lists,
    )


def _run_batch(
    pipeline: "ClassifierPipeline",
    sections: list,
    *,
    generation_type,
    profile_name: Optional[str],
    hide_callback: Optional[Callable],
    notify_callback: Optional[Callable],
    add_mark_callback: Optional[Callable],
    blur_callback: Optional[Callable],
    write_dump: bool,
    run_control: Optional["PipelineRunControl"],
    run_source=None,
    unreadable_lists: Sequence = (),
) -> PipelineRunOutcome:
    """The file loop shared by directory and file list runs: each section's
    files in turn, with one stem-group gate, report, checkpoint and dump."""
    errors = pipeline.validate()
    if errors:
        raise PipelineValidationError(pipeline.name, errors)

    from Weidr.compare.action_callbacks import ActionCallbacks
    from Weidr.compare.base_compare import gather_files
    from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context
    from Weidr.compare.pipeline_post_mortem import StemGroupLedger
    from Weidr.compare.pipeline_run_report import PipelineRunReport, PipelineRunStats
    from Weidr.files.related_image import (
        clear_base_stem_dir_cache,
        clear_generate_gate_cache,
    )
    from Weidr.utils.constants import ClassifierActionType

    directories = [section.directory for section in sections if section.directory is not None]
    list_paths = [section.snapshot.list_path for section in sections if section.snapshot is not None]
    section_keys = [section.key for section in sections]
    still_in_profile = _profile_membership_check(profile_name, directories, list_paths)
    ledger = StemGroupLedger(
        pipeline,
        run_id=run_control.run_id if run_control is not None else None,
        resumed_from=run_control.resumed_from if run_control is not None else None,
        seeded_stems=run_control.seed_processed_stems() if run_control is not None else None,
    )

    # 0 means "no intermediate flush" (single batch at end-of-run).
    _gen_cfg = config.pipeline_generate_batch_size
    _scr_cfg = config.pipeline_scramble_batch_size
    # all_generates/all_scrambles are the full audit record: written to the
    # dump and used by rerun-last, regardless of how often the batch flushed.
    all_generates, on_generate, dispatch_generate_batch = make_generate_batch_state(
        generation_type, _gen_cfg if _gen_cfg > 0 else None,
        on_flush=run_control.generates_flushed if run_control is not None else None,
        on_result=ledger.generates_flushed,
    )
    all_scrambles, on_scramble, execute_scramble_batch = make_scramble_batch_state(
        _scr_cfg if _scr_cfg > 0 else None,
        on_flush=run_control.scrambles_flushed if run_control is not None else None,
        on_result=ledger.scrambles_flushed,
    )
    if run_control is not None:
        base_on_generate, base_on_scramble = on_generate, on_scramble

        # Noted before the base callback, which may flush (and clear) at once.
        def on_generate(path, edit_suffix=None, target_dir=None):
            run_control.note_generate(path, edit_suffix, target_dir)
            base_on_generate(path, edit_suffix, target_dir)

        def on_scramble(path, modifier=None):
            run_control.note_scramble(path, modifier)
            base_on_scramble(path, modifier)

    # The ledger hears of each request before the callback, which may flush it.
    unrecorded_on_generate, unrecorded_on_scramble = on_generate, on_scramble

    def on_generate(path, edit_suffix=None, target_dir=None):
        ledger.generate_queued(path, edit_suffix)
        unrecorded_on_generate(path, edit_suffix, target_dir)

    def on_scramble(path, modifier=None):
        ledger.scramble_queued(path, modifier)
        unrecorded_on_scramble(path, modifier)

    moves: list = []
    callbacks = ActionCallbacks(
        hide_callback=hide_callback,
        notify_callback=notify_callback,
        add_mark_callback=add_mark_callback,
        blur_callback=blur_callback,
        generate_callback=on_generate,
        scramble_callback=on_scramble,
        moved_callback=(
            (lambda old, new: moves.append((old, new)))
            if any(section.snapshot is not None for section in sections) else None
        ),
    )

    clear_base_stem_dir_cache()
    clear_generate_gate_cache()
    report = PipelineRunReport()
    report.ledger = ledger
    total = 0
    errors = 0
    actions: dict[str, int] = {}
    files_by_directory: dict[str, int] = {}
    files_missing = 0
    files_excluded = 0
    # One set shared across every directory in the run, so a stem group
    # spanning two scanned directories is still only evaluated once.
    # None disables the stem-group gate entirely (every file evaluated).
    processed_stems = set() if pipeline.dedupe_stem_groups else None
    cancelled = False
    from Weidr.compare.llm_question import cancel_scope, history_scope
    run_id = run_control.run_id if run_control is not None else ""
    from extensions.llm import CancelToken
    llm_cancel = CancelToken()
    if run_control is not None:
        run_control.add_cancel_listener(llm_cancel.cancel)

    if run_control is not None:
        total, errors, actions, files_by_directory = run_control.seed_counters()
        if processed_stems is not None:
            processed_stems = run_control.seed_processed_stems() or set()
        for path, edit_suffix, target_dir in run_control.carried_generates():
            on_generate(path, edit_suffix, target_dir)
        for path, modifier in run_control.carried_scrambles():
            on_scramble(path, modifier)

    for section_index, section in enumerate(sections):
        key = section.key
        if run_control is not None:
            if run_control.is_cancelled():
                cancelled = True
                ledger.directories_not_scanned(section_keys[section_index:])
                break
            if run_control.is_directory_completed(key):
                ledger.directory_completed_earlier(key)
                continue
        if not still_in_profile(section):
            _log_left_profile(pipeline, key, profile_name)
            ledger.directories_not_scanned([key])
            continue
        if section.directory is not None:
            directory = section.directory
            files = pipeline.sort_files_for_run(list(gather_files(directory)))
            items = [(path, path) for path in files]
            logger.info(
                "Pipeline %r: scanning %s — %d file(s)", pipeline.name, directory, len(files)
            )
        else:
            items, missing, excluded = _list_section_items(pipeline, section)
            files_missing += missing
            files_excluded += excluded
            files = [path for path, _origin in items]
            logger.info(
                "Pipeline %r: file list %s — %d file(s), %d missing, %d of another type",
                pipeline.name, key, len(files), missing, excluded,
            )
            _warn_missing_columns(pipeline, section.snapshot, report)
        ledger.directory_gathered(key, files)
        files_by_directory[key] = len(files)
        if run_control is not None:
            run_control.directory_started(key, len(files))
        left_profile = False
        for image_path, origin in items:
            if run_control is not None:
                if run_control.is_cancelled():
                    cancelled = True
                    break
                if run_control.is_file_processed(origin):
                    ledger.file_skipped_resumed(image_path)
                    continue
            if not still_in_profile(section):
                _log_left_profile(pipeline, key, profile_name)
                left_profile = True
                break
            if section.directory is not None:
                base_directory = section.directory
            else:
                if not os.path.isfile(image_path):
                    # Gone since the start, e.g. moved for an earlier file of
                    # its stem group.
                    files_missing += 1
                    if run_control is not None:
                        run_control.file_done(
                            origin, processed_stems=processed_stems,
                            files_evaluated=total, errors=errors,
                            action_counts=actions, files_by_directory=files_by_directory,
                        )
                    continue
                base_directory = os.path.dirname(image_path)
            ledger.file_started(image_path)
            try:
                msg_snapshot = report.message_count()
                # A list section's rows feed column conditions; passed only
                # then, so the directory loop calls the runner as before.
                list_kwargs = (
                    {"record_lookup": section.snapshot.record_for}
                    if section.snapshot is not None else {}
                )
                with cancel_scope(llm_cancel), history_scope(run_id=run_id, pipeline=pipeline.name):
                    outcome = run_pipeline_with_context(
                        pipeline, image_path, callbacks,
                        base_directory=base_directory, report=report,
                        processed_stems=processed_stems, **list_kwargs,
                    )
                if outcome.unanswered and llm_cancel.is_cancelled:
                    # Interrupted by the cancel: not marked processed, so a
                    # resumed run evaluates it again.
                    ledger.file_finished(image_path)
                    cancelled = True
                    break
                result = outcome.action
                total += 1
                action_key = result.value if isinstance(result, ClassifierActionType) else "(no action)"
                actions[action_key] = actions.get(action_key, 0) + 1
                if not config.debug:
                    summary = _seed_summary(
                        report, image_path, outcome, msg_snapshot,
                        bool(pipeline.preferred_target_suffix()),
                    )
                    if summary:
                        logger.info("Pipeline %r: %s", pipeline.name, summary)
            except Exception as e:
                errors += 1
                logger.exception(_("Pipeline run error on {0}").format(image_path))
                ledger.file_error(image_path, e)
            ledger.file_finished(image_path)
            if run_control is not None:
                # A file that raised counts as processed too, so resuming
                # doesn't retry it forever.
                run_control.file_done(
                    origin, processed_stems=processed_stems,
                    files_evaluated=total, errors=errors,
                    action_counts=actions, files_by_directory=files_by_directory,
                )
        if cancelled:
            ledger.directories_not_scanned(section_keys[section_index + 1:])
            break
        if left_profile:
            # Not marked finished: the rest of it was never evaluated.
            continue
        if run_control is not None:
            run_control.directory_finished(key)

    if cancelled:
        logger.info(
            _("Pipeline {0!r}: run cancelled after {1} file(s)").format(pipeline.name, total)
        )

    gen_label = generation_type.get_text() if generation_type is not None else None
    stats = PipelineRunStats(
        pipeline_name=pipeline.name,
        profile_name=profile_name,
        directories=directories,
        source=(
            {"kind": run_source.kind, "list_path": run_source.list_path,
             "path_column": run_source.path_column, "filter_column": run_source.filter_column,
             "filter_value": run_source.filter_value, "file_count": run_source.file_count,
             "fingerprint": run_source.fingerprint}
            if run_source is not None else None
        ),
        files_missing=files_missing,
        files_excluded=files_excluded,
        file_lists=list_paths if run_source is None else [],
        file_lists_unreadable=[[path, reason] for path, reason in unreadable_lists],
        files_by_directory=files_by_directory,
        files_evaluated=total,
        errors=errors,
        action_counts=actions,
        generates_queued=len(all_generates),
        generation_type_label=gen_label,
        generation_type_value=generation_type.value if generation_type is not None else None,
        category_map=dict(pipeline.category_map or {}),
        cancelled=cancelled,
        run_id=run_control.run_id if run_control is not None else None,
        resumed_from=run_control.resumed_from if run_control is not None else None,
        files_skipped=run_control.files_skipped if run_control is not None else 0,
    )
    summary = report.format_completion_report(stats)
    logger.info("\n%s", summary)
    refusals = report.llm_refusal_count()
    if refusals:
        logger.info(_("Pipeline {0}: the model declined to answer {1} LLM question(s); "
                      "see the run report.").format(pipeline.name, refusals))
    dispatch_generate_batch()   # flush generate remainder
    execute_scramble_batch()    # flush scramble remainder
    from Weidr.compare.pipeline_run_control import CANCEL_SHUTDOWN
    if not cancelled:
        post_mortem_status = "completed"
    elif run_control is not None and run_control.cancel_reason == CANCEL_SHUTDOWN:
        post_mortem_status = "interrupted"
    else:
        post_mortem_status = "cancelled"
    presented = post_mortem_status != "interrupted"
    post_mortem = ledger.build(status=post_mortem_status, presented=presented)
    dump_path = None
    if write_dump:
        run_info = None
        if run_control is not None:
            run_info = {
                "run_id": run_control.run_id,
                "status": "cancelled" if cancelled else "completed",
                "started_at": run_control.started_at,
                "resumed_from": run_control.resumed_from,
            }
        dump_path = write_pipeline_run_dump(
            pipeline, stats, report, all_generates, all_scrambles, run_info=run_info,
            post_mortem=post_mortem)
    dump_path_text = str(dump_path) if dump_path is not None else None
    post_mortem_summary = _log_post_mortem(pipeline, post_mortem, dump_path_text, presented)
    if run_control is not None:
        run_control.final_checkpoint()
    _record_moves_in_lists(pipeline, sections, moves)

    return PipelineRunOutcome(
        stats=stats, report=report, summary=summary,
        generates=all_generates, scrambles=all_scrambles,
        cancelled=cancelled,
        dump_path=dump_path_text,
        post_mortem=post_mortem_summary,
        moves=moves,
    )


def _record_moves_in_lists(pipeline, sections, moves: list) -> None:
    """Write the run's moves into the file lists it ran over, when the
    pipeline records moves. A list that cannot be written is logged; the
    run's outcome is not affected."""
    if not moves or not getattr(pipeline, "record_moves_in_list", True):
        return
    from Weidr.files.file_list_source import FileListError, moved_path_column, path_key, record_moves_in_list

    moved = {path_key(old) for old, _new in moves}
    for section in sections:
        snapshot = section.snapshot
        if snapshot is None:
            continue
        if not snapshot.path_column:
            if any(path_key(p) in moved for p in snapshot.paths):
                logger.info(_("Pipeline {0}: the file list {1} has no columns, so the files the run "
                              "moved were not recorded in it.").format(pipeline.name, snapshot.list_path))
            continue
        try:
            count = record_moves_in_list(snapshot.list_path, snapshot.path_column, moves)
        except (OSError, FileListError) as e:
            logger.warning(_("Pipeline {0}: the files the run moved could not be recorded in the "
                             "file list {1}: {2}").format(pipeline.name, snapshot.list_path, e))
            continue
        except Exception:
            logger.exception(
                _("Pipeline {0}: recording moves in {1} failed").format(pipeline.name, snapshot.list_path)
            )
            continue
        if count:
            logger.info(_("Pipeline {0}: recorded {1} moved file(s) in the column {2} of the file "
                          "list {3}.").format(pipeline.name, count, moved_path_column(snapshot.path_column),
                                              snapshot.list_path))


def _warn_missing_columns(pipeline, snapshot, report) -> None:
    """Warn when the pipeline's column conditions or question placeholders
    read columns the list does not have (a JSON list has none): for those
    their when_missing holds on every file."""
    used = pipeline.record_columns() if hasattr(pipeline, "record_columns") else []
    absent = [column for column in used if column not in snapshot.columns]
    if not absent:
        return
    message = _("Pipeline {0}: the file list {1} has no column {2}; conditions on it apply their "
                "\"when missing\" setting to every file.").format(
        pipeline.name, snapshot.list_path, ", ".join(absent))
    logger.warning(message)
    report.add("WARNING", _("File list"), snapshot.list_path, message)


def _list_section_items(pipeline, section: _RunSection) -> tuple[list, int, int]:
    """``(items, missing, excluded)`` for a file list section: items are
    (path, listed origin) pairs of the existing files of the types a
    directory run gathers, in snapshot order or run_sort_by order."""
    from Weidr.compare.base_compare import gather_extensions

    extensions = {e.lower() for e in gather_extensions()}
    snapshot = section.snapshot
    items: list = []
    missing = snapshot.missing_at_start
    excluded = 0
    for path, origin in zip(snapshot.paths, snapshot.origins):
        if os.path.splitext(path)[1].lower() not in extensions:
            excluded += 1
        elif not os.path.isfile(path):
            missing += 1
        else:
            items.append((path, origin))
    if section.sort_by_pipeline and items:
        origin_of = dict(items)
        items = [(path, origin_of.get(path, path)) for path in pipeline.sort_files_for_run(list(origin_of))]
    return items, missing, excluded


def _profile_membership_check(profile_name: Optional[str], directories: list,
                              list_paths: Sequence[str] = ()) -> Callable[["_RunSection"], bool]:
    """``still_in_profile(section)`` for a run started on *profile_name*.

    The run's directories and file lists are fixed when it starts. One that
    was in the profile then and has since been removed from it (or whose
    profile was removed) must not be scanned any further. Those that weren't
    in the profile at the start, which a resumed run can hold after the user
    confirmed using the recorded ones, are not checked. Reads the held
    profile object only, so the per-file check is cheap.
    """
    from Weidr.files.directory_profile import DirectoryProfile

    profile = DirectoryProfile.get_profile_by_name(profile_name) if profile_name else None
    if profile is None:
        return lambda section: True
    watched_dirs = {d for d in directories if profile.contains_directory(d)}
    watched_lists = {p for p in list_paths if profile.contains_file_list(p)}
    if not watched_dirs and not watched_lists:
        return lambda section: True

    def still_in_profile(section: "_RunSection") -> bool:
        if section.directory is not None:
            if section.directory not in watched_dirs:
                return True
            return not profile.removed and profile.contains_directory(section.directory)
        list_path = section.snapshot.list_path
        if list_path not in watched_lists:
            return True
        return not profile.removed and profile.contains_file_list(list_path)

    return still_in_profile


def _log_left_profile(pipeline, directory: str, profile_name: Optional[str]) -> None:
    logger.warning(_("Pipeline {0}: {1} is no longer in profile {2}; the rest of it is skipped.").format(
        pipeline.name, directory, profile_name))


def _log_post_mortem(pipeline, post_mortem: Optional[dict], dump_path: Optional[str],
                     presented: bool) -> Optional[dict]:
    """Log the post-mortem overview and return its status summary when it
    is presented; for a run that isn't (shutdown), log one line pointing at
    the dump. The bucket sections with their first groups are logged only
    with config.debug2."""
    from Weidr.compare.pipeline_post_mortem import render_log_text, status_summary
    if post_mortem is None:
        return None
    if not presented:
        if dump_path:
            logger.info(_("Pipeline {0}: the post-mortem of the interrupted run is in {1}").format(
                pipeline.name, dump_path))
        return None
    try:
        logger.info("\n%s", render_log_text(post_mortem, dump_path, detailed=config.debug2))
    except Exception:
        logger.exception(_("The pipeline run's post-mortem could not be logged."))
    return status_summary(post_mortem, dump_path)
