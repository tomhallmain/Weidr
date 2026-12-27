"""
Execution engine for ClassifierPipeline (Phase 2).

run_pipeline() is the public entry point for full pipeline execution;
run_single_node() executes one node in isolation for on-demand GUI runs.
All imports of heavy dependencies (CLIP, classifiers, prototype embeddings)
are deferred to the point of use so the module can be imported without
loading ML models.

No existing modules are modified.
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import Callable, Optional

from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.debounced_generate_queue import DebouncedGenerateQueue
from Weidr.compare.dynamic_media_sampling import FrameSampling, match_media
from Weidr.compare.llm_question import history_scope, refusal_binding_scope
from Weidr.compare.pipeline_context import PipelineContext, PipelineFileResult, build_pipeline_context
from Weidr.compare.pipeline_decision_record import build_decision_record
from Weidr.compare.pipeline_post_mortem import ConditionTrace, condition_label as _condition_label
from Weidr.compare.pipeline_run_report import PipelineRunReport
from Weidr.compare.classifier_pipeline import (
    AlwaysCondition,
    AudioClassifierRankCondition,
    ClassifierPipeline,
    CompositeCondition,
    ClassifierRankCondition,
    EmbeddingCondition,
    FilenameContainsCondition,
    GroupCondition,
    GroupChildResultCondition,
    LLMQuestionCondition,
    LookaheadCondition,
    MediaTypeCondition,
    NodeOutcome,
    NodeResultCondition,
    OcrTextCondition,
    OutcomeType,
    PromptCondition,
    PrototypeCondition,
    BaseStemMatchCondition,
    RecordColumnCondition,
    UnknownSuffixCondition,
    RelatedImageCondition,
    VarianceFromOriginalCondition,
    resolve_pipeline_path,
)


from Weidr.files.related_image import (
    _matches_any_valid_suffix,
    extract_filename_base_stem,
    find_files_by_base_stem,
    get_related_image_path,
)
from Weidr.utils.config import config
from Weidr.utils.constants import ActionType, ClassifierActionType
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("classifier_pipeline_runner")

# ---------------------------------------------------------------------------
# Module-level prototype cache — avoids re-loading from disk on every image.
# Keyed by directory path; value is a numpy array or None (load failed).
# ---------------------------------------------------------------------------
_pos_prototype_cache: dict[str, object] = {}
_neg_prototype_cache: dict[str, object] = {}

# Seed embeddings for VarianceFromOriginalCondition, keyed by (seed path, mode
# name); value is an embedding or None (computation failed). A stem group has
# one seed and as many derivatives as there are categories, so without this the
# same seed embedding is recomputed once per derivative.
_seed_embedding_cache: dict[tuple, object] = {}


def _load_prototype(directory: str, cache: dict) -> object:
    if directory in cache:
        return cache[directory]
    try:
        from Weidr.compare.embedding_prototype import EmbeddingPrototype
        proto = EmbeddingPrototype.calculate_prototype_from_directory(directory)
        cache[directory] = proto
        return proto
    except Exception:
        logger.exception(_("Failed to load prototype from {0}").format(directory))
        cache[directory] = None
        return None


# ---------------------------------------------------------------------------
# Stem-group validity helpers
# ---------------------------------------------------------------------------

def _seed_exists_in_dirs(base_stem: str, dirs: list) -> bool:
    """Return True if a file whose stem equals base_stem exactly (no suffix) exists in dirs."""
    for f in find_files_by_base_stem(dirs, base_stem, use_cache=True):
        if os.path.splitext(os.path.basename(f))[0].lower() == base_stem.lower():
            return True
    return False


def _resolve_stem_group(
    image_path: str,
    base_stem: str,
    is_seed: bool,
    require_filed_seed: bool = True,
    case_out: Optional[list] = None,
) -> tuple:
    """
    Classify this image's role in its stem group and decide whether to evaluate.

    Returns (should_evaluate: bool, should_mark_done: bool). *case_out*, when
    given, receives the case's label ("type1_seed", "type1_derivative",
    "type2", "malformed_a", "malformed_b", "malformed_c", or "not_checked"
    for the fallback below) for the run's post-mortem report.

    The six cases:

    Type 1 — valid
        Image stem == base_stem (this IS the seed) AND the seed file is found
        in at least one configured target directory.
        → (True, True): evaluate; seed marks the group done after its terminal outcome.

    Type 1 — derivative
        Stem ≠ base_stem AND the seed file IS present in the working directory.
        The RelatedImageCondition type-3 guard will block generation anyway.
        → (True, False): evaluate normally; do NOT mark done (seed will do it).

    Type 2 — valid
        Stem ≠ base_stem, seed NOT in working directory, related-image metadata
        exists, AND the exact basename named in that metadata is found in a target
        directory. The first derivative encountered acts as the generation source.
        → (True, True): evaluate; derivative marks the group done.

    Malformed A
        Stem ≠ base_stem, seed not in working dir, and no related-image metadata.
        Cannot determine seed identity.
        → (False, True): skip; mark done to suppress remaining derivatives.

    Malformed B
        Related-image metadata is present but the exact-named file is not found
        in any target directory. Seed is not filed.
        → (False, True): skip; mark done.

    Malformed C
        Image IS the seed (stem == base_stem) but no copy of the seed is found
        in any target directory. Seed is unfiled; generating variants is premature.
        → (False, True): skip; mark done; derivatives that arrive later hit the
        early-exit in run_pipeline.

    Note: if config.directories_to_search_for_related_images is empty, the target
    checks (Type 1 valid, Type 2, Malformed B/C) cannot be performed. In that case
    the function falls back to (True, is_seed) — seeds mark the group done, derivatives
    do not — without enforcing the target-presence requirement.

    The same fallback applies when *require_filed_seed* is False. The Malformed
    cases exist to stop variants being generated from a seed that is not filed;
    a pipeline that cannot generate must still evaluate such files.
    """
    def case(label: str, result: tuple) -> tuple:
        if case_out is not None:
            case_out.append(label)
        return result

    target_dirs = config.directories_to_search_for_related_images

    if not target_dirs or not require_filed_seed:
        # No target dirs configured: skip validity checks, use seeds-only marking.
        return case("not_checked", (True, is_seed))

    if is_seed:
        # Type 1 valid or Malformed C.
        if _seed_exists_in_dirs(base_stem, target_dirs):
            return case("type1_seed", (True, True))   # Type 1 valid
        if config.debug:
            logger.debug(
                "stem-group %r: Malformed C — seed in working dir but not in any target dir (%s)",
                base_stem, image_path,
            )
        return case("malformed_c", (False, True))  # Malformed C

    # Derivative: check if seed is present in the working directory.
    working_dir = os.path.dirname(os.path.abspath(image_path))
    if _seed_exists_in_dirs(base_stem, [working_dir]):
        # Type 1 derivative; type-3 guard handles; seed marks done
        return case("type1_derivative", (True, False))

    # Seed not in working dir: inspect related-image metadata.
    related_path, found_on_disk = get_related_image_path(image_path)
    if related_path is None:
        if config.debug:
            logger.debug(
                "stem-group %r: Malformed A — no related-image metadata (%s)",
                base_stem, image_path,
            )
        return case("malformed_a", (False, True))  # Malformed A

    if not found_on_disk:
        if config.debug:
            logger.debug(
                "stem-group %r: Malformed B — metadata names %r but file not found in target dirs (%s)",
                base_stem, os.path.basename(related_path), image_path,
            )
        return case("malformed_b", (False, True))  # Malformed B

    # Type 2 valid; this derivative is the generation source
    return case("type2", (True, True))


def _stem_group_gate(pipeline, context: PipelineContext, case_out: Optional[list] = None) -> tuple:
    """(should_evaluate, should_mark_done) of a batch run for *context*'s stem
    group; *case_out* as in _resolve_stem_group."""
    if context.preferred_to_generate is not None:
        return _resolve_stem_group(
            context.seed_path, context.base_stem, True, require_filed_seed=True, case_out=case_out)
    if context.substitution_enabled:
        # The preferred file's presence is already established; whether the
        # seed is filed does not matter for it.
        return True, True
    return _resolve_stem_group(
        context.reached_path, context.base_stem,
        context.reached_is_seed_by_name or context.assume_seed,
        require_filed_seed=_can_generate(pipeline), case_out=case_out,
    )


def _can_generate(pipeline) -> bool:
    """True when a run of *pipeline* can dispatch GENERATE, from a node outcome
    or from its default_action."""
    return (
        pipeline.has_generate_action()
        or pipeline.default_action == ClassifierActionType.GENERATE
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pipeline(
    pipeline: ClassifierPipeline,
    image_path: str,
    callbacks: ActionCallbacks,
    **kwargs,
) -> Optional[ClassifierActionType]:
    """run_pipeline_with_context for callers that only need the action."""
    return run_pipeline_with_context(pipeline, image_path, callbacks, **kwargs).action


def run_pipeline_with_context(
    pipeline: ClassifierPipeline,
    image_path: str,
    callbacks: ActionCallbacks,
    *,
    base_directory: Optional[str] = None,
    report: Optional[PipelineRunReport] = None,
    generate_queue: Optional[DebouncedGenerateQueue] = None,
    processed_stems: Optional[set] = None,
    dry_run: bool = False,
    assume_seed: bool = False,
    record_lookup: Optional[Callable[[str], Optional[dict]]] = None,
) -> PipelineFileResult:
    """
    Walk the pipeline nodes and return the ClassifierActionType to fire (None
    for no action) with the run's PipelineContext.

    Execution halts at the first EXECUTE / ACCEPT / REJECT outcome, or when
    all nodes have been visited (in which case ``default_action`` applies).
    GOTO jumps forward; CONTINUE advances sequentially.
    EXECUTE_AND_CONTINUE fires an action immediately and then advances to the
    next node, accumulating actions without halting.  If all nodes are
    exhausted and no ``default_action`` is set, but one or more
    EXECUTE_AND_CONTINUE outcomes fired, the last such action type is returned
    so callers can account for the work done.

    seed_category guard
        When ``pipeline.seed_category`` is non-empty and the current image
        is the seed (its file stem equals the base stem), any pipeline node
        whose on_match would fire GENERATE for the seed category's suffix is
        skipped (treated as no-match) without evaluating its condition.  This
        prevents redundant generation for the category the seed already
        represents.  ``pipeline.seed_category`` must be a key in
        ``pipeline.category_map`` (enforced by ``validate()``).

    report
        Optional ``PipelineRunReport`` that accumulates notable-but-non-fatal
        events (e.g. base-stem overflow, unrecognised suffix files) during
        evaluation.  Pass the same report object for every call in a batch to
        collect a run-level summary; call ``report.format_completion_report()``
        at the end.

    generate_queue
        Optional ``DebouncedGenerateQueue`` that serialises GENERATE callbacks
        with a minimum inter-dispatch interval, preventing burst requests from
        overloading the cross-process generator.  When omitted, GENERATE
        callbacks are invoked synchronously.

    processed_stems
        Optional batch-level set of base stems already handled. When provided:
        - Images whose base_stem is already in the set are skipped immediately.
        - Before entering the evaluation loop, _resolve_stem_group() classifies
          the image's stem-group role. For a pipeline that can generate,
          malformed cases (A, B, C) are skipped without evaluation and marked
          done to suppress later derivatives of the same stem group.
        - After any terminal outcome, images flagged should_mark_done add
          their base_stem to the set so subsequent group members are skipped.
        Pass the same set for every call in a batch run. The parameter is
        optional so callers that need independent per-variant evaluation can
        omit it. RELATED_IMAGE ascending sort is strongly recommended when
        passing processed_stems; it ensures seeds are evaluated before their
        derivatives for maximum skip efficiency.

    assume_seed
        Treat *image_path* as the seed of its stem group regardless of whether
        its file stem matches the extracted base stem. Used by on-demand
        single-media runs ("Run Current"), where the user's chosen image is
        the seed by definition — this keeps the seed_category guard effective
        for filenames that don't look like seeds (e.g. suffixed derivatives).

    preferred_target_category
        When set on the pipeline, the working-directory file named base stem +
        that category's suffix (any separator run before the suffix; the first
        of several with an allowed media type) is evaluated in place of
        *image_path*, on every node and action, and the stem group is done
        afterwards whichever member was reached. When every such file has a
        media type the pipeline does not apply to, the group is skipped and
        marked done. With none, see _generate_missing_preferred. The seed-category guard then
        covers the whole group, and GENERATE for the preferred suffix is
        skipped as well.

    record_lookup
        Path -> row of the file list being run or browsed. Column conditions
        and LLM question placeholders read the row of *image_path*, the
        reached file, even when another file is evaluated in its place.
        Without it they find no row.

    LLM questions run in a refusal_binding_scope(): after the model refused
    a question about a file and the fallback model answered, the call's
    later questions about that file go to the fallback model first.
    """
    with refusal_binding_scope():
        return _run_pipeline_with_context(
            pipeline, image_path, callbacks, base_directory=base_directory, report=report,
            generate_queue=generate_queue, processed_stems=processed_stems, dry_run=dry_run,
            assume_seed=assume_seed, record_lookup=record_lookup)


def _run_pipeline_with_context(
    pipeline: ClassifierPipeline,
    image_path: str,
    callbacks: ActionCallbacks,
    *,
    base_directory: Optional[str],
    report: Optional[PipelineRunReport],
    generate_queue: Optional[DebouncedGenerateQueue],
    processed_stems: Optional[set],
    dry_run: bool,
    assume_seed: bool,
    record_lookup: Optional[Callable[[str], Optional[dict]]],
) -> PipelineFileResult:
    """run_pipeline_with_context inside its refusal binding scope."""
    ledger = _ledger_of(report)
    if not pipeline.is_active or not pipeline.nodes:
        if config.debug:
            logger.debug("Pipeline %r: skipped (inactive or no nodes) for %s", pipeline.name, image_path)
        if ledger is not None:
            ledger.file_early_exit(image_path, "pipeline_inactive")
        return PipelineFileResult()
    substitution = bool(pipeline.preferred_target_suffix())
    # With substitution the gate applies to the preferred file, checked once it
    # is resolved: that is the file the nodes run on.
    if not substitution and not pipeline.media_type_allowed(image_path):
        if config.debug:
            logger.debug("Pipeline %r: media type not allowed for %s", pipeline.name, image_path)
        if ledger is not None:
            ledger.file_early_exit(image_path, "media_type")
        return PipelineFileResult()

    base_stem: Optional[str] = extract_filename_base_stem(image_path)

    if processed_stems is not None and base_stem and base_stem in processed_stems:
        if config.debug:
            logger.debug("Pipeline %r: stem %r already processed, skipping %s", pipeline.name, base_stem, image_path)
        if ledger is not None:
            ledger.file_early_exit(image_path, "already_processed", base_stem=base_stem)
        return PipelineFileResult()

    context = build_pipeline_context(pipeline, image_path, base_stem, assume_seed=assume_seed)
    context = dataclasses.replace(context, record=_lookup_record(record_lookup, image_path))
    evaluated_path = context.evaluated_path
    if config.debug:
        logger.debug(
            "Pipeline %r: reached %s (base_stem=%r, seed_by_name=%s, assume_seed=%s), evaluating %s",
            pipeline.name, image_path, base_stem, context.reached_is_seed_by_name,
            assume_seed, evaluated_path,
        )
    if ledger is not None:
        ledger.begin_decision(image_path, base_stem, context)

    if context.skip_reason is not None:
        return _skip_stem_group(pipeline, context, report, processed_stems)

    if context.preferred_to_generate is not None:
        return _generate_missing_preferred(
            pipeline, context, callbacks,
            base_directory=base_directory, report=report, generate_queue=generate_queue,
            processed_stems=processed_stems, dry_run=dry_run,
        )

    # Stem-group skip and validity gate.
    should_mark_done = False
    stem_case: list = []
    if processed_stems is not None and base_stem:
        should_evaluate, should_mark_done = _stem_group_gate(pipeline, context, case_out=stem_case)
        if not should_evaluate:
            if config.debug:
                logger.debug("Pipeline %r: stem group resolve says skip %s", pipeline.name, image_path)
            if ledger is not None:
                ledger.decision_stem_resolved(stem_case[0] if stem_case else None, evaluate=False)
            processed_stems.add(base_stem)
            return PipelineFileResult(context=context)
    if ledger is not None:
        ledger.decision_evaluating(
            _evaluated_kind(context, base_stem, processed_stems, should_mark_done, stem_case),
            stem_case[0] if stem_case else None,
        )

    node_results: dict[str, bool] = {}
    node_scores: dict[str, object] = {}
    node_order = [n.name for n in pipeline.nodes]
    nodes_by_name = {n.name: n for n in pipeline.nodes}

    def _finish(action: Optional[ClassifierActionType]) -> PipelineFileResult:
        """Capture the decision record, then hand the action back to the caller.

        Every terminal path routes through here so a new outcome type cannot
        silently skip recording.  The early returns above are deliberately not
        routed through it: no node ran for those files, so there is no verdict
        to record and a record would imply an evaluation that never happened.
        """
        llm_answers = report.take_llm_answers(evaluated_path) if report is not None else []
        if pipeline.record_node_verdicts and report is not None:
            try:
                report.add_decision(
                    build_decision_record(
                        pipeline.name, evaluated_path, action, node_results, node_scores,
                        context=context, llm_answers=llm_answers,
                    )
                )
            except Exception:
                # Recording is an audit aid; never let it break the run.
                logger.exception(
                    _("Pipeline {0!r}: failed to record decision for {1}").format(pipeline.name, evaluated_path)
                )
        return PipelineFileResult(action=action, context=context, evaluated=True)

    def _dispatch(via: str, node_name: Optional[str], action_type, action_modifier) -> None:
        _dispatch_recorded(
            ledger, via, node_name,
            action_type,
            action_modifier,
            pipeline.name,
            evaluated_path,
            callbacks,
            base_directory,
            generate_queue=generate_queue,
            move_to_working_dir=pipeline.move_to_working_dir,
            dry_run=dry_run,
            output_root=pipeline.output_root,
        )

    current_name: Optional[str] = node_order[0]
    last_etc_action: Optional[ClassifierActionType] = None  # last EXECUTE_AND_CONTINUE action

    while current_name is not None:
        node = nodes_by_name[current_name]

        if not node.enabled:
            if config.debug:
                logger.debug("Pipeline %r: node %r disabled — skipped", pipeline.name, node.name)
            if report and config.debug:
                report.add(
                    "INFO",
                    node.name,
                    evaluated_path,
                    _("Node {0} is disabled — skipped").format(node.name),
                )
            if ledger is not None:
                ledger.node_step(node.name, "disabled")
            idx = node_order.index(current_name)
            current_name = node_order[idx + 1] if idx + 1 < len(node_order) else None
            continue

        # GENERATE guards: skip GENERATE for a category the group already has
        # (the seed's, or the preferred file's) without running the condition.
        guard = (
            context.skips_generate(node.on_match.action_modifier)
            if node.on_match.action_type == ClassifierActionType.GENERATE else None
        )
        trace = ConditionTrace() if ledger is not None and guard is None else None
        error_text: Optional[str] = None
        if guard is not None:
            result, score = False, None
            category = (
                context.seed_category if guard == "seed" else context.preferred_target_category
            )
            if config.debug:
                logger.debug(
                    "Pipeline %r: node %r — group already has category %r (%s guard), GENERATE skipped",
                    pipeline.name, node.name, category, guard,
                )
            if report:
                if guard == "seed":
                    detail = _("Seed image is assigned to category '{0}'; GENERATE skipped.").format(category)
                    data = {"seed_category_skip": True}
                else:
                    detail = _("Preferred source file is category '{0}'; GENERATE skipped.").format(category)
                    data = {"preferred_target_skip": True}
                report.add("INFO", node.name, evaluated_path, detail, data=data)
        else:
            try:
                result, score = _evaluate_condition(
                    node.condition, evaluated_path, node_results, node_scores, base_directory,
                    node_name=node.name, report=report,
                    pipeline_categories=list(pipeline.category_map.values()),
                    is_seed=context.evaluated_is_seed_by_name,
                    output_root=pipeline.output_root,
                    sampling=pipeline.frame_sampling(),
                    context=context,
                    trace=trace,
                )
            except LLMQuestionUnanswered as e:
                return _end_unanswered(pipeline, node.name, evaluated_path, e, context, report, ledger,
                                       node_results=node_results, node_scores=node_scores)
            except Exception as e:
                logger.exception(
                    _("Pipeline {0!r}: error in node {1!r} on {2} — treating as no-match").format(pipeline.name, node.name, evaluated_path)
                )
                result, score = False, None
                error_text = f"{type(e).__name__}: {e}"

        node_results[node.name] = result
        node_scores[node.name] = score
        if config.debug:
            logger.debug(
                "Pipeline %r: node %r → %s (score=%s)",
                pipeline.name, node.name, "MATCH" if result else "NO-MATCH", score,
            )

        outcome: NodeOutcome = node.on_match if result else node.on_no_match
        if config.debug:
            logger.debug(
                "Pipeline %r: node %r outcome → %s",
                pipeline.name, node.name, outcome.outcome_type.value,
            )
        if ledger is not None:
            if guard is not None:
                step = "guard_seed" if guard == "seed" else "guard_preferred"
            elif error_text is not None:
                step = "error"
            else:
                step = "matched" if result else "no_match"
            ledger.node_step(
                node.name, step, score=score, outcome=outcome, error=error_text,
                condition=trace.root() if trace is not None else None,
            )

        if outcome.outcome_type == OutcomeType.EXECUTE:
            _dispatch("node", node.name, outcome.action_type, outcome.action_modifier or None)
            if should_mark_done and base_stem:
                processed_stems.add(base_stem)
            if ledger is not None:
                ledger.decision_terminal(node.name, outcome.outcome_type.value)
            return _finish(outcome.action_type)

        if outcome.outcome_type == OutcomeType.EXECUTE_AND_CONTINUE:
            _dispatch("node", node.name, outcome.action_type, outcome.action_modifier or None)
            last_etc_action = outcome.action_type
            # Fall through to CONTINUE — advance to the next node.
            idx = node_order.index(current_name)
            current_name = node_order[idx + 1] if idx + 1 < len(node_order) else None
            continue

        if outcome.outcome_type == OutcomeType.ACCEPT:
            if should_mark_done and base_stem:
                processed_stems.add(base_stem)
            if ledger is not None:
                ledger.decision_terminal(node.name, outcome.outcome_type.value)
            return _finish(None)

        if outcome.outcome_type == OutcomeType.REJECT:
            _dispatch("default_reject", node.name, pipeline.default_reject_action, None)
            if should_mark_done and base_stem:
                processed_stems.add(base_stem)
            if ledger is not None:
                ledger.decision_terminal(node.name, outcome.outcome_type.value)
            return _finish(pipeline.default_reject_action)

        if outcome.outcome_type == OutcomeType.GOTO:
            current_name = outcome.target_node
        else:  # CONTINUE
            idx = node_order.index(current_name)
            current_name = node_order[idx + 1] if idx + 1 < len(node_order) else None

    # All nodes exhausted without a terminal outcome.
    if config.debug:
        logger.debug(
            "Pipeline %r: all nodes exhausted for %s — default_action=%s",
            pipeline.name, evaluated_path, pipeline.default_action,
        )
    _dispatch("default", None, pipeline.default_action, None)
    if should_mark_done and base_stem:
        processed_stems.add(base_stem)
    if ledger is not None:
        if pipeline.default_action is not None:
            exhausted = "default_action"
        elif last_etc_action is not None:
            exhausted = "last_execute_and_continue"
        else:
            exhausted = "none"
        ledger.decision_terminal(None, "exhausted", exhausted=exhausted)
    # If no explicit default action was set but EXECUTE_AND_CONTINUE actions fired,
    # return the last such action so callers can account for the work done.
    return _finish(
        pipeline.default_action if pipeline.default_action is not None else last_etc_action
    )


def _lookup_record(record_lookup, path: str) -> Optional[dict]:
    if record_lookup is None:
        return None
    try:
        record = record_lookup(path)
    except Exception:
        logger.exception(_("Record lookup failed for {0}").format(path))
        return None
    return record if isinstance(record, dict) else None


def _ledger_of(report: Optional[PipelineRunReport]):
    """The post-mortem ledger a batch run attached to *report*, or None."""
    return getattr(report, "ledger", None) if report is not None else None


def _evaluated_kind(
    context: PipelineContext,
    base_stem: Optional[str],
    processed_stems: Optional[set],
    should_mark_done: bool,
    stem_case: list,
) -> str:
    """Which file of its stem group an evaluation runs on, for the post-mortem."""
    if context.substituted:
        return "preferred"
    if not base_stem:
        return "no_base_stem"
    if processed_stems is None:
        return "each_member"
    if not should_mark_done:
        return "derivative_not_marked"
    if stem_case and stem_case[0] == "type2":
        return "type2_source"
    return "seed"


def _dispatch_recorded(
    ledger,
    via: str,
    node_name: Optional[str],
    action_type: Optional[ClassifierActionType],
    action_modifier: Optional[str],
    pipeline_name: str,
    image_path: str,
    callbacks: ActionCallbacks,
    base_directory: Optional[str],
    **kwargs,
) -> str:
    """_dispatch_action, with the dispatch and its result recorded in *ledger*
    when there is one. *via* says what decided the action ("node",
    "default", "default_reject", "preferred_missing")."""
    # An exhausted walk with no default_action does nothing, which the
    # decision's terminal already records; a REJECT without
    # default_reject_action is kept so the REJECT shows as doing nothing.
    record = (
        ledger.action_started(via, node_name, action_type, action_modifier, image_path)
        if ledger is not None and not (via == "default" and action_type is None) else None
    )
    result = _dispatch_action(
        action_type, action_modifier, pipeline_name, image_path, callbacks, base_directory,
        **kwargs,
    )
    if record is not None:
        ledger.action_finished(record, result)
    return result


def _skip_stem_group(
    pipeline: ClassifierPipeline,
    context: PipelineContext,
    report: Optional[PipelineRunReport],
    processed_stems: Optional[set],
) -> PipelineFileResult:
    """Report *context*'s skip_reason and mark its stem group done."""
    if config.debug:
        logger.debug("Pipeline %r: %s", pipeline.name, context.skip_reason)
    ledger = _ledger_of(report)
    if ledger is not None:
        ledger.decision_skipped(context.skip_code)
    if report:
        report.add("INFO", _("Preferred source"), context.reached_path, context.skip_reason,
                   data={"preferred_source_skip": True})
    if processed_stems is not None and context.base_stem:
        processed_stems.add(context.base_stem)
    return PipelineFileResult(context=context)


def _presence_checks(condition) -> list:
    """The conditions in *condition* that test which files of the stem group
    already exist: RelatedImageCondition, and BaseStemMatchCondition outside
    its overflow mode. Taken from the condition itself, nested ANDs, or a NOT
    of one of them; not from under OR/XOR, which cannot be checked apart from
    their other operands."""
    if isinstance(condition, RelatedImageCondition):
        return [condition]
    if isinstance(condition, BaseStemMatchCondition):
        overflow_mode = condition.max_stem_group_size != 0 or not (
            condition.search_directory or condition.use_working_directory
        )
        return [] if overflow_mode else [condition]
    if isinstance(condition, CompositeCondition):
        if condition.operator == "AND":
            return [c for sub in condition.sub_conditions for c in _presence_checks(sub)]
        if condition.operator == "NOT" and len(condition.sub_conditions) == 1:
            return [condition] if _presence_checks(condition.sub_conditions[0]) else []
    return []


def _generate_nodes(pipeline: ClassifierPipeline, suffix: str) -> list:
    """Enabled nodes whose on_match dispatches GENERATE for *suffix*."""
    return [
        node for node in pipeline.nodes
        if node.enabled
        and node.on_match.outcome_type in (OutcomeType.EXECUTE, OutcomeType.EXECUTE_AND_CONTINUE)
        and node.on_match.action_type == ClassifierActionType.GENERATE
        and node.on_match.action_modifier == suffix
    ]


def _category_unfilled(
    pipeline: ClassifierPipeline,
    nodes: list,
    source_path: str,
    context: PipelineContext,
    base_directory: Optional[str],
    report: Optional[PipelineRunReport],
    checks_out: Optional[list] = None,
    evidence: bool = False,
) -> bool:
    """Whether one of *nodes* passes all its presence checks for *source_path*.

    Every other condition counts as passed: it judges the content of the file
    evaluated, and with the preferred file missing there is none to judge.
    *source_path* need not exist; the presence checks go by its name.

    *checks_out*, when given, receives one dict per node checked (node name,
    each check's summary and result, or the error), for the post-mortem.
    With *evidence*, each check also carries its traced condition tree
    ("trace", see ConditionTrace) with the evidence noted in it, and the
    checks after the first one that fails are evaluated as well.
    """
    is_seed = context.base_stem is not None and (
        os.path.splitext(os.path.basename(source_path))[0].lower() == context.base_stem.lower()
    )
    for node in nodes:
        checked: list = []
        if checks_out is not None:
            checks_out.append({"node": node.name, "checks": checked})
        try:
            passed = True
            for check in _presence_checks(node.condition):
                trace = ConditionTrace(evidence=True) if evidence else None
                matched = _evaluate_condition(
                    check, source_path, {}, {}, base_directory,
                    node_name=node.name, report=report,
                    pipeline_categories=list(pipeline.category_map.values()),
                    is_seed=is_seed,
                    output_root=pipeline.output_root,
                    context=context,
                    trace=trace,
                )[0]
                checked.append({"check": _condition_label(check), "matched": bool(matched)})
                if trace is not None:
                    checked[-1]["trace"] = trace.root()
                if not matched:
                    passed = False
                    if not evidence:
                        break
            if passed:
                return True
        except Exception as e:
            logger.exception(
                _(
                    "Pipeline {0!r}: error in presence check of node {1!r} on {2} — treating as "
                    "filled"
                ).format(pipeline.name, node.name, source_path)
            )
            if checks_out is not None:
                checks_out[-1]["error"] = f"{type(e).__name__}: {e}"
    return False


def _generate_missing_preferred(
    pipeline: ClassifierPipeline,
    context: PipelineContext,
    callbacks: ActionCallbacks,
    *,
    base_directory: Optional[str],
    report: Optional[PipelineRunReport],
    generate_queue: Optional[DebouncedGenerateQueue],
    processed_stems: Optional[set],
    dry_run: bool,
) -> PipelineFileResult:
    """Request the missing preferred file from the seed, then every other
    category from the path the preferred file is expected at.

    A category is requested when one of its GENERATE nodes passes its presence
    checks (_category_unfilled): the preferred category on the seed, the
    others on the expected path. The seed's category is never requested, and
    no other node condition is evaluated. Nothing is requested, and the group
    is skipped, when the preferred category has no such node or is already
    filled, or in a batch run when the seed is not filed. The requests made
    from the expected path depend on Teikr running them after the preferred
    one, and on it writing the preferred file under that name into the working
    directory (move_to_working_dir); none of this can be checked here. The
    stem group is marked done either way.
    """
    seed = context.seed_path
    expected = context.preferred_to_generate
    wanted = os.path.basename(expected)
    ledger = _ledger_of(report)

    def skip(reason: str, code: str) -> PipelineFileResult:
        return _skip_stem_group(
            pipeline, dataclasses.replace(context, skip_reason=reason, skip_code=code),
            report, processed_stems,
        )

    def unfilled(nodes: list, suffix: str) -> bool:
        source_path = context.source_for(suffix)
        checks: Optional[list] = [] if ledger is not None else None
        result = _category_unfilled(
            pipeline, nodes, source_path, context, base_directory, report, checks_out=checks,
        )
        if ledger is not None:
            ledger.presence_checked(suffix, source_path, result, checks)
        return result

    if processed_stems is not None:
        stem_case: list = []
        should_evaluate, _should_mark_done = _stem_group_gate(pipeline, context, case_out=stem_case)
        if ledger is not None:
            ledger.decision_stem_resolved(stem_case[0] if stem_case else None, evaluate=None)
        if not should_evaluate:
            return skip(_("Seed {0} is not filed in any related-image directory; preferred "
                          "source file {1} not generated, stem group skipped.").format(
                os.path.basename(seed), wanted), "seed_not_filed")

    preferred_nodes = _generate_nodes(pipeline, context.preferred_suffix)
    if not preferred_nodes:
        return skip(_("No preferred source file {0}, and no enabled GENERATE node for category "
                      "'{1}' to generate it; stem group skipped.").format(
            wanted, context.preferred_target_category), "no_generate_node_for_preferred")
    if not unfilled(preferred_nodes, context.preferred_suffix):
        return skip(_("No preferred source file {0}, and category '{1}' is already filled for "
                      "this stem group; stem group skipped.").format(
            wanted, context.preferred_target_category), "preferred_already_filled")

    requests = [(context.source_for(context.preferred_suffix), context.preferred_suffix)]
    for suffix in dict.fromkeys(node.on_match.action_modifier for node in pipeline.nodes):
        if not suffix or suffix == context.preferred_suffix or context.represents(suffix):
            continue
        nodes = _generate_nodes(pipeline, suffix)
        if nodes and unfilled(nodes, suffix):
            requests.append((context.source_for(suffix), suffix))
    if ledger is not None:
        ledger.decision_preferred_requested(expected)

    if config.debug:
        logger.debug(
            "Pipeline %r: preferred file %s missing, requesting %s",
            pipeline.name, expected, [(os.path.basename(p), s) for p, s in requests],
        )
    if report:
        report.add(
            "INFO", _("Preferred source"), context.reached_path,
            _("Preferred source file {0} missing; requested from seed {1}, then {2} "
              "from it.").format(
                wanted, os.path.basename(seed),
                ", ".join(s for _p, s in requests[1:]) or _("no other category"),
            ),
            data={"preferred_source_generate": True},
        )
    # The working directory, not base_directory (the scanned root, which a
    # recursive scan can leave above it): with move_to_working_dir that is
    # where the preferred file is written, so where the expected path points.
    for path, suffix in requests:
        _dispatch_recorded(
            ledger, "preferred_missing", None,
            ClassifierActionType.GENERATE,
            suffix,
            pipeline.name,
            path,
            callbacks,
            context.working_dir,
            generate_queue=generate_queue,
            move_to_working_dir=pipeline.move_to_working_dir,
            dry_run=dry_run,
            output_root=pipeline.output_root,
        )
    if processed_stems is not None and context.base_stem:
        processed_stems.add(context.base_stem)
    return PipelineFileResult(action=ClassifierActionType.GENERATE, context=context)


def run_single_node(
    pipeline: ClassifierPipeline,
    node,
    image_path: str,
    callbacks: ActionCallbacks,
    *,
    base_directory: Optional[str] = None,
) -> tuple[bool, Optional[ClassifierActionType]]:
    """
    Evaluate one node's condition against a single image and fire the resulting
    outcome's action, without walking the rest of the pipeline.

    Backs the editor's "Run Node on Current Media" context-menu action.
    Deliberate differences from run_pipeline():
      - runs even if node.enabled is False or the pipeline is inactive —
        the user explicitly picked this node;
      - the seed-category GENERATE guard and stem-group logic are skipped;
      - GOTO / CONTINUE / ACCEPT outcomes are no-ops (there is no traversal);
      - REJECT fires pipeline.default_reject_action, as in the main loop;
      - prior-node conditions (node_result etc.) see no prior results and
        evaluate as no-match.

    Returns (matched, fired_action_type_or_None). Raises OCRFailed, without
    firing an action, when text recognition failed.
    """
    node_results: dict[str, bool] = {}
    node_scores: dict[str, object] = {}
    try:
        base_stem = extract_filename_base_stem(image_path)
        file_stem = os.path.splitext(os.path.basename(image_path))[0]
        matched, score = _evaluate_condition(
            node.condition, image_path, node_results, node_scores, base_directory,
            node_name=node.name,
            pipeline_categories=list(pipeline.category_map.values()),
            is_seed=(base_stem is not None and file_stem.lower() == base_stem.lower()),
            output_root=pipeline.output_root,
            sampling=pipeline.frame_sampling(),
        )
    except OCRFailed:
        raise
    except Exception:
        logger.exception(
            _("Pipeline {0!r}: error in node {1!r} on {2} — treating as no-match").format(pipeline.name, node.name, image_path)
        )
        matched, score = False, None
    logger.info(
        "Pipeline %r: single-node run %r on %s → %s (score=%s)",
        pipeline.name, node.name, image_path,
        "MATCH" if matched else "NO-MATCH", score,
    )

    outcome: NodeOutcome = node.on_match if matched else node.on_no_match
    action: Optional[ClassifierActionType] = None
    if outcome.outcome_type in (OutcomeType.EXECUTE, OutcomeType.EXECUTE_AND_CONTINUE):
        action = outcome.action_type
        _dispatch_action(
            outcome.action_type,
            outcome.action_modifier or None,
            pipeline.name,
            image_path,
            callbacks,
            base_directory,
            move_to_working_dir=pipeline.move_to_working_dir,
            output_root=pipeline.output_root,
        )
    elif outcome.outcome_type == OutcomeType.REJECT:
        action = pipeline.default_reject_action
        _dispatch_action(
            pipeline.default_reject_action,
            None,
            pipeline.name,
            image_path,
            callbacks,
            base_directory,
            move_to_working_dir=pipeline.move_to_working_dir,
            output_root=pipeline.output_root,
        )
    return matched, action


# ---------------------------------------------------------------------------
# Condition evaluation
# ---------------------------------------------------------------------------

def _evaluate_condition(
    condition,
    image_path: str,
    node_results: dict[str, bool],
    node_scores: dict[str, object],
    base_directory: Optional[str] = None,
    *,
    node_name: str = "",
    report: Optional[PipelineRunReport] = None,
    pipeline_categories: list = [],
    is_seed: bool = False,
    output_root: str = "",
    sampling: Optional[FrameSampling] = None,
    context: Optional[PipelineContext] = None,
    trace: Optional[ConditionTrace] = None,
) -> tuple[bool, object]:
    """Return (matched, score); see _evaluate_untraced.

    *trace*, when given, records this condition's result, and through
    composites and groups every sub-condition's, for the post-mortem.
    LLM requests made for the condition carry *node_name* into the
    prompt/response history.
    """
    kwargs = dict(
        node_name=node_name, report=report, pipeline_categories=pipeline_categories,
        is_seed=is_seed, output_root=output_root, sampling=sampling, context=context,
    )
    with history_scope(node=node_name):
        if trace is None:
            return _evaluate_untraced(
                condition, image_path, node_results, node_scores, base_directory, **kwargs)
        trace.enter()
        try:
            result = _evaluate_untraced(
                condition, image_path, node_results, node_scores, base_directory,
                trace=trace, **kwargs)
        except Exception as e:
            trace.leave(condition, None, None, error=f"{type(e).__name__}: {e}")
            raise
        trace.leave(condition, result[0], result[1])
        return result


def _evaluate_untraced(
    condition,
    image_path: str,
    node_results: dict[str, bool],
    node_scores: dict[str, object],
    base_directory: Optional[str] = None,
    *,
    node_name: str = "",
    report: Optional[PipelineRunReport] = None,
    pipeline_categories: list = [],
    is_seed: bool = False,
    output_root: str = "",
    sampling: Optional[FrameSampling] = None,
    context: Optional[PipelineContext] = None,
    trace: Optional[ConditionTrace] = None,
) -> tuple[bool, object]:
    """Return (matched, score). Score is a raw float where available, else None.

    *output_root* is the pipeline's, which relative search directories resolve
    against.

    *sampling* is the pipeline's dynamic media sampling: conditions on image
    content judge video, GIF, PDF and ePub files by sampled frames/pages (see
    _match_frames). Without it they see the file's first frame/page.

    *is_seed* is the filename-derived seed determination, deliberately not the
    assume_seed-influenced one used for the seed-category GENERATE guard:
    whether a file has an original is a fact about the file, not a caller's
    intent about how to treat it.

    *context* is the run's PipelineContext, None for a single-node run.
    """

    if isinstance(condition, AlwaysCondition):
        return True, None

    if isinstance(condition, EmbeddingCondition):
        from Weidr.compare.compare_embeddings_clip import CompareEmbeddingClip

        def embedding_match(path: str) -> tuple[bool, object]:
            result = CompareEmbeddingClip.multi_text_compare(
                path, condition.positives, condition.negatives, condition.threshold
            )
            score = CompareEmbeddingClip.cached_multi_text_score(
                path, condition.positives, condition.negatives
            )
            if config.debug:
                logger.debug(
                    "Embedding[%s]: %s score=%s threshold=%.3f → %s",
                    node_name, os.path.basename(path),
                    f"{score:.4f}" if score is not None else "n/a",
                    condition.threshold, "MATCH" if result else "NO-MATCH",
                )
            return bool(result), score

        return _match_frames(image_path, sampling, embedding_match)

    if isinstance(condition, ClassifierRankCondition):
        return _eval_classifier_rank(condition, image_path, pipeline_categories=pipeline_categories,
                                     node_name=node_name, sampling=sampling)

    if isinstance(condition, AudioClassifierRankCondition):
        return _eval_audio_classifier_rank(condition, image_path, pipeline_categories=pipeline_categories)

    if isinstance(condition, PrototypeCondition):
        return _match_frames(image_path, sampling, lambda path: _eval_prototype(condition, path))

    if isinstance(condition, PromptCondition):
        return _eval_prompt(condition, image_path)

    if isinstance(condition, FilenameContainsCondition):
        return _eval_filename_contains(condition, image_path)

    if isinstance(condition, OcrTextCondition):
        return _eval_ocr_text(condition, image_path, sampling)

    if isinstance(condition, MediaTypeCondition):
        return _eval_media_type(condition, image_path)

    if isinstance(condition, LLMQuestionCondition):
        return _eval_llm_question_media(condition, image_path, node_name, report, context,
                                        node_results, node_scores)

    if isinstance(condition, RecordColumnCondition):
        return _eval_record_column(condition, image_path, node_name, report, context)

    if isinstance(condition, LookaheadCondition):
        return _eval_lookahead(condition, image_path)

    if isinstance(condition, NodeResultCondition):
        prior = node_results.get(condition.node_name)
        if prior is None:
            logger.warning(
                _("NodeResultCondition references {0!r} which has no result yet").format(condition.node_name)
            )
            return False, None
        return (prior == condition.expected_result), float(prior)

    if isinstance(condition, BaseStemMatchCondition):
        return _eval_base_stem_match(condition, image_path, base_directory=base_directory,
                                     node_name=node_name, report=report,
                                     pipeline_categories=pipeline_categories,
                                     output_root=output_root, trace=trace)

    if isinstance(condition, UnknownSuffixCondition):
        return _eval_unknown_suffix(condition, image_path, base_directory=base_directory,
                                    node_name=node_name, report=report, output_root=output_root)

    if isinstance(condition, RelatedImageCondition):
        return _eval_related_image(condition, image_path, base_directory,
                                   node_name=node_name, output_root=output_root,
                                   context=context, trace=trace)

    if isinstance(condition, VarianceFromOriginalCondition):
        return _eval_variance_from_original(condition, image_path, is_seed)

    if isinstance(condition, CompositeCondition):
        return _eval_composite(condition, image_path, node_results, node_scores, base_directory,
                               report=report, pipeline_categories=pipeline_categories,
                               is_seed=is_seed, node_name=node_name, output_root=output_root,
                               sampling=sampling, context=context, trace=trace)

    if isinstance(condition, GroupCondition):
        return _eval_group(condition, node_name, image_path, node_results, node_scores,
                           base_directory, report=report, pipeline_categories=pipeline_categories,
                           is_seed=is_seed, output_root=output_root, sampling=sampling,
                           context=context, trace=trace)

    if isinstance(condition, GroupChildResultCondition):
        key = f"{condition.group_node_name}/{condition.child_node_name}"
        prior = node_results.get(key)
        if prior is None:
            logger.warning(
                _("GroupChildResultCondition references {0!r} which has no result yet").format(key)
            )
            return False, None
        return (prior == condition.expected_result), float(prior)

    raise ValueError(f"Unknown condition type: {type(condition).__name__}")


def _match_frames(image_path: str, sampling: Optional[FrameSampling], evaluate) -> tuple[bool, object]:
    """``evaluate(path) -> (matched, score)`` applied to *image_path*'s content.

    With *sampling*, video, GIF, PDF and ePub files are judged by sampled
    frames/pages (match_media), and the score is the highest numeric frame score.
    Otherwise, and for any other file, *evaluate* sees *image_path* itself.
    *evaluate* must not apply negation: a negated condition means the file as a
    whole doesn't match, so negation goes on the result of this call.
    """
    from Weidr.utils.media_utils import is_classifier_dynamic_media_path
    if sampling is None or not is_classifier_dynamic_media_path(image_path):
        return evaluate(image_path)
    frame_scores: list[float] = []

    def frame_matcher(frame_path: str) -> tuple[bool, None]:
        matched, score = evaluate(frame_path)
        if isinstance(score, (int, float)):
            frame_scores.append(float(score))
        return bool(matched), None

    result = match_media(image_path, frame_matcher, sampling)
    if config.debug and result.sampling is not None:
        logger.debug(
            "Sampled %s: %d/%d frames matched (required %d) → %s",
            os.path.basename(image_path), result.sampling.positive_count,
            result.sampling.processed_samples, result.sampling.required_positive_count,
            "MATCH" if result.matched else "NO-MATCH",
        )
    return result.matched, (max(frame_scores) if frame_scores else None)


def _eval_classifier_rank(
    condition: ClassifierRankCondition,
    image_path: str,
    pipeline_categories: list = [],
    node_name: str = "",
    sampling: Optional[FrameSampling] = None,
) -> tuple[bool, object]:
    from Weidr.image.image_classifier_manager import image_classifier_manager
    classifier = image_classifier_manager.get_classifier(condition.classifier_name)
    if classifier is None:
        logger.error(
            _("ClassifierRankCondition: classifier {0!r} not found").format(condition.classifier_name)
        )
        return False, None

    categories = (
        pipeline_categories
        if condition.inherit_categories and not condition.categories
        else condition.categories
    )
    if not categories:
        # Misconfiguration -- always no-match, regardless of negate, so a broken
        # condition can't accidentally flip into "always allow".
        return False, None

    def rank_match(path: str) -> tuple[bool, object]:
        ranked = classifier.predict_image_ranked(path)

        # The returned score is the highest-ranked listed category's in the rank
        # window, whether or not it reaches min_confidence, so a run dump shows
        # how far below the threshold a no-match was.
        best_score = None
        matched_score = None
        matched_category = None
        matched_rank = None
        for rank_idx, (category, score) in enumerate(ranked, start=1):
            if rank_idx > condition.max_rank:
                break
            if rank_idx < condition.min_rank:
                continue
            if category in categories and best_score is None:
                best_score = score
            if category in categories and score >= condition.min_confidence:
                matched_score = score
                matched_category = category
                matched_rank = rank_idx
                break

        matched = matched_score is not None
        if config.debug:
            logger.debug(
                "ClassifierRank[%s]: %s %s categories=%s ranks=%d-%d min=%.3f "
                "top=%s hit=%s → %s",
                node_name, condition.classifier_name, os.path.basename(path), list(categories),
                condition.min_rank, condition.max_rank, condition.min_confidence,
                [(c, round(float(sc), 4)) for c, sc in ranked[:5]],
                f"{matched_category}@{matched_rank}={matched_score:.4f}" if matched else "none",
                "HIT" if matched else "NO HIT",
            )
        return matched, best_score

    from Weidr.image.llm_media_classifier import LLMClassificationUnavailable, LLMClassificationUnclear

    if getattr(classifier, "is_llm", False):
        # An LLM classifier judges the whole file in one request, so the
        # node's frame sampling does not apply.
        sampling = None
    try:
        matched, best_score = _match_frames(image_path, sampling, rank_match)
    except LLMClassificationUnavailable as e:
        raise LLMQuestionUnanswered(str(e)) from e
    except LLMClassificationUnclear:
        # No match whatever negate says, so an unreadable answer cannot
        # flip into a match.
        return False, None
    if condition.negate:
        return (not matched), best_score
    return matched, best_score


def _eval_audio_classifier_rank(
    condition: AudioClassifierRankCondition,
    image_path: str,
    pipeline_categories: list = [],
) -> tuple[bool, object]:
    """Audio-domain sibling of :func:`_eval_classifier_rank` -- same rank/category/
    confidence/negate logic, dispatched to ``audio_classifier_manager`` instead of
    the image classifier registry. See :class:`AudioClassifierRankCondition`.
    """
    from Weidr.image.audio_classifier_manager import audio_classifier_manager
    classifier = audio_classifier_manager.get_classifier(condition.classifier_name)
    if classifier is None:
        logger.error(
            _("AudioClassifierRankCondition: classifier {0!r} not found").format(condition.classifier_name)
        )
        return False, None

    categories = (
        pipeline_categories
        if condition.inherit_categories and not condition.categories
        else condition.categories
    )
    if not categories:
        # Misconfiguration -- always no-match, regardless of negate, so a broken
        # condition can't accidentally flip into "always allow".
        return False, None

    ranked = classifier.predict_audio_ranked(image_path)

    # Score as in _eval_classifier_rank: the highest-ranked listed category's
    # in the rank window, whether or not it reaches min_confidence.
    best_score = None
    matched = False
    for rank_idx, (category, score) in enumerate(ranked, start=1):
        if rank_idx > condition.max_rank:
            break
        if rank_idx < condition.min_rank:
            continue
        if category in categories and best_score is None:
            best_score = score
        if category in categories and score >= condition.min_confidence:
            matched = True
            break

    if condition.negate:
        return (not matched), best_score
    return matched, best_score


def _eval_prototype(
    condition: PrototypeCondition, image_path: str
) -> tuple[bool, object]:
    from Weidr.compare.embedding_prototype import EmbeddingPrototype

    if not condition.prototype_directory:
        return False, None

    pos_proto = _load_prototype(condition.prototype_directory, _pos_prototype_cache)
    if pos_proto is None:
        return False, None

    pos_sim = EmbeddingPrototype.compare_with_prototype(image_path, pos_proto)

    if condition.negative_prototype_directory:
        neg_proto = _load_prototype(
            condition.negative_prototype_directory, _neg_prototype_cache
        )
        if neg_proto is not None:
            neg_sim = EmbeddingPrototype.compare_with_prototype(
                image_path, neg_proto, negative_prototype=1
            )
            final = pos_sim - condition.negative_lambda * neg_sim
        else:
            final = pos_sim
    else:
        final = pos_sim

    return final >= condition.threshold, final


def _eval_prompt(
    condition: PromptCondition, image_path: str
) -> tuple[bool, object]:
    from Weidr.image.image_data_extractor import image_data_extractor
    try:
        positive_prompt, negative_prompt = (
            image_data_extractor.extract_prompts_all_strategies(image_path)
        )
    except Exception:
        return False, None

    if positive_prompt is None:
        return False, None

    if condition.use_blacklist:
        from Weidr.utils.config import config
        blacklist = getattr(config, "prompts_blacklist", []) or []
        return any(term.lower() in positive_prompt.lower() for term in blacklist), None

    if not condition.prompts:
        return False, None

    matched = any(p.lower() in positive_prompt.lower() for p in condition.prompts)
    return matched, None


def _eval_media_type(
    condition: MediaTypeCondition, image_path: str
) -> tuple[bool, object]:
    from Weidr.utils.media_utils import get_media_type_for_path
    media_type = get_media_type_for_path(image_path)
    return media_type in condition.media_types, media_type.value


class LLMQuestionUnanswered(Exception):
    """An LLM question or LLM classifier of a node got no answer (server
    unreachable, timeout, cancelled, LLM switched off). The file's
    evaluation ends without an action: treating it as no-match would take
    the node's on-no-match branch for every file while the server is down."""


class RecordValueMissing(LLMQuestionUnanswered):
    """A column condition or LLM question placeholder found no value, and
    its when_missing is "end": the file's evaluation ends without an
    action, the same way as for an unanswered question."""


class OCRFailed(LLMQuestionUnanswered):
    """Text recognition failed for an OCR condition: the file's evaluation
    ends without an action, the same way as for an unanswered question."""


_unanswered_warned: set = set()


def _end_unanswered(pipeline, node_name: str, path: str, error: LLMQuestionUnanswered,
                    context, report, ledger, *, node_results: Optional[dict] = None,
                    node_scores: Optional[dict] = None) -> PipelineFileResult:
    """End a file's evaluation on an unanswered LLM question or failed text
    recognition (OCRFailed, marked ``ocr_failed``), without an action. Warns
    once per pipeline and kind per session; each file goes to the run
    report, and with record_node_verdicts gets a decision record marked
    ``unanswered``, with the nodes evaluated so far. A missing list value
    (RecordValueMissing) is marked ``record_missing`` and not logged: the
    batch warns about absent columns when a list section starts."""
    missing = isinstance(error, RecordValueMissing)
    ocr_failed = isinstance(error, OCRFailed)
    if missing:
        detail = _("Node {0}: {1}; file left without an action.").format(node_name, error)
    elif ocr_failed:
        detail = _("Node {0}: text recognition failed ({1}); file left without an action.").format(
            node_name, error)
    else:
        detail = _("Node {0}: the LLM got no answer ({1}); file left without an action.").format(
            node_name, error)
    warned_key = (pipeline.name, ocr_failed)
    if not missing and warned_key not in _unanswered_warned:
        _unanswered_warned.add(warned_key)
        logger.warning(_("Pipeline {0}: {1}").format(pipeline.name, detail))
    if report is not None:
        report.add("WARNING", node_name, path, detail)
        llm_answers = report.take_llm_answers(path)
        if pipeline.record_node_verdicts:
            try:
                record = build_decision_record(
                    pipeline.name, path, None, node_results or {}, node_scores or {},
                    context=context, llm_answers=llm_answers,
                )
                record["record_missing" if missing else "ocr_failed" if ocr_failed else "unanswered"] = True
                report.add_decision(record)
            except Exception:
                logger.exception(
                    _("Pipeline {0!r}: failed to record decision for {1}").format(pipeline.name, path)
                )
    if ledger is not None:
        ledger.decision_terminal(
            node_name,
            "record_missing" if missing else "ocr_failed" if ocr_failed else "llm_unanswered",
        )
    return PipelineFileResult(context=context, unanswered=True, record_missing=missing,
                              ocr_failed=ocr_failed)


def _when_missing(when_missing: str, detail: str) -> tuple[bool, object]:
    """The result a record condition's *when_missing* gives; raises
    RecordValueMissing for "end"."""
    from Weidr.compare.classifier_pipeline_conditions import WHEN_MISSING_END, WHEN_MISSING_MATCH
    if when_missing == WHEN_MISSING_END:
        raise RecordValueMissing(detail)
    return when_missing == WHEN_MISSING_MATCH, None


def _eval_record_column(
    condition: RecordColumnCondition, image_path: str, node_name: str,
    report: Optional[PipelineRunReport], context: Optional[PipelineContext],
) -> tuple[bool, object]:
    """The reached file's row decides (S-4/S-5 of the file list design: the
    row of the file in the list, also when another file is evaluated)."""
    from Weidr.compare.record_values import MISSING, NOT_A_NUMBER, evaluate_record_column, note_record_use

    note_record_use()
    record = context.record if context is not None else None
    matched, score, problem = evaluate_record_column(condition, record)
    if problem == MISSING:
        if record is None:
            detail = _("no list row for the file")
        else:
            detail = _("the list has no column {0}").format(condition.column)
        return _when_missing(condition.when_missing, detail)
    if problem == NOT_A_NUMBER and report is not None and report.note_once(("not_a_number", node_name)):
        report.add("WARNING", node_name, image_path,
                   _("Node {0}: column {1} holds {2!r}, which is not a number; the condition does not match "
                     "(reported once per run).").format(node_name, condition.column, score))
    return bool(matched), score


def _eval_llm_question_media(
    condition: LLMQuestionCondition, image_path: str, node_name: str,
    report: Optional[PipelineRunReport] = None,
    context: Optional[PipelineContext] = None,
    node_results: Optional[dict] = None,
    node_scores: Optional[dict] = None,
) -> tuple[bool, object]:
    """Ask the question once about the whole file; dynamic media go as a
    video or sampled frames in one request, so the node's frame sampling does
    not apply. Raises LLMQuestionUnanswered when the question went
    unanswered, or was refused with on_refusal "end". An unclear reply is an
    answer and does not match.

    Column placeholders take the reached file's row, node placeholders the
    results and scores of nodes evaluated before this one for the file
    (*node_results*, *node_scores*). When one has no value the question is
    not asked and when_missing holds."""
    question = condition.question
    if condition.placeholders():
        from Weidr.compare.classifier_pipeline_conditions import (
            fill_question,
            node_reference,
            node_reference_value,
        )
        from Weidr.compare.record_values import note_record_use

        record = context.record if context is not None else None
        if condition.column_placeholders():
            note_record_use()
            if record is None:
                return _when_missing(condition.when_missing,
                                     _("no list value for the question's placeholders"))
        missing_node = []

        def value_of(placeholder: str) -> Optional[str]:
            reference = node_reference(placeholder)
            if reference is None:
                return record.get(placeholder)
            value = node_reference_value(*reference, node_results or {}, node_scores or {})
            if value is None:
                missing_node.append(reference[1])
            return value

        question = fill_question(condition.question, value_of)
        if question is None:
            if missing_node:
                return _when_missing(
                    condition.when_missing,
                    _("node {0} has no value for the question's placeholders").format(missing_node[0]))
            return _when_missing(condition.when_missing, _("no list value for the question's placeholders"))
    errors: list[str] = []
    result = _eval_llm_question(condition, image_path, node_name, errors, report, question=question)
    if errors:
        raise LLMQuestionUnanswered(errors[-1])
    return result


def _eval_llm_question(
    condition: LLMQuestionCondition, image_path: str, node_name: str, errors: list,
    report: Optional[PipelineRunReport] = None, *, question: Optional[str] = None,
) -> tuple[bool, object]:
    """Score is the answer's confidence where the server reports one. A
    refusal does what the condition's on_refusal says; ending the file's
    evaluation goes through *errors*, like an unanswered question. An unsure
    answer (allow_unsure) does not match. A yes or no without a confidence
    does not match with require_confidence; with a min_confidence it is
    warned about once per run and node. The answer is noted in *report*.
    *question* is the text to ask, the condition's when not given."""
    from Weidr.compare.classifier_pipeline_conditions import ON_REFUSAL_END, ON_REFUSAL_MATCH
    from Weidr.compare.llm_question import ask_about_media
    from extensions.llm import clean_response
    asked = question if question is not None else condition.question
    outcome = ask_about_media(image_path, asked, model=condition.model,
                              allow_unsure=condition.allow_unsure)
    if report is not None:
        report.note_llm_answer(
            node_name, image_path,
            kind=outcome.answer.kind if outcome.answer is not None else "unanswered",
            model=outcome.model, cached=outcome.cached,
            reply=clean_response(outcome.answer.raw) if outcome.answer is not None else outcome.error,
            attempts=outcome.attempts, attempt_kinds=outcome.attempt_kinds,
            question=asked if asked != condition.question else "",
            bound=outcome.bound,
        )
    if outcome.answer is None:
        errors.append(outcome.error)
        return False, None
    if outcome.answer.refused:
        if config.debug:
            logger.debug("LLM question[%s]: %s refused: %r", node_name,
                         os.path.basename(image_path), outcome.answer.raw[:80])
        if condition.on_refusal == ON_REFUSAL_END:
            errors.append(_("the model declined to answer"))
            return False, None
        return condition.on_refusal == ON_REFUSAL_MATCH, None
    matched = outcome.answer.meets(condition.trigger_on == "yes", condition.min_confidence)
    if outcome.answer.answer is not None and outcome.answer.confidence is None:
        if condition.require_confidence:
            matched = False
        if ((condition.min_confidence is not None or condition.require_confidence)
                and report is not None and report.note_once(("llm_no_confidence", node_name))):
            if condition.require_confidence:
                detail = _("Node {0}: the server reports no confidence for the answer, so the "
                           "answer counts as unsure and the node does not match (reported once "
                           "per run).").format(node_name)
            else:
                detail = _("Node {0}: the server reports no confidence for the answer, so the "
                           "minimum confidence does not apply and the answer counts as given "
                           "(reported once per run).").format(node_name)
            report.add("WARNING", node_name, image_path, detail)
    if config.debug:
        logger.debug("LLM question[%s]: %s answered %r → %s", node_name,
                     os.path.basename(image_path), outcome.answer.raw[:80],
                     "MATCH" if matched else "NO-MATCH")
    return matched, outcome.answer.confidence


def _eval_filename_contains(
    condition: FilenameContainsCondition, image_path: str
) -> tuple[bool, object]:
    if not condition.patterns:
        return False, None
    filename = os.path.basename(image_path)
    if not condition.case_sensitive:
        filename = filename.lower()
    for pattern in condition.patterns:
        p = pattern if condition.case_sensitive else pattern.lower()
        if p and p in filename:
            return True, pattern
    return False, None


def _ocr_pattern_match(condition: OcrTextCondition, text: str) -> tuple[bool, float]:
    """(whether any pattern is found, similarity of the closest one)."""
    from Weidr.compare.classifier_pipeline_conditions import ocr_allowed_distance
    from Weidr.utils.text_distance import closest_substring_distance

    def normalized(s: str) -> str:
        s = " ".join(s.split())
        return s if condition.case_sensitive else s.casefold()

    text = normalized(text)
    found, best = False, 0.0
    for pattern in map(normalized, condition.patterns):
        distance = closest_substring_distance(pattern, text)
        found = found or distance <= ocr_allowed_distance(pattern, condition.max_distance)
        best = max(best, 1.0 - distance / len(pattern))
    return found, best


def _ocr_text_matches(condition: OcrTextCondition, result) -> tuple[bool, object]:
    """(matched, score) for one image's SuryaOCRResult."""
    characters = sum(not c.isspace() for c in result.text)
    found, score = True, characters
    if condition.patterns:
        found, score = _ocr_pattern_match(condition, result.text)
    if characters < condition.min_characters or result.line_count < condition.min_lines:
        return False, score
    if condition.min_confidence > 0 and (
        result.avg_confidence is None or result.avg_confidence < condition.min_confidence
    ):
        return False, score
    return found, score


def _eval_ocr_text(
    condition: OcrTextCondition, image_path: str, sampling: Optional[FrameSampling]
) -> tuple[bool, object]:
    """Raises OCRFailed when the file or any of its judged frames could not
    be read and the others don't already make a match."""
    from Weidr.compare.llm_question import _note_unanswered
    from Weidr.image.frame_cache import FrameCache
    from Weidr.image.image_ops import ImageOps
    from Weidr.utils.media_utils import is_audio_path_by_extension

    if is_audio_path_by_extension(image_path):
        return False, None
    errors: list[Exception] = []

    def text_match(path: str) -> tuple[bool, object]:
        # Collected here: frame sampling drops a frame's exception.
        try:
            return _ocr_text_matches(condition, ImageOps.run_ocr(FrameCache.get_image_path(path)))
        except Exception as e:
            errors.append(e)
            return False, None

    try:
        matched, score = _match_frames(image_path, sampling, text_match)
    except Exception as e:
        errors.append(e)
        matched, score = False, None
    if errors and not matched:
        # Keeps prevalidation from caching the result.
        _note_unanswered()
        raise OCRFailed(f"{type(errors[0]).__name__}: {errors[0]}") from errors[0]
    return matched, score


def _eval_lookahead(
    condition: LookaheadCondition, image_path: str
) -> tuple[bool, object]:
    from Weidr.compare.compare_embeddings_clip import CompareEmbeddingClip
    from Weidr.compare.lookahead import Lookahead

    lookahead = Lookahead.get_lookahead_by_name(condition.lookahead_name)
    if lookahead is None:
        logger.warning(
            _("LookaheadCondition: lookahead {0!r} not found").format(condition.lookahead_name)
        )
        return False, None

    if lookahead.is_prevalidation_name:
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
        prevalidation = ClassifierActionsManager.get_prevalidation_by_name(
            lookahead.name_or_text
        )
        if prevalidation is None:
            return False, None
        positives = prevalidation.positives
        negatives = prevalidation.negatives
    else:
        positives = [lookahead.name_or_text] if lookahead.name_or_text else []
        negatives = []

    if not positives and not negatives:
        return False, None

    result = CompareEmbeddingClip.multi_text_compare(
        image_path, positives, negatives, lookahead.threshold
    )
    return bool(result), None



def _resolved_search_directory(search_directory: str, output_root: str,
                               node_name: str) -> Optional[str]:
    """*search_directory* resolved against *output_root*, or None (logged)
    when it is relative and cannot be; never against the working directory."""
    resolved = resolve_pipeline_path(search_directory, output_root)
    if resolved is None:
        logger.error(
            _(
                "Node {0!r}: search directory {1!r} is relative and the pipeline has no absolute "
                "output root; treated as no-match"
            ).format(node_name, search_directory)
        )
    return resolved


def _eval_base_stem_match(
    condition: BaseStemMatchCondition,
    image_path: str,
    *,
    base_directory: Optional[str] = None,
    node_name: str = "",
    report: Optional[PipelineRunReport] = None,
    pipeline_categories: list = [],
    output_root: str = "",
    trace: Optional[ConditionTrace] = None,
) -> tuple[bool, object]:
    base_stem = extract_filename_base_stem(image_path)
    if not base_stem:
        if config.debug:
            logger.debug("BaseStemMatch[%s]: no base stem extractable from %s", node_name, image_path)
        return False, None
    if condition.search_directory:
        search_directory = _resolved_search_directory(condition.search_directory, output_root, node_name)
        if search_directory is None:
            return False, None
        dirs = [search_directory]
    elif condition.use_working_directory:
        dirs = [base_directory or os.path.dirname(os.path.abspath(image_path))]
    else:
        dirs = config.directories_to_search_for_related_images
    if not dirs:
        if config.debug:
            logger.debug("BaseStemMatch[%s]: no search directories configured", node_name)
        return False, None
    matches = find_files_by_base_stem(dirs, base_stem, use_cache=True)
    if config.debug:
        logger.debug(
            "BaseStemMatch[%s]: base_stem=%r, dirs=%s, raw_matches=%d",
            node_name, base_stem, dirs, len(matches),
        )
    if condition.suffix_filter:
        matches = [
            f for f in matches
            if _matches_any_valid_suffix(
                os.path.splitext(os.path.basename(f))[0],
                condition.suffix_filter,
            )
        ]
        if config.debug:
            logger.debug("BaseStemMatch[%s]: after suffix filter %s → %d matches", node_name, condition.suffix_filter, len(matches))
    if trace is not None:
        trace.note(directories=list(dirs), files=list(matches), suffixes=list(condition.suffix_filter or ()))

    # Overflow-detection mode: active when max_stem_group_size > 0, or when < 0
    # (explicit auto-compute sentinel), or when 0 with no search_directory set
    # (implicit auto-compute for unscoped nodes). Auto-compute resolves to
    # len(pipeline_categories) + 1 at runtime.
    effective_limit = condition.max_stem_group_size
    if effective_limit < 0 and pipeline_categories:
        effective_limit = len(pipeline_categories) + 1
    elif (effective_limit == 0 and pipeline_categories
          and not condition.search_directory
          and not condition.use_working_directory):
        effective_limit = len(pipeline_categories) + 1

    if effective_limit > 0:
        overflow = len(matches) > effective_limit
        if overflow:
            if config.debug:
                logger.debug(
                    "BaseStemMatchCondition: stem %r has %d matches (limit %d) — not unique",
                    base_stem, len(matches), effective_limit,
                )
            if report:
                report.add(
                    "WARNING", node_name, image_path,
                    _(
                        "Stem {0} matches {1} files "
                        "(limit {2}) — base stem is not unique enough"
                    ).format(
                        base_stem,
                        len(matches),
                        effective_limit,
                    ),
                    data={"base_stem": base_stem, "match_count": len(matches)},
                )
        return overflow, None

    if report and len(matches) > 1:
        detail = _(
            "{0} files share base stem {1} in the search location"
        ).format(len(matches), base_stem)
        if condition.suffix_filter:
            detail += _(" (suffix filter: {0})").format(
                condition.suffix_filter
            )
        report.add(
            "NOTABLE",
            node_name,
            image_path,
            detail,
            data={"matches": matches, "base_stem": base_stem},
        )
    found = bool(matches)
    result = found if condition.require_match else not found
    if config.debug:
        logger.debug(
            "BaseStemMatch[%s]: found=%s, require_match=%s → result=%s",
            node_name, found, condition.require_match, result,
        )
    return result, None


def _eval_unknown_suffix(
    condition: UnknownSuffixCondition,
    image_path: str,
    *,
    base_directory: Optional[str] = None,
    node_name: str = "",
    report: Optional[PipelineRunReport] = None,
    output_root: str = "",
) -> tuple[bool, object]:
    """Return (True, None) if an unresolvable unknown-suffix file exists for this stem.

    The caller is expected to wrap this in CompositeCondition(NOT): the guard blocks
    generation when the stem group is ambiguous and classifier inference cannot resolve it.

    Search scope (see UnknownSuffixCondition docstring):
      search_directory set → use it exclusively.
      use_base_directory=True → use base_directory (or image's own dir as fallback).
      Otherwise → use config.directories_to_search_for_related_images.
    """
    base_stem = extract_filename_base_stem(image_path)
    if not base_stem:
        return False, None
    if condition.search_directory:
        search_directory = _resolved_search_directory(condition.search_directory, output_root, node_name)
        if search_directory is None:
            return False, None
        dirs = [search_directory]
    elif condition.use_base_directory:
        dirs = [base_directory or os.path.dirname(os.path.abspath(image_path))]
    else:
        dirs = config.directories_to_search_for_related_images
    if not dirs:
        return False, None

    all_matches = find_files_by_base_stem(dirs, base_stem, use_cache=True)

    has_unresolvable = False

    for f in all_matches:
        if os.path.normpath(f) == os.path.normpath(image_path):
            continue  # skip the image being evaluated
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem.lower() == base_stem.lower():
            continue  # seed image — no suffix, always excluded from the guard
        if _matches_any_valid_suffix(stem, condition.expected_suffixes):
            continue  # known suffix — fine

        # Unknown suffix found.
        if report:
            report.add(
                "NOTABLE", node_name, image_path,
                _("Unrecognised suffix in stem group: {0}").format(
                    os.path.basename(f)
                ),
                data={"unknown_file": f, "base_stem": base_stem},
            )

        resolved = False
        if condition.classifier_name:
            resolved = _infer_category_from_file(
                f, condition.classifier_name, condition.inference_threshold,
                node_name=node_name, image_path=image_path, report=report,
            )

        if not resolved:
            if report:
                suffix = (
                    _(" — classifier inconclusive")
                    if condition.classifier_name
                    else ""
                )
                report.add(
                    "WARNING", node_name, image_path,
                    _("Cannot determine category of {0}{1}").format(
                        os.path.basename(f),
                        suffix,
                    ),
                    data={"unknown_file": f, "base_stem": base_stem},
                )
            has_unresolvable = True

    return has_unresolvable, None


def _infer_category_from_file(
    file_path: str,
    classifier_name: str,
    threshold: float,
    *,
    node_name: str = "",
    image_path: str = "",
    report: Optional[PipelineRunReport] = None,
) -> bool:
    """Run the named classifier on file_path and return True if the top result
    meets the confidence threshold (i.e. the file's category can be inferred)."""
    try:
        from Weidr.image.image_classifier_manager import image_classifier_manager
        classifier = image_classifier_manager.get_classifier(classifier_name)
        if classifier is None:
            logger.warning(
                _("UnknownSuffixCondition: classifier {0!r} not found").format(classifier_name)
            )
            return False
        ranked = classifier.predict_image_ranked(file_path)
        if ranked and ranked[0][1] >= threshold:
            category, score = ranked[0]
            if report:
                report.add(
                    "INFO", node_name, image_path,
                    _(
                        "{0} inferred as {1} "
                        "(confidence {2}) — treated as resolved"
                    ).format(
                        os.path.basename(file_path),
                        category,
                        f"{score:.0%}",
                    ),
                    data={"unknown_file": file_path, "inferred_category": category, "score": score},
                )
            return True
        return False
    except Exception:
        logger.exception(
            _("UnknownSuffixCondition: classifier inference failed for {0}").format(file_path)
        )
        return False


def _eval_related_image(
    condition: RelatedImageCondition,
    image_path: str,
    base_directory: Optional[str],
    *,
    node_name: str = "",
    output_root: str = "",
    context: Optional[PipelineContext] = None,
    trace: Optional[ConditionTrace] = None,
) -> tuple[bool, object]:
    from Weidr.files.related_image import (
        downstream_variants_in_dir, should_run_generate_action, upstream_source_in_dir,
    )
    # The preferred file is itself a derivative of the seed in the working
    # directory, so the upstream-source block would stop every generation
    # from it. Its own derivatives are still counted.
    gate_kwargs = {"ignore_upstream_source": True} if context is not None and context.substituted else {}
    if condition.search_directory:
        search_directory = _resolved_search_directory(condition.search_directory, output_root, node_name)
        if search_directory is None:
            return False, None
        dirs = [search_directory]
    elif condition.use_configured_search_directories:
        dirs = list(config.directories_to_search_for_related_images or [])
    else:
        dirs = [base_directory or os.path.dirname(image_path)]
    if not dirs:
        return False, None
    for search_dir in dirs:
        needed = should_run_generate_action(
            image_path, condition.edit_suffix, search_dir, condition.count_threshold,
            **gate_kwargs,
        )
        if trace is not None and trace.evidence:
            trace.note(
                directories=list(dirs),
                files=downstream_variants_in_dir(image_path, condition.edit_suffix, search_dir),
                suffixes=[condition.edit_suffix],
                blocked_by=None if gate_kwargs else upstream_source_in_dir(image_path, search_dir),
            )
        if not needed:
            return False, None
    return True, None


def _resolve_embedding_mode(mode_name: str):
    """CompareMode member for *mode_name*, or None when it isn't an embedding mode."""
    from Weidr.compare.embedding_capture import embedding_capture_modes

    for mode in embedding_capture_modes():
        if mode.name == mode_name:
            return mode
    return None


def _seed_embedding(seed_path: str, mode) -> object:
    key = (seed_path, mode.name)
    if key not in _seed_embedding_cache:
        from Weidr.compare.embedding_capture import compute_media_embedding

        _seed_embedding_cache[key] = compute_media_embedding(seed_path, mode)
    return _seed_embedding_cache[key]


def _cosine_similarity(first, second) -> Optional[float]:
    """Cosine similarity of two embeddings, or None if they can't be compared."""
    import numpy as np

    a = np.asarray(first).ravel()
    b = np.asarray(second).ravel()
    if a.size == 0 or a.shape != b.shape:
        return None
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return float(np.dot(a, b) / (norm_a * norm_b))


def _eval_variance_from_original(
    condition: VarianceFromOriginalCondition,
    image_path: str,
    is_seed: bool,
) -> tuple[bool, object]:
    """Compare image_path against the seed of its related-image group.

    Fires when similarity falls outside the configured band, or inside it when
    inverted. Returns the similarity as the score so a run with
    record_node_verdicts on reports the actual numbers -- the only practical
    way to calibrate a band.
    """
    if is_seed:
        return False, None   # the original has nothing to vary from

    from Weidr.files.related_image import get_image_edit_redo_params

    related_path, _edit_suffix = get_image_edit_redo_params(image_path)
    if related_path is None or not os.path.isfile(related_path):
        return condition.match_on_unresolved, None

    mode = _resolve_embedding_mode(condition.compare_mode)
    if mode is None:
        logger.warning(
            _("VarianceFromOriginal: {0!r} is not an embedding capture mode").format(condition.compare_mode)
        )
        return condition.match_on_unresolved, None

    seed_embedding = _seed_embedding(related_path, mode)
    if seed_embedding is None:
        return condition.match_on_unresolved, None

    from Weidr.compare.embedding_capture import compute_media_embedding

    image_embedding = compute_media_embedding(image_path, mode)
    if image_embedding is None:
        return condition.match_on_unresolved, None

    similarity = _cosine_similarity(seed_embedding, image_embedding)
    if similarity is None:
        return condition.match_on_unresolved, None

    in_band = condition.min_similarity <= similarity <= condition.max_similarity
    return (in_band if condition.invert else not in_band), similarity


def _eval_group(
    condition: GroupCondition,
    outer_node_name: str,
    image_path: str,
    node_results: dict[str, bool],
    node_scores: dict[str, object],
    base_directory: Optional[str],
    *,
    report: Optional[PipelineRunReport] = None,
    pipeline_categories: list = [],
    is_seed: bool = False,
    output_root: str = "",
    sampling: Optional[FrameSampling] = None,
    context: Optional[PipelineContext] = None,
    trace: Optional[ConditionTrace] = None,
) -> tuple[bool, object]:
    """Evaluate every child node and store results under '<outer>/<child>' keys."""
    for child in condition.nodes:
        key = f"{outer_node_name}/{child.name}"
        try:
            child_result, child_score = _evaluate_condition(
                child.condition, image_path, node_results, node_scores, base_directory,
                node_name=key, report=report, pipeline_categories=pipeline_categories,
                is_seed=is_seed, output_root=output_root, sampling=sampling,
                context=context, trace=trace,
            )
        except LLMQuestionUnanswered:
            raise
        except Exception:
            logger.exception(
                _("Group {0!r}: error evaluating child {1!r} — treating as no-match").format(outer_node_name, child.name)
            )
            child_result, child_score = False, None
        node_results[key] = child_result
        node_scores[key] = child_score
        if config.debug:
            logger.debug("Group %r: child %r → %s (score=%s)",
                         outer_node_name, child.name, "MATCH" if child_result else "NO-MATCH", child_score)

    child_results = [
        node_results.get(f"{outer_node_name}/{c.name}", False)
        for c in condition.nodes
    ]
    if condition.operator == "AND":
        return all(child_results), None
    return any(child_results), None   # OR (default)


def _eval_composite(
    condition: CompositeCondition,
    image_path: str,
    node_results: dict[str, bool],
    node_scores: dict[str, object],
    base_directory: Optional[str] = None,
    *,
    report: Optional[PipelineRunReport] = None,
    pipeline_categories: list = [],
    is_seed: bool = False,
    node_name: str = "",
    output_root: str = "",
    sampling: Optional[FrameSampling] = None,
    context: Optional[PipelineContext] = None,
    trace: Optional[ConditionTrace] = None,
) -> tuple[bool, object]:
    sub_results = [
        _evaluate_condition(sub, image_path, node_results, node_scores, base_directory,
                            node_name=node_name, report=report,
                            pipeline_categories=pipeline_categories, is_seed=is_seed,
                            output_root=output_root, sampling=sampling, context=context,
                            trace=trace)[0]
        for sub in condition.sub_conditions
    ]
    op = condition.operator
    if op == "AND":
        return all(sub_results), None
    if op == "OR":
        return any(sub_results), None
    if op == "NOT":
        return not sub_results[0], None
    if op == "XOR":
        return (sub_results[0] != sub_results[1]), None
    logger.error(_("Unknown composite operator {0!r}").format(op))
    return False, None


# ---------------------------------------------------------------------------
# Action dispatch
# ---------------------------------------------------------------------------

def _dispatch_action(
    action_type: Optional[ClassifierActionType],
    action_modifier: Optional[str],
    pipeline_name: str,
    image_path: str,
    callbacks: ActionCallbacks,
    base_directory: Optional[str],
    *,
    generate_queue: Optional[DebouncedGenerateQueue] = None,
    move_to_working_dir: bool = True,
    dry_run: bool = False,
    output_root: str = "",
) -> str:
    """Carry out *action_type* and return a code for what happened: "none",
    "dry_run", "dispatched", "queued", "no_callback", "already_at_target",
    "target_unresolved", "target_create_failed", "file_action_failed",
    "delete_failed" or "not_implemented"."""
    # dry_run: the caller only wants the would-be action type (advisory
    # prevalidation for external-context display); execute nothing.
    # output_root: the pipeline's; a relative MOVE/COPY target resolves
    # against it.
    if action_type is None:
        return "none"
    if dry_run:
        return "dry_run"

    hide_callback = callbacks.hide_callback
    notify_callback = callbacks.notify_callback
    add_mark_callback = callbacks.add_mark_callback
    blur_callback = callbacks.blur_callback
    generate_callback = callbacks.generate_callback
    scramble_callback = callbacks.scramble_callback
    _notify = notify_callback or (lambda *a, **kw: None)
    base_message = pipeline_name + _(" detected")

    result = "dispatched"
    if action_type == ClassifierActionType.SKIP:
        _notify(
            "\n" + base_message + _(" - skipped"),
            base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False,
        )

    elif action_type == ClassifierActionType.HIDE:
        if hide_callback:
            hide_callback(image_path)
        else:
            result = "no_callback"
        _notify(
            "\n" + base_message + _(" - hidden"),
            base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False,
        )

    elif action_type == ClassifierActionType.NOTIFY:
        _notify(
            "\n" + base_message,
            base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False,
        )

    elif action_type == ClassifierActionType.ADD_MARK:
        if add_mark_callback:
            add_mark_callback(image_path)
        else:
            result = "no_callback"
        _notify(
            "\n" + base_message + _(" - marked"),
            base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False,
        )

    elif action_type.requires_target_directory():
        if action_modifier:
            target_directory = resolve_pipeline_path(action_modifier, output_root)
            if target_directory is None:
                logger.error(
                    _(
                        "Pipeline {0!r}: {1} target {2!r} is relative and the pipeline has no "
                        "absolute output root; {3} skipped"
                    ).format(pipeline_name, action_type.value, action_modifier, image_path)
                )
                return "target_unresolved"
        else:
            target_directory = base_directory
        if not target_directory:
            logger.error(
                _("Pipeline {0!r}: MOVE/COPY has no target directory").format(pipeline_name)
            )
            return "target_unresolved"
        if not os.path.exists(target_directory):
            try:
                os.makedirs(target_directory, exist_ok=True)
            except Exception as e:
                logger.error(
                    _("Pipeline {0!r}: could not create {1}: {2}").format(pipeline_name, target_directory, e)
                )
                return "target_create_failed"
        already_at_target = (
            os.path.normpath(os.path.dirname(image_path))
            == os.path.normpath(target_directory)
        )
        if already_at_target:
            result = "already_at_target"
        else:
            from Weidr.files.file_action import FileAction
            from Weidr.utils.utils import Utils
            move_fn = (
                Utils.move_file if action_type == ClassifierActionType.MOVE
                else Utils.copy_file
            )
            action_kind = (
                ActionType.MOVE_FILE if action_type == ClassifierActionType.MOVE
                else ActionType.COPY_FILE
            )
            short_target = Utils.get_relative_dirpath(target_directory, levels=2)
            verb = _("Moving") if action_type == ClassifierActionType.MOVE else _("Copying")
            _notify(
                f"\n{verb} file: {os.path.basename(image_path)} -> {short_target}",
                base_message=base_message, action_type=action_kind, is_manual=False,
            )
            try:
                new_path = FileAction.add_file_action(move_fn, image_path, target_directory)
                if (action_type == ClassifierActionType.MOVE and callbacks.moved_callback is not None
                        and isinstance(new_path, str) and new_path):
                    callbacks.moved_callback(image_path, new_path)
            except Exception as e:
                logger.error(
                    _("Pipeline {0!r}: file action failed for {1} -> {2}: {3}").format(pipeline_name, image_path, target_directory, e)
                )
                result = "file_action_failed"

    elif action_type == ClassifierActionType.DELETE:
        _notify(
            "\n" + _("Deleting file: ") + os.path.basename(image_path),
            base_message=base_message, action_type=ActionType.REMOVE_FILE, is_manual=False,
        )
        try:
            from Weidr.utils.utils import Utils
            with Utils.file_operation_lock:
                os.remove(image_path)
        except Exception as e:
            logger.error(
                _("Pipeline {0!r}: delete failed for {1}: {2}").format(pipeline_name, image_path, e)
            )
            result = "delete_failed"

    elif action_type == ClassifierActionType.BLUR:
        _notify(
            "\n" + base_message + _(" - blurred"),
            base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False,
        )
        if blur_callback:
            blur_callback(image_path)
        else:
            result = "no_callback"

    elif action_type == ClassifierActionType.GENERATE:
        _notify(
            "\n" + base_message + _(" - generating"),
            base_message=base_message, action_type=ActionType.GENERATE_IMAGE, is_manual=False,
        )
        if generate_callback:
            target_dir = (base_directory or os.path.dirname(image_path)) if move_to_working_dir else None
            if generate_queue is not None:
                generate_queue.submit(generate_callback, image_path, action_modifier or None, target_dir=target_dir)
                result = "queued"
            else:
                generate_callback(image_path, action_modifier or None, target_dir=target_dir)
        else:
            result = "no_callback"

    elif action_type == ClassifierActionType.SCRAMBLE:
        _notify(
            "\n" + base_message + _(" - scrambling"),
            base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False,
        )
        if scramble_callback:
            scramble_callback(image_path, action_modifier or None)
        else:
            result = "no_callback"

    else:
        # TODO: ROTATE is implemented for ClassifierAction/Prevalidation
        # (compare/classifier_action.py) only. It's still selectable here
        # because _fill_action_combo() lists the full ClassifierActionType
        # enum, but this pipeline/node-graph engine discards the matched
        # node's category/score before dispatch, so there's no classifier
        # label to derive a rotation angle from -- needs that plumbing added
        # before ROTATE (or any future action type) can work here too.
        logger.warning(
            _(
                "Pipeline {0!r}: action type {1} is not implemented in the pipeline engine, "
                "skipping"
            ).format(pipeline_name, action_type)
        )
        result = "not_implemented"
    return result
