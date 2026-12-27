"""
Which categories of a pipeline a stem group still lacks, found without
running the pipeline.

Grouping, source file, stem-group gate and presence checks are the pipeline
runner's own functions, so the result also shows how a run sees the group.
Only presence checks are evaluated: no classifier, OCR or LLM condition, and
nothing is dispatched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from Weidr.compare import classifier_pipeline_runner as runner
from Weidr.compare.base_compare import gather_files
from Weidr.compare.classifier_pipeline_conditions import RelatedImageCondition
from Weidr.compare.pipeline_context import PipelineContext, build_pipeline_context
from Weidr.compare.pipeline_post_mortem import natural_key, skip_label
from Weidr.files.related_image import (
    clear_base_stem_dir_cache, clear_generate_gate_cache, extract_filename_base_stem,
    matched_by_number_only,
)
from Weidr.utils.translations import _


class CoverageState(Enum):
    COVERED = "covered"
    MISSING = "missing"
    # Not there, but a run would not request it either.
    BLOCKED = "blocked"
    UNCHECKABLE = "uncheckable"
    ERROR = "error"

    def get_text(self) -> str:
        return {
            CoverageState.COVERED: _("covered"),
            CoverageState.MISSING: _("missing"),
            CoverageState.BLOCKED: _("not present, but blocked"),
            CoverageState.UNCHECKABLE: _("cannot be checked"),
            CoverageState.ERROR: _("error"),
        }[self]


@dataclass
class CategoryCoverage:
    name: str
    suffix: str
    state: CoverageState
    reason: str = ""
    # The files that count as the category's.
    files: List[str] = field(default_factory=list)
    # A check counted only files whose name ends in a number, not the suffix.
    number_only: bool = False
    # Per GENERATE node: {"node", "checks": [{"check", "matched", "trace"}], "error"}.
    checks: List[dict] = field(default_factory=list)


@dataclass
class GroupCoverage:
    base_stem: str
    members: List[str]
    checked_from: str
    seed_path: Optional[str]
    categories: List[CategoryCoverage]
    # Why a batch run would skip the whole group; empty when it wouldn't.
    skip_reason: str = ""
    missing_directories: List[str] = field(default_factory=list)

    def in_state(self, state: CoverageState) -> List[CategoryCoverage]:
        return [c for c in self.categories if c.state is state]

    @property
    def number_only(self) -> bool:
        return any(c.number_only for c in self.categories)


@dataclass
class CoverageReport:
    pipeline_name: str
    directory: str
    groups: List[GroupCoverage] = field(default_factory=list)
    cancelled: bool = False

    @property
    def missing_directories(self) -> List[str]:
        return list(dict.fromkeys(d for g in self.groups for d in g.missing_directories))

    def missing_by_category(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for group in self.groups:
            for category in group.in_state(CoverageState.MISSING):
                counts[category.name] = counts.get(category.name, 0) + 1
        return counts


def can_report_coverage(pipeline) -> bool:
    """Whether *pipeline* names categories and generates."""
    return bool(pipeline.category_map) and pipeline.has_generate_action()


def stem_groups(pipeline, directory: str) -> Dict[str, List[str]]:
    """The files a batch run of *pipeline* over *directory* covers, by stem
    group, ordered by base stem."""
    any_type = bool(pipeline.preferred_target_suffix())  # as in the runner's media type gate
    groups: Dict[str, List[str]] = {}
    for path in dict.fromkeys(gather_files(directory)):
        base_stem = extract_filename_base_stem(path)
        if base_stem and (any_type or pipeline.media_type_allowed(path)):
            groups.setdefault(base_stem, []).append(path)
    return dict(sorted(groups.items(), key=lambda item: natural_key(item[0])))


def report_coverage(
    pipeline,
    directory: str,
    base_stem: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> CoverageReport:
    """Coverage of every stem group a run over *directory* covers, or of
    *base_stem*'s alone. *progress* receives the groups done and their total."""
    clear_base_stem_dir_cache()
    clear_generate_gate_cache()
    report = CoverageReport(pipeline.name, directory)
    groups = stem_groups(pipeline, directory)
    if base_stem is not None:
        groups = {stem: paths for stem, paths in groups.items() if stem == base_stem}
    for done, (stem, members) in enumerate(groups.items(), 1):
        if is_cancelled():
            report.cancelled = True
            break
        report.groups.append(check_stem_group(pipeline, stem, members, directory))
        if progress is not None:
            progress(done, len(groups))
    return report


def check_stem_group(pipeline, base_stem: str, members: List[str], base_directory: str) -> GroupCoverage:
    """Coverage of the group *members*, as a run over *base_directory* sees it
    from the group's seed, or without one from its first file in run order."""
    reached = _start_file(pipeline, base_stem, members)
    context = build_pipeline_context(pipeline, reached, base_stem)
    categories = [
        _check_category(pipeline, name, suffix, context, base_directory)
        for name, suffix in pipeline.category_map.items()
    ]
    searched = {
        directory for category in categories for check in _checks(category.checks)
        for _type, note in _trace_notes(check.get("trace"))
        for directory in note.get("directories", ())
    }
    return GroupCoverage(
        base_stem=base_stem,
        members=members,
        checked_from=context.evaluated_path,
        seed_path=context.seed_path,
        categories=categories,
        skip_reason=_skip_reason(pipeline, context, categories),
        missing_directories=sorted(d for d in searched if not os.path.isdir(d)),
    )


def _start_file(pipeline, base_stem: str, members: List[str]) -> str:
    seeds = [
        path for path in members
        if os.path.splitext(os.path.basename(path))[0].lower() == base_stem.lower()
    ]
    candidates = seeds or members
    return candidates[0] if len(candidates) == 1 else pipeline.sort_files_for_run(candidates)[0]


def _skip_reason(pipeline, context: PipelineContext, categories: List[CategoryCoverage]) -> str:
    if context.skip_reason is not None:
        return context.skip_reason
    if not pipeline.dedupe_stem_groups:
        return ""
    case: list = []
    should_evaluate, _mark_done = runner._stem_group_gate(pipeline, context, case_out=case)
    if not should_evaluate:
        return skip_label(case[0] if case else "stem_group_invalid")
    if context.preferred_to_generate is not None:
        # Without a request for the preferred file, a run requests no other.
        if not runner._generate_nodes(pipeline, context.preferred_suffix):
            return skip_label("no_generate_node_for_preferred")
        preferred = next(c for c in categories if c.suffix == context.preferred_suffix)
        if preferred.state not in (CoverageState.MISSING, CoverageState.UNCHECKABLE):
            return skip_label("preferred_already_filled")
    return ""


def _check_category(
    pipeline, name: str, suffix: str, context: PipelineContext, base_directory: str,
) -> CategoryCoverage:
    if context.represents(suffix):
        stands_for = context.preferred_path if suffix == context.preferred_suffix else context.seed_path
        return CategoryCoverage(
            name, suffix, CoverageState.COVERED, files=[stands_for] if stands_for else [])

    nodes = runner._generate_nodes(pipeline, suffix)
    if not nodes:
        return CategoryCoverage(
            name, suffix, CoverageState.UNCHECKABLE, _("no enabled GENERATE node for this category"))
    checkable = [node for node in nodes if runner._presence_checks(node.condition)]
    checks: List[dict] = []
    if checkable and runner._category_unfilled(
        pipeline, checkable, context.source_for(suffix), context, base_directory, None,
        checks_out=checks, evidence=True,
    ):
        # Below the threshold of a related-image check. The files of another
        # passed check are ones it requires, not the category's.
        files = _files([
            note for check in _checks(checks) for kind, note in _trace_notes(check.get("trace"))
            if kind == RelatedImageCondition.condition_type
        ])
        reason = _("fewer files than the node requires") if files else ""
        return CategoryCoverage(name, suffix, CoverageState.MISSING, reason, files, checks=checks)

    verdicts = [_node_verdict(node_checks) for node_checks in checks]
    if len(checkable) < len(nodes):
        verdicts.append((
            CoverageState.UNCHECKABLE,
            _("a GENERATE node has no check for existing files that can be evaluated on its own"),
        ))
    # One file present covers the category even where another node is blocked.
    for state in (CoverageState.ERROR, CoverageState.UNCHECKABLE,
                  CoverageState.COVERED, CoverageState.BLOCKED):
        reason = next((r for s, r in verdicts if s is state), None)
        if reason is not None:
            break
    failed = _failed_notes(checks)
    number_only = state is CoverageState.COVERED and any(
        note.get("suffixes") and matched_by_number_only(note.get("files", ()), note["suffixes"])
        for note in failed
    )
    return CategoryCoverage(name, suffix, state, reason, _files(failed), number_only, checks)


def _node_verdict(node_checks: dict) -> tuple:
    """(state, reason) of a node whose presence checks did not all pass."""
    if "error" in node_checks:
        return CoverageState.ERROR, node_checks["error"]
    notes = _failed_notes([node_checks])
    if any(note.get("files") for note in notes):
        return CoverageState.COVERED, ""
    if any(not check["matched"] and not list(_trace_notes(check.get("trace")))
           for check in node_checks["checks"]):
        # The runner counts a check without a directory to search as not passed.
        return CoverageState.UNCHECKABLE, _("no search directory is set, or it could not be determined")
    blocked_by = next((note["blocked_by"] for note in notes if note.get("blocked_by")), None)
    if blocked_by:
        return CoverageState.BLOCKED, _("the file checked is a derivative of {0}").format(
            os.path.basename(blocked_by))
    return CoverageState.BLOCKED, _("a file the node requires was not found")


def _trace_notes(entry: Optional[dict]) -> Iterator[Tuple[str, dict]]:
    """(condition type, evidence) of each condition in a traced tree that
    noted any."""
    if not entry:
        return
    if "evidence" in entry:
        yield entry["type"], entry["evidence"]
    for child in entry.get("children", ()):
        yield from _trace_notes(child)


def _checks(nodes_checks: List[dict]) -> Iterator[dict]:
    for node_checks in nodes_checks:
        yield from node_checks["checks"]


def _failed_notes(nodes_checks: List[dict]) -> List[dict]:
    """The evidence of the checks that did not pass."""
    return [
        note for check in _checks(nodes_checks) if not check["matched"]
        for _type, note in _trace_notes(check.get("trace"))
    ]


def _files(notes: List[dict]) -> List[str]:
    return list(dict.fromkeys(f for note in notes for f in note.get("files", ())))


# ----------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------
def _names(paths: List[str]) -> str:
    return ", ".join(os.path.basename(p) for p in paths)


def category_line(category: CategoryCoverage) -> str:
    line = f"{category.name} ({category.suffix}): {category.state.get_text()}"
    if category.files:
        line += f" [{_names(category.files)}]"
    if category.reason:
        line += f" - {category.reason}"
    if category.number_only:
        line += " - " + _("covered only by a file name ending in a number")
    return line


def group_text(group: GroupCoverage, with_checks: bool = False) -> str:
    """Multi-line description of *group*, *with_checks* down to each node's
    checks and their results."""
    lines = [group.base_stem, "  " + _("checked from: {0}").format(group.checked_from)]
    if group.seed_path is None:
        lines.append("  " + _("The seed is missing."))
    if group.skip_reason:
        lines.append("  " + _("A run would skip this group: {0}").format(group.skip_reason))
    for category in group.categories:
        lines.append("  " + category_line(category))
        if not with_checks:
            continue
        for node_checks in category.checks:
            lines.append(f"    {node_checks['node']}")
            for check in node_checks["checks"]:
                result = _("passed") if check["matched"] else _("not passed")
                lines.append(f"      {check['check']}: {result}")
            if "error" in node_checks:
                lines.append(f"      {node_checks['error']}")
    return "\n".join(lines)


def _wants_attention(group: GroupCoverage) -> bool:
    return group.number_only or any(c.state is not CoverageState.COVERED for c in group.categories)


def summary_lines(report: CoverageReport) -> List[str]:
    """Counts over all groups; the first line stands on its own."""
    groups = report.groups
    lacking = [g for g in groups if g.in_state(CoverageState.MISSING)]
    lines = [_("{0} of {1} stem group(s) lack files for the pipeline {2}").format(
        len(lacking), len(groups), report.pipeline_name)]
    if report.cancelled:
        lines.append(_("Cancelled: the report is incomplete."))
    lines.append(_("complete: {0}").format(
        sum(all(c.state is CoverageState.COVERED for c in g.categories) for g in groups)))
    for name, count in report.missing_by_category().items():
        lines.append(_("missing {0}: {1}").format(name, count))
    for count, text in (
        (sum(bool(g.in_state(CoverageState.BLOCKED)) for g in groups), _("groups with a blocked category: {0}")),
        (sum(bool(g.in_state(CoverageState.UNCHECKABLE)) for g in groups),
         _("groups with a category that cannot be checked: {0}")),
        (sum(bool(g.in_state(CoverageState.ERROR)) for g in groups), _("groups with an error: {0}")),
        (sum(bool(g.skip_reason) for g in groups), _("groups a run would skip: {0}")),
        (sum(g.number_only for g in groups),
         _("groups covered only by a file name ending in a number: {0}")),
    ):
        if count:
            lines.append(text.format(count))
    for directory in report.missing_directories:
        lines.append(_("Search directory not found: {0}").format(directory))
    return lines


def report_text(report: CoverageReport) -> str:
    """The summary, then every group with something other than full coverage."""
    blocks = [report.directory + "\n" + "\n".join(summary_lines(report))]
    blocks += [group_text(g) for g in report.groups if _wants_attention(g)]
    return "\n\n".join(blocks)
