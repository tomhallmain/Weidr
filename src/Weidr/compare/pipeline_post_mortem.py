"""
Stem-group post-mortem for batch pipeline runs.

A batch run attaches a StemGroupLedger to its PipelineRunReport. The batch
tells it which files each directory holds; the runner tells it what happened
at each file (early exits, skips, node steps, dispatched actions). At the end
build() turns this into one record per stem group: its state before the run,
what the run did with it, and for every category why it was or wasn't
generated. Groups are bucketed by before-state plus actions taken, then
listed by base stem, then by file name.

The result is written to the run dump as its "post_mortem" block, which is
the complete report. render_log_text() gives the overview logged at the end
of a run. All codes in the block are untranslated identifiers; labels are
translated only when rendered.

Recording never changes a decision and never breaks a run: every ledger
entry point catches its own exceptions.
"""

from __future__ import annotations

import functools
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("pipeline_post_mortem")

POST_MORTEM_VERSION = 2

# Bucket order: by disposition, skipped buckets by skip code.
DISPOSITION_ORDER = (
    "error", "skipped", "not_evaluated_media_type", "preferred_requested",
    "evaluated", "decided_earlier", "not_reached", "pipeline_inactive",
)
SKIP_CODE_ORDER = (
    "no_base_stem", "preferred_media_type",
    "no_seed_for_preferred", "seed_media_type", "seed_not_filed",
    "no_generate_node_for_preferred", "preferred_already_filled",
    "malformed_a_no_metadata", "malformed_b_source_not_filed",
    "malformed_c_seed_not_filed", "stem_group_invalid",
)
_MALFORMED_SKIP_CODES = {
    "malformed_a": "malformed_a_no_metadata",
    "malformed_b": "malformed_b_source_not_filed",
    "malformed_c": "malformed_c_seed_not_filed",
}
# Category pre-states meaning "the group doesn't have it".
_ABSENT_STATES = ("absent", "no_seed", "unknown")
# Groups logged per bucket with config.debug2.
DETAIL_GROUPS_PER_BUCKET = 10
MAX_FILED_MATCHES = 8
MAX_LABEL_CHARS = 120


# ---------------------------------------------------------------------------
# Condition trace
# ---------------------------------------------------------------------------

def condition_label(condition) -> str:
    """Short untranslated description of *condition* for a trace entry."""
    operator = getattr(condition, "operator", None)
    condition_type = getattr(condition, "condition_type", type(condition).__name__)
    if condition_type == "composite":
        return str(operator)
    if condition_type == "group":
        return f"group({operator})"
    try:
        label = condition.summary()
    except Exception:
        label = condition_type
    return label if len(label) <= MAX_LABEL_CHARS else label[:MAX_LABEL_CHARS - 1] + "…"


def _json_safe(value) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float, str)):
        return value
    return None


class ConditionTrace:
    """Collects one node's condition tree while it is evaluated: every
    condition's type, label, result and score, nested as evaluated.

    With *evidence*, an entry also holds what the condition noted about how
    it came to its result, e.g. the files it found. A run leaves it off, since
    the entries are written to its dump."""

    def __init__(self, evidence: bool = False) -> None:
        self._stack: list[list] = [[]]
        self._notes: list[dict] = [{}]
        self.evidence = evidence

    def enter(self) -> None:
        self._stack.append([])
        self._notes.append({})

    def note(self, **details) -> None:
        """Evidence for the condition being evaluated."""
        if self.evidence:
            self._notes[-1].update(details)

    def leave(self, condition, matched, score, error: Optional[str] = None) -> None:
        children = self._stack.pop() if len(self._stack) > 1 else []
        notes = self._notes.pop() if len(self._notes) > 1 else {}
        entry = {
            "type": getattr(condition, "condition_type", type(condition).__name__),
            "label": condition_label(condition),
            "matched": None if matched is None else bool(matched),
            "score": _json_safe(score),
        }
        operator = getattr(condition, "operator", None)
        if operator is not None:
            entry["operator"] = operator
        if children:
            entry["children"] = children
        if notes:
            entry["evidence"] = notes
        if error is not None:
            entry["error"] = error
        self._stack[-1].append(entry)

    def root(self) -> Optional[dict]:
        top = self._stack[0]
        return top[0] if top else None


def failing_conditions(entry: Optional[dict], desired: bool = True) -> list[dict]:
    """The leaf conditions of a traced tree that made it come out other than
    *desired*: for a no-match AND, its false operands; under a NOT, the
    operand that matched."""
    if not entry:
        return []
    if entry.get("matched") == desired and "error" not in entry:
        return []
    children = entry.get("children")
    if not children:
        return [{k: entry[k] for k in ("type", "label", "matched", "score", "error") if k in entry}]
    if entry.get("operator") == "NOT":
        return failing_conditions(children[0], not desired)
    if entry.get("operator") == "XOR":
        return [c for child in children for c in failing_conditions(child, child.get("matched", False))]
    found = []
    for child in children:
        found.extend(failing_conditions(child, desired))
    return found


# ---------------------------------------------------------------------------
# Ledger state
# ---------------------------------------------------------------------------

def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


_NATURAL_RE = re.compile(r"(\d+)")


def natural_key(text: str) -> tuple:
    """Case-insensitive natural sort key ("a2" before "a10")."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in _NATURAL_RE.split(text or "") if part != ""
    )


@dataclass
class _Member:
    path: str
    # In the directory listing gathered at directory start (not only seen by
    # a decision).
    listed: bool = False
    fate: str = "not_reached"
    decided_at: Optional[str] = None
    notes: list = field(default_factory=list)
    messages: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def directory(self) -> str:
        return os.path.dirname(self.path)


@dataclass
class _Action:
    source_path: str
    action: Optional[str]
    modifier: Optional[str]
    node: Optional[str]
    via: str
    result: str = "pending"
    batch: Optional[int] = None
    error: Optional[str] = None

    def to_json(self) -> dict:
        d = {
            "source": self.source_path, "action": self.action, "modifier": self.modifier,
            "node": self.node, "via": self.via, "result": self.result,
        }
        if self.batch is not None:
            d["batch"] = self.batch
        if self.error is not None:
            d["error"] = self.error
        return d


@dataclass
class _Decision:
    reached: str
    evaluated: Optional[str] = None
    substituted: bool = False
    kind: Optional[str] = None            # skipped | preferred_requested | evaluated
    evaluated_kind: Optional[str] = None
    stem_resolve: Optional[str] = None
    skip_code: Optional[str] = None
    steps: list = field(default_factory=list)
    terminal: Optional[dict] = None
    error: Optional[str] = None
    expected: Optional[str] = None        # expected preferred path when requested
    presence: dict = field(default_factory=dict)


@dataclass
class _Group:
    base_stem: Optional[str]
    members: dict = field(default_factory=dict)     # normalized path -> _Member
    decisions: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    probed: bool = False
    seed_filed: str = "not_checked"
    filed: dict = field(default_factory=dict)        # suffix -> (state, matches)


def _guarded(method):
    """Run a ledger entry point under its lock; log and swallow any failure
    so recording never changes or breaks the run."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            with self._lock:
                return method(self, *args, **kwargs)
        except Exception:
            if not self._failure_logged:
                self._failure_logged = True
                logger.exception(_(
                    "Post-mortem recording failed in {0}; the run continues, but its "
                    "post-mortem may be incomplete."
                ).format(method.__name__))
            return None
    return wrapper


# ---------------------------------------------------------------------------
# Static pipeline facts
# ---------------------------------------------------------------------------

def _generate_modifiers(node) -> list[str]:
    from Weidr.utils.constants import ClassifierActionType
    found = []
    for outcome in (node.on_match, node.on_no_match):
        if outcome is not None and outcome.action_type == ClassifierActionType.GENERATE:
            found.append(outcome.action_modifier or "")
    return found


def _walk_conditions(condition):
    yield condition
    for sub in getattr(condition, "sub_conditions", None) or []:
        yield from _walk_conditions(sub)
    for child in getattr(condition, "nodes", None) or []:
        child_condition = getattr(child, "condition", None)
        if child_condition is not None:
            yield from _walk_conditions(child_condition)


def _related_suffixes(node) -> list[str]:
    return [
        c.edit_suffix for c in _walk_conditions(node.condition)
        if getattr(c, "condition_type", None) == "related_image"
    ]


def _base_stem_checks(condition) -> list:
    """BaseStemMatch conditions among the runner's presence checks of
    *condition*, NOT-wrapped ones included."""
    from Weidr.compare import classifier_pipeline_runner as runner
    found = []
    for check in runner._presence_checks(condition):
        for c in _walk_conditions(check):
            if getattr(c, "condition_type", None) == "base_stem_match":
                found.append(c)
    return found


class _CategorySpec:
    def __init__(self, pipeline, name: str, suffix: str) -> None:
        self.name = name
        self.suffix = suffix
        if name == pipeline.seed_category:
            self.role = "seed"
        elif name == pipeline.preferred_target_category:
            self.role = "preferred"
        else:
            self.role = "plain"
        self.nodes = [n for n in pipeline.nodes if suffix in _generate_modifiers(n)]
        node_ids = {id(n) for n in self.nodes}
        self.mismatch_nodes = [
            n for n in pipeline.nodes
            if id(n) not in node_ids and _generate_modifiers(n) and suffix in _related_suffixes(n)
        ]
        # (directories or None for the configured related-image dirs, suffix filter)
        probes = {}
        for node in self.nodes + self.mismatch_nodes:
            for check in _base_stem_checks(node.condition):
                if check.search_directory:
                    resolved = pipeline.resolve_path(check.search_directory)
                    if resolved is None:
                        continue
                    dirs: Optional[tuple] = (resolved,)
                elif check.use_working_directory:
                    continue    # the working directory comes from the listing
                else:
                    dirs = None
                probes[(dirs, tuple(check.suffix_filter or ()))] = True
        self.probes = list(probes)

    def facts(self) -> dict:
        return {
            "name": self.name,
            "suffix": self.suffix,
            "role": self.role,
            "generate_nodes": [
                {"name": n.name, "enabled": bool(n.enabled),
                 "modifier_matches_related_image": all(
                     s == self.suffix for s in _related_suffixes(n)) if _related_suffixes(n) else None}
                for n in self.nodes
            ],
            "mismatched_nodes": [
                {"name": n.name, "enabled": bool(n.enabled),
                 "modifiers": _generate_modifiers(n), "related_image_suffix": self.suffix}
                for n in self.mismatch_nodes
            ],
        }


def pipeline_facts(pipeline, specs: list) -> dict:
    mapped = {spec.suffix for spec in specs}
    unmapped = sorted({
        m for n in pipeline.nodes for m in _generate_modifiers(n) if m and m not in mapped
    })
    sort_by = getattr(pipeline, "run_sort_by", None)
    return {
        "pipeline_name": pipeline.name,
        "seed_category": pipeline.seed_category or None,
        "preferred_target_category": pipeline.preferred_target_category or None,
        "run_sort_by": getattr(sort_by, "name", None) if sort_by is not None else None,
        "dedupe_stem_groups": bool(pipeline.dedupe_stem_groups),
        "move_to_working_dir": bool(pipeline.move_to_working_dir),
        "record_node_verdicts": bool(pipeline.record_node_verdicts),
        "categories": [spec.facts() for spec in specs],
        "categories_without_generate_node": [s.name for s in specs if not s.nodes and s.role != "seed"],
        "unmapped_generate_modifiers": unmapped,
    }


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------

class StemGroupLedger:
    """Records one batch run's stem groups and builds its post-mortem.

    The batch calls directory_gathered() before walking a directory and
    file_started()/file_finished() around each file; the runner reports
    through the methods below while it handles the file. Only the batch's
    worker thread is expected to call in; the lock keeps build() consistent
    if that ever changes.
    """

    def __init__(
        self,
        pipeline,
        *,
        run_id: Optional[str] = None,
        resumed_from: Optional[str] = None,
        seeded_stems: Optional[set] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._failure_logged = False
        self.pipeline = pipeline
        self.run_id = run_id
        self.resumed_from = resumed_from
        self._seeded_stems = set(seeded_stems or ())
        self._groups: dict = {}            # group key -> _Group
        self._member_group: dict = {}      # normalized path -> group key
        self._current: Optional[tuple] = None   # (group, decision)
        self._last_finished: Optional[str] = None
        self._run_level_messages: list = []
        self._unattributed_actions: list = []
        self._pending_generates: list = []
        self._pending_scrambles: list = []
        self._generate_batches = 0
        self._scramble_batches = 0
        self._not_scanned: list = []
        self._completed_earlier: list = []
        try:
            self._specs = [
                _CategorySpec(pipeline, name, suffix)
                for name, suffix in (pipeline.category_map or {}).items()
            ]
        except Exception:
            self._failure_logged = True
            logger.exception(_(
                "Post-mortem: the pipeline's categories could not be read; the post-mortem "
                "will not list them."
            ))
            self._specs = []

    # -- membership ----------------------------------------------------------

    @staticmethod
    def _base_stem(path: str) -> Optional[str]:
        # The runner's binding, so a run and its post-mortem agree on stems.
        from Weidr.compare import classifier_pipeline_runner as runner
        return runner.extract_filename_base_stem(path)

    def _group_key(self, base_stem: Optional[str], path: str) -> str:
        return base_stem if base_stem else "\0" + _norm(path)

    def _member(self, path: str, base_stem: Optional[str] = None, known_stem: bool = False):
        key = _norm(path)
        group_key = self._member_group.get(key)
        if group_key is None:
            if not known_stem:
                base_stem = self._base_stem(path)
            group_key = self._group_key(base_stem, path)
            group = self._groups.get(group_key)
            if group is None:
                group = self._groups[group_key] = _Group(base_stem=base_stem or None)
            group.members[key] = _Member(path=path)
            self._member_group[key] = group_key
        group = self._groups[group_key]
        return group, group.members[key]

    def _decision(self) -> Optional[_Decision]:
        return self._current[1] if self._current is not None else None

    # -- batch hooks -----------------------------------------------------------

    @_guarded
    def directory_gathered(self, directory: str, files) -> None:
        for path in files:
            _group, member = self._member(path)
            member.listed = True

    @_guarded
    def directory_completed_earlier(self, directory: str) -> None:
        self._completed_earlier.append(directory)

    @_guarded
    def directories_not_scanned(self, directories) -> None:
        self._not_scanned.extend(directories)

    @_guarded
    def file_started(self, path: str) -> None:
        self._current = None

    @_guarded
    def file_finished(self, path: str) -> None:
        self._current = None
        self._last_finished = path

    @_guarded
    def file_skipped_resumed(self, path: str) -> None:
        _group, member = self._member(path)
        member.fate = "processed_by_earlier_run"

    @_guarded
    def file_error(self, path: str, error: BaseException) -> None:
        text = f"{type(error).__name__}: {error}"
        decision = self._decision()
        if decision is None or _norm(decision.reached) != _norm(path):
            group, member = self._member(path)
            decision = _Decision(reached=path)
            group.decisions.append(decision)
            member.fate = "decision"
        decision.error = text

    # -- runner hooks ----------------------------------------------------------

    @_guarded
    def file_early_exit(self, path: str, reason: str, base_stem: Optional[str] = None) -> None:
        if base_stem is not None:
            group, member = self._member(path, base_stem, known_stem=True)
        else:
            group, member = self._member(path)
        if reason != "already_processed":
            member.fate = reason
            return
        decided = [d for d in group.decisions if _norm(d.reached) != _norm(path)]
        if decided:
            deciding = decided[-1].reached
            member.decided_at = deciding
            same_dir = _norm(os.path.dirname(deciding)) == _norm(member.directory)
            member.fate = "already_decided" if same_dir else "decided_in_other_directory"
        elif group.base_stem in self._seeded_stems:
            member.fate = "decided_earlier"
        else:
            member.fate = "already_decided"

    @_guarded
    def begin_decision(self, reached: str, base_stem: Optional[str], context) -> None:
        group, member = self._member(reached, base_stem, known_stem=True)
        decision = _Decision(
            reached=reached,
            evaluated=context.evaluated_path,
            substituted=bool(context.substituted),
        )
        group.decisions.append(decision)
        member.fate = "decision"
        if context.substituted:
            # The preferred file is a member too (same base stem by name).
            _g, preferred = self._member(context.preferred_path, base_stem, known_stem=True)
            if _norm(context.preferred_path) != _norm(reached):
                preferred.notes.append({"evaluated_for": reached})
        if not group.probed:
            group.probed = True
            self._probe(group)
        self._current = (group, decision)

    @_guarded
    def decision_skipped(self, skip_code: Optional[str]) -> None:
        decision = self._decision()
        if decision is not None:
            decision.kind = "skipped"
            decision.skip_code = skip_code or "unknown"

    @_guarded
    def decision_stem_resolved(self, case: Optional[str], evaluate: Optional[bool]) -> None:
        """*evaluate* False: the case skips the group; None: informational."""
        decision = self._decision()
        if decision is None:
            return
        decision.stem_resolve = case
        if evaluate is False:
            decision.kind = "skipped"
            decision.skip_code = _MALFORMED_SKIP_CODES.get(case, "stem_group_invalid")

    @_guarded
    def decision_evaluating(self, evaluated_kind: str, case: Optional[str]) -> None:
        decision = self._decision()
        if decision is not None:
            decision.kind = "evaluated"
            decision.evaluated_kind = evaluated_kind
            if case is not None:
                decision.stem_resolve = case

    @_guarded
    def decision_preferred_requested(self, expected: str) -> None:
        decision = self._decision()
        if decision is not None:
            decision.kind = "preferred_requested"
            decision.expected = expected

    @_guarded
    def presence_checked(self, suffix: str, source: str, unfilled: bool, checks) -> None:
        decision = self._decision()
        if decision is not None:
            decision.presence[suffix] = {
                "source": source, "unfilled": bool(unfilled), "nodes": checks or [],
            }

    @_guarded
    def node_step(self, node: str, step: str, *, score=None, outcome=None,
                  error: Optional[str] = None, condition: Optional[dict] = None) -> None:
        decision = self._decision()
        if decision is None:
            return
        entry: dict = {"node": node, "step": step}
        if score is not None:
            entry["score"] = _json_safe(score)
        if outcome is not None:
            entry["outcome"] = outcome.outcome_type.value
            if outcome.target_node:
                entry["goto"] = outcome.target_node
        if error is not None:
            entry["error"] = error
        if condition is not None:
            entry["condition"] = condition
        decision.steps.append(entry)

    @_guarded
    def decision_terminal(self, node: Optional[str], outcome: str,
                          exhausted: Optional[str] = None) -> None:
        decision = self._decision()
        if decision is not None:
            decision.terminal = {"node": node, "outcome": outcome}
            if exhausted is not None:
                decision.terminal["exhausted"] = exhausted

    @_guarded
    def action_started(self, via: str, node: Optional[str], action_type,
                       modifier: Optional[str], path: str) -> Optional[_Action]:
        record = _Action(
            source_path=path,
            action=getattr(action_type, "value", None),
            modifier=modifier or None,
            node=node,
            via=via,
        )
        if self._current is not None:
            self._current[0].actions.append(record)
        else:
            self._unattributed_actions.append(record)
        return record

    @_guarded
    def action_finished(self, record: _Action, result: str) -> None:
        if record.result == "pending":
            record.result = result

    # -- generate / scramble batches -------------------------------------------

    def _queued(self, action: str, path: str, modifier: Optional[str], pending: list) -> None:
        modifier = modifier or None
        record = None
        if self._current is not None:
            record = next((
                a for a in reversed(self._current[0].actions)
                if a.action == action and a.result == "pending"
                and a.modifier == modifier and _norm(a.source_path) == _norm(path)
            ), None)
        if record is None:
            # Carried over from the run this one resumes, or not dispatched by
            # the runner at all.
            record = _Action(source_path=path, action=action, modifier=modifier,
                             node=None, via="carried")
            group_key = self._member_group.get(_norm(path))
            if group_key is None:
                base_stem = self._base_stem(path)
                group_key = self._group_key(base_stem, path)
                if group_key not in self._groups:
                    self._groups[group_key] = _Group(base_stem=base_stem or None)
            self._groups[group_key].actions.append(record)
        record.result = "queued"
        pending.append(record)

    @_guarded
    def generate_queued(self, path: str, edit_suffix: Optional[str] = None) -> None:
        self._queued("GENERATE", path, edit_suffix, self._pending_generates)

    @_guarded
    def generates_flushed(self, ok: bool, error: Optional[str] = None) -> None:
        if not self._pending_generates:
            return
        self._generate_batches += 1
        for record in self._pending_generates:
            record.result = "batch_sent" if ok else "batch_failed"
            record.batch = self._generate_batches
            if not ok:
                record.error = error
        self._pending_generates.clear()

    @_guarded
    def scramble_queued(self, path: str, modifier: Optional[str] = None) -> None:
        self._queued("SCRAMBLE", path, modifier, self._pending_scrambles)

    @_guarded
    def scrambles_flushed(self, failures: Optional[dict] = None) -> None:
        if not self._pending_scrambles:
            return
        self._scramble_batches += 1
        failures = {_norm(p): e for p, e in (failures or {}).items()}
        for record in self._pending_scrambles:
            error = failures.get(_norm(record.source_path))
            record.result = "batch_failed" if error is not None else "batch_sent"
            record.batch = self._scramble_batches
            if error is not None:
                record.error = error
        self._pending_scrambles.clear()

    # -- messages ----------------------------------------------------------------

    @_guarded
    def message_added(self, index: int, image_path: str) -> None:
        if not image_path:
            self._run_level_messages.append(index)
            return
        key = _norm(image_path)
        group_key = self._member_group.get(key)
        if group_key is not None:
            group = self._groups[group_key]
            group.messages.append(index)
            group.members[key].messages.append(index)
            return
        group = self._groups.get(self._group_key(self._base_stem(image_path), image_path))
        if group is not None:
            group.messages.append(index)
        else:
            self._run_level_messages.append(index)

    # -- probes --------------------------------------------------------------------

    def _probe(self, group: _Group) -> None:
        """What the group already has outside its working directory, looked up
        before this decision dispatches anything."""
        from Weidr.compare import classifier_pipeline_runner as runner
        base_stem = group.base_stem
        if not base_stem:
            return
        target_dirs = list(config.directories_to_search_for_related_images or [])
        if target_dirs and runner._can_generate(self.pipeline):
            group.seed_filed = "yes" if runner._seed_exists_in_dirs(base_stem, target_dirs) else "no"
        for spec in self._specs:
            if not spec.probes:
                group.filed[spec.suffix] = ("no_probe", [])
                continue
            matches: list = []
            for dirs, suffix_filter in spec.probes:
                search = list(dirs) if dirs is not None else target_dirs
                if not search:
                    continue
                found = runner.find_files_by_base_stem(search, base_stem, use_cache=True)
                if suffix_filter:
                    found = [f for f in found
                             if runner._matches_any_valid_suffix(_stem(f), list(suffix_filter))]
                matches.extend(found)
            group.filed[spec.suffix] = ("yes" if matches else "no", matches)

    # -- build -------------------------------------------------------------------------

    def build(self, *, status: str, presented: bool) -> Optional[dict]:
        """The post-mortem block for the run dump, or None if building failed."""
        try:
            with self._lock:
                return self._build(status, presented)
        except Exception:
            logger.exception(_("The pipeline run's post-mortem could not be built."))
            return None

    def _build(self, status: str, presented: bool) -> dict:
        records = [self._group_record(group) for group in self._groups.values()]
        self._flag_case_collisions(records)

        # Two levels: the outcome (what the run did), then the categories'
        # before-state under it.
        tops: dict = {}
        for record in records:
            tops.setdefault(record["_top"], {}).setdefault(record["_states"], []).append(record)

        def top_order(item):
            key, subs = item
            disposition, detail = key[0], key[1] or ""
            skip_index = SKIP_CODE_ORDER.index(detail) if (
                disposition == "skipped" and detail in SKIP_CODE_ORDER) else len(SKIP_CODE_ORDER)
            count = sum(len(groups) for groups in subs.values())
            return (DISPOSITION_ORDER.index(disposition) if disposition in DISPOSITION_ORDER
                    else len(DISPOSITION_ORDER), skip_index, -count, repr(key))

        def group_order(record):
            return (record["base_stem"] is None, natural_key(record["base_stem"] or ""),
                    natural_key(record["members"][0][0] if record["members"] else ""))

        bucket_list = []
        flag_totals: dict = {}
        total_files = 0
        for number, (top_key, subs) in enumerate(sorted(tops.items(), key=top_order), 1):
            disposition, detail, seed, actions = top_key
            flag_counts: dict = {}
            fate_counts: dict = {}
            state_buckets = []
            ordered = sorted(subs.items(), key=lambda kv: (-len(kv[1]), repr(kv[0])))
            for sub_number, (states, groups) in enumerate(ordered, 1):
                groups.sort(key=group_order)
                sub_flags: dict = {}
                file_count = 0
                for record in groups:
                    file_count += record.pop("_file_count")
                    for flag in record.get("flags", ()):
                        sub_flags[flag] = sub_flags.get(flag, 0) + 1
                    for name, fate in record.pop("_fates").items():
                        counts = fate_counts.setdefault(name, {})
                        counts[fate] = counts.get(fate, 0) + 1
                    del record["_top"], record["_states"]
                for flag, n in sub_flags.items():
                    flag_counts[flag] = flag_counts.get(flag, 0) + n
                state_buckets.append({
                    "number": f"{number}.{sub_number}",
                    "categories": dict(states),
                    "group_count": len(groups),
                    "file_count": file_count,
                    "flag_counts": sub_flags,
                    "groups": groups,
                })
            for flag, n in flag_counts.items():
                flag_totals[flag] = flag_totals.get(flag, 0) + n
            bucket_file_count = sum(b["file_count"] for b in state_buckets)
            total_files += bucket_file_count
            bucket_list.append({
                "number": number,
                "key": {
                    "disposition": disposition,
                    "detail": detail,
                    "seed": seed,
                    "actions": list(actions),
                },
                "group_count": sum(b["group_count"] for b in state_buckets),
                "file_count": bucket_file_count,
                "flag_counts": flag_counts,
                "fate_counts": fate_counts,
                "state_buckets": state_buckets,
            })

        return {
            "version": POST_MORTEM_VERSION,
            "status": status,
            "presented": bool(presented),
            "pipeline": pipeline_facts(self.pipeline, self._specs),
            "run": {
                "run_id": self.run_id,
                "resumed_from": self.resumed_from,
                "stopped_after": self._last_finished if status != "completed" else None,
                "directories_not_scanned": list(self._not_scanned),
                "directories_completed_earlier": list(self._completed_earlier),
                "messages": list(self._run_level_messages),
                "unattributed_actions": [a.to_json() for a in self._unattributed_actions],
            },
            "totals": {
                "groups": len(records),
                "files": total_files,
                "buckets": len(bucket_list),
                "state_buckets": sum(len(b["state_buckets"]) for b in bucket_list),
            },
            "flag_totals": flag_totals,
            "buckets": bucket_list,
        }

    # -- one group -----------------------------------------------------------------------

    def _classify(self, group: _Group, member: _Member) -> tuple:
        """(role, category name) of *member* in *group*."""
        from Weidr.files.related_image import _stem_matches_any_suffix, stem_has_separated_suffix
        stem = _stem(member.path)
        base = group.base_stem
        if not base:
            return "no_base_stem", None
        if stem.lower() == base.lower():
            return "seed", None
        preferred = self.pipeline.preferred_target_suffix()
        # The preferred-file lookup's own rule (build_pipeline_context).
        if preferred and stem_has_separated_suffix(stem, base, preferred):
            spec = next((s for s in self._specs if s.suffix == preferred), None)
            return "preferred", spec.name if spec is not None else None
        matching = [s for s in self._specs if _stem_matches_any_suffix(stem, [s.suffix])]
        if matching:
            best = max(matching, key=lambda s: len(s.suffix))
            return "derivative", best.name
        return "unclassified", None

    def _group_record(self, group: _Group) -> dict:
        """One group's record. Fields equal to the bucket key, empty or at
        their default are left out; files are named without their directory,
        which the group states once."""
        from Weidr.compare import classifier_pipeline_runner as runner
        members = sorted(group.members.values(),
                         key=lambda m: (natural_key(m.name), natural_key(m.directory)))
        roles = {id(m): self._classify(group, m) for m in members}
        seeds = [m for m in members if roles[id(m)][0] == "seed"]
        unclassified = [m for m in members if roles[id(m)][0] == "unclassified"]
        directories = sorted({m.directory for m in members}, key=natural_key)
        decisions = group.decisions
        flags: list = []

        suspected: list = []
        if group.base_stem and not seeds:
            for m in unclassified:
                try:
                    related, _found = runner.get_related_image_path(m.path, check_extra_directories=None)
                except Exception:
                    related = None
                if related is None:
                    suspected.append(m.path)

        type2 = None
        for d in decisions:
            if d.stem_resolve in ("type2", "malformed_a", "malformed_b"):
                type2 = {"type2": "found", "malformed_b": "metadata_no_file",
                         "malformed_a": "no_metadata"}[d.stem_resolve]
                break
        seed_filed = group.seed_filed
        for d in decisions:
            if d.stem_resolve == "type1_seed":
                seed_filed = "yes"
            elif d.stem_resolve == "malformed_c":
                seed_filed = "no"

        disposition, detail = self._disposition(group, members)
        actions = group.actions

        categories: dict = {}
        states: list = []
        fates: dict = {}
        cut_short = False
        for spec in self._specs:
            state, fate, entry = self._category_record(
                group, spec, members, roles, seeds, disposition, actions)
            states.append((spec.name, state))
            fates[spec.name] = fate
            if entry.pop("_requested_present", False):
                flags.append("requested_but_present")
            if fate == "requested_n":
                flags.append("requested_twice")
            if entry.pop("_cut_short", False):
                cut_short = True
            if state == "variant_only":
                flags.append("preferred_variant_only")
            if entry:
                categories[spec.name] = entry
        if cut_short:
            flags.append("cut_short_by_terminal")
        if self.pipeline.dedupe_stem_groups and len(decisions) > 1:
            flags.append("several_decisions")
        if len(seeds) > 1:
            flags.append("several_seeds")
        if suspected or (group.base_stem and not seeds and len(unclassified) > 1):
            flags.append("suspected_seeds")
        if len(directories) > 1:
            flags.append("spans_directories")
        if any(d.error is not None for d in decisions):
            flags.append("error")
        if self._listing_mismatch(group, members, roles):
            flags.append("listing_mismatch")
        flags = list(dict.fromkeys(flags))

        directory_index = {d: n for n, d in enumerate(directories)}
        member_rows = []
        for m in members:
            role, category = roles[id(m)]
            if m.path in suspected:
                role = "suspected_seed"
            member_rows.append(self._member_record(
                group, m, role, category, actions,
                directory_index if len(directories) > 1 else None))
        for d in decisions:
            if d.expected:
                member_rows.append([os.path.basename(d.expected), "expected_preferred",
                                    "requested_from_seed"])
        member_rows.sort(key=lambda r: natural_key(r[0]))

        key_actions = tuple(sorted({
            f"{a.action} {a.modifier}" if a.modifier else str(a.action)
            for a in actions if a.action is not None
        }))
        seed_key = "{0}/{1}".format(">1" if len(seeds) > 1 else str(len(seeds)), seed_filed)

        record: dict = {
            "_top": (disposition, detail, seed_key, key_actions),
            "_states": tuple(states),
            "_fates": fates,
            "_file_count": len(members),
            "base_stem": group.base_stem,
        }
        if len(directories) == 1:
            record["directory"] = directories[0]
        elif directories:
            record["directories"] = directories
        if flags:
            record["flags"] = flags
        seed: dict = {}
        if len(seeds) > 1:
            seed["files"] = [m.name for m in seeds]
        if type2 is not None:
            seed["type2_source"] = type2
        if suspected:
            seed["suspected"] = [os.path.basename(p) for p in suspected]
        if seed:
            record["seed"] = seed
        if categories:
            record["categories"] = categories
        several = len(decisions) > 1
        if decisions:
            record["decisions"] = [_decision_json(d, several) for d in decisions]
        if actions:
            record["actions"] = [_action_json(a) for a in actions]
        if group.messages:
            record["messages"] = list(group.messages)
        record["members"] = member_rows
        if disposition == "decided_earlier" and self.resumed_from:
            record["decided_by_run"] = self.resumed_from
        return record

    def _disposition(self, group: _Group, members: list) -> tuple:
        decisions = group.decisions
        if any(d.error is not None for d in decisions):
            return "error", None
        if decisions:
            first = decisions[0]
            if first.kind == "skipped":
                return "skipped", first.skip_code
            if first.kind == "evaluated":
                kinds = sorted({d.evaluated_kind for d in decisions if d.kind == "evaluated"})
                terminals = sorted({_terminal_text(d.terminal) for d in decisions if d.kind == "evaluated"})
                return "evaluated", " · ".join(["/".join(kinds), "/".join(terminals)])
            # A decision whose handling was never recorded.
            return first.kind or "unknown", None
        fates = [m.fate for m in members]
        if fates and all(f == "pipeline_inactive" for f in fates):
            return "pipeline_inactive", None
        if (any(f in ("processed_by_earlier_run", "decided_earlier") for f in fates)
                or (group.base_stem is not None and group.base_stem in self._seeded_stems)):
            return "decided_earlier", None
        if "media_type" in fates and "not_reached" not in fates:
            return "not_evaluated_media_type", None
        return "not_reached", None

    def _category_record(self, group, spec, members, roles, seeds, disposition, actions) -> tuple:
        """(state, fate, entry) of one category in *group*. The entry holds
        only what the bucket key and fate counts don't: present files, filed
        matches, and the fate with its detail unless the group was skipped."""
        in_wd = [m for m in members if roles[id(m)][1] == spec.name]
        filed, filed_matches = group.filed.get(spec.suffix, ("not_checked", []))
        if spec.role == "seed":
            state = "seed" if seeds else "no_seed"
        elif spec.role == "preferred":
            exact = [m for m in in_wd if roles[id(m)][0] == "preferred"]
            if not exact:
                # A file the suffix matching elsewhere counts for this
                # category (truncated suffix, variant number, more than
                # separators between base stem and suffix), though not one
                # the preferred-file lookup accepts.
                state = "variant_only" if in_wd else "absent"
            elif len(exact) > 1:
                state = "several"
            elif not self.pipeline.media_type_allowed(exact[0].path):
                state = "media_type_not_allowed"
            else:
                state = "present"
        elif filed == "not_checked":
            state = ("wd_many" if len(in_wd) > 1 else "wd") if in_wd else "unknown"
        else:
            has_filed = filed == "yes"
            if not in_wd:
                state = "filed" if has_filed else "absent"
            elif has_filed:
                state = "wd_filed"
            else:
                state = "wd_many" if len(in_wd) > 1 else "wd"

        fate, detail = self._fate(group, spec, state, disposition, actions)
        entry: dict = {}
        if in_wd:
            entry["wd"] = [m.name for m in in_wd]
        if filed_matches:
            entry["filed"] = [os.path.basename(p) for p in filed_matches[:MAX_FILED_MATCHES]]
            if len(filed_matches) > MAX_FILED_MATCHES:
                entry["filed_count"] = len(filed_matches)
        if fate != "group_skipped":
            entry["fate"] = fate
            detail = dict(detail)
            if "from" in detail:
                detail["from"] = [os.path.basename(p) for p in detail["from"]]
            cut_short = detail.pop("cut_short", False)
            if detail:
                entry["why"] = detail
            if cut_short:
                entry["_cut_short"] = True
        if fate in ("requested", "requested_n") and state not in _ABSENT_STATES:
            entry["_requested_present"] = True
        return state, fate, entry

    def _fate(self, group, spec, state, disposition, actions) -> tuple:
        requests = [a for a in actions
                    if a.action == "GENERATE" and a.modifier == spec.suffix and a.result != "none"]
        if requests:
            return ("requested" if len(requests) == 1 else "requested_n"), {
                "from": [a.source_path for a in requests],
                "nodes": sorted({a.node for a in requests if a.node}),
                "results": [a.result for a in requests],
            }
        if disposition not in ("evaluated", "preferred_requested"):
            return "group_skipped", {"disposition": disposition}
        if spec.role == "seed":
            return "seed", {}
        if spec.role == "preferred" and any(d.evaluated_kind == "preferred" for d in group.decisions):
            return "preferred_source", {}
        reason, detail = self._why_not(group, spec, disposition)
        if state not in _ABSENT_STATES:
            return "present_no_action", {"reason": reason, **detail}
        return reason, detail

    def _why_not(self, group, spec, disposition) -> tuple:
        if not spec.nodes:
            if spec.mismatch_nodes:
                return "no_node_modifier_mismatch", {"nodes": [
                    {"name": n.name, "modifiers": _generate_modifiers(n)} for n in spec.mismatch_nodes]}
            return "no_node", {}
        enabled = [n for n in spec.nodes if n.enabled]
        if not enabled:
            return "node_disabled", {"nodes": [n.name for n in spec.nodes]}

        if disposition == "preferred_requested":
            if spec.suffix == self._seed_suffix():
                return "excluded", {}
            decision = next(d for d in group.decisions if d.kind == "preferred_requested")
            presence = decision.presence.get(spec.suffix)
            if presence is None:
                return "not_reached", {}
            if any("error" in n for n in presence["nodes"]):
                return "presence_check_error", {"checks": presence["nodes"]}
            if not presence["unfilled"]:
                return "judged_filled", {"checks": presence["nodes"]}
            return "not_reached", {}

        decision = next((d for d in group.decisions if d.kind == "evaluated"), None)
        if decision is None:
            return "not_reached", {}
        node_order = [n.name for n in self.pipeline.nodes]
        steps = {s["node"]: s for s in decision.steps}
        found = []
        for node in enabled:
            step = steps.get(node.name)
            if step is None:
                found.append(("not_reached", self._not_reached_detail(decision, node.name, node_order)))
            elif step["step"] == "guard_seed":
                found.append(("seed_guard", {"node": node.name}))
            elif step["step"] == "guard_preferred":
                found.append(("preferred_guard", {"node": node.name}))
            elif step["step"] == "error":
                found.append(("node_error", {"node": node.name, "error": step.get("error")}))
            elif step["step"] == "no_match":
                found.append(("no_match", {
                    "node": node.name,
                    "failing": failing_conditions(step.get("condition")),
                }))
            else:
                found.append(("matched_no_request", {"node": node.name}))
        priority = ("matched_no_request", "no_match", "node_error", "seed_guard",
                    "preferred_guard", "not_reached")
        found.sort(key=lambda f: priority.index(f[0]))
        return found[0]

    @staticmethod
    def _not_reached_detail(decision, node_name: str, node_order: list) -> dict:
        index = node_order.index(node_name)
        prior = [s for s in decision.steps
                 if s["node"] in node_order and node_order.index(s["node"]) < index]
        if prior:
            last = prior[-1]
            target = last.get("goto")
            if (last.get("outcome") == "GOTO" and target in node_order
                    and node_order.index(target) > index):
                return {"goto_from": last["node"], "goto_target": target}
        terminal = decision.terminal or {}
        detail = {"terminal_node": terminal.get("node"), "terminal_outcome": terminal.get("outcome")}
        if terminal.get("outcome") in ("REJECT", "ACCEPT", "EXECUTE"):
            detail["cut_short"] = True
        return detail

    def _seed_suffix(self) -> str:
        seed = self.pipeline.seed_category
        return (self.pipeline.category_map or {}).get(seed, "") if seed else ""

    def _listing_mismatch(self, group: _Group, members: list, roles: dict) -> bool:
        """Whether a decision saw a preferred file the listing lacks, or
        missed one the listing has in the reached file's directory."""
        listed = {_norm(m.path) for m in members if m.listed}
        preferred_missing_codes = {
            "no_seed_for_preferred", "seed_media_type", "seed_not_filed",
            "no_generate_node_for_preferred", "preferred_already_filled",
        }
        for d in group.decisions:
            if d.substituted and d.evaluated and _norm(d.evaluated) not in listed:
                return True
            if d.kind == "preferred_requested" or d.skip_code in preferred_missing_codes:
                reached_dir = _norm(os.path.dirname(d.reached))
                if any(roles[id(m)][0] == "preferred" and _norm(m.directory) == reached_dir
                       for m in members):
                    return True
        return False

    def _member_record(self, group, member: _Member, role: str, category, actions,
                       directory_index: Optional[dict]) -> list:
        """[name, role, fate], plus a dict of extras when there are any: the
        directory's index into the group's directories (when it has several),
        the deciding file when it is in another directory, notes, the indexes
        of actions sourced from this file and of its messages."""
        fate = member.fate
        if fate == "decision":
            decision = next((d for d in group.decisions
                             if _norm(d.reached) == _norm(member.path)), None)
            if decision is None:
                fate = "not_reached"
            elif decision.error is not None:
                fate = "error"
            elif decision.kind == "skipped":
                fate = "skipped_group"
            elif decision.kind == "preferred_requested":
                fate = "requested_preferred"
            elif decision.substituted and _norm(decision.evaluated) != _norm(member.path):
                fate = "evaluated_preferred_in_place"
            else:
                fate = "evaluated"
        row: list = [member.name, f"{role}:{category}" if category else role, fate]
        extras: dict = {}
        if directory_index is not None:
            extras["dir"] = directory_index[member.directory]
        if member.decided_at and fate == "decided_in_other_directory":
            extras["decided_at"] = member.decided_at
        if member.notes:
            extras["notes"] = [
                {k: os.path.basename(v) for k, v in note.items()} for note in member.notes]
        sourced = [i for i, a in enumerate(actions) if _norm(a.source_path) == _norm(member.path)]
        if sourced:
            extras["actions"] = sourced
        if member.messages:
            extras["messages"] = member.messages
        if extras:
            row.append(extras)
        return row

    @staticmethod
    def _flag_case_collisions(records: list) -> None:
        by_lower: dict = {}
        for record in records:
            if record["base_stem"]:
                by_lower.setdefault(record["base_stem"].lower(), []).append(record)
        for same in by_lower.values():
            if len({r["base_stem"] for r in same}) > 1:
                for record in same:
                    record.setdefault("flags", []).append("case_collision")


def _decision_json(decision: _Decision, several: bool) -> dict:
    """A decision with files by name. Its kind and skip code are the bucket
    key's unless the group has *several* decisions."""
    d: dict = {"reached": os.path.basename(decision.reached)}
    if decision.evaluated and _norm(decision.evaluated) != _norm(decision.reached):
        d["evaluated"] = os.path.basename(decision.evaluated)
    if several or decision.error is not None:
        d["kind"] = "error" if decision.error is not None else decision.kind
        for key in ("evaluated_kind", "skip_code"):
            if getattr(decision, key) is not None:
                d[key] = getattr(decision, key)
    if decision.stem_resolve is not None:
        d["stem_resolve"] = decision.stem_resolve
    for key in ("terminal", "error"):
        if getattr(decision, key) is not None:
            d[key] = getattr(decision, key)
    if decision.expected is not None:
        d["expected"] = os.path.basename(decision.expected)
    if decision.steps:
        d["node_trail"] = decision.steps
    if decision.presence:
        d["presence_checks"] = {
            suffix: {**check, "source": os.path.basename(check["source"])}
            for suffix, check in decision.presence.items()
        }
    return d


def _action_json(action: _Action) -> dict:
    d = action.to_json()
    d["source"] = os.path.basename(action.source_path)
    return {k: v for k, v in d.items() if v is not None}


def _terminal_text(terminal: Optional[dict]) -> str:
    if not terminal:
        return "unfinished"
    if terminal.get("outcome") == "exhausted":
        return "exhausted:" + str(terminal.get("exhausted"))
    return f"{terminal.get('outcome')}@{terminal.get('node')}"


# ---------------------------------------------------------------------------
# Summaries and log rendering
# ---------------------------------------------------------------------------

def status_summary(post_mortem: Optional[dict], dump_path: Optional[str]) -> Optional[dict]:
    """The outcome buckets without their groups, for a run's status (MCP)."""
    if not post_mortem:
        return None
    return {
        "dump_path": dump_path,
        "status": post_mortem.get("status"),
        "presented": post_mortem.get("presented"),
        "totals": post_mortem.get("totals"),
        "flag_totals": post_mortem.get("flag_totals"),
        "buckets": [
            {**{k: b[k] for k in ("number", "key", "group_count", "file_count", "flag_counts")},
             "state_bucket_count": len(b["state_buckets"])}
            for b in post_mortem.get("buckets", [])
        ],
    }


def iter_groups(post_mortem: dict):
    """(bucket, state bucket, group) for every group, in report order."""
    for bucket in post_mortem.get("buckets", []):
        for state_bucket in bucket["state_buckets"]:
            for group in state_bucket["groups"]:
                yield bucket, state_bucket, group


def _status_label(code: str) -> str:
    return {
        "completed": _("run complete"),
        "cancelled": _("run stopped"),
        "interrupted": _("run interrupted"),
    }.get(code, code)


def _disposition_label(code: str) -> str:
    return {
        "error": _("Error during evaluation"),
        "skipped": _("Skipped before evaluation"),
        "not_evaluated_media_type": _("Not evaluated (media type)"),
        "preferred_requested": _("Preferred file missing, requested from seed"),
        "evaluated": _("Evaluated"),
        "decided_earlier": _("Decided by the earlier run"),
        "not_reached": _("Not reached"),
        "pipeline_inactive": _("Pipeline did not evaluate"),
    }.get(code, code)


def skip_label(code: str) -> str:
    """Why a run skips a stem group: *code* is a skip code, or a case label of
    _resolve_stem_group."""
    return _skip_label(_MALFORMED_SKIP_CODES.get(code, code))


def _skip_label(code: Optional[str]) -> str:
    return {
        "no_base_stem": _("no base stem"),
        "preferred_media_type": _("preferred file of a media type the pipeline doesn't apply to"),
        "no_seed_for_preferred": _("preferred file missing, no seed in the working directory"),
        "seed_media_type": _("preferred file missing, seed of a disallowed media type"),
        "seed_not_filed": _("preferred file missing, seed not filed"),
        "no_generate_node_for_preferred": _("preferred file missing, no enabled GENERATE node for it"),
        "preferred_already_filled": _("preferred file missing, preferred category already filled"),
        "malformed_a_no_metadata": _("no seed and no related-image metadata"),
        "malformed_b_source_not_filed": _("related-image source not found in the target directories"),
        "malformed_c_seed_not_filed": _("seed not filed in any related-image directory"),
        "stem_group_invalid": _("stem group not valid"),
    }.get(code or "", code or "")


def _state_label(code: str) -> str:
    return {
        "absent": _("absent"),
        "wd": _("in working dir"),
        "wd_many": _("several in working dir"),
        "filed": _("filed"),
        "wd_filed": _("in working dir + filed"),
        "unknown": _("unknown"),
        "seed": _("seed"),
        "no_seed": _("no seed"),
        "present": _("present"),
        "several": _("several"),
        "media_type_not_allowed": _("media type not allowed"),
        "variant_only": _("present, but not under the expected name"),
    }.get(code, code)


def _flag_label(code: str) -> str:
    return {
        "requested_but_present": _("requested although present"),
        "requested_twice": _("requested twice"),
        "several_decisions": _("several decisions"),
        "several_seeds": _("several seeds"),
        "suspected_seeds": _("suspected seeds"),
        "spans_directories": _("spans directories"),
        "error": _("error"),
        "listing_mismatch": _("listing mismatch"),
        "case_collision": _("base stem case collision"),
        "cut_short_by_terminal": _("cut short by an earlier node"),
        "preferred_variant_only": _("preferred file not under the expected name"),
    }.get(code, code)


def _seed_label(seed_key: str) -> str:
    count, _sep, filed = seed_key.partition("/")
    filed_text = {"yes": _("filed"), "no": _("not filed"), "not_checked": _("filing not checked")}.get(
        filed, filed)
    if count == "0":
        return _("no seed")
    if count == ">1":
        return _("several seeds, {0}").format(filed_text)
    return _("seed, {0}").format(filed_text)


def _flags_text(flags: dict) -> str:
    if not flags:
        return ""
    return "[" + ", ".join(
        f"{_flag_label(k)} {v}" for k, v in sorted(flags.items(), key=lambda kv: (-kv[1], kv[0]))
    ) + "]"


def bucket_label(bucket: dict) -> str:
    """The outcome of a top-level bucket: what was done, seed, actions."""
    key = bucket["key"]
    parts = [_disposition_label(key["disposition"])]
    if key["disposition"] == "skipped":
        parts[0] += ": " + _skip_label(key["detail"])
    elif key["detail"]:
        parts[0] += " (" + key["detail"] + ")"
    parts.append(_seed_label(key["seed"]))
    parts.append(_("actions: {0}").format(", ".join(key["actions"])) if key["actions"]
                 else _("no actions"))
    return " · ".join(parts)


def state_bucket_label(state_bucket: dict) -> str:
    """The categories a state bucket's groups had before the run."""
    present = [f"{name} {_state_label(state)}" for name, state in state_bucket["categories"].items()
               if state not in _ABSENT_STATES and state != "seed"]
    return ", ".join(present) if present else _("no category present")


def render_log_text(post_mortem: dict, dump_path: Optional[str], detailed: bool = False) -> str:
    """The post-mortem overview for the log: pipeline facts and one line per
    outcome bucket. *detailed* (config.debug2) adds per bucket its fate
    counts, largest state buckets and first groups."""
    pipeline = post_mortem["pipeline"]
    totals = post_mortem["totals"]
    lines = [
        _("Post-mortem — {0} — {1}").format(pipeline["pipeline_name"],
                                            _status_label(post_mortem["status"])),
        _("{0} stem groups · {1} files · {2} outcome buckets · {3} before-state buckets").format(
            totals["groups"], totals["files"], totals["buckets"], totals.get("state_buckets", 0)),
    ]
    if post_mortem["flag_totals"]:
        lines.append(_("Flagged groups: {0}").format(_flags_text(post_mortem["flag_totals"])))
    run = post_mortem["run"]
    if run.get("stopped_after"):
        lines.append(_("Stopped after: {0}").format(run["stopped_after"]))
    if run.get("directories_not_scanned"):
        lines.append(_("Directories not scanned: {0}").format(
            "; ".join(run["directories_not_scanned"])))
    if run.get("directories_completed_earlier"):
        lines.append(_("Directories completed by run {0}: {1}").format(
            run.get("resumed_from"), "; ".join(run["directories_completed_earlier"])))

    lines.append("")
    lines.append(_("Pipeline facts"))
    lines.append("  " + _("Seed category: {0} · preferred category: {1}").format(
        pipeline["seed_category"] or "—", pipeline["preferred_target_category"] or "—"))
    for category in pipeline["categories"]:
        nodes = [
            (_("{0} (enabled)") if n["enabled"] else _("{0} (disabled)")).format(n["name"])
            for n in category["generate_nodes"]
        ]
        nodes += [
            _("{0} checks {1} but generates {2}").format(
                n["name"], n["related_image_suffix"], ", ".join(m for m in n["modifiers"] if m))
            for n in category["mismatched_nodes"]
        ]
        if not nodes:
            nodes = [_("no GENERATE node")]
        lines.append(f"  {category['name']} {category['suffix']}  " + "; ".join(nodes))
    if pipeline["unmapped_generate_modifiers"]:
        lines.append("  " + _("GENERATE modifiers outside the category map: {0}").format(
            ", ".join(pipeline["unmapped_generate_modifiers"])))

    lines.append("")
    lines.append(_("Buckets"))
    for bucket in post_mortem["buckets"]:
        line = "  #{0}  {1} · {2}".format(
            bucket["number"], bucket_label(bucket),
            _("{0} groups, {1} files, {2} before-states").format(
                bucket["group_count"], bucket["file_count"], len(bucket["state_buckets"])))
        flags = _flags_text(bucket["flag_counts"])
        lines.append(line + ("  " + flags if flags else ""))

    if detailed:
        for bucket in post_mortem["buckets"]:
            lines.extend(_bucket_detail_lines(bucket, dump_path))

    lines.append("")
    if dump_path:
        lines.append(_("Full post-mortem: the post_mortem block in {0}").format(dump_path))
    else:
        lines.append(_("The run data could not be written, so the full post-mortem was not saved."))
    return "\n".join(lines)


def _bucket_detail_lines(bucket: dict, dump_path: Optional[str]) -> list[str]:
    lines = [
        "",
        "══ #{0} · {1} ══".format(
            bucket["number"],
            _("{0} groups, {1} files").format(bucket["group_count"], bucket["file_count"])),
        bucket_label(bucket),
    ]
    for name, counts in bucket["fate_counts"].items():
        lines.append("  " + _("{0}: {1}").format(
            name, ", ".join(f"{fate} {n}" for fate, n in sorted(counts.items(), key=lambda kv: -kv[1]))))
    state_buckets = bucket["state_buckets"]
    for state_bucket in state_buckets[:DETAIL_GROUPS_PER_BUCKET]:
        lines.append("  #{0}  {1} · {2}".format(
            state_bucket["number"], state_bucket_label(state_bucket),
            _("{0} groups").format(state_bucket["group_count"])))
    if len(state_buckets) > DETAIL_GROUPS_PER_BUCKET:
        lines.append("  " + _("… {0} more before-states").format(
            len(state_buckets) - DETAIL_GROUPS_PER_BUCKET))
    shown = 0
    for state_bucket in state_buckets:
        for group in state_bucket["groups"]:
            if shown >= DETAIL_GROUPS_PER_BUCKET:
                break
            shown += 1
            flags = ", ".join(_flag_label(f) for f in group.get("flags", ()))
            lines.append("  ▸ {0} (#{1}){2}".format(
                group["base_stem"] if group["base_stem"] is not None else _("(no base stem)"),
                state_bucket["number"], f"  [{flags}]" if flags else ""))
            for member in group["members"]:
                lines.append(f"      {member[0]}  {member[1]} · {member[2]}")
    remaining = bucket["group_count"] - shown
    if remaining > 0:
        lines.append("  " + _("… {0} more groups, see the post_mortem block in {1}").format(
            remaining, dump_path or _("(run data not written)")))
    return lines
