from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Optional

from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

logger = logging.getLogger(__name__)


@dataclass
class PipelineMessage:
    severity: str   # "INFO", "NOTABLE", "WARNING"
    node: str
    image_path: str
    detail: str
    data: Optional[Any] = None


# Kinds of LLM question answers the report counts.
LLM_ANSWER_KINDS = ("yes", "no", "unsure", "unclear", "refusal", "unanswered")
# Length the visible reply is cut to in a decision record.
LLM_REPLY_RECORD_CHARS = 300


@dataclass
class PipelineRunStats:
    """Aggregate counters for a single batch pipeline run."""

    pipeline_name: str
    profile_name: Optional[str] = None
    directories: list[str] = field(default_factory=list)
    files_by_directory: dict[str, int] = field(default_factory=dict)
    files_evaluated: int = 0
    errors: int = 0
    action_counts: dict[str, int] = field(default_factory=dict)
    generates_queued: int = 0
    generation_type_label: Optional[str] = None
    generation_type_value: Optional[str] = None
    category_map: dict[str, str] = field(default_factory=dict)
    cancelled: bool = False
    run_id: Optional[str] = None
    resumed_from: Optional[str] = None
    # Files a resumed run passed over because an earlier run processed them.
    files_skipped: int = 0
    # A run over a file list: the list and how it was read (kind, list_path,
    # path_column, filter_column, filter_value, file_count, fingerprint);
    # None for a run over directories.
    source: Optional[dict] = None
    # Listed files missing at the start or when their turn came, and listed
    # files of a type the run does not evaluate.
    files_missing: int = 0
    files_excluded: int = 0
    # A profile run's file lists (their counts are in files_by_directory)
    # and [list path, reason] for each that could not be read.
    file_lists: list[str] = field(default_factory=list)
    file_lists_unreadable: list = field(default_factory=list)


class PipelineRunReport:
    """Accumulates notable-but-non-fatal events during a single pipeline run.

    Thread-safe: safe to emit from concurrent evaluations if the runner ever
    parallelises condition evaluation in future.
    """

    SEVERITIES = ("WARNING", "NOTABLE", "INFO")

    def __init__(self) -> None:
        self._messages: list[PipelineMessage] = []
        # Decision records are kept out of _messages deliberately: there is one
        # per evaluated file, and every message added to _messages is rendered
        # into format_completion_report() and echoed by format_seed_summary(),
        # so routing them through that channel would bury the actual warnings
        # under thousands of routine lines.  The completion report shows only a
        # count; the full records go to the run dump.
        self._decisions: list[dict] = []
        # (node, model) -> counts per LLM answer kind, plus "cached".
        self._llm_counts: dict[tuple[str, str], dict[str, int]] = {}
        # path -> that file's LLM answers until its decision record takes them.
        self._llm_answers: dict[str, list[dict]] = {}
        self._lock = Lock()
        self._noted_once: set = set()
        # A batch run's post-mortem ledger (Weidr.compare.pipeline_post_mortem),
        # which the runner reports to through this report; None elsewhere.
        self.ledger = None

    @staticmethod
    def _is_seed_category_skip(msg: PipelineMessage) -> bool:
        """A GENERATE skipped because the stem group already has the category
        (the seed's, or the preferred source file's): fires once per group."""
        return isinstance(msg.data, dict) and bool(
            msg.data.get("seed_category_skip") or msg.data.get("preferred_target_skip")
        )

    @staticmethod
    def _severity_heading(severity: str) -> str:
        return {
            "WARNING": _("Warnings"),
            "NOTABLE": _("Notable events"),
            "INFO": _("Information"),
        }.get(severity, severity)

    def add(
        self,
        severity: str,
        node: str,
        image_path: str,
        detail: str,
        data: Optional[Any] = None,
    ) -> int:
        """Add a message and return its index in messages()."""
        if severity not in self.SEVERITIES:
            logger.warning(_("PipelineRunReport.add: unknown severity {0!r}").format(severity))
        with self._lock:
            index = len(self._messages)
            self._messages.append(PipelineMessage(severity, node, image_path, detail, data))
        if self.ledger is not None:
            self.ledger.message_added(index, image_path)
        return index

    def note_once(self, key) -> bool:
        """True the first time *key* is passed for this report, so a
        recurring problem is reported once per run."""
        with self._lock:
            if key in self._noted_once:
                return False
            self._noted_once.add(key)
            return True

    def note_llm_answer(self, node: str, path: str, *, kind: str, model: str = "",
                        cached: bool = False, reply: str = "", attempts: int = 1,
                        attempt_kinds: tuple = (), question: str = "", bound: bool = False) -> None:
        """Count one LLM question answer; *kind* is one of LLM_ANSWER_KINDS,
        the final one when the question was asked again (*attempts* > 1,
        *attempt_kinds* the kind of each reply). *model* is the one that
        gave the final reply. *question* is the question as asked, given
        when it differs from the node's (placeholders filled in). *bound*:
        asked of the fallback model first, because an earlier question about
        the file was refused."""
        with self._lock:
            counts = self._llm_counts.setdefault((node, model), {})
            counts[kind] = counts.get(kind, 0) + 1
            if cached:
                counts["cached"] = counts.get("cached", 0) + 1
            if bound:
                counts["bound"] = counts.get("bound", 0) + 1
            if attempts > 1 and not cached:
                counts["retried"] = counts.get("retried", 0) + 1
                if kind in ("yes", "no"):
                    counts["retry_answered"] = counts.get("retry_answered", 0) + 1
            entry = {
                "node": node,
                "kind": kind,
                "reply": reply[:LLM_REPLY_RECORD_CHARS],
                "model": model,
                "cached": cached,
                "attempts": attempts,
            }
            if attempt_kinds and len(attempt_kinds) > 1:
                entry["attempt_kinds"] = list(attempt_kinds)
            if question:
                entry["question"] = question
            if bound:
                entry["bound_to_fallback"] = True
            self._llm_answers.setdefault(path, []).append(entry)

    def take_llm_answers(self, path: str) -> list[dict]:
        """The LLM answers noted for *path* since the last call, in order."""
        with self._lock:
            return self._llm_answers.pop(path, [])

    def llm_answer_counts(self) -> list[dict]:
        """Per node and model: counts per answer kind, from the cache, asked
        again, and answered yes or no when asked again."""
        with self._lock:
            return [
                {"node": node, "model": model,
                 **{k: counts.get(k, 0) for k in (*LLM_ANSWER_KINDS, "cached", "retried", "retry_answered", "bound")}}
                for (node, model), counts in sorted(self._llm_counts.items())
            ]

    def llm_refusal_count(self) -> int:
        with self._lock:
            return sum(c.get("refusal", 0) for c in self._llm_counts.values())

    def add_decision(self, record: dict) -> None:
        """Record one file's pipeline decision (see Weidr.compare.pipeline_decision_record)."""
        with self._lock:
            self._decisions.append(record)

    def decisions(self) -> list[dict]:
        with self._lock:
            return list(self._decisions)

    def decision_count(self) -> int:
        with self._lock:
            return len(self._decisions)

    def messages(self) -> list[PipelineMessage]:
        with self._lock:
            return list(self._messages)

    def messages_by_severity(self, severity: str) -> list[PipelineMessage]:
        with self._lock:
            return [m for m in self._messages if m.severity == severity]

    def has_messages(self) -> bool:
        with self._lock:
            return bool(self._messages)

    def message_count(self) -> int:
        with self._lock:
            return len(self._messages)

    def clear(self) -> None:
        with self._lock:
            self._messages.clear()
            self._decisions.clear()
            self._llm_counts.clear()
            self._llm_answers.clear()

    def format_seed_summary(
        self,
        image_path: str,
        action: Optional[Any],
        messages_since: int = 0,
        seed_path: Optional[str] = None,
    ) -> str:
        """Return a compact one-or-few-line summary for a single seed image.

        *messages_since* should be the ``message_count()`` captured immediately
        before ``run_pipeline`` was called for this image, so that only messages
        produced during that call are included.

        *seed_path*, when given, is the stem group's seed and *image_path* the
        preferred source file evaluated in its place; both are named.
        """
        try:
            action_label = action.get_translation()
        except AttributeError:
            action_label = _("(no action)")
        image_name = os.path.basename(image_path)
        if seed_path is not None:
            image_name = _("{0} (seed: {1})").format(image_name, os.path.basename(seed_path))
        with self._lock:
            recent = self._messages[messages_since:]
        # Seed-category-skip notes fire on every seed image, so surfacing them
        # here would just repeat the same line once per seed file — the
        # completion report's total count already covers it.
        recent = [m for m in recent if not self._is_seed_category_skip(m)]
        if not recent:
            return f"{image_name} → {action_label}"
        lines = [f"{image_name} → {action_label}"]
        for msg in recent:
            lines.append(f"  [{msg.node}] {msg.detail}")
        return "\n".join(lines)

    def format_completion_report(self, stats: PipelineRunStats) -> str:
        """Return a multi-line human-readable end-of-run summary."""
        lines: list[str] = []

        if stats.cancelled:
            lines.append(_("Pipeline {0} — run cancelled").format(stats.pipeline_name))
        else:
            lines.append(
                _("Pipeline {0} — run complete").format(stats.pipeline_name)
            )
        lines.append("─" * 48)

        if stats.profile_name:
            lines.append(_("Profile: {0}").format(stats.profile_name))

        if stats.category_map:
            cats = ", ".join(
                _("{0} → {1}").format(name, suffix)
                for name, suffix in sorted(stats.category_map.items())
            )
            lines.append(_("Categories: {0}").format(cats))

        source = stats.source or {}
        if source.get("kind") == "file_list":
            lines.append(_("File list: {0}").format(source.get("list_path")))
            if source.get("filter_column"):
                lines.append(_("  Rows where {0} = {1}").format(
                    source.get("filter_column"), source.get("filter_value") or ""))
            lines.append(_("  {0} listed file(s), {1} missing, {2} of a type the run does not evaluate").format(
                source.get("file_count", 0), stats.files_missing, stats.files_excluded))
        elif stats.directories:
            lines.append(_("Directories scanned:"))
            for directory in stats.directories:
                count = stats.files_by_directory.get(directory, 0)
                lines.append(
                    _("  {0}  ({1} {2})").format(
                        directory,
                        count,
                        _("file(s)"),
                    )
                )

        if stats.file_lists:
            lines.append(_("File lists scanned:"))
            for list_path in stats.file_lists:
                lines.append(_("  {0}  ({1} {2})").format(
                    list_path, stats.files_by_directory.get(list_path, 0), _("file(s)")))
            if stats.files_missing or stats.files_excluded:
                lines.append(_("  Listed files missing: {0}, of a type the run does not evaluate: {1}").format(
                    stats.files_missing, stats.files_excluded))
        if stats.file_lists_unreadable:
            lines.append(_("File lists skipped (could not be read):"))
            for list_path, reason in stats.file_lists_unreadable:
                lines.append(_("  {0}: {1}").format(list_path, reason))

        lines.append("")
        lines.append(
            _("Files evaluated: {0}").format(stats.files_evaluated)
        )
        if stats.files_skipped:
            lines.append(
                _("Resumed run: {0} file(s) already processed earlier were skipped").format(
                    stats.files_skipped)
            )
        if stats.errors:
            lines.append(
                _("Errors during evaluation: {0}").format(stats.errors)
            )

        lines.append("")
        lines.append(_("Actions taken:"))
        if stats.action_counts:
            for key, count in sorted(stats.action_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                try:
                    label = ClassifierActionType(key).get_translation()
                except ValueError:
                    label = _(key)
                lines.append(
                    _("  {0}× {1}").format(count, label)
                )
        else:
            lines.append("  " + _("(none)"))

        if stats.generates_queued:
            if stats.generation_type_label:
                gen_line = _(
                    "Generations queued: {0} ({1})"
                ).format(stats.generates_queued, stats.generation_type_label)
            else:
                gen_line = _("Generations queued: {0}").format(
                    stats.generates_queued
                )
            lines.append("")
            lines.append(gen_line)

        llm_counts = self.llm_answer_counts()
        if llm_counts:
            lines.append("")
            lines.append(_("LLM answers:"))
            for c in llm_counts:
                lines.append(
                    _("  {0} ({1}): {2} yes, {3} no, {4} unclear, {5} refused, {6} unanswered; "
                      "{7} from the cache").format(
                        c["node"], c["model"] or _("server default"), c["yes"], c["no"],
                        c["unclear"], c["refusal"], c["unanswered"], c["cached"])
                )
                if c["unsure"]:
                    lines.append(_("    answered unsure: {0}").format(c["unsure"]))
                if c["bound"]:
                    lines.append(_("    asked of the fallback model first, after a refusal on the "
                                   "same file: {0}").format(c["bound"]))
                if c["retried"]:
                    lines.append(
                        _("    asked again: {0}, then answered yes or no: {1}").format(
                            c["retried"], c["retry_answered"])
                    )

        decision_count = self.decision_count()
        if decision_count:
            lines.append("")
            lines.append(
                _("Decision records captured: {0}").format(decision_count)
            )

        for severity in self.SEVERITIES:
            section = self._format_message_section(severity, self._severity_heading(severity))
            if section:
                lines.append("")
                lines.extend(section)

        return "\n".join(lines)

    def _format_message_section(
        self, severity: str, heading: str
    ) -> list[str]:
        msgs = self.messages_by_severity(severity)
        if not msgs:
            return []
        lines = [f"── {heading} ({len(msgs)}) ──"]
        # Group messages with identical (node, detail, data) — e.g. the same
        # stem-uniqueness finding repeated for every file in a stem group.
        groups: dict[tuple, list[PipelineMessage]] = {}
        for msg in msgs:
            key = (msg.node, msg.detail, repr(msg.data))
            groups.setdefault(key, []).append(msg)
        for group in groups.values():
            if self._is_seed_category_skip(group[0]):
                lines.extend(self._format_seed_skip_group_lines(group))
            elif len(group) == 1:
                lines.extend(self._format_message_lines(group[0]))
            else:
                lines.extend(self._format_grouped_message_lines(group))
        return lines

    @staticmethod
    def _format_seed_skip_group_lines(msgs: list[PipelineMessage]) -> list[str]:
        """One clear line with a total count — the skipped files are exactly
        the seed images already implied by pipeline.seed_category, so listing
        each filename would just repeat the seed file list."""
        return [_("  {0} ({1} file(s))").format(msgs[0].detail, len(msgs))]

    @staticmethod
    def _format_grouped_message_lines(msgs: list[PipelineMessage]) -> list[str]:
        node = msgs[0].node
        lines = [_("  [{0}] — {1} files").format(node, len(msgs))]
        for msg in msgs:
            image_name = os.path.basename(msg.image_path) if msg.image_path else _("(unknown)")
            lines.append(f"    · {image_name}")
        lines.append(f"    {msgs[0].detail}")
        lines.extend(PipelineRunReport._format_data_lines(msgs[0].data))
        return lines

    @staticmethod
    def _format_message_lines(msg: PipelineMessage) -> list[str]:
        image_name = os.path.basename(msg.image_path) if msg.image_path else _("(unknown)")
        lines = [
            f"  [{msg.node}] {image_name}",
            f"    {msg.detail}",
        ]
        lines.extend(PipelineRunReport._format_data_lines(msg.data))
        return lines

    @staticmethod
    def _format_data_lines(data: Optional[Any]) -> list[str]:
        if not isinstance(data, dict):
            return []
        lines = []
        matches = data.get("matches")
        if matches:
            shown = matches[:8]
            for path in shown:
                lines.append(f"      · {os.path.basename(path)}")
            remaining = len(matches) - len(shown)
            if remaining > 0:
                lines.append(
                    _("      · … and {0} more").format(remaining)
                )
        unknown_file = data.get("unknown_file")
        if unknown_file and not matches:
            lines.append(f"      · {os.path.basename(unknown_file)}")
        return lines
