"""
Condition data model for ClassifierPipeline.

Each condition is a plain dataclass describing one check a PipelineNode can
make.  Conditions carry no evaluation logic -- that lives in
Weidr.compare.classifier_pipeline_runner -- and no validation logic, which lives in
ClassifierPipeline._validate_condition.

Deserialization (_condition_from_dict) lives in
Weidr.compare.classifier_pipeline_nodes rather than here, because GroupCondition
holds child PipelineNodes and PipelineNode holds a condition: putting the
deserializer next to PipelineNode is what keeps the three pipeline modules
acyclic.

This module must not import from any other compare/ module.  Keeping it
dependency-free is what allows the node and pipeline modules to import it
without a cycle, so a new condition type needing a runtime dependency should
resolve that dependency at evaluation time in the runner instead.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, field
from typing import Callable, ClassVar, List, Optional, Tuple

from extensions.llm.yes_no import normalize_expected, normalize_min_confidence
from Weidr.utils.constants import CompareMediaType
from Weidr.utils.translations import _


# ---------------------------------------------------------------------------
# Condition types
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingCondition:
    """CLIP text-embedding similarity check."""
    condition_type: ClassVar[str] = "embedding"

    positives: Optional[list] = None
    negatives: Optional[list] = None
    threshold: float = 0.23

    def __post_init__(self):
        self.positives = list(self.positives) if self.positives else []
        self.negatives = list(self.negatives) if self.negatives else []

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "positives": self.positives,
            "negatives": self.negatives,
            "threshold": self.threshold,
        }

    def summary(self) -> str:
        pos = ", ".join(self.positives) if self.positives else "(none)"
        return f"Embedding(+[{pos}], thresh={self.threshold})"

    def display_summary(self) -> str:
        pos = ", ".join(self.positives) if self.positives else _("(none)")
        return _("Embedding") + f"(+[{pos}], thresh={self.threshold})"


@dataclass
class ClassifierRankCondition:
    """Checks where specific categories appear in a model's ranked output."""
    condition_type: ClassVar[str] = "classifier_rank"

    classifier_name: str = ""
    categories: Optional[list] = None
    min_rank: int = 1
    max_rank: int = 1
    min_confidence: float = 0.0
    # When True and categories is empty, the runner substitutes the pipeline's
    # category_map values at evaluation time.  Set this instead of listing every
    # category explicitly when the condition should always match the pipeline's
    # own category set.
    inherit_categories: bool = False
    # When True, flips the rank/category/confidence result. Lets this condition
    # express "none of these categories rank highly" directly -- e.g. as a third
    # AND sub-condition on a category-fill generate node, alongside conditions
    # like RelatedImageCondition/BaseStemMatchCondition where True already means
    # "clear to generate" -- without wrapping it in a CompositeCondition(NOT, ...)
    # (which the pipeline editor's sub-condition picker doesn't support nesting,
    # and which would cost a second, separate classifier evaluation; the
    # classifier call itself is not cached and is not necessarily cheap).
    # Classifier-not-found and no-categories-configured are error states and are
    # NOT negated -- they always evaluate to no-match, regardless of this flag.
    negate: bool = False

    def __post_init__(self):
        self.categories = list(self.categories) if self.categories else []

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "classifier_name": self.classifier_name,
            "categories": self.categories,
            "min_rank": self.min_rank,
            "max_rank": self.max_rank,
            "min_confidence": self.min_confidence,
            "inherit_categories": self.inherit_categories,
            "negate": self.negate,
        }

    def summary(self) -> str:
        if self.inherit_categories and not self.categories:
            cats = "(pipeline categories)"
        else:
            cats = ", ".join(self.categories) if self.categories else "(none)"
        rank = f"rank {self.min_rank}" if self.min_rank == self.max_rank else f"rank {self.min_rank}-{self.max_rank}"
        prefix = "NOT " if self.negate else ""
        return f"{prefix}ClassifierRank({self.classifier_name}, [{cats}], {rank})"

    def display_summary(self) -> str:
        if self.inherit_categories and not self.categories:
            cats = _("(pipeline categories)")
        else:
            cats = ", ".join(self.categories) if self.categories else _("(none)")
        rank = (
            _("rank {0}").format(self.min_rank)
            if self.min_rank == self.max_rank
            else _("rank {0}-{1}").format(self.min_rank, self.max_rank)
        )
        prefix = _("NOT ") if self.negate else ""
        return prefix + _("ClsRank") + f"({self.classifier_name}, [{cats}], {rank})"


@dataclass
class AudioClassifierRankCondition:
    """Audio-domain sibling of :class:`ClassifierRankCondition`.

    Same shape and semantics (rank window, categories, min confidence, negate,
    inherit_categories), evaluated against ``Weidr.image.audio_classifier_manager``'s
    registry instead of the image classifier registry. Kept as a separate
    condition type rather than a ``domain`` field on ``ClassifierRankCondition``,
    mirroring how distinct concerns already get distinct condition types in
    this module (e.g. ``PrototypeCondition`` vs ``LookaheadCondition``) rather
    than retrofitting a field onto a condition type that already just shipped
    a ``negate`` flag.
    Pair it with a ``MediaTypeCondition([CompareMediaType.AUDIO])``
    gate earlier in the pipeline, since nothing here restricts evaluation to
    audio files on its own.
    """
    condition_type: ClassVar[str] = "audio_classifier_rank"

    classifier_name: str = ""
    categories: Optional[list] = None
    min_rank: int = 1
    max_rank: int = 1
    min_confidence: float = 0.0
    inherit_categories: bool = False
    negate: bool = False

    def __post_init__(self):
        self.categories = list(self.categories) if self.categories else []

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "classifier_name": self.classifier_name,
            "categories": self.categories,
            "min_rank": self.min_rank,
            "max_rank": self.max_rank,
            "min_confidence": self.min_confidence,
            "inherit_categories": self.inherit_categories,
            "negate": self.negate,
        }

    def summary(self) -> str:
        if self.inherit_categories and not self.categories:
            cats = "(pipeline categories)"
        else:
            cats = ", ".join(self.categories) if self.categories else "(none)"
        rank = f"rank {self.min_rank}" if self.min_rank == self.max_rank else f"rank {self.min_rank}-{self.max_rank}"
        prefix = "NOT " if self.negate else ""
        return f"{prefix}AudioClassifierRank({self.classifier_name}, [{cats}], {rank})"

    def display_summary(self) -> str:
        if self.inherit_categories and not self.categories:
            cats = _("(pipeline categories)")
        else:
            cats = ", ".join(self.categories) if self.categories else _("(none)")
        rank = (
            _("rank {0}").format(self.min_rank)
            if self.min_rank == self.max_rank
            else _("rank {0}-{1}").format(self.min_rank, self.max_rank)
        )
        prefix = _("NOT ") if self.negate else ""
        return prefix + _("AudioClsRank") + f"({self.classifier_name}, [{cats}], {rank})"


@dataclass
class PrototypeCondition:
    """Embedding prototype similarity check."""
    condition_type: ClassVar[str] = "prototype"

    prototype_directory: str = ""
    negative_prototype_directory: str = ""
    threshold: float = 0.23
    negative_lambda: float = 0.5

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "prototype_directory": self.prototype_directory,
            "negative_prototype_directory": self.negative_prototype_directory,
            "threshold": self.threshold,
            "negative_lambda": self.negative_lambda,
        }

    def summary(self) -> str:
        return f"Prototype(thresh={self.threshold})"

    def display_summary(self) -> str:
        return _("Prototype") + f"(thresh={self.threshold})"


@dataclass
class PromptCondition:
    """Prompt / blacklist text-detection check."""
    condition_type: ClassVar[str] = "prompt"

    prompts: Optional[list] = None
    use_blacklist: bool = False

    def __post_init__(self):
        self.prompts = list(self.prompts) if self.prompts else []

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "prompts": self.prompts,
            "use_blacklist": self.use_blacklist,
        }

    def summary(self) -> str:
        if self.use_blacklist:
            return "Blacklist"
        terms = ", ".join(self.prompts) if self.prompts else "(none)"
        return f"Prompts([{terms}])"

    def display_summary(self) -> str:
        if self.use_blacklist:
            return _("Blacklist")
        terms = ", ".join(self.prompts) if self.prompts else _("(none)")
        return _("Prompts") + f"([{terms}])"


@dataclass
class FilenameContainsCondition:
    """Checks whether the media filename contains any of the given substrings."""
    condition_type: ClassVar[str] = "filename_contains"

    patterns: Optional[list] = None
    case_sensitive: bool = False

    def __post_init__(self):
        self.patterns = list(self.patterns) if self.patterns else []

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "patterns": self.patterns,
            "case_sensitive": self.case_sensitive,
        }

    def summary(self) -> str:
        terms = ", ".join(self.patterns) if self.patterns else "(none)"
        cs = "cs" if self.case_sensitive else "ci"
        return f"FilenameContains([{terms}], {cs})"

    def display_summary(self) -> str:
        terms = ", ".join(self.patterns) if self.patterns else _("(none)")
        cs = _("case-sensitive") if self.case_sensitive else _("case-insensitive")
        return _("FilenameContains") + f"([{terms}], {cs})"


def _at_least_one(value) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError, OverflowError):
        return 1


# Characters by which recognized text may differ from an OCR pattern by default.
OCR_DEFAULT_MAX_DISTANCE = 2
# Shorter patterns have to occur exactly: one wrong character in three letters
# makes them another word.
OCR_MIN_FUZZY_LENGTH = 4


def ocr_allowed_distance(pattern: str, max_distance: int) -> int:
    """*max_distance*, limited to one character per three of *pattern*, so a
    short pattern doesn't match unrelated text."""
    if len(pattern) < OCR_MIN_FUZZY_LENGTH:
        return 0
    return min(max_distance, len(pattern) // 3)


@dataclass
class OcrTextCondition:
    """Checks whether text recognition (Surya OCR) finds a text in the image:
    any of *patterns*, or any text at all without patterns.

    A pattern is found when a part of the recognized text differs from it by
    at most *max_distance* inserted, missing or wrong characters (see
    ocr_allowed_distance for short patterns); 0 requires an exact occurrence.
    Line breaks and repeated spaces count as one space. With
    *case_sensitive*, a letter in the wrong case is a wrong character.

    The text also needs at least *min_characters* (whitespace not counted) in
    at least *min_lines* lines, recognized with at least *min_confidence* on
    average. A set minimum confidence is not met by a result without one.

    Videos, GIFs and documents are judged by sampled frames or pages, each of
    which has to meet all criteria by itself. Audio files don't match.

    When recognition fails, the file's evaluation ends without an action.

    The score is the similarity of the closest pattern (1.0: occurs exactly),
    or the number of characters found without patterns; of several frames, the
    highest."""
    condition_type: ClassVar[str] = "ocr_text"

    patterns: Optional[list] = None
    max_distance: int = OCR_DEFAULT_MAX_DISTANCE
    case_sensitive: bool = False
    min_characters: int = 1
    min_lines: int = 1
    min_confidence: float = 0.0

    def __post_init__(self):
        self.min_characters = _at_least_one(self.min_characters)
        self.min_lines = _at_least_one(self.min_lines)
        self.min_confidence = normalize_min_confidence(self.min_confidence) or 0.0
        self.patterns = [str(p).strip() for p in self.patterns or [] if str(p).strip()]
        try:
            self.max_distance = max(0, int(self.max_distance))
        except (TypeError, ValueError, OverflowError):
            self.max_distance = OCR_DEFAULT_MAX_DISTANCE
        self.case_sensitive = bool(self.case_sensitive)

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "patterns": self.patterns,
            "max_distance": self.max_distance,
            "case_sensitive": self.case_sensitive,
            "min_characters": self.min_characters,
            "min_lines": self.min_lines,
            "min_confidence": self.min_confidence,
        }

    def summary(self) -> str:
        parts = []
        if self.patterns:
            parts.append(f"[{', '.join(self.patterns)}], distance≤{self.max_distance}, "
                         f"{'cs' if self.case_sensitive else 'ci'}")
        parts.append(f"chars≥{self.min_characters}")
        if self.min_lines > 1:
            parts.append(f"lines≥{self.min_lines}")
        if self.min_confidence > 0:
            parts.append(f"conf≥{self.min_confidence:.2f}")
        return f"OcrText({', '.join(parts)})"

    def display_summary(self) -> str:
        parts = []
        if self.patterns:
            parts.append(f"[{', '.join(self.patterns)}]")
            parts.append(_("character distance ≤ {0}").format(self.max_distance)
                         if self.max_distance else _("exact match"))
            parts.append(_("case-sensitive") if self.case_sensitive else _("case-insensitive"))
        parts.append(_("characters ≥ {0}").format(self.min_characters))
        if self.min_lines > 1:
            parts.append(_("lines ≥ {0}").format(self.min_lines))
        if self.min_confidence > 0:
            parts.append(_("confidence ≥ {0}").format(f"{self.min_confidence:.2f}"))
        return _("OCR Text") + f"({', '.join(parts)})"


# What an LLMQuestionCondition does when the model declines to answer.
ON_REFUSAL_NO_MATCH = "no_match"
ON_REFUSAL_MATCH = "match"
# End the file's evaluation without an action, as for an unanswered question.
ON_REFUSAL_END = "end"
ON_REFUSAL_VALUES = (ON_REFUSAL_NO_MATCH, ON_REFUSAL_MATCH, ON_REFUSAL_END)

# What a condition on a list record does when the file has no record (no list
# run, file not in the list, a JSON list), the column is missing, or (for a
# question placeholder) the value is empty. "end" ends the file's evaluation
# without an action, as for an unanswered LLM question.
WHEN_MISSING_NO_MATCH = "no_match"
WHEN_MISSING_MATCH = "match"
WHEN_MISSING_END = "end"
WHEN_MISSING_VALUES = (WHEN_MISSING_NO_MATCH, WHEN_MISSING_MATCH, WHEN_MISSING_END)

# Longest value a question placeholder takes from a record.
PLACEHOLDER_MAX_CHARS = 200

# Question placeholders that take an earlier node's result ({node:Name}, as
# yes or no) or score ({score:Name}) in place of a list column. A column whose
# name starts with one of these can't be a placeholder.
NODE_RESULT_PREFIX = "node:"
NODE_SCORE_PREFIX = "score:"
NODE_REFERENCE_RESULT = "node"
NODE_REFERENCE_SCORE = "score"


def parse_question_template(text: str) -> List[Tuple[Optional[str], Optional[str]]]:
    """Split a question into (literal, None) and (None, column) parts.
    ``{column}`` is a placeholder; ``{{`` and ``}}`` stand for braces.
    Raises ValueError (translated message) for an unbalanced brace or an
    empty placeholder."""
    parts: List[Tuple[Optional[str], Optional[str]]] = []
    literal: List[str] = []
    i = 0
    while i < len(text):
        char = text[i]
        if char == "{":
            if text.startswith("{{", i):
                literal.append("{")
                i += 2
                continue
            end = text.find("}", i + 1)
            if end < 0 or "{" in text[i + 1:end]:
                raise ValueError(_("A '{' has no closing '}'; write '{{' for a brace."))
            column = text[i + 1:end].strip()
            if not column:
                raise ValueError(_("A placeholder names no column."))
            if literal:
                parts.append(("".join(literal), None))
                literal = []
            parts.append((None, column))
            i = end + 1
            continue
        if char == "}":
            if text.startswith("}}", i):
                literal.append("}")
                i += 2
                continue
            raise ValueError(_("A '}' has no opening '{'; write '}}' for a brace."))
        literal.append(char)
        i += 1
    if literal:
        parts.append(("".join(literal), None))
    return parts


def question_placeholders(text: str) -> List[str]:
    """A question's placeholders (columns and node references as written),
    in order; [] when the question has none or does not parse."""
    try:
        return [column for _literal, column in parse_question_template(text) if column is not None]
    except ValueError:
        return []


def node_reference(placeholder: str) -> Optional[Tuple[str, str]]:
    """(NODE_REFERENCE_RESULT or NODE_REFERENCE_SCORE, node name) for a
    {node:Name} or {score:Name} placeholder, None for a column. The name is
    a top-level node's, or "<group>/<child>" for a group's child; it is ""
    when the placeholder names none."""
    for kind, prefix in ((NODE_REFERENCE_RESULT, NODE_RESULT_PREFIX),
                         (NODE_REFERENCE_SCORE, NODE_SCORE_PREFIX)):
        if placeholder.startswith(prefix):
            return kind, placeholder[len(prefix):].strip()
    return None


def node_reference_value(kind: str, name: str, node_results: dict,
                         node_scores: dict) -> Optional[str]:
    """What a node placeholder inserts, or None when the node has no result
    in this evaluation (not reached, skipped by a GOTO) or, for a score, no
    score. Results and bool scores give "yes" or "no", left untranslated as
    they are model input; numbers have two decimals."""
    result = node_results.get(name)
    if result is None:
        return None
    if kind == NODE_REFERENCE_RESULT:
        return "yes" if result else "no"
    score = node_scores.get(name)
    if score is None:
        return None
    if isinstance(score, bool):
        return "yes" if score else "no"
    if isinstance(score, numbers.Real):
        return f"{float(score):.2f}"
    return placeholder_value(score) or None


def placeholder_value(raw) -> str:
    """A record value as a placeholder takes it: trimmed, line breaks as
    spaces, at most PLACEHOLDER_MAX_CHARS characters."""
    text = " ".join(str(raw if raw is not None else "").splitlines()).strip()
    return text[:PLACEHOLDER_MAX_CHARS]


def fill_question(text: str, value_of: Callable[[str], Optional[str]]) -> Optional[str]:
    """*text* with each placeholder replaced by ``placeholder_value`` of
    ``value_of(column)``; None when a column has no value or an empty one.
    Raises ValueError like parse_question_template."""
    out: List[str] = []
    for literal, column in parse_question_template(text):
        if column is None:
            out.append(literal)
            continue
        raw = value_of(column)
        value = placeholder_value(raw) if raw is not None else ""
        if not value:
            return None
        out.append(value)
    return "".join(out)


@dataclass
class LLMQuestionCondition:
    """Asks the classifier LLM a yes/no question about the image. Matches
    when the answer is *trigger_on* with at least *min_confidence*, where the
    server reports token probabilities. An unclear reply never matches; a
    refusal does what *on_refusal* says.

    Placeholders in the question insert, when it is asked:
      {column}        the value of that column in the file's row of the list
                      being run or browsed;
      {node:Name}     yes or no, the result of node Name earlier in the same
                      evaluation ("Group/Child" for a group's child);
      {score:Name}    that node's score (an LLM question's confidence, a
                      classifier's or embedding's score), two decimals.
    Any number of questions can build on earlier ones this way, each naming
    any node before it. Without a value (no row or an empty cell; a node not
    evaluated, or one without a score) the question is not asked and
    *when_missing* holds. Each question is a request of its own: what the
    model should know of earlier answers has to be in its text.

    *require_confidence*: a yes or no without a reported confidence (a
    server without token probabilities) counts as unsure and does not
    match. Off, such an answer counts as given, and a run report warns once
    per node that *min_confidence* doesn't apply there.

    *allow_unsure*: the model may answer "unsure"; the system prompt names
    yes, no and unsure, so the question needs no instruction about them.
    Unsure never matches, is final (not asked again), and lowers the
    confidence of a yes or no by its probability. Backends that answer with
    a probability of yes (audio) can't answer unsure.

    In a pipeline run, once the model refused a question about a file and
    the fallback model (llm_refusal_retry_model) answered, every later
    question about that file that would go to the same model goes to the
    fallback first; a question naming another *model* keeps it.

    The score is the answer's confidence, None without one."""
    condition_type: ClassVar[str] = "llm_question"

    question: str = ""
    trigger_on: str = "yes"
    min_confidence: Optional[float] = None
    model: str = ""
    on_refusal: str = ON_REFUSAL_NO_MATCH
    # What holds when a placeholder has no value; the question is not asked then.
    when_missing: str = WHEN_MISSING_NO_MATCH
    require_confidence: bool = False
    allow_unsure: bool = False

    def __post_init__(self):
        self.question = (self.question or "").strip()
        self.trigger_on = normalize_expected(self.trigger_on)
        self.min_confidence = normalize_min_confidence(self.min_confidence)
        self.model = (self.model or "").strip()
        if self.on_refusal not in ON_REFUSAL_VALUES:
            self.on_refusal = ON_REFUSAL_NO_MATCH
        if self.when_missing not in WHEN_MISSING_VALUES:
            self.when_missing = WHEN_MISSING_NO_MATCH
        self.require_confidence = bool(self.require_confidence)
        self.allow_unsure = bool(self.allow_unsure)

    def placeholders(self) -> List[str]:
        return question_placeholders(self.question)

    def column_placeholders(self) -> List[str]:
        """The list columns the question's placeholders read."""
        return [p for p in self.placeholders() if node_reference(p) is None]

    def node_references(self) -> List[Tuple[str, str]]:
        """node_reference() of each node placeholder, in order."""
        return [ref for ref in map(node_reference, self.placeholders()) if ref is not None]

    def to_dict(self) -> dict:
        d = {
            "condition_type": self.condition_type,
            "question": self.question,
            "trigger_on": self.trigger_on,
            "min_confidence": self.min_confidence,
            "model": self.model,
        }
        # Left out at its default, so pipelines saved before it existed keep
        # their fingerprint and stay resumable.
        if self.on_refusal != ON_REFUSAL_NO_MATCH:
            d["on_refusal"] = self.on_refusal
        if self.when_missing != WHEN_MISSING_NO_MATCH:
            d["when_missing"] = self.when_missing
        if self.require_confidence:
            d["require_confidence"] = True
        if self.allow_unsure:
            d["allow_unsure"] = True
        return d

    def _short_question(self) -> str:
        return self.question if len(self.question) <= 40 else self.question[:39] + "…"

    def summary(self) -> str:
        refusal = "" if self.on_refusal == ON_REFUSAL_NO_MATCH else f", refusal → {self.on_refusal}"
        flags = "".join([", unsure allowed" if self.allow_unsure else "",
                         ", confidence required" if self.require_confidence else ""])
        return f"LLMQuestion({self._short_question()!r} → {self.trigger_on}{refusal}{flags})"

    def display_summary(self) -> str:
        answer = _("yes") if self.trigger_on == "yes" else _("no")
        refusal = ""
        if self.on_refusal == ON_REFUSAL_MATCH:
            refusal = ", " + _("refusal matches")
        elif self.on_refusal == ON_REFUSAL_END:
            refusal = ", " + _("refusal ends")
        if self.allow_unsure:
            refusal += ", " + _("unsure allowed")
        if self.require_confidence:
            refusal += ", " + _("confidence required")
        return _("LLM Question") + f"({self._short_question()} → {answer}{refusal})"


RECORD_TEXT_OPERATORS = ("equals", "not_equals", "one_of", "contains", "matches")
RECORD_NUMBER_OPERATORS = ("less", "less_equal", "greater", "greater_equal")
RECORD_PRESENCE_OPERATORS = ("empty", "not_empty")
RECORD_OPERATORS = RECORD_TEXT_OPERATORS + RECORD_NUMBER_OPERATORS + RECORD_PRESENCE_OPERATORS

_RECORD_OPERATOR_SYMBOLS = {
    "equals": "=", "not_equals": "≠", "one_of": "∈", "matches": "~",
    "less": "<", "less_equal": "≤", "greater": ">", "greater_equal": "≥",
}


@dataclass
class RecordColumnCondition:
    """Checks a column of the file's row in the file list being run or
    browsed. Values are compared trimmed; text operators ignore case unless
    *case_sensitive*; number operators read a dot or comma as the decimal
    separator. *value* is a list for one_of. Without a record, or without
    the column, *when_missing* holds."""
    condition_type: ClassVar[str] = "record_column"

    column: str = ""
    operator: str = "equals"
    value: object = ""
    case_sensitive: bool = False
    when_missing: str = WHEN_MISSING_NO_MATCH

    def __post_init__(self):
        self.column = (self.column or "").strip()
        if self.operator == "one_of":
            if isinstance(self.value, (list, tuple)):
                self.value = [str(v) for v in self.value]
            else:
                self.value = [str(self.value)] if self.value not in (None, "") else []
        else:
            if isinstance(self.value, (list, tuple)):
                self.value = str(self.value[0]) if self.value else ""
            self.value = "" if self.value is None else str(self.value)
        self.case_sensitive = bool(self.case_sensitive)
        if self.when_missing not in WHEN_MISSING_VALUES:
            self.when_missing = WHEN_MISSING_NO_MATCH

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "column": self.column,
            "operator": self.operator,
            "value": self.value,
            "case_sensitive": self.case_sensitive,
            "when_missing": self.when_missing,
        }

    def _value_text(self) -> str:
        if self.operator in RECORD_PRESENCE_OPERATORS:
            return ""
        if self.operator == "one_of":
            return "[" + ", ".join(self.value) + "]"
        return str(self.value)

    def summary(self) -> str:
        symbol = _RECORD_OPERATOR_SYMBOLS.get(self.operator, self.operator)
        return f"Column({self.column} {symbol} {self._value_text()})".replace(" )", ")")

    def display_summary(self) -> str:
        if self.operator == "contains":
            relation = _("contains")
        elif self.operator == "empty":
            relation = _("is empty")
        elif self.operator == "not_empty":
            relation = _("is not empty")
        else:
            relation = _RECORD_OPERATOR_SYMBOLS.get(self.operator, self.operator)
        text = f"{self.column} {relation} {self._value_text()}".rstrip()
        return _("Column") + f"({text})"


@dataclass
class AlwaysCondition:
    """No check required — always matches, so the node's on_match outcome
    simply executes. Useful for unconditional action nodes."""
    condition_type: ClassVar[str] = "always"

    def to_dict(self) -> dict:
        return {"condition_type": self.condition_type}

    def summary(self) -> str:
        return "Always()"

    def display_summary(self) -> str:
        return _("Always (no check)")


@dataclass
class MediaTypeCondition:
    """Tests whether the file's resolved media type is one of the listed types."""
    condition_type: ClassVar[str] = "media_type"

    media_types: Optional[list] = None   # list[CompareMediaType]

    def __post_init__(self):
        raw = list(self.media_types) if self.media_types else []
        self.media_types = [
            mt if isinstance(mt, CompareMediaType) else CompareMediaType(mt)
            for mt in raw
        ]

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "media_types": [mt.value for mt in self.media_types],
        }

    def summary(self) -> str:
        names = ", ".join(mt.value for mt in self.media_types) if self.media_types else "(none)"
        return f"MediaType([{names}])"

    def display_summary(self) -> str:
        names = ", ".join(mt.get_translation() for mt in self.media_types) if self.media_types else _("(none)")
        return _("MediaType") + f"([{names}])"


@dataclass
class LookaheadCondition:
    """References a named Lookahead check."""
    condition_type: ClassVar[str] = "lookahead"

    lookahead_name: str = ""

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "lookahead_name": self.lookahead_name,
        }

    def summary(self) -> str:
        return f"Lookahead({self.lookahead_name})"

    def display_summary(self) -> str:
        return _("Lookahead: {0}").format(self.lookahead_name)


@dataclass
class NodeResultCondition:
    """References the boolean result of an earlier pipeline node."""
    condition_type: ClassVar[str] = "node_result"

    node_name: str = ""
    expected_result: bool = True

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "node_name": self.node_name,
            "expected_result": self.expected_result,
        }

    def summary(self) -> str:
        val = "True" if self.expected_result else "False"
        return f"NodeResult({self.node_name}={val})"

    def display_summary(self) -> str:
        val = _("yes") if self.expected_result else _("no")
        return _("NodeResult") + f"({self.node_name}={val})"


@dataclass
class CompositeCondition:
    """AND / OR / NOT / XOR composition of other conditions."""
    condition_type: ClassVar[str] = "composite"
    VALID_OPERATORS: ClassVar[set] = {"AND", "OR", "NOT", "XOR"}

    operator: str = "AND"
    sub_conditions: Optional[list] = None

    def __post_init__(self):
        self.sub_conditions = list(self.sub_conditions) if self.sub_conditions else []

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "operator": self.operator,
            "sub_conditions": [c.to_dict() for c in self.sub_conditions],
        }

    def summary(self) -> str:
        parts = " | ".join(c.summary() for c in self.sub_conditions)
        return f"Composite({self.operator}: {parts})"

    def display_summary(self) -> str:
        parts = " | ".join(c.display_summary() for c in self.sub_conditions)
        return _("Composite") + f"({self.operator}: {parts})"


@dataclass
class BaseStemMatchCondition:
    """Matches when a file sharing the same filename base stem exists in the configured search directories."""
    condition_type: ClassVar[str] = "base_stem_match"

    require_match: bool = True
    # One or more accepted suffixes for the category (case-insensitive; trailing digits accepted).
    # Empty list = match any file with the base stem.
    suffix_filter: list = field(default_factory=list)
    # If set, search only this directory instead of config.directories_to_search_for_related_images.
    search_directory: str = ""
    # When True and search_directory is empty, scan base_directory (the directory currently
    # being processed by the pipeline runner) instead of config.directories_to_search_for_related_images.
    use_working_directory: bool = False
    # When > 0, the condition switches to overflow-detection mode: returns True when the
    # total number of files found for this base stem exceeds this limit (non-unique stem),
    # False otherwise. require_match is ignored in this mode. Wire on_match=REJECT and
    # on_no_match=CONTINUE on the node to reject non-unique stems.
    # When < 0 (sentinel), auto-computes the limit as len(pipeline_categories) + 1 at
    # runtime regardless of search_directory. Useful when the search covers a directory
    # that contains all category subdirs and the exact count is not known at edit time.
    # When 0 and search_directory is unset, also auto-computes from pipeline_categories.
    # When 0 and search_directory is set, overflow detection is disabled entirely.
    max_stem_group_size: int = 0

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "require_match": self.require_match,
            "suffix_filter": self.suffix_filter,
            "search_directory": self.search_directory,
            "use_working_directory": self.use_working_directory,
            "max_stem_group_size": self.max_stem_group_size,
        }

    def summary(self) -> str:
        mode = "found" if self.require_match else "not found"
        if self.max_stem_group_size > 0:
            scope = f"dir={self.search_directory!r}, " if self.search_directory else ("working_dir, " if self.use_working_directory else "")
            return f"BaseStemMatch({scope}max={self.max_stem_group_size})"
        if self.suffix_filter:
            joined = ", ".join(self.suffix_filter)
            return f"BaseStemMatch(suffix=[{joined}], require={mode})"
        if self.search_directory:
            return f"BaseStemMatch(dir={self.search_directory!r}, require={mode})"
        if self.use_working_directory:
            return f"BaseStemMatch(working_dir, require={mode})"
        return f"BaseStemMatch(require={mode})"

    def display_summary(self) -> str:
        if self.max_stem_group_size > 0:
            scope = f"dir={self.search_directory}, " if self.search_directory else (_("working_dir, ") if self.use_working_directory else "")
            return _("BaseStemMatch") + f"({scope}max={self.max_stem_group_size})"
        mode = _("found") if self.require_match else _("not found")
        if self.suffix_filter:
            joined = ", ".join(self.suffix_filter)
            return _("BaseStemMatch") + f"(suffix=[{joined}], require={mode})"
        if self.search_directory:
            return _("BaseStemMatch") + f"(dir={self.search_directory}, require={mode})"
        if self.use_working_directory:
            return _("BaseStemMatch") + f"(working_dir, require={mode})"
        return _("BaseStemMatch") + f"(require={mode})"


@dataclass
class UnknownSuffixCondition:
    """Returns True when the stem group contains a file with an unrecognised suffix that
    cannot be resolved by classifier inference.

    Intended to be wrapped in CompositeCondition(NOT) as a guard node: the NOT passes
    (CONTINUE) when the stem group is clean, and blocks (REJECT) when an ambiguous file
    is present and the classifier cannot determine its category.

    The seed image (file whose stem equals the base stem exactly, i.e. no suffix) is
    always excluded from the unknown-suffix check.

    Search scope (in priority order):
      1. search_directory if non-empty → scan exactly that directory.
      2. use_base_directory=True → scan the base_directory passed to run_pipeline
         (i.e. the working directory), falling back to the image's own directory.
      3. Otherwise → scan config.directories_to_search_for_related_images.

    For the category-fill guard node, use_base_directory=True is the correct choice:
    the guard only needs to detect ambiguous files in the working directory pool, not
    in the target directories (files there are categorised by their location, not suffix).
    """
    condition_type: ClassVar[str] = "unknown_suffix"

    # Valid suffixes for all expected categories combined (same format as BaseStemMatchCondition.suffix_filter).
    expected_suffixes: list = field(default_factory=list)
    # If set, search only this directory; otherwise uses config.directories_to_search_for_related_images.
    search_directory: str = ""
    # Classifier to run on unrecognised files to attempt category inference.
    # Empty = no inference; unrecognised files always trigger the block.
    classifier_name: str = ""
    # Minimum top-1 confidence for classifier inference to count as deterministic.
    inference_threshold: float = 0.85
    # When True and search_directory is empty, scan base_directory (the working dir
    # passed to run_pipeline) instead of config.directories_to_search_for_related_images.
    use_base_directory: bool = False

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "expected_suffixes": self.expected_suffixes,
            "search_directory": self.search_directory,
            "classifier_name": self.classifier_name,
            "inference_threshold": self.inference_threshold,
            "use_base_directory": self.use_base_directory,
        }

    def summary(self) -> str:
        suffixes = ", ".join(self.expected_suffixes) if self.expected_suffixes else "(none)"
        infer = f", infer={self.classifier_name!r}" if self.classifier_name else ""
        if self.search_directory:
            scope = f", dir={self.search_directory!r}"
        elif self.use_base_directory:
            scope = ", dir=base"
        else:
            scope = ""
        return f"UnknownSuffix(expected=[{suffixes}]{infer}{scope})"

    def display_summary(self) -> str:
        suffixes = ", ".join(self.expected_suffixes) if self.expected_suffixes else _("(none)")
        parts = [f"expected=[{suffixes}]"]
        if self.classifier_name:
            parts.append(f"infer={self.classifier_name}")
        if self.search_directory:
            parts.append(f"dir={self.search_directory}")
        elif self.use_base_directory:
            parts.append("dir=base")
        return _("UnknownSuffix") + "(" + ", ".join(parts) + ")"


@dataclass
class RelatedImageCondition:
    """Checks whether a generate action should run based on downstream image state."""
    condition_type: ClassVar[str] = "related_image"

    edit_suffix: str = ""
    search_directory: str = ""  # empty = see use_configured_search_directories
    count_threshold: int = 1
    # When True and search_directory is empty, search all directories from
    # config.directories_to_search_for_related_images instead of base_directory.
    use_configured_search_directories: bool = True

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "edit_suffix": self.edit_suffix,
            "search_directory": self.search_directory,
            "count_threshold": self.count_threshold,
            "use_configured_search_directories": self.use_configured_search_directories,
        }

    def summary(self) -> str:
        suffix_part = f"RelatedImage(suffix={self.edit_suffix!r}, threshold={self.count_threshold}"
        if self.search_directory:
            return suffix_part + f", dir={self.search_directory!r})"
        if not self.use_configured_search_directories:
            return suffix_part + ", dir=base)"
        return suffix_part + ")"

    def display_summary(self) -> str:
        parts = [f"suffix={self.edit_suffix}", f"threshold={self.count_threshold}"]
        if self.search_directory:
            parts.append(f"dir={self.search_directory}")
        elif not self.use_configured_search_directories:
            parts.append("dir=base")
        return _("RelatedImage") + "(" + ", ".join(parts) + ")"


@dataclass
class VarianceFromOriginalCondition:
    """Similarity of a derivative image to the seed of its related-image group.

    Fires when similarity falls OUTSIDE [min_similarity, max_similarity]. For
    image edits used as comparative examples both ends are failures: too
    similar means nothing was really varied, too different means it no longer
    depicts the same subject.

    Stored as similarity (higher = closer) rather than variance so it reads
    the same direction as EmbeddingCondition and PrototypeCondition; the
    variance framing lives in the display summary.

    Seeds themselves never match -- they have no original to vary from.
    """
    condition_type: ClassVar[str] = "variance_from_original"

    # Acceptable similarity band, inclusive on both ends.
    min_similarity: float = 0.55
    max_similarity: float = 0.95
    # CompareMode name. Held as a str, not the enum: this module must not
    # import from other compare/ modules, so the runner resolves it.
    compare_mode: str = "CLIP_EMBEDDING"
    # Fire for images INSIDE the band instead of outside it, so one band can
    # serve both "mark the rejects" and "collect the good examples".
    invert: bool = False
    # Result when the original can't be resolved or an embedding can't be
    # computed. False by default: an unresolvable original is not evidence of
    # bad variance, and True would match every unrelated file in the directory.
    match_on_unresolved: bool = False

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "min_similarity": self.min_similarity,
            "max_similarity": self.max_similarity,
            "compare_mode": self.compare_mode,
            "invert": self.invert,
            "match_on_unresolved": self.match_on_unresolved,
        }

    def _band_parts(self) -> list:
        parts = [f"{self.min_similarity}-{self.max_similarity}", self.compare_mode]
        if self.invert:
            parts.append("inside")
        if self.match_on_unresolved:
            parts.append("unresolved=match")
        return parts

    def summary(self) -> str:
        return "VarianceFromOriginal(" + ", ".join(self._band_parts()) + ")"

    def display_summary(self) -> str:
        parts = [f"{self.min_similarity}-{self.max_similarity}", self.compare_mode]
        if self.invert:
            parts.append(_("inside band"))
        if self.match_on_unresolved:
            parts.append(_("unresolved matches"))
        return _("VarianceFromOriginal") + "(" + ", ".join(parts) + ")"


@dataclass
class GroupCondition:
    """
    An ordered group of child PipelineNodes evaluated as a unit.

    Each child's condition is evaluated independently and its result is stored
    in the shared node_results dict under the key ``"<outer_node>/<child_name>"``.
    The group's own boolean result is OR (any child matched) or AND (all matched).

    Child node on_match / on_no_match outcomes are intentionally ignored — routing
    is controlled by the outer pipeline node that holds this condition.
    """
    condition_type: ClassVar[str] = "group"
    VALID_OPERATORS: ClassVar[set] = {"OR", "AND"}

    operator: str = "OR"
    nodes: Optional[list] = None   # list[PipelineNode]

    def __post_init__(self):
        self.nodes = list(self.nodes) if self.nodes else []

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "operator": self.operator,
            "nodes": [n.to_dict() for n in self.nodes],
        }

    def summary(self) -> str:
        n = len(self.nodes)
        names = ", ".join(c.name for c in self.nodes[:3])
        suffix = f", +{n - 3}" if n > 3 else ""
        return f"Group({self.operator}: {names}{suffix})"

    def display_summary(self) -> str:
        n = len(self.nodes)
        names = ", ".join(c.name for c in self.nodes[:3])
        extra = _(" +{0}").format(n - 3) if n > 3 else ""
        return _("Group({0}: {1}{2})").format(self.operator, names, extra)


@dataclass
class GroupChildResultCondition:
    """
    Checks the stored result of a specific child node inside a prior group node.

    The runner stores child results under ``"<group_node_name>/<child_name>"``
    so this condition can look them up without any extra runtime state.
    """
    condition_type: ClassVar[str] = "group_child_result"

    group_node_name: str = ""
    child_node_name: str = ""
    expected_result: bool = True

    def to_dict(self) -> dict:
        return {
            "condition_type": self.condition_type,
            "group_node_name": self.group_node_name,
            "child_node_name": self.child_node_name,
            "expected_result": self.expected_result,
        }

    def summary(self) -> str:
        val = "True" if self.expected_result else "False"
        return f"GroupChild({self.group_node_name}/{self.child_node_name}={val})"

    def display_summary(self) -> str:
        val = _("yes") if self.expected_result else _("no")
        return _("GroupChild") + f"({self.group_node_name}/{self.child_node_name}={val})"


# Union type alias (informational only — Python does not enforce it at runtime)
NodeCondition = (
    EmbeddingCondition
    | ClassifierRankCondition
    | AudioClassifierRankCondition
    | PrototypeCondition
    | PromptCondition
    | FilenameContainsCondition
    | OcrTextCondition
    | LLMQuestionCondition
    | RecordColumnCondition
    | AlwaysCondition
    | MediaTypeCondition
    | LookaheadCondition
    | NodeResultCondition
    | CompositeCondition
    | BaseStemMatchCondition
    | UnknownSuffixCondition
    | RelatedImageCondition
    | VarianceFromOriginalCondition
    | GroupCondition
    | GroupChildResultCondition
)


def record_columns_used(conditions) -> List[str]:
    """Columns that RecordColumnConditions and LLM question column
    placeholders among *conditions* (each walked with iter_conditions) read, in first-use
    order."""
    columns: List[str] = []
    for root in conditions:
        for condition in iter_conditions(root):
            if isinstance(condition, RecordColumnCondition):
                used = [condition.column] if condition.column else []
            elif isinstance(condition, LLMQuestionCondition):
                used = condition.column_placeholders()
            else:
                used = []
            for column in used:
                if column not in columns:
                    columns.append(column)
    return columns


def iter_conditions(condition):
    """*condition* and every condition nested in it, through composites and
    the child nodes of groups."""
    yield condition
    if isinstance(condition, CompositeCondition):
        for sub in condition.sub_conditions:
            yield from iter_conditions(sub)
    elif isinstance(condition, GroupCondition):
        for child in condition.nodes:
            yield from iter_conditions(child.condition)
