"""
ClassifierPipeline: multi-node decision-tree classifier.

A ClassifierPipeline is an ordered list of PipelineNodes.  Each node holds a
single NodeCondition and two NodeOutcomes (on_match / on_no_match).  Execution
walks the list from the first node, branching or halting according to the
outcomes, and eventually returns a ClassifierActionType (or None for no action).

Storage lives in app_info_cache under "classifier_pipelines".  No existing
ClassifierAction or Prevalidation data is touched.

The condition and node data models live in classifier_pipeline_conditions and
classifier_pipeline_nodes; execution lives in classifier_pipeline_runner.  This
module holds the pipeline object itself, its profile-scoped subclass, and the
global store.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from Weidr.files.related_image import suffix_is_numeric
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.constants import ClassifierActionType, CompareMediaType, ImageGenerationType, SortBy
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

# Re-exported for backward compatibility: these types moved to the sibling
# modules above, but call sites across the app and test suite still import them
# from here, and this module remains the single import point for the whole
# pipeline model.  Keep both lists in sync when adding a condition type.
from Weidr.compare.dynamic_media_sampling import DEFAULT_RATIO, FrameSampling, normalize_ratio
from Weidr.compare.classifier_pipeline_conditions import (  # noqa: F401
    AlwaysCondition,
    AudioClassifierRankCondition,
    BaseStemMatchCondition,
    ClassifierRankCondition,
    CompositeCondition,
    EmbeddingCondition,
    FilenameContainsCondition,
    GroupChildResultCondition,
    GroupCondition,
    LLMQuestionCondition,
    LookaheadCondition,
    MediaTypeCondition,
    NodeCondition,
    NodeResultCondition,
    OcrTextCondition,
    PromptCondition,
    PrototypeCondition,
    RECORD_NUMBER_OPERATORS,
    RECORD_OPERATORS,
    RECORD_PRESENCE_OPERATORS,
    RecordColumnCondition,
    RelatedImageCondition,
    VarianceFromOriginalCondition,
    UnknownSuffixCondition,
    iter_conditions,
    parse_question_template,
    record_columns_used,
)
from Weidr.compare import example_pipelines
from Weidr.compare.classifier_pipeline_nodes import (  # noqa: F401
    NodeOutcome,
    OutcomeType,
    PipelineNode,
    _condition_from_dict,
)

logger = get_logger("classifier_pipeline")


def _group_child_keys(condition, prefix: str) -> set:
    """The "<prefix>/<child>" names under which the runner stores the results
    of the group children in *condition*, nested groups and composites
    included."""
    keys: set = set()
    if isinstance(condition, CompositeCondition):
        for sub in condition.sub_conditions:
            keys |= _group_child_keys(sub, prefix)
    elif isinstance(condition, GroupCondition):
        for child in condition.nodes:
            key = f"{prefix}/{child.name}"
            keys.add(key)
            keys |= _group_child_keys(child.condition, key)
    return keys


def is_rooted_path(path: str) -> bool:
    """True when *path* does not depend on the working directory: absolute,
    or on Windows starting at a drive or a root separator. os.path.isabs
    alone is False for "/x" on Windows from Python 3.13."""
    return (os.path.isabs(path) or path.startswith(("/", "\\"))
            or bool(os.path.splitdrive(path)[0]))


def resolve_pipeline_path(path: str, output_root: str) -> Optional[str]:
    """*path* as a pipeline run uses it: empty and rooted paths unchanged, a
    relative path joined onto *output_root*, or None when *path* is relative
    and *output_root* is empty or relative itself."""
    if not path or is_rooted_path(path):
        return path
    if not output_root or not is_rooted_path(output_root):
        return None
    return os.path.normpath(os.path.join(output_root, path))


# ---------------------------------------------------------------------------
# ClassifierPipeline
# ---------------------------------------------------------------------------

@dataclass(eq=False, repr=False)
class ClassifierPipeline:
    name: str = field(default_factory=lambda: _("New Pipeline"))
    description: str = ""
    nodes: Optional[list] = None      # list[PipelineNode]; defaulted in __post_init__
    default_action: Optional[ClassifierActionType] = None
    default_reject_action: Optional[ClassifierActionType] = None
    is_active: bool = True
    applies_to_media_types: Optional[list] = None   # list[CompareMediaType]; None = all types
    # ImageGenerationType to use for GENERATE actions; None inherits the application's
    # current global generation mode at run time.
    generation_type: Optional[ImageGenerationType] = None
    # When True (default), GENERATE actions include the current working directory as
    # the target directory in the Teikr request so generated files land there.
    move_to_working_dir: bool = True
    # Optional mapping of human-readable category name → filesystem suffix.
    # e.g. {"Apple": "_apple", "Banana": "_banana"}
    # The suffix values are the identifiers used by BaseStemMatchCondition / UnknownSuffixCondition.
    # BaseStemMatchCondition infers its overflow limit as len(category_map) + 1 when
    # max_stem_group_size is left at 0.
    category_map: dict = field(default_factory=dict)
    # The category that seed images (images whose file stem equals the base stem,
    # i.e. no suffix) belong to by default.  When set, the runner skips GENERATE
    # for this category when the image under evaluation is a seed, without needing
    # a ClassifierRankCondition seed guard in the node.  Must be a key present in
    # category_map (validated by validate()).  Empty string = feature disabled.
    seed_category: str = ""
    # The category whose file, not the seed, is the source each stem group is
    # evaluated on: a key of category_map, its value being the suffix. When
    # set, a run replaces the file it reached with the working-directory file
    # named base stem + that suffix, any separator run allowed before the
    # suffix ("x__fix"; the first of several). When there is none, the run
    # requests it from the seed and the other unfilled categories from it,
    # without evaluating node conditions (classifier_pipeline_runner.
    # _generate_missing_preferred). Kept apart from seed_category, which still
    # names what the seed itself represents. Empty string = feature disabled.
    preferred_target_category: str = ""
    # File order for batch runs (see Weidr.utils.constants.SortBy).  None = no sort --
    # gather_files' raw, unordered glob result is used as-is, which is the
    # fastest option for a large directory since it skips wrapping/sorting
    # entirely.
    run_sort_by: Optional[SortBy] = None
    # When True (default), a batch run shares one processed-stem set across all
    # files so each stem group is only evaluated once: derivatives of a stem
    # already handled are skipped without evaluation, and stem groups whose seed
    # cannot be located or is not filed are skipped instead of generating (see
    # classifier_pipeline_runner._resolve_stem_group).  Turn off for a pipeline
    # that must evaluate every file independently of its stem group.
    # Sort order does not affect correctness here -- a derivative never marks a
    # group done while its seed is still in the working directory -- but
    # SortBy.RELATED_IMAGE ascending lets derivatives skip earlier.
    dedupe_stem_groups: bool = True
    # When True, each evaluated file adds a decision record (per-node matched
    # flag and score, plus the action that fired) to the run's PipelineRunReport,
    # which the run dump then persists.  Off by default: the records are one per
    # file and are held in memory until the dump is written.
    record_node_verdicts: bool = False
    # After a run over a CSV/TSV file list, write the new path of each listed
    # file a MOVE action moved into the list file's column named after its
    # path column (Weidr.files.file_list_source.record_moves_in_list), so the list
    # still finds the files when it is loaded again.
    record_moves_in_list: bool = True
    # Absolute directory that relative directories in the pipeline resolve
    # against: MOVE/COPY targets and condition search directories. With it
    # empty, a relative directory is a validation error; at run time a
    # relative MOVE/COPY is skipped and a relative search is a no-match.
    output_root: str = ""
    # Dynamic media (video, GIF, PDF, ePub) in image-content conditions
    # (classifier rank, embedding, prototype): the share of frames/pages
    # sampled, and the share of those samples that must match. Same meaning and
    # defaults as a classifier action's dynamic_content_* ratios.
    dynamic_content_sample_ratio: float = DEFAULT_RATIO
    dynamic_content_positive_ratio: float = DEFAULT_RATIO

    def __post_init__(self):
        self.dynamic_content_sample_ratio = normalize_ratio(self.dynamic_content_sample_ratio)
        self.dynamic_content_positive_ratio = normalize_ratio(self.dynamic_content_positive_ratio)
        if self.nodes is None:
            self.nodes = []
        if self.applies_to_media_types is not None:
            coerced = [
                mt if isinstance(mt, CompareMediaType) else CompareMediaType(mt)
                for mt in self.applies_to_media_types
            ]
            self.applies_to_media_types = coerced if coerced else None

    def resolve_path(self, path: str) -> Optional[str]:
        """*path* resolved against output_root (see resolve_pipeline_path)."""
        return resolve_pipeline_path(path, self.output_root)

    def media_type_allowed(self, path: str) -> bool:
        """Return False when applies_to_media_types is set and path's type is not in it."""
        if self.applies_to_media_types is None:
            return True
        from Weidr.utils.media_utils import get_media_type_for_path
        return get_media_type_for_path(path) in self.applies_to_media_types

    @staticmethod
    def _record_column_errors(node_name: str, condition: RecordColumnCondition) -> list:
        from Weidr.compare.record_values import parse_number
        import re

        errors = []
        if not condition.column:
            errors.append(_("Node {0}: the column condition names no column.").format(node_name))
        if condition.operator not in RECORD_OPERATORS:
            errors.append(_("Node {0}: unknown column operator {1}.").format(node_name, condition.operator))
            return errors
        if condition.operator in RECORD_PRESENCE_OPERATORS:
            return errors
        values = condition.value if condition.operator == "one_of" else [condition.value]
        if not [v for v in values if str(v).strip()]:
            errors.append(_("Node {0}: the column condition has no value.").format(node_name))
        elif condition.operator == "matches":
            try:
                re.compile(str(condition.value))
            except re.error as e:
                errors.append(_("Node {0}: invalid regular expression: {1}").format(node_name, e))
        elif condition.operator in RECORD_NUMBER_OPERATORS and parse_number(condition.value) is None:
            errors.append(_("Node {0}: {1} is not a number.").format(node_name, condition.value))
        return errors

    def record_columns(self) -> list:
        """Columns the pipeline's column conditions and LLM question
        placeholders read, in first-use order."""
        return record_columns_used(node.condition for node in self.nodes)

    def uses_record_values(self) -> bool:
        return bool(self.record_columns())

    def uses_llm_question(self) -> bool:
        return any(
            isinstance(condition, LLMQuestionCondition)
            for node in self.nodes
            for condition in iter_conditions(node.condition)
        )

    def uses_llm(self) -> bool:
        """An LLM question or a rank condition on an LLM classifier."""
        from Weidr.image.image_classifier_manager import image_classifier_manager

        return self.uses_llm_question() or any(
            isinstance(condition, ClassifierRankCondition)
            and image_classifier_manager.is_llm_classifier(condition.classifier_name)
            for node in self.nodes
            for condition in iter_conditions(node.condition)
        )

    def _ocr_node_names(self) -> list[str]:
        """Enabled nodes with an OCR condition, nested ones included."""
        return [
            node.name for node in self.nodes
            if node.enabled and any(
                isinstance(condition, OcrTextCondition) for condition in iter_conditions(node.condition))
        ]

    def _ocr_unavailable_errors(self) -> list[str]:
        names = self._ocr_node_names()
        if not names:
            return []
        from Weidr.image.ocr_results import ocr_unavailable_reason
        reason = ocr_unavailable_reason()
        if reason is None:
            return []
        return [_("Node {0}: text can't be recognized: {1}.").format(name, reason) for name in names]

    def __eq__(self, other):
        return isinstance(other, ClassifierPipeline) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    def has_generate_action(self) -> bool:
        """True if any enabled node can produce a GENERATE action on match or no-match."""
        for node in self.nodes:
            if not node.enabled:
                continue
            for outcome in (node.on_match, node.on_no_match):
                if outcome is not None and outcome.action_type == ClassifierActionType.GENERATE:
                    return True
        return False

    def sort_files_for_run(self, files: list) -> list:
        """
        Order *files* (already gathered, e.g. by Weidr.compare.base_compare.gather_files)
        per run_sort_by before a batch run.

        Returns *files* unchanged when run_sort_by is unset (the default) --
        the fastest option for a large directory, since it skips wrapping
        every path in a SortableFile and sorting entirely, keeping
        gather_files' raw, unordered glob result as-is.
        """
        if self.run_sort_by is None or not files:
            return files
        from Weidr.files.file_browser import FileBrowser
        from Weidr.files.sortable_file import SortableFile
        file_browser = FileBrowser(directory="", recursive=False, sort_by=self.run_sort_by)
        sortable_files = [SortableFile(f) for f in files]
        return file_browser.get_sorted_files(sortable_files)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> list[str]:
        """
        Return a list of error strings (empty list = valid).

        Checks:
        - No duplicate node names
        - GOTO targets exist and are forward references
        - NodeResultCondition references name a node earlier in the list
        - ClassifierRankCondition classifier names are registered (lazy — skipped if
          image_classifier_manager is not yet loaded)
        - LookaheadCondition names resolve
        - seed_category, when set, must be a key in category_map
        - preferred_target_category, when set, must be a key in category_map,
          differ from seed_category, and have dedupe_stem_groups on
        """
        errors: list[str] = []
        if not self.name.strip():
            errors.append(_("Pipeline name is empty."))

        if self.seed_category:
            if not self.category_map:
                errors.append(
                    _("seed_category '{0}' is set but category_map is empty.").format(
                        self.seed_category
                    )
                )
            elif self.seed_category not in self.category_map:
                errors.append(
                    _("seed_category '{0}' is not a key in category_map.").format(
                        self.seed_category
                    )
                )

        if self.preferred_target_category:
            errors.extend(self._preferred_target_category_errors())

        if self.output_root and not is_rooted_path(self.output_root):
            errors.append(
                _("Output root {0} is not an absolute path.").format(self.output_root)
            )

        for category, suffix in self.category_map.items():
            if suffix_is_numeric(suffix):
                errors.append(
                    _("category_map entry '{0}': suffix '{1}' is purely numeric and cannot be used as a suffix.").format(
                        category, suffix
                    )
                )

        node_names: list[str] = []
        seen_names: set[str] = set()
        for node in self.nodes:
            if not node.name.strip():
                errors.append(_("A node has an empty name."))
            elif node.name in seen_names:
                errors.append(_("Duplicate node name: {0}.").format(node.name))
            else:
                seen_names.add(node.name)
            node_names.append(node.name)

        all_names = set(node_names)

        for i, node in enumerate(self.nodes):
            defined_before = set(node_names[:i])

            for outcome in (node.on_match, node.on_no_match):
                if outcome.outcome_type == OutcomeType.GOTO:
                    if not outcome.target_node:
                        errors.append(_("Node {0}: GOTO has no target.").format(node.name))
                    elif outcome.target_node not in all_names:
                        errors.append(
                            _("Node {0}: GOTO target {1} does not exist.").format(
                                node.name, outcome.target_node
                            )
                        )
                    else:
                        target_idx = node_names.index(outcome.target_node)
                        if target_idx <= i:
                            errors.append(
                                _("Node {0}: GOTO target {1} must be a later node (cycle prevention).").format(
                                    node.name, outcome.target_node
                                )
                            )
                if outcome.outcome_type.requires_action and outcome.action_type is None:
                    errors.append(
                        _("Node {0}: {1} outcome has no action_type.").format(
                            node.name, outcome.outcome_type.display()
                        )
                    )
                if (outcome.outcome_type.requires_action
                        and outcome.action_type is not None
                        and outcome.action_type.requires_target_directory()
                        and self.resolve_path(outcome.action_modifier) is None):
                    errors.append(self._unresolved_directory_error(node.name, outcome.action_modifier))

            errors.extend(
                self._validate_condition(node.condition, node.name, defined_before)
            )

            # RelatedImageCondition/GENERATE outcome consistency
            if isinstance(node.condition, RelatedImageCondition):
                for outcome in (node.on_match, node.on_no_match):
                    if (outcome.outcome_type.requires_action
                            and outcome.action_type == ClassifierActionType.GENERATE
                            and outcome.action_modifier != node.condition.edit_suffix):
                        errors.append(
                            _("Node {0}: RelatedImageCondition.edit_suffix ({1}) must match the GENERATE outcome's action_modifier ({2}).").format(
                                node.name, node.condition.edit_suffix, outcome.action_modifier
                            )
                        )

        return errors

    def run_errors(self) -> list[str]:
        """What keeps the pipeline from running or being activated here:
        validate()'s errors, and optional software missing on this machine.
        The latter doesn't keep the pipeline from being saved, where
        validate_warnings() reports it."""
        return self.validate() + self._ocr_unavailable_errors()

    def _preferred_target_category_errors(self) -> list[str]:
        category = self.preferred_target_category
        errors: list[str] = []
        if not self.category_map:
            errors.append(
                _("preferred_target_category '{0}' is set but category_map is empty.").format(category)
            )
        elif category not in self.category_map:
            errors.append(
                _("preferred_target_category '{0}' is not a key in category_map.").format(category)
            )
        if category == self.seed_category:
            errors.append(
                _("preferred_target_category '{0}' must differ from seed_category.").format(category)
            )
        if not self.dedupe_stem_groups:
            # Without it every member of a stem group would evaluate the same
            # preferred file again and generate from it again.
            errors.append(
                _("preferred_target_category '{0}' requires dedupe_stem_groups.").format(category)
            )
        return errors

    def preferred_target_suffix(self) -> str:
        """Suffix of preferred_target_category, or "" when the feature is off."""
        if not self.preferred_target_category:
            return ""
        return self.category_map.get(self.preferred_target_category, "")

    def _validate_condition(self, condition, node_name: str,
                            defined_before: set[str]) -> list[str]:
        errors: list[str] = []

        if isinstance(condition, NodeResultCondition):
            if not condition.node_name:
                errors.append(_("Node {0}: NodeResultCondition has no node_name.").format(node_name))
            elif condition.node_name not in defined_before:
                errors.append(
                    _("Node {0}: NodeResultCondition references {1} which is not a prior node.").format(
                        node_name, condition.node_name
                    )
                )

        elif isinstance(condition, ClassifierRankCondition):
            if not condition.classifier_name:
                errors.append(
                    _("Node {0}: ClassifierRankCondition has no classifier_name.").format(node_name)
                )
            else:
                try:
                    from Weidr.image.image_classifier_manager import image_classifier_manager
                    names = image_classifier_manager.get_model_names()
                    if names and condition.classifier_name not in names:
                        errors.append(
                            _("Node {0}: classifier {1} is not registered.").format(
                                node_name, condition.classifier_name
                            )
                        )
                except Exception:
                    pass  # manager not available during unit tests — skip
            if condition.min_rank < 1:
                errors.append(_("Node {0}: min_rank must be ≥ 1.").format(node_name))
            if condition.max_rank < condition.min_rank:
                errors.append(_("Node {0}: max_rank must be ≥ min_rank.").format(node_name))

        elif isinstance(condition, AudioClassifierRankCondition):
            if not condition.classifier_name:
                errors.append(
                    _("Node {0}: AudioClassifierRankCondition has no classifier_name.").format(node_name)
                )
            else:
                try:
                    from Weidr.image.audio_classifier_manager import audio_classifier_manager
                    names = audio_classifier_manager.get_model_names()
                    if names and condition.classifier_name not in names:
                        errors.append(
                            _("Node {0}: audio classifier {1} is not registered.").format(
                                node_name, condition.classifier_name
                            )
                        )
                except Exception:
                    pass  # manager not available during unit tests — skip
            if condition.min_rank < 1:
                errors.append(_("Node {0}: min_rank must be ≥ 1.").format(node_name))
            if condition.max_rank < condition.min_rank:
                errors.append(_("Node {0}: max_rank must be ≥ min_rank.").format(node_name))

        elif isinstance(condition, VarianceFromOriginalCondition):
            if not (0.0 <= condition.min_similarity <= 1.0):
                errors.append(
                    _("Node {0}: min_similarity must be between 0 and 1.").format(node_name)
                )
            if not (0.0 <= condition.max_similarity <= 1.0):
                errors.append(
                    _("Node {0}: max_similarity must be between 0 and 1.").format(node_name)
                )
            elif condition.max_similarity < condition.min_similarity:
                errors.append(
                    _("Node {0}: max_similarity ({1}) must be ≥ min_similarity ({2}).").format(
                        node_name, condition.max_similarity, condition.min_similarity
                    )
                )
            try:
                from Weidr.compare.embedding_capture import embedding_capture_modes
                mode_names = [m.name for m in embedding_capture_modes()]
                if condition.compare_mode not in mode_names:
                    errors.append(
                        _("Node {0}: {1} is not an embedding compare mode.").format(
                            node_name, condition.compare_mode
                        )
                    )
            except Exception:
                pass  # embedding modules not importable during unit tests — skip

        elif isinstance(condition, FilenameContainsCondition):
            if not condition.patterns:
                errors.append(
                    _("Node {0}: FilenameContainsCondition has no patterns.").format(node_name)
                )

        elif isinstance(condition, LLMQuestionCondition):
            if not condition.question:
                errors.append(_("Node {0}: LLM question is empty.").format(node_name))
            else:
                try:
                    parse_question_template(condition.question)
                except ValueError as e:
                    errors.append(_("Node {0}: LLM question: {1}").format(node_name, e))
                else:
                    errors.extend(self._node_reference_errors(node_name, condition, defined_before))

        elif isinstance(condition, RecordColumnCondition):
            errors.extend(self._record_column_errors(node_name, condition))

        elif isinstance(condition, MediaTypeCondition):
            if not condition.media_types:
                errors.append(
                    _("Node {0}: MediaTypeCondition has no media_types.").format(node_name)
                )

        elif isinstance(condition, LookaheadCondition):
            if not condition.lookahead_name:
                errors.append(_("Node {0}: LookaheadCondition has no lookahead_name.").format(node_name))
            else:
                try:
                    from Weidr.compare.lookahead import Lookahead
                    if Lookahead.get_lookahead_by_name(condition.lookahead_name) is None:
                        errors.append(
                            _("Node {0}: lookahead {1} is not defined.").format(
                                node_name, condition.lookahead_name
                            )
                        )
                except Exception:
                    pass

        elif isinstance(condition, BaseStemMatchCondition):
            errors.extend(self._search_directory_errors(
                node_name, condition.search_directory,
                _("Node {0}: BaseStemMatchCondition.search_directory ({1}) is not a valid directory."),
            ))

        elif isinstance(condition, UnknownSuffixCondition):
            errors.extend(self._search_directory_errors(
                node_name, condition.search_directory,
                _("Node {0}: UnknownSuffixCondition.search_directory ({1}) is not a valid directory."),
            ))

        elif isinstance(condition, RelatedImageCondition):
            if not condition.edit_suffix:
                errors.append(_("Node {0}: RelatedImageCondition has no edit_suffix.").format(node_name))
            errors.extend(self._search_directory_errors(
                node_name, condition.search_directory,
                _("Node {0}: RelatedImageCondition.search_directory ({1}) is not a valid directory."),
            ))

        elif isinstance(condition, CompositeCondition):
            if condition.operator not in CompositeCondition.VALID_OPERATORS:
                errors.append(
                    _("Node {0}: unknown composite operator {1}.").format(node_name, condition.operator)
                )
            n = len(condition.sub_conditions)
            if condition.operator == "NOT" and n != 1:
                errors.append(
                    _("Node {0}: NOT requires exactly 1 sub-condition, got {1}.").format(node_name, n)
                )
            if condition.operator == "XOR" and n != 2:
                errors.append(
                    _("Node {0}: XOR requires exactly 2 sub-conditions, got {1}.").format(node_name, n)
                )
            if condition.operator in ("AND", "OR") and n < 1:
                # Unlike NOT (fixed arity 1) and XOR (fixed arity 2), AND/OR
                # generalize to any operand count: all([x]) == x and
                # any([x]) == x, so a single sub-condition is well-defined
                # (just redundant) rather than invalid. Only an empty list
                # has no sub-condition to evaluate at all.
                errors.append(
                    _("Node {0}: {1} requires at least 1 sub-condition, got {2}.").format(
                        node_name, condition.operator, n
                    )
                )
            for sub in condition.sub_conditions:
                errors.extend(self._validate_condition(sub, node_name, defined_before))

        elif isinstance(condition, GroupCondition):
            if condition.operator not in GroupCondition.VALID_OPERATORS:
                errors.append(
                    _("Node {0}: GroupCondition has unknown operator {1}.").format(
                        node_name, condition.operator
                    )
                )
            if not condition.nodes:
                errors.append(_("Node {0}: GroupCondition has no child nodes.").format(node_name))
            else:
                seen_children: set[str] = set()
                earlier_siblings: set[str] = set()
                for child in condition.nodes:
                    if not child.name.strip():
                        errors.append(
                            _("Node {0}: GroupCondition child has an empty name.").format(node_name)
                        )
                    elif child.name in seen_children:
                        errors.append(
                            _("Node {0}: GroupCondition duplicate child name {1}.").format(
                                node_name, child.name
                            )
                        )
                    else:
                        seen_children.add(child.name)
                    child_key = f"{node_name}/{child.name}"
                    # Children are evaluated in order, so a child can read
                    # its earlier siblings' results.
                    errors.extend(
                        self._validate_condition(child.condition, child_key,
                                                 defined_before | earlier_siblings)
                    )
                    earlier_siblings.add(child_key)

        elif isinstance(condition, GroupChildResultCondition):
            if not condition.group_node_name:
                errors.append(
                    _("Node {0}: GroupChildResultCondition has no group_node_name.").format(node_name)
                )
            if not condition.child_node_name:
                errors.append(
                    _("Node {0}: GroupChildResultCondition has no child_node_name.").format(node_name)
                )
            if condition.group_node_name and condition.group_node_name not in defined_before:
                errors.append(
                    _("Node {0}: GroupChildResultCondition references group {1} which is not a prior node.").format(
                        node_name, condition.group_node_name
                    )
                )

        return errors

    def _node_reference_errors(self, node_name: str, condition: LLMQuestionCondition,
                               defined_before: set[str]) -> list[str]:
        """Errors for {node:…}/{score:…} placeholders that name no node
        evaluated before *node_name*: a prior node, a child of a prior group
        ("Group/Child"), or an earlier sibling in *defined_before*."""
        errors: list[str] = []
        known = set(defined_before)
        for node in self.nodes:
            if node.name in defined_before:
                known |= _group_child_keys(node.condition, node.name)
        braced = any("{" in name or "}" in name for name in known)
        for _kind, name in condition.node_references():
            if not name:
                errors.append(_("Node {0}: an LLM question placeholder names no node.").format(node_name))
            elif name not in known:
                if braced:
                    errors.append(_("Node {0}: the LLM question names {1}, which is not an earlier node; "
                                    "a node whose name has braces can't be named.").format(node_name, name))
                else:
                    errors.append(_("Node {0}: the LLM question names {1}, which is not an earlier "
                                    "node.").format(node_name, name))
        return errors

    def _unresolved_directory_error(self, node_name: str, directory: str) -> str:
        return _("Node {0}: {1} is a relative path and the pipeline has no absolute output root.").format(
            node_name, directory
        )

    def _search_directory_errors(self, node_name: str, directory: str,
                                 not_a_directory_message: str) -> list[str]:
        """Errors for a condition's search_directory: unresolvable, or not an
        existing directory once resolved. *not_a_directory_message* takes the
        node name and the resolved directory."""
        if not directory:
            return []
        resolved = self.resolve_path(directory)
        if resolved is None:
            return [self._unresolved_directory_error(node_name, directory)]
        if not os.path.isdir(resolved):
            return [not_a_directory_message.format(node_name, resolved)]
        return []

    # ------------------------------------------------------------------
    # Category-map suffix warnings (non-blocking)
    # ------------------------------------------------------------------

    def validate_warnings(self) -> list[str]:
        """Return non-blocking warning strings for category/suffix mismatches.

        Checks:
        - BaseStemMatchCondition.suffix_filter and UnknownSuffixCondition.expected_suffixes
          values that are not present in category_map (only when category_map is non-empty).
        - ClassifierRankCondition nodes that have inherit_categories=True but the pipeline
          has no category_map to inherit from.
        - dedupe_stem_groups without a seeds-first run order on a generating pipeline
          (see _warn_dedupe_without_seed_first_sort).
        - NodeResultCondition references that can never hold
          (see _warn_unreachable_node_results).
        - OCR nodes while text recognition is unavailable on this machine.
        """
        known = set(self.category_map.values())
        warnings: list[str] = []
        for node in self.nodes:
            self._collect_suffix_warnings(node.condition, node.name, known, warnings)
        self._warn_dedupe_without_seed_first_sort(warnings)
        self._warn_unreachable_node_results(warnings)
        warnings.extend(self._ocr_unavailable_errors())
        return warnings

    def _warn_unreachable_node_results(self, warnings: list) -> None:
        """Warn for a NodeResultCondition expecting the verdict of an earlier
        node whose outcome for that verdict ends the run: a later node is only
        evaluated when the referenced one did not end it, so the reference
        never holds."""
        ends_run = (OutcomeType.EXECUTE, OutcomeType.ACCEPT, OutcomeType.REJECT)
        by_name = {n.name: n for n in self.nodes}

        def node_results(condition):
            if isinstance(condition, NodeResultCondition):
                yield condition
            elif isinstance(condition, CompositeCondition):
                for sub in condition.sub_conditions:
                    yield from node_results(sub)
            elif isinstance(condition, GroupCondition):
                for child in condition.nodes:
                    yield from node_results(child.condition)

        for node in self.nodes:
            for ref in node_results(node.condition):
                referenced = by_name.get(ref.node_name)
                if referenced is None or referenced is node:
                    continue
                if ref.expected_result and referenced.on_match.outcome_type in ends_run:
                    warnings.append(_(
                        "Node {0}: requires a match of {1}, but a match of {1} ends the run, "
                        "so this never holds."
                    ).format(node.name, ref.node_name))
                elif not ref.expected_result and referenced.on_no_match.outcome_type in ends_run:
                    warnings.append(_(
                        "Node {0}: requires a no-match of {1}, but a no-match of {1} ends the run, "
                        "so this never holds."
                    ).format(node.name, ref.node_name))

    def _warn_dedupe_without_seed_first_sort(self, warnings: list) -> None:
        """Warn when stem-group dedup is on but the run order does not put seeds first.

        Dedup evaluates only the first file of each stem group, so which file
        that is decides what the run does.  For a generating pipeline the
        difference is concrete: reached seed-first, a stem group generates only
        its missing categories; reached derivative-first, the derivative
        generates every category it is not itself a variant of -- including a
        duplicate of its own category, since should_run_generate_action only
        counts files downstream of the file being evaluated and a derivative has
        none.  The seed is still evaluated afterwards (a derivative does not mark
        the group done while its seed is present), so those generations are
        duplicates rather than replacements.

        SortBy.RELATED_IMAGE ascending groups each stem's files together with the
        seed first, which is why it is the order to pair with dedup.

        Scoped to pipelines that can generate: that is where the ordering changes
        which actions are dispatched, and warning on every saved pipeline for a
        difference most of them cannot exhibit would be noise.

        Not raised with preferred_target_category set: every stem group is then
        handled through its preferred file and marked done, whichever member is
        reached first, so the order cannot change what is generated.
        """
        if not self.dedupe_stem_groups:
            return
        if self.preferred_target_suffix():
            return
        if self.run_sort_by is SortBy.RELATED_IMAGE:
            return
        if not self.has_generate_action():
            return
        warnings.append(
            _("Stem-group dedup is on but the run sort order is not '{0}'. Whichever "
              "file of a stem group is reached first is the only one evaluated, so a "
              "derivative reached before its seed can generate duplicates. Set the run "
              "sort order to '{0}', or turn off stem-group dedup.").format(
                SortBy.RELATED_IMAGE.get_text()
            )
        )

    def _collect_suffix_warnings(
        self, condition, node_name: str, known_suffixes: set, warnings: list
    ) -> None:
        if isinstance(condition, ClassifierRankCondition):
            if condition.inherit_categories and not known_suffixes:
                warnings.append(
                    _("Node {0}: ClassifierRankCondition has inherit_categories=True but the pipeline has no category map — condition will match nothing.").format(node_name)
                )
        elif isinstance(condition, AudioClassifierRankCondition):
            if condition.inherit_categories and not known_suffixes:
                warnings.append(
                    _("Node {0}: AudioClassifierRankCondition has inherit_categories=True but the pipeline has no category map — condition will match nothing.").format(node_name)
                )
        elif isinstance(condition, BaseStemMatchCondition):
            if known_suffixes:
                for sf in condition.suffix_filter:
                    if sf not in known_suffixes:
                        warnings.append(
                            _("Node {0}: suffix filter {1} is not in the pipeline's category map.").format(node_name, sf)
                        )
        elif isinstance(condition, UnknownSuffixCondition):
            if known_suffixes:
                for sf in condition.expected_suffixes:
                    if sf not in known_suffixes:
                        warnings.append(
                            _("Node {0}: expected suffix {1} is not in the pipeline's category map.").format(node_name, sf)
                        )
        elif isinstance(condition, VarianceFromOriginalCondition):
            # A band this wide admits almost everything, so the node fires for
            # almost nothing. It can come from misreading the semantics: it is
            # a band of ACCEPTABLE similarity, not of rejected similarity.
            if condition.max_similarity - condition.min_similarity > 0.9:
                warnings.append(
                    _("Node {0}: similarity band {1}-{2} is very wide — the condition will rarely fire.").format(
                        node_name, condition.min_similarity, condition.max_similarity
                    )
                )
        elif isinstance(condition, CompositeCondition):
            for sub in condition.sub_conditions:
                self._collect_suffix_warnings(sub, node_name, known_suffixes, warnings)
        elif isinstance(condition, GroupCondition):
            for child in condition.nodes:
                self._collect_suffix_warnings(
                    child.condition, f"{node_name}/{child.name}", known_suffixes, warnings
                )

    # ------------------------------------------------------------------
    # Flow preview (plain text, no Qt dependency)
    # ------------------------------------------------------------------

    def flow_summary(self) -> str:
        """Multi-line summary: one node per two lines, suitable for a scrollable list cell."""
        if not self.nodes:
            return _("(empty)")
        _LABELS = {
            "embedding": _("Embedding"),
            "classifier_rank": _("ClsRank"),
            "audio_classifier_rank": _("AudioClsRank"),
            "prototype": _("Prototype"),
            "prompt": _("Prompt"),
            "always": _("Always"),
            "lookahead": _("Lookahead"),
            "node_result": _("NodeResult"),
            "composite": _("Composite"),
            "group": _("Group"),
            "group_child_result": _("GroupChild"),
        }
        lines = []
        for node in self.nodes:
            cond_type = getattr(node.condition, "condition_type", "")
            if cond_type == "group":
                op = getattr(node.condition, "operator", "OR")
                n = len(getattr(node.condition, "nodes", []))
                cond_label = _("Group ({0}, {1} children)").format(op, n)
            else:
                cond_label = _LABELS.get(cond_type, cond_type)
            lines.append(f"{node.name} [{cond_label}]")
            lines.append(
                f"  ✓ {node.on_match.display_summary()}  ✗ {node.on_no_match.display_summary()}"
            )
        if self.default_action:
            lines.append(_("(end) → {0}").format(self.default_action.get_translation()))
        return "\n".join(lines)

    def flow_preview(self) -> str:
        if not self.nodes:
            return _("(no nodes)")
        lines: list[str] = []
        for node in self.nodes:
            lines.append(f"[{node.name}: {node.condition_summary()}]")
            if isinstance(node.condition, GroupCondition):
                op = node.condition.operator
                for child in node.condition.nodes:
                    lines.append(f"  {'·'} {child.name}: {child.condition_summary()}")
                lines.append(_("  ({0} of {1} children)").format(op, len(node.condition.nodes)))
            lines.append(f"  ✓ → {node.on_match.display_summary()}")
            lines.append(f"  ✗ → {node.on_no_match.display_summary()}")
            lines.append("")
        if self.default_action:
            lines.append(_("(end) → {0}").format(self.default_action.get_translation()))
        return "\n".join(lines).rstrip()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "description": self.description,
            "nodes": [n.to_dict() for n in self.nodes],
            "default_action": self.default_action.value if self.default_action else None,
            "default_reject_action": (
                self.default_reject_action.value if self.default_reject_action else None
            ),
            "is_active": self.is_active,
            "applies_to_media_types": (
                [mt.value for mt in self.applies_to_media_types]
                if self.applies_to_media_types is not None else None
            ),
            "generation_type": self.generation_type.value if self.generation_type else None,
            "move_to_working_dir": self.move_to_working_dir,
        }
        if self.category_map:
            d["category_map"] = dict(self.category_map)
        if self.seed_category:
            d["seed_category"] = self.seed_category
        if self.preferred_target_category:
            d["preferred_target_category"] = self.preferred_target_category
        if self.run_sort_by:
            # The member name: SortBy values are translated text, which would
            # tie the saved pipeline to the locale it was saved under.
            d["run_sort_by"] = self.run_sort_by.name
        # Both written only when set away from their default, so a config saved
        # before these fields existed round-trips unchanged.
        if not self.dedupe_stem_groups:
            d["dedupe_stem_groups"] = False
        if self.record_node_verdicts:
            d["record_node_verdicts"] = True
        if not self.record_moves_in_list:
            d["record_moves_in_list"] = False
        if self.output_root:
            d["output_root"] = self.output_root
        if self.dynamic_content_sample_ratio != DEFAULT_RATIO:
            d["dynamic_content_sample_ratio"] = self.dynamic_content_sample_ratio
        if self.dynamic_content_positive_ratio != DEFAULT_RATIO:
            d["dynamic_content_positive_ratio"] = self.dynamic_content_positive_ratio
        return d

    def frame_sampling(self) -> FrameSampling:
        """Sampling settings for dynamic media in this pipeline's conditions."""
        return FrameSampling(self.dynamic_content_sample_ratio, self.dynamic_content_positive_ratio)

    @staticmethod
    def from_dict(d: dict) -> "ClassifierPipeline":
        def _opt_action(val):
            if not val:
                return None
            return ClassifierActionType[val] if isinstance(val, str) else val

        def _opt_sort_by(val):
            if not val:
                return None
            if not isinstance(val, str):
                return val
            return SortBy.get(val)  # also accepts the translated text older configs stored

        raw_map = d.get("category_map")
        if raw_map is None:
            # Backward compat: old "categories" list → identity map (name == suffix)
            raw_map = {s: s for s in d.get("categories", [])}

        return ClassifierPipeline(
            name=d.get("name", _("New Pipeline")),
            description=d.get("description", ""),
            nodes=[PipelineNode.from_dict(n) for n in d.get("nodes", [])],
            default_action=_opt_action(d.get("default_action")),
            default_reject_action=_opt_action(d.get("default_reject_action")),
            is_active=d.get("is_active", True),
            applies_to_media_types=d.get("applies_to_media_types"),
            generation_type=(
                ImageGenerationType.get(d["generation_type"])
                if d.get("generation_type") else None
            ),
            category_map=raw_map,
            seed_category=d.get("seed_category", ""),
            preferred_target_category=d.get("preferred_target_category", ""),
            run_sort_by=_opt_sort_by(d.get("run_sort_by")),
            move_to_working_dir=d.get("move_to_working_dir", True),
            dedupe_stem_groups=d.get("dedupe_stem_groups", True),
            record_node_verdicts=d.get("record_node_verdicts", False),
            record_moves_in_list=d.get("record_moves_in_list", True),
            output_root=d.get("output_root", ""),
            dynamic_content_sample_ratio=d.get("dynamic_content_sample_ratio", DEFAULT_RATIO),
            dynamic_content_positive_ratio=d.get("dynamic_content_positive_ratio", DEFAULT_RATIO),
        )


# ---------------------------------------------------------------------------
# PrevalidationPipeline — profile-scoped subclass (mirrors Prevalidation)
# ---------------------------------------------------------------------------

@dataclass(eq=False, repr=False)
class PrevalidationPipeline(ClassifierPipeline):
    """
    A ClassifierPipeline that is scoped to a DirectoryProfile, allowing it to
    participate in the prevalidation pass (Phase 5 integration).
    """

    profile_name: Optional[str] = None

    # Runtime-only: populated by update_profile_instance(), never serialized
    profile: object = field(init=False, default=None)
    _profile_missing_logged: bool = field(init=False, default=False)

    def __post_init__(self):
        super().__post_init__()

    def validate_warnings(self) -> list[str]:
        """The pipeline's warnings, and one when OCR is the first check."""
        warnings = super().validate_warnings()
        first = next((node for node in self.nodes if node.enabled), None)
        if first is not None and first.name in self._ocr_node_names():
            warnings.append(
                _("Node {0}: text is recognized in every file you browse to, which can take seconds "
                  "per file and loads the GPU. A cheaper node before it (e.g. a classifier) can "
                  "limit this to the files that need it.").format(first.name)
            )
        return warnings

    def update_profile_instance(self, profile_name: Optional[str] = None) -> None:
        name = profile_name or self.profile_name
        self.profile_name = name
        self.profile = None
        self.resolve_profile()

    def resolve_profile(self) -> None:
        """Point ``profile`` at the registered DirectoryProfile named by
        ``profile_name``; failing that, keep a held profile that is still
        registered (it can be set with no ``profile_name``).

        Anything else leaves ``profile`` None with ``profile_name`` set (taken
        from the held profile if there was none), which gating treats as
        matching no directory, so a pipeline never widens to global scope.
        """
        from Weidr.files.directory_profile import DirectoryProfile
        had_profile = self.profile is not None
        self.profile, self.profile_name = DirectoryProfile.resolve_reference(
            self.profile_name, self.profile
        )
        if self.profile is None and self.profile_name and (had_profile or not self._profile_missing_logged):
            logger.error(_("Prevalidation pipeline {0} is scoped to profile {1}, which does not exist. "
                           "It will not run until that profile exists again or the pipeline is saved "
                           "with another profile.").format(self.name, self.profile_name))
            self._profile_missing_logged = True
        elif self.profile is not None:
            self._profile_missing_logged = False

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["profile_name"] = self.profile_name
        d["pipeline_class"] = "prevalidation"
        return d

    @staticmethod
    def from_dict(d: dict) -> "PrevalidationPipeline":
        def _opt_action(val):
            if not val:
                return None
            return ClassifierActionType[val] if isinstance(val, str) else val

        raw_map = d.get("category_map")
        if raw_map is None:
            raw_map = {s: s for s in d.get("categories", [])}

        return PrevalidationPipeline(
            profile_name=d.get("profile_name"),
            name=d.get("name", _("New Pipeline")),
            description=d.get("description", ""),
            nodes=[PipelineNode.from_dict(n) for n in d.get("nodes", [])],
            default_action=_opt_action(d.get("default_action")),
            default_reject_action=_opt_action(d.get("default_reject_action")),
            is_active=d.get("is_active", True),
            applies_to_media_types=d.get("applies_to_media_types"),
            category_map=raw_map,
            dedupe_stem_groups=d.get("dedupe_stem_groups", True),
            record_node_verdicts=d.get("record_node_verdicts", False),
            record_moves_in_list=d.get("record_moves_in_list", True),
            output_root=d.get("output_root", ""),
            dynamic_content_sample_ratio=d.get("dynamic_content_sample_ratio", DEFAULT_RATIO),
            dynamic_content_positive_ratio=d.get("dynamic_content_positive_ratio", DEFAULT_RATIO),
        )


# ---------------------------------------------------------------------------
# ClassifierPipelines — global storage manager
# ---------------------------------------------------------------------------

_CACHE_KEY = "classifier_pipelines"

CATEGORY_FILL_EXAMPLE_FILE = "category_fill.json"


class ClassifierPipelines:
    pipelines: list[ClassifierPipeline] = []
    _prevalidation_pipelines: list["PrevalidationPipeline"] = []
    _action_pipelines: list[ClassifierPipeline] = []

    @staticmethod
    def _rebuild_type_cache() -> None:
        """Re-sort the pipelines by kind, and resolve prevalidation pipelines'
        profiles. Every change to the pipeline list goes through here: load()
        replaces the objects and editor saves swap them, and a pipeline whose
        named profile is not resolved runs nowhere."""
        pv: list["PrevalidationPipeline"] = []
        ac: list[ClassifierPipeline] = []
        for p in ClassifierPipelines.pipelines:
            if isinstance(p, PrevalidationPipeline):
                try:
                    p.resolve_profile()
                except Exception:
                    logger.exception(_("Failed to resolve the profile of pipeline {0}").format(p.name))
                pv.append(p)
            else:
                ac.append(p)
        ClassifierPipelines._prevalidation_pipelines = pv
        ClassifierPipelines._action_pipelines = ac

    @staticmethod
    def from_dict(d: dict) -> ClassifierPipeline:
        """A ClassifierPipeline or PrevalidationPipeline, per *d*'s pipeline_class."""
        if d.get("pipeline_class") == "prevalidation":
            return PrevalidationPipeline.from_dict(d)
        return ClassifierPipeline.from_dict(d)

    @staticmethod
    def load() -> None:
        raw = app_info_cache.get_meta(_CACHE_KEY, default_val=None)
        result: list[ClassifierPipeline] = []
        for d in (raw or []):
            try:
                result.append(ClassifierPipelines.from_dict(d))
            except Exception:
                logger.exception(_("Failed to load pipeline from cache entry"))
        ClassifierPipelines.pipelines = result
        ClassifierPipelines._rebuild_type_cache()

    # ------------------------------------------------------------------
    # JSON files
    # ------------------------------------------------------------------

    @staticmethod
    def pipelines_from_json(data) -> list[ClassifierPipeline]:
        """Pipelines from parsed JSON: one pipeline dict, a list of them, or a
        pipeline run dump (its "pipeline" entry). Raises ValueError with a
        user-facing message when *data* is none of these."""
        if isinstance(data, dict) and isinstance(data.get("pipeline"), dict):
            entries = [data["pipeline"]]
        elif isinstance(data, dict):
            entries = [data]
        elif isinstance(data, list):
            entries = data
        else:
            raise ValueError(_("The file does not contain a pipeline."))
        if not entries or not all(
            isinstance(e, dict) and isinstance(e.get("nodes"), list) for e in entries
        ):
            raise ValueError(_("The file does not contain a pipeline."))
        pipelines = []
        for entry in entries:
            try:
                pipelines.append(ClassifierPipelines.from_dict(entry))
            except Exception as e:
                raise ValueError(_("Pipeline {0} could not be read: {1}").format(
                    entry.get("name", "?"), e)) from e
        return pipelines

    @staticmethod
    def read_json_file(path: str) -> list[ClassifierPipeline]:
        """Pipelines from the JSON file at *path* (see pipelines_from_json).
        Raises OSError when the file cannot be read, ValueError when it is
        not valid JSON or holds no pipeline."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ClassifierPipelines.pipelines_from_json(data)

    @staticmethod
    def write_json_file(pipeline: ClassifierPipeline, path: str) -> None:
        """Write *pipeline* to *path* in the form read_json_file reads."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(pipeline.to_dict(), f, indent=2, ensure_ascii=False)
            f.write("\n")

    @staticmethod
    def json_file_name(pipeline: ClassifierPipeline) -> str:
        """A file name for exporting *pipeline*: its name with characters that
        are invalid in Windows file names replaced."""
        stem = re.sub(r'[\\/:*?"<>|]+', "_", pipeline.name).strip(" ._") or "pipeline"
        return stem + ".json"

    @staticmethod
    def unique_name(name: str) -> str:
        """*name*, or *name* with " (2)", " (3)", ... appended if a stored
        pipeline already has it."""
        existing = {p.name for p in ClassifierPipelines.pipelines}
        candidate = name
        counter = 2
        while candidate in existing:
            candidate = f"{name} ({counter})"
            counter += 1
        return candidate

    @staticmethod
    def list_example_files() -> list[str]:
        """Paths of the example pipeline JSON files, sorted by file name,
        extracting them from their archive first when needed."""
        example_pipelines.ensure_extracted()
        directory = example_pipelines.EXAMPLE_PIPELINES_DIRECTORY
        return [os.path.join(directory, n) for n in example_pipelines.json_files_in(directory)]

    @staticmethod
    def build_demo_pipeline() -> "ClassifierPipeline":
        """
        Demo pipeline that exercises every available condition type.

        Flow summary
        ────────────
        1  Media type check       MediaTypeCondition      — non-images are accepted immediately
        2  Filename hints         GroupCondition (OR)     — 3 FilenameContains children
        3  Filename says NSFW?    GroupChildResultCondition  — hide if "nsfw_" prefix matched
        4  Filename says safe?    GroupChildResultCondition  — accept if "safe_" prefix matched
        5  Person visible?        EmbeddingCondition      — skip person checks if no person
        6  Sensitive content?     CompositeCondition (OR) — embedding + prompt sub-conditions
        7  Safe prototype match?  PrototypeCondition      — jump past rank check if prototype matches
        8  Had filename hint?     NodeResultCondition     — mark for review if hinted but not resolved
        9  Classifier rank check  ClassifierRankCondition — accept if safe category ranks highly
        10 Lookahead safety       LookaheadCondition      — accept if lookahead says safe
        11 Related image exists?  RelatedImageCondition   — generate or reject
        """

        # ------------------------------------------------------------------
        # Node 1 — MediaTypeCondition
        # ------------------------------------------------------------------
        node_media_type = PipelineNode(
            name="Media type check",
            condition=MediaTypeCondition(
                media_types=[CompareMediaType.IMAGE, CompareMediaType.GIF],
            ),
            on_match=NodeOutcome(OutcomeType.CONTINUE),
            on_no_match=NodeOutcome(OutcomeType.ACCEPT),
        )

        # ------------------------------------------------------------------
        # Node 2 — GroupCondition (OR) with three FilenameContains children
        # ------------------------------------------------------------------
        node_filename_hints = PipelineNode(
            name="Filename category hints",
            condition=GroupCondition(
                operator="OR",
                nodes=[
                    PipelineNode(
                        name="is_marked_nsfw",
                        condition=FilenameContainsCondition(
                            patterns=["nsfw_", "_nsfw", "explicit_"],
                            case_sensitive=False,
                        ),
                    ),
                    PipelineNode(
                        name="is_marked_safe",
                        condition=FilenameContainsCondition(
                            patterns=["safe_", "_safe", "sfw_"],
                            case_sensitive=False,
                        ),
                    ),
                    PipelineNode(
                        name="is_a_draft",
                        condition=FilenameContainsCondition(
                            patterns=["draft_", "_draft", "_wip"],
                            case_sensitive=False,
                        ),
                    ),
                ],
            ),
            on_match=NodeOutcome(OutcomeType.CONTINUE),
            on_no_match=NodeOutcome(OutcomeType.CONTINUE),
        )

        # ------------------------------------------------------------------
        # Node 3 — GroupChildResultCondition (NSFW child)
        # ------------------------------------------------------------------
        node_nsfw_hint = PipelineNode(
            name="Filename says NSFW?",
            condition=GroupChildResultCondition(
                group_node_name="Filename category hints",
                child_node_name="is_marked_nsfw",
                expected_result=True,
            ),
            on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE),
            on_no_match=NodeOutcome(OutcomeType.CONTINUE),
        )

        # ------------------------------------------------------------------
        # Node 4 — GroupChildResultCondition (safe child)
        # ------------------------------------------------------------------
        node_safe_hint = PipelineNode(
            name="Filename says safe?",
            condition=GroupChildResultCondition(
                group_node_name="Filename category hints",
                child_node_name="is_marked_safe",
                expected_result=True,
            ),
            on_match=NodeOutcome(OutcomeType.ACCEPT),
            on_no_match=NodeOutcome(OutcomeType.CONTINUE),
        )

        # ------------------------------------------------------------------
        # Node 5 — EmbeddingCondition
        # ------------------------------------------------------------------
        node_person = PipelineNode(
            name="Person visible?",
            condition=EmbeddingCondition(
                positives=["person", "human face", "portrait", "people"],
                negatives=["landscape", "architecture", "food", "object without people"],
                threshold=0.25,
            ),
            on_match=NodeOutcome(OutcomeType.CONTINUE),
            on_no_match=NodeOutcome(OutcomeType.GOTO, target_node="Related image exists?"),
        )

        # ------------------------------------------------------------------
        # Node 6 — CompositeCondition (OR) containing Embedding + Prompt
        # ------------------------------------------------------------------
        node_sensitive = PipelineNode(
            name="Sensitive content?",
            condition=CompositeCondition(
                operator="OR",
                sub_conditions=[
                    EmbeddingCondition(
                        positives=["explicit content", "nudity", "adult material"],
                        negatives=["clothed", "safe for work", "family friendly"],
                        threshold=0.28,
                    ),
                    PromptCondition(
                        prompts=["nsfw", "nude", "explicit", "adult content"],
                        use_blacklist=False,
                    ),
                ],
            ),
            on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.HIDE),
            on_no_match=NodeOutcome(OutcomeType.CONTINUE),
        )

        # ------------------------------------------------------------------
        # Node 7 — PrototypeCondition
        # ------------------------------------------------------------------
        node_prototype = PipelineNode(
            name="Safe prototype match?",
            condition=PrototypeCondition(
                prototype_directory="prototypes/safe_content",
                negative_prototype_directory="prototypes/unsafe_content",
                threshold=0.23,
            ),
            on_match=NodeOutcome(OutcomeType.GOTO, target_node="Related image exists?"),
            on_no_match=NodeOutcome(OutcomeType.CONTINUE),
        )

        # ------------------------------------------------------------------
        # Node 8 — NodeResultCondition
        # ------------------------------------------------------------------
        node_hint_review = PipelineNode(
            name="Had filename hint?",
            condition=NodeResultCondition(
                node_name="Filename category hints",
                expected_result=True,
            ),
            on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.ADD_MARK),
            on_no_match=NodeOutcome(OutcomeType.CONTINUE),
        )

        # ------------------------------------------------------------------
        # Node 9 — RelatedImageCondition  (GOTO target from nodes 5 and 7)
        # ------------------------------------------------------------------
        node_related = PipelineNode(
            name="Related image exists?",
            condition=RelatedImageCondition(
                edit_suffix="_reviewed",
                search_directory="",
                count_threshold=1,
            ),
            on_match=NodeOutcome(
                OutcomeType.EXECUTE,
                action_type=ClassifierActionType.GENERATE,
                action_modifier="_reviewed",
            ),
            on_no_match=NodeOutcome(OutcomeType.REJECT),
        )

        return ClassifierPipeline(
            name="Example: Full Feature Demo",
            description=(
                "Demo pipeline (inactive). Exercises condition types that do not "
                "require runtime-registered resources: "
                "MediaType → Group(FilenameContains×3) → GroupChildResult×2 → "
                "Embedding → Composite(Embedding+Prompt) → Prototype → "
                "NodeResult → RelatedImage."
            ),
            nodes=[
                node_media_type,
                node_filename_hints,
                node_nsfw_hint,
                node_safe_hint,
                node_person,
                node_sensitive,
                node_prototype,
                node_hint_review,
                node_related,
            ],
            is_active=False,
        )

    @staticmethod
    def build_category_fill_pipeline(
        target_dir_apple: str = "target/A/",
        target_dir_banana: str = "target/B/",
        target_dir_cherry: str = "target/C/",
    ) -> "ClassifierPipeline":
        """
        Demo pipeline for filling a per-category target directory set, read
        from CATEGORY_FILL_EXAMPLE_FILE with each category node's target
        directory replaced by the matching argument.

        Illustrates the recommended category-fill pipeline architecture:
        guard → uniqueness check → per-category GENERATE nodes.

        Categories and suffixes
        ───────────────────────
          apple   _apple   → target/A/
          banana  _banana  → target/B/
          cherry  _cherry  → target/C/

        Pipeline flow
        ─────────────
        1  Unknown-suffix guard   CompositeCondition(NOT, UnknownSuffixCondition)
             Passes when every file in the stem group has a recognised suffix.
             Rejects when an unrecognised file is found that cannot be resolved
             by classifier inference, preventing ambiguous generation.

        2  Generate apple         CompositeCondition(AND)
        3  Generate banana          [0] RelatedImageCondition — not a local derivative
        4  Generate cherry              AND no existing variant in working dir
                                    [1] BaseStemMatchCondition(require_match=False,
                                            search_directory="target/X/")
                                        — no file with this base stem in target dir
             on_match  → EXECUTE_AND_CONTINUE GENERATE (dispatch and advance to next node)
             on_no_match → CONTINUE (check next category)

        Behaviour table
        ─────────────────────────────────────────────────────────────────────────
        Image state                         Guard   Cond[0]  Cond[1]  Action
        ─────────────────────────────────────────────────────────────────────────
        Seed, no apple in target            pass    True     True     GENERATE _apple
        Seed, apple in target               pass    True     False    skip → check banana
        Seed, apple variant in working dir  pass    False    —        skip → check banana
        Type-3 derivative (all categories)  pass    False    —        skip all → default
        Unknown suffix, unresolvable        fail    —        —        REJECT
        ─────────────────────────────────────────────────────────────────────────

        The pipeline is inactive by default. Before activating, set its output
        root, which the relative placeholder target directories resolve
        against, or replace them with absolute paths.

        Target directories are matched by node name, so renaming the category
        nodes in the JSON file requires updating the names below.

        Seed guard note
        ───────────────────────
        Each category node could optionally include a ClassifierRankCondition
        (categories=[the other categories], negate=True) as a third AND
        sub-condition, to skip generation when the seed image is already
        classified as one of the other categories. negate=True flips the
        condition's match so True means "none of the listed categories rank
        highly" -- matching the True-means-clear-to-generate polarity of the
        other two sub-conditions -- without wrapping it in a separate NOT
        composite (unsupported by the editor's sub-condition picker) or paying
        for a second, separate classifier evaluation. This is omitted here
        pending classifier validation.

        Stem-group dedup note
        ─────────────────────────────
        dedupe_stem_groups (on by default) makes a batch run evaluate each stem
        group once, skipping derivatives of a group already handled.  This
        pipeline sets run_sort_by=RELATED_IMAGE so seeds are reached before
        their derivatives, which is what makes that skip a win: a derivative
        reached first would generate every category it is not itself a variant
        of -- including a duplicate of its own, since should_run_generate_action
        only counts files downstream of the file being evaluated.
        """
        example_pipelines.ensure_extracted()
        path = os.path.join(example_pipelines.EXAMPLE_PIPELINES_DIRECTORY, CATEGORY_FILL_EXAMPLE_FILE)
        (pipeline,) = ClassifierPipelines.read_json_file(path)
        target_dirs = {
            "Generate apple": target_dir_apple,
            "Generate banana": target_dir_banana,
            "Generate cherry": target_dir_cherry,
        }
        for node in pipeline.nodes:
            if node.name in target_dirs:
                # sub_conditions[1] is the BaseStemMatchCondition on the target dir.
                node.condition.sub_conditions[1].search_directory = target_dirs[node.name]
        return pipeline

    @staticmethod
    def build_scramble_coherence_pipeline(
        target_dir_coherent: str = "target/coherent/",
        target_dir_semiinco: str = "target/semi_incoherent/",
        target_dir_inco: str = "target/incoherent/",
    ) -> "ClassifierPipeline":
        """
        Demo pipeline for building a three-bucket coherence training set.

        Categories and suffixes
        ───────────────────────
          coherent         _coherent  → GENERATE (image-generation pass) → target/coherent/
          semi-incoherent  _semiinco  → SCRAMBLE (semi_scramble_image)   → target/semi_incoherent/
          incoherent       _inco      → SCRAMBLE (scramble_image)         → target/incoherent/

        Each category node checks two AND conditions:
          [0] RelatedImageCondition — no existing variant with this suffix in
              the working dir (use_configured_search_directories=False)
          [1] BaseStemMatchCondition(require_match=False, search_directory=target_dir)
              — no file for this base stem already exists in the category target directory

        The pipeline is inactive by default. Set target directories, configure
        directories_to_search_for_related_images to include the target dirs,
        and attach a coherence classifier before activating.

        run_sort_by is RELATED_IMAGE so seeds are reached before their
        derivatives, which is what dedupe_stem_groups (on by default) needs to
        skip a derivative rather than let it generate duplicates of categories
        the seed already covered.
        """
        CATEGORY_MAP = {
            "Coherent":        "_coherent",
            "Semi-incoherent": "_semiinco",
            "Incoherent":      "_inco",
        }
        ALL_SUFFIXES = list(CATEGORY_MAP.values())

        node_guard = PipelineNode(
            name="Unknown-suffix guard",
            condition=CompositeCondition(
                operator="NOT",
                sub_conditions=[
                    UnknownSuffixCondition(
                        expected_suffixes=ALL_SUFFIXES,
                        use_base_directory=True,
                    ),
                ],
            ),
            on_match=NodeOutcome(OutcomeType.CONTINUE),
            on_no_match=NodeOutcome(OutcomeType.REJECT),
        )

        node_uniqueness = PipelineNode(
            name="Stem uniqueness check",
            condition=BaseStemMatchCondition(max_stem_group_size=-1),
            on_match=NodeOutcome(OutcomeType.REJECT),
            on_no_match=NodeOutcome(OutcomeType.CONTINUE),
        )

        def _make_node(
            name: str,
            suffix: str,
            action: ClassifierActionType,
            target_dir: str = "",
        ) -> PipelineNode:
            return PipelineNode(
                name=name,
                condition=CompositeCondition(
                    operator="AND",
                    sub_conditions=[
                        RelatedImageCondition(
                            edit_suffix=suffix,
                            use_configured_search_directories=False,
                            count_threshold=1,
                        ),
                        BaseStemMatchCondition(
                            require_match=False,
                            search_directory=target_dir,
                        ),
                    ],
                ),
                on_match=NodeOutcome(
                    OutcomeType.EXECUTE_AND_CONTINUE,
                    action_type=action,
                    action_modifier=suffix,
                ),
                on_no_match=NodeOutcome(OutcomeType.CONTINUE),
            )

        node_coherent = _make_node(
            "Generate coherent variant",
            "_coherent",
            ClassifierActionType.GENERATE,
            target_dir_coherent,
        )
        node_semi = _make_node(
            "Scramble semi-incoherent variant",
            "_semiinco",
            ClassifierActionType.SCRAMBLE,
            target_dir_semiinco,
        )
        node_incoherent = _make_node(
            "Scramble incoherent variant",
            "_inco",
            ClassifierActionType.SCRAMBLE,
            target_dir_inco,
        )

        return ClassifierPipeline(
            name="Example: Scramble Coherence Set Builder",
            description=(
                "Demo pipeline (inactive). Builds a three-bucket coherence training set "
                "from a directory of seed images. "
                "coherent → GENERATE (_coherent suffix, target/coherent/); "
                "semi-incoherent → SCRAMBLE via semi_scramble_image (_semiinco suffix, target/semi_incoherent/); "
                "incoherent → SCRAMBLE via scramble_image (_inco suffix, target/incoherent/). "
                "Set target directories, configure search dirs, and add a coherence classifier before activating."
            ),
            nodes=[node_guard, node_uniqueness, node_coherent, node_semi, node_incoherent],
            is_active=False,
            category_map=CATEGORY_MAP,
            seed_category="Coherent",
            # Pairs with dedupe_stem_groups: seeds sort before their derivatives,
            # so a stem group generates only its genuinely missing categories.
            run_sort_by=SortBy.RELATED_IMAGE,
        )

    @staticmethod
    def store() -> None:
        app_info_cache.set_meta(
            _CACHE_KEY,
            [p.to_dict() for p in ClassifierPipelines.pipelines],
        )

    @staticmethod
    def get_pipeline_by_name(name: str) -> Optional[ClassifierPipeline]:
        for p in ClassifierPipelines.pipelines:
            if p.name == name:
                return p
        return None

    @staticmethod
    def get_all_pipelines() -> list[ClassifierPipeline]:
        return ClassifierPipelines.pipelines

    @staticmethod
    def get_prevalidation_pipelines() -> list["PrevalidationPipeline"]:
        return ClassifierPipelines._prevalidation_pipelines

    @staticmethod
    def get_action_pipelines() -> list[ClassifierPipeline]:
        return ClassifierPipelines._action_pipelines

    @staticmethod
    def add_pipeline(pipeline: ClassifierPipeline) -> None:
        ClassifierPipelines.pipelines.append(pipeline)
        ClassifierPipelines._rebuild_type_cache()

    @staticmethod
    def remove_pipeline(name: str) -> None:
        ClassifierPipelines.pipelines = [
            p for p in ClassifierPipelines.pipelines if p.name != name
        ]
        ClassifierPipelines._rebuild_type_cache()

    @staticmethod
    def get_active_pipelines_for_profile(
        profile_name: Optional[str],
    ) -> list["PrevalidationPipeline"]:
        """Return active PrevalidationPipelines whose profile matches."""
        return [
            p for p in ClassifierPipelines._prevalidation_pipelines
            if p.is_active and p.profile_name == profile_name
        ]
