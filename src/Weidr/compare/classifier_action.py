"""
Classifier action and prevalidation models (serialization, validation, run logic).

List storage and directory/prevalidation cache live in
``Weidr.compare.classifier_actions_manager.ClassifierActionsManager``.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import math
import os
import threading
from typing import Callable, ClassVar, Optional

from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_categories import model_strategy_positive_categories
from Weidr.compare.dynamic_media_sampling import count_sample_matches, evaluate_dynamic_media, normalize_ratio
from Weidr.compare.compare_embeddings_clip import CompareEmbeddingClip
from Weidr.compare.embedding_prototype import EmbeddingPrototype
from Weidr.compare.lookahead import Lookahead
from extensions.llm.yes_no import normalize_expected, normalize_min_confidence
from Weidr.files.directory_profile import DirectoryProfile
from Weidr.files.file_action import FileAction
from Weidr.image.audio_classifier_manager import audio_classifier_manager
from Weidr.image.image_classifier_manager import image_classifier_manager
from Weidr.image.llm_media_classifier import LLMClassificationNoResult
from Weidr.image.image_data_extractor import image_data_extractor
from Weidr.image.frame_cache import FrameCache
from Weidr.image.image_ops import ImageOps
from Weidr.image.video_ops import VideoOps
from Weidr.files.related_image import extract_filename_base_stem, find_files_by_base_stem
from Weidr.utils.config import config
from Weidr.utils.media_utils import (
    get_media_type_for_path,
    is_classifier_dynamic_media_path,
    parse_rotation_label,
    resolve_rendered_frame_source,
    rotated_sibling_output_path,
)
from Weidr.utils.constants import ActionType, ClassifierActionType, CompareMediaType
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.running_tasks_registry import start_thread
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils


logger = get_logger("classifier_action")


@dataclass
class TriggerDetail:
    """What caused find_first_trigger_slot() to return a positive result."""
    trigger_type: str                              # "image_classifier", "embedding", "prompt", "prototype", "filename", "llm_question"
    category: Optional[str] = None                # matched category (image classifier only)
    top_predictions: Optional[list] = None        # [(category, score), ...] ranked highest first
    llm_answer: Optional[str] = None              # the model's reply, shortened (LLM question only)


@dataclass
class TriggerFrameResult:
    """Position of the first matching frame found by find_first_trigger_slot()."""
    slot_index: int               # 0-based index into the planned sample slots
    total_planned_slots: int      # planned_slots returned by stream_frame_samples
    frame_path: str               # absolute path to the matching frame file
    detail: Optional["TriggerDetail"] = None      # what triggered (populated for manual seeks)
    # True when the match rests on the LLM question, which judges the file as
    # a whole: there is no position to seek to, slot_index is 0 and
    # frame_path the media file itself.
    whole_media: bool = False


_frame_evaluation = threading.local()


@contextmanager
def _whole_media_deferred():
    """While sampled frames of a dynamic media file are evaluated: the LLM
    question and an LLM classifier judge the whole file and are asked once
    afterwards, so the per-frame evaluators leave them out (OR: no match,
    AND: no veto)."""
    previous = getattr(_frame_evaluation, "deferred", False)
    _frame_evaluation.deferred = True
    try:
        yield
    finally:
        _frame_evaluation.deferred = previous


def _is_whole_media_deferred() -> bool:
    return getattr(_frame_evaluation, "deferred", False)


class ClassifierClassificationMode(Enum):
    SELECTED_CATEGORIES = "selected_categories"
    MODEL_STRATEGY = "model_strategy"

    @staticmethod
    def from_value(value):
        if isinstance(value, ClassifierClassificationMode):
            return value
        value_str = str(value or "").strip().lower()
        if value_str == ClassifierClassificationMode.MODEL_STRATEGY.value:
            return ClassifierClassificationMode.MODEL_STRATEGY
        return ClassifierClassificationMode.SELECTED_CATEGORIES


class ValidationCombineMode(Enum):
    """How multiple enabled validation types on one ClassifierAction/Prevalidation
    combine into a single match/no-match result.

    OR (default, existing behavior): the first enabled type that matches wins
    (short-circuit) -- see ClassifierAction._evaluate_image_path_match().
    AND (new): every enabled type must match -- see
    ClassifierAction._evaluate_image_path_match_and(). NOT/XOR are deliberately
    not offered here; the enabled-type set can be arbitrarily large (unlike the
    binary ClassifierPipeline CompositeCondition operators), so only the two
    combinators that generalize to N types are exposed.
    """
    OR = "or"
    AND = "and"

    @staticmethod
    def from_value(value):
        if isinstance(value, ValidationCombineMode):
            return value
        value_str = str(value or "").strip().lower()
        if value_str == ValidationCombineMode.AND.value:
            return ValidationCombineMode.AND
        return ValidationCombineMode.OR



@dataclass(eq=False, repr=False)
class ClassifierAction:
    NO_POSITIVES_STR: ClassVar[str] = _("(no positives set)")
    NO_NEGATIVES_STR: ClassVar[str] = _("(no negatives set)")

    # ------------------------------------------------------------------
    # Serializable fields — all appear in the generated __init__
    # ------------------------------------------------------------------
    name: str = field(default_factory=lambda: _("New Classifier Action"))
    positives: list = field(default_factory=list)
    negatives: list = field(default_factory=list)
    threshold: float = 0.23                    # backward-compat alias; resolved in __post_init__
    text_embedding_threshold: Optional[float] = None
    prototype_threshold: float = 0.23
    action: ClassifierActionType = field(default=ClassifierActionType.NOTIFY)
    action_modifier: str = ""
    related_image_edit_suffix: str = ""
    # Despite the "image_classifier" naming (kept for backward compatibility with
    # every already-serialized ClassifierAction/Prevalidation), these three fields
    # are domain-generic: classifier_domain picks which registry the name is
    # resolved against (image_classifier_manager or audio_classifier_manager), and
    # everything else -- validation flow, MOVE-target category resolution, model
    # strategy caching -- is shared. Only the discrete per-file classifier call
    # actually differs by domain (see _classify_with_classifier() and friends).
    image_classifier_name: str = ""
    image_classifier_selected_categories: list = field(default_factory=list)
    classification_mode: ClassifierClassificationMode = field(
        default=ClassifierClassificationMode.SELECTED_CATEGORIES
    )
    # "image" or "audio". A single ClassifierAction only ever targets one domain's
    # classifier at a time -- consistent with applies_to_media_types already
    # scoping an action to a single kind of media.
    classifier_domain: str = "image"
    use_embedding: bool = True
    use_image_classifier: bool = False
    use_prompts: bool = False
    use_blacklist: bool = False
    use_pseudostatic_dynamic_media: bool = False
    move_to_same_dir: bool = False
    is_active: bool = True
    use_prototype: bool = False
    prototype_directory: str = ""
    negative_prototype_directory: str = ""
    negative_prototype_lambda: float = 0.5
    dynamic_content_sample_ratio: float = 0.1
    dynamic_content_positive_ratio: float = 0.1
    _last_used_profile: Optional[str] = None
    lookahead_names: list = field(default_factory=list)
    use_filename_contains: bool = False
    filename_contains_patterns: Optional[list] = None
    filename_contains_case_sensitive: bool = False
    use_base_stem_match: bool = False
    base_stem_match_require_match: bool = True
    validation_combine_mode: ValidationCombineMode = field(default=ValidationCombineMode.OR)
    applies_to_media_types: Optional[list] = None
    # Yes/no question put to the configured LLM about the image; the rule
    # matches when the answer is llm_trigger_on ("yes" or "no") with at
    # least llm_min_confidence, where the server reports token probabilities.
    use_llm_question: bool = False
    llm_question: str = ""
    llm_trigger_on: str = "yes"
    llm_min_confidence: Optional[float] = None
    llm_model: str = ""
    can_run: bool = True
    initialization_error: Optional[str] = None

    # ------------------------------------------------------------------
    # Runtime-only state — excluded from __init__, never serialized
    # ------------------------------------------------------------------
    image_classifier: object = field(init=False, default=None)
    _missing_image_classifier_logged: bool = field(init=False, default=False)
    image_classifier_categories: list = field(init=False, default_factory=list)
    _cached_prototype: object = field(init=False, default=None)
    _cached_negative_prototype: object = field(init=False, default=None)
    _blocked_run_logged: bool = field(init=False, default=False)
    _model_strategy_sig: Optional[tuple] = field(init=False, default=None)
    _model_strategy_positives: Optional[frozenset] = field(init=False, default=None)
    _llm_error_logged: bool = field(init=False, default=False)
    _llm_unclear_logged: bool = field(init=False, default=False)
    _llm_refused_logged: bool = field(init=False, default=False)
    _llm_classifier_logged: bool = field(init=False, default=False)
    # Set while a media sweep runs; cancel_run() cancels it.
    _run_cancel: object = field(init=False, default=None, repr=False)

    def __post_init__(self):
        # Backward compat: if text_embedding_threshold is None, fall back to threshold
        if self.text_embedding_threshold is None:
            self.text_embedding_threshold = self.threshold
        self.threshold = self.text_embedding_threshold
        # Normalize action enum
        if not isinstance(self.action, Enum):
            self.action = ClassifierActionType[self.action]
        # Normalize classification mode
        self.classification_mode = ClassifierClassificationMode.from_value(self.classification_mode)
        # Normalize validation combine mode
        self.validation_combine_mode = ValidationCombineMode.from_value(self.validation_combine_mode)
        # Normalize classifier_domain: any unrecognized/garbage value falls back to
        # "image" (the pre-existing, only-ever-supported behavior before audio
        # classifiers existed) rather than raising -- keeps old serialized data safe.
        if self.classifier_domain not in ("image", "audio"):
            self.classifier_domain = "image"
        # Normalize list fields that callers may pass as None
        self.lookahead_names = list(self.lookahead_names) if self.lookahead_names else []
        self.filename_contains_patterns = list(self.filename_contains_patterns) if self.filename_contains_patterns else []
        # Normalize ratios
        self.dynamic_content_sample_ratio = self._normalize_ratio(self.dynamic_content_sample_ratio, default_val=0.1)
        self.dynamic_content_positive_ratio = self._normalize_ratio(self.dynamic_content_positive_ratio, default_val=0.1)
        # Coerce bool fields that may arrive as ints/strings from JSON
        self.use_pseudostatic_dynamic_media = bool(self.use_pseudostatic_dynamic_media)
        self.can_run = bool(self.can_run)
        # Normalize applies_to_media_types: None means all types; otherwise coerce each
        # element to CompareMediaType (accepting enum instances or their string values).
        if self.applies_to_media_types is not None:
            coerced = [
                mt if isinstance(mt, CompareMediaType) else CompareMediaType(mt)
                for mt in self.applies_to_media_types
            ]
            self.applies_to_media_types = coerced if coerced else None
        self.use_llm_question = bool(self.use_llm_question)
        self.llm_question = (self.llm_question or "").strip()
        self.llm_model = (self.llm_model or "").strip()
        self.llm_trigger_on = normalize_expected(self.llm_trigger_on)
        self.llm_min_confidence = normalize_min_confidence(self.llm_min_confidence)

    def mark_runtime_valid(self) -> None:
        """Call after validate() succeeds (e.g. user saved in the editor) to clear load-time failure state."""
        self.can_run = True
        self.initialization_error = None
        self._blocked_run_logged = False
        self._llm_error_logged = False
        self._llm_unclear_logged = False
        self._llm_refused_logged = False
        self._llm_classifier_logged = False
        self._invalidate_model_strategy_cache()

    def _invalidate_model_strategy_cache(self) -> None:
        self._model_strategy_sig = None
        self._model_strategy_positives = None

    def __eq__(self, other):
        """Check equality based on name (classifier actions are uniquely identified by name)."""
        if not isinstance(other, ClassifierAction):
            return False
        return self.name == other.name

    def __hash__(self):
        """Hash based on name (classifier actions are uniquely identified by name)."""
        return hash(self.name)

    def set_positives(self, text):
        self.positives = [x.strip() for x in Utils.split(text, ",") if len(x) > 0]

    def set_negatives(self, text):
        self.negatives = [x.strip() for x in Utils.split(text, ",") if len(x) > 0]

    @staticmethod
    def _normalize_ratio(value, default_val: float = 0.1) -> float:
        return normalize_ratio(value, default_val)

    def get_positives_str(self):
        if len(self.positives) > 0:
            out = ""
            for i in range(len(self.positives)):
                out += self.positives[i].replace(",", "\\,") + ", " if i < len(self.positives)-1 else self.positives[i]
            return out
        else:
            return ClassifierAction.NO_POSITIVES_STR

    # ------------------------------------------------------------------
    # Classifier domain dispatch: image vs. audio only really differ in the
    # discrete per-file call (predict_image vs. predict_audio, different
    # manager/wrapper). Everything else -- config, validation, MOVE-target
    # resolution, model-strategy caching -- is shared and reads
    # self.classifier_domain to pick the registry/method pair, so call sites
    # below don't need their own if/else.
    # ------------------------------------------------------------------
    def _classifier_domain_manager(self):
        return audio_classifier_manager if self.classifier_domain == "audio" else image_classifier_manager

    def _classify_with_classifier(self, path: str) -> Optional[str]:
        if self.image_classifier is None:
            return None
        if self.classifier_domain == "audio":
            return self.image_classifier.classify_audio(path)
        try:
            return self.image_classifier.classify_image(path)
        except LLMClassificationNoResult as e:
            self._log_llm_classifier_no_result(e)
            return None

    def _predict_ranked_with_classifier(self, path: str):
        if self.image_classifier is None:
            return None
        if self.classifier_domain == "audio":
            return self.image_classifier.predict_audio_ranked(path)
        try:
            return self.image_classifier.predict_image_ranked(path)
        except LLMClassificationNoResult as e:
            self._log_llm_classifier_no_result(e)
            return None

    def _test_categories_with_classifier(self, path: str, categories) -> bool:
        if self.image_classifier is None:
            return False
        if self.classifier_domain == "audio":
            return self.image_classifier.test_audio_for_categories(path, categories)
        try:
            return self.image_classifier.test_image_for_categories(path, categories)
        except LLMClassificationNoResult as e:
            self._log_llm_classifier_no_result(e)
            return False

    def _log_llm_classifier_no_result(self, error: Exception) -> None:
        """An LLM classifier without scores (no answer, or one naming no
        category) is no match; an unanswered one already counts for
        track_llm_calls, so the result is not cached."""
        if not self._llm_classifier_logged:
            self._llm_classifier_logged = True
            logger.warning(_("The LLM classifier of \"{0}\" gave no category: {1}").format(self.name, error))

    def uses_llm_classifier(self) -> bool:
        """Whether the rule's image classifier is answered by the LLM. Read
        from the registered configuration, so no model is loaded."""
        if not self.use_image_classifier or self.classifier_domain == "audio":
            return False
        return image_classifier_manager.is_llm_classifier(self.image_classifier_name)

    def has_whole_media_validation(self) -> bool:
        """Any enabled type that judges dynamic media as a whole, once per
        file: the LLM question and an LLM classifier."""
        return self.use_llm_question or self.uses_llm_classifier()

    def _check_llm_classifier(self, media_path: str, _detail_out: Optional[list] = None) -> tuple[bool, Optional[str]]:
        """The image classifier check of the OR/AND evaluators for an LLM
        classifier, one request about the whole *media_path*."""
        if self.image_classifier is None and self.image_classifier_name:
            self.ensure_image_classifier_loaded(None)
        if self.image_classifier is None:
            if not self._missing_image_classifier_logged:
                logger.error(_("Classifier {0} not found for classifier action {1}").format(
                    self.image_classifier_name, self.name))
                self._missing_image_classifier_logged = True
            return False, None
        if self.classification_mode == ClassifierClassificationMode.MODEL_STRATEGY:
            predicted = self._classify_with_classifier(media_path)
            matched = predicted is not None and predicted in self._resolve_model_strategy_positive_categories()
            category = predicted if matched else None
        else:
            matched = self._test_categories_with_classifier(media_path, self.image_classifier_selected_categories)
            predicted = self._classify_with_classifier(media_path) if matched else None
            category = predicted if predicted in self.image_classifier_selected_categories else None
        if matched and _detail_out is not None:
            _detail_out[0] = self._build_classifier_detail(media_path, predicted)
        return matched, category

    def _check_whole_media_types(
        self, media_path: str, and_mode: bool, _detail_out: Optional[list] = None
    ) -> tuple[bool, Optional[str]]:
        """The LLM types, the costliest, after all others: the LLM classifier,
        then the LLM question, each one request about the whole file. AND
        needs every enabled one to match, OR any."""
        category: Optional[str] = None
        if and_mode:
            if self.uses_llm_classifier():
                matched, category = self._check_llm_classifier(media_path, _detail_out)
                if not matched:
                    return False, None
            if self.use_llm_question and not self._check_llm_question(media_path, _detail_out):
                return False, None
            return True, category
        if self.uses_llm_classifier():
            matched, category = self._check_llm_classifier(media_path, _detail_out)
            if matched:
                return True, category
        if self.use_llm_question and self._check_llm_question(media_path, _detail_out):
            return True, None
        return False, None

    def set_image_classifier(self, classifier_name):
        self.image_classifier_name = classifier_name
        self.image_classifier = self._classifier_domain_manager().get_classifier(classifier_name)
        self._missing_image_classifier_logged = False
        self.image_classifier_categories = []
        self._invalidate_model_strategy_cache()
        if self.image_classifier is not None:
            self.image_classifier_categories.extend(list(self.image_classifier.model_categories))

    def ensure_image_classifier_loaded(self, notify_callback):
        """Lazy load the classifier (image or audio, per classifier_domain) if it
        hasn't been loaded yet."""
        if self.image_classifier is None and self.image_classifier_name:
            try:
                if notify_callback is not None:
                    notify_callback(_("Loading {0} classifier <{1}> ...").format(
                        _("audio") if self.classifier_domain == "audio" else _("image"),
                        self.image_classifier_name,
                    ))
                self.set_image_classifier(self.image_classifier_name)
            except Exception as e:
                logger.error(
                    _("Error loading {0} classifier <{1}>: {2}").format(self.classifier_domain, self.image_classifier_name, e)
                )

    def is_selected_category_unset(self):
        # TODO - this may be incorrect, would make more sense to be the opposite logic, need to check
        return len(self.image_classifier_selected_categories) > 0

    def _check_prompt_validation(self, image_path):
        """Check if image prompts match the positive and negative criteria.

        positive_match/negative_match each default to True when their side
        (self.positives / self.negatives) isn't configured, so an unconfigured
        side never blocks the other. Combined with `and` (not `or`): a rule
        with only positives set requires the positive terms to actually be
        found. With `or`, the unconfigured side's default True would make the
        check pass regardless of the configured side's terms.
        """
        try:
            positive_prompt, negative_prompt = image_data_extractor.extract_prompts_all_strategies(image_path)

            # Skip if no prompts found (None indicates failure to extract prompts)
            if positive_prompt is None:
                return False

            # Check positive prompts
            positive_match = True
            if self.positives:
                positive_match = any(pos.lower() in positive_prompt.lower() for pos in self.positives)

            # Check negative prompts
            negative_match = True
            if self.negatives:
                negative_match = any(neg.lower() in negative_prompt.lower() for neg in self.negatives)

            return positive_match and negative_match

        except Exception as e:
            logger.error(_("Error checking prompt validation for {0}: {1}").format(image_path, e))
            return False

    def _check_filename_contains(self, image_path: str) -> bool:
        if not self.filename_contains_patterns:
            return False
        filename = os.path.basename(image_path)
        if not self.filename_contains_case_sensitive:
            filename = filename.lower()
        for pattern in self.filename_contains_patterns:
            p = pattern if self.filename_contains_case_sensitive else pattern.lower()
            if p and p in filename:
                return True
        return False

    def _check_base_stem_match(self, image_path: str) -> bool:
        base_stem = extract_filename_base_stem(image_path)
        if not base_stem:
            return False
        dirs = config.directories_to_search_for_related_images
        if not dirs:
            return False
        found = bool(find_files_by_base_stem(dirs, base_stem, use_cache=True))
        return found if self.base_stem_match_require_match else not found

    def _check_llm_question(self, media_path: str, _detail_out: Optional[list] = None) -> bool:
        """Ask the LLM question about *media_path* as a whole. No answer (LLM
        off, unreachable, refusal, unreadable reply) counts as no match, so a
        rule never acts on a failed call."""
        from Weidr.compare.llm_question import ask_about_media

        outcome = ask_about_media(media_path, self.llm_question, model=self.llm_model)
        if outcome.answer is None:
            if not self._llm_error_logged:
                logger.warning(_("The LLM question of \"{0}\" got no answer: {1}").format(
                    self.name, outcome.error))
                self._llm_error_logged = True
            return False
        if outcome.answer.refused:
            if not self._llm_refused_logged:
                logger.warning(_("The model declined to answer the LLM question of \"{0}\": {1}").format(
                    self.name, outcome.answer.raw[:200]))
                self._llm_refused_logged = True
            return False
        if outcome.answer.answer is None:
            if not self._llm_unclear_logged:
                logger.warning(_("The LLM answer for \"{0}\" was neither yes nor no: {1}").format(
                    self.name, outcome.answer.raw[:200]))
                self._llm_unclear_logged = True
            return False
        matched = outcome.answer.meets(self.llm_trigger_on == "yes", self.llm_min_confidence)
        if matched and _detail_out is not None:
            _detail_out[0] = TriggerDetail(trigger_type="llm_question", llm_answer=outcome.answer.raw[:200])
        return matched

    def _check_lookaheads(self, image_path, lookahead_eval_cache=None):
        """Check if any lookahead prevalidations are triggered. Returns True if any lookahead passes."""
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager

        if not self.lookahead_names:
            return False
        
        for lookahead_name in self.lookahead_names:
            # Look up the lookahead from the shared list
            lookahead = Lookahead.get_lookahead_by_name(lookahead_name)
            if lookahead is None:
                continue

            if lookahead_eval_cache is not None:
                eval_cache_key = Lookahead.eval_cache_key(lookahead_name, image_path)
                if eval_cache_key in lookahead_eval_cache:
                    if lookahead_eval_cache[eval_cache_key]:
                        return True
                    continue
            else:
                # Check if this lookahead has already been evaluated in this prevalidate call
                if lookahead.run_result is not None:
                    # Use cached result
                    if lookahead.run_result:
                        logger.info(f"Lookahead {lookahead_name} triggered for prevalidation {self.name} (cached)")
                        return True
                    continue
            
            name_or_text = lookahead.name_or_text
            threshold = lookahead.threshold
            
            # Check if it's a prevalidation name or custom text
            if lookahead.is_prevalidation_name:
                # It's a prevalidation name - get the referenced prevalidation
                lookahead_prevalidation = ClassifierActionsManager.get_prevalidation_by_name(name_or_text)
                if lookahead_prevalidation is None:
                    # Prevalidation not found, skip this lookahead
                    if lookahead_eval_cache is not None:
                        lookahead_eval_cache[eval_cache_key] = False
                    else:
                        lookahead.run_result = False  # Cache the result
                    continue
                # Use the lookahead prevalidation's positives/negatives
                positives = lookahead_prevalidation.positives
                negatives = lookahead_prevalidation.negatives
                # Skip if the referenced prevalidation has no positives or negatives
                if not positives and not negatives:
                    if lookahead_eval_cache is not None:
                        lookahead_eval_cache[eval_cache_key] = False
                    else:
                        lookahead.run_result = False  # Cache the result
                    continue
            else:
                # It's custom text, treat as a positive
                positives = [name_or_text]
                negatives = []
            
            # Check if this lookahead passes
            result = CompareEmbeddingClip.multi_text_compare(image_path, positives, negatives, threshold)
            if lookahead_eval_cache is not None:
                lookahead_eval_cache[eval_cache_key] = result
            else:
                lookahead.run_result = result  # Cache the result
            
            if result:
                # logger.info(f"Lookahead {lookahead_name} triggered for prevalidation {self.name}")
                return True
        
        return False

    def ensure_prototype_loaded(self, notify_callback, force_recalculate=False):
        """Lazy load the prototype embeddings if needed."""
        if not self.use_prototype or not self.prototype_directory:
            return
        
        # Load positive prototype
        if self._cached_prototype is None or force_recalculate:
            try:
                if notify_callback is not None:
                    notify_callback(_("Loading embedding prototype from {0}...").format(self.prototype_directory))
                self._cached_prototype = EmbeddingPrototype.calculate_prototype_from_directory(
                    self.prototype_directory,
                    force_recalculate=force_recalculate,
                    notify_callback=notify_callback
                )
                if self._cached_prototype is None:
                    logger.error(
                        _("Failed to load prototype from {0}").format(self.prototype_directory)
                    )
            except Exception as e:
                logger.error(
                    _("Error loading prototype from {0}: {1}").format(self.prototype_directory, e)
                )
                self._cached_prototype = None
        
        # Load negative prototype if specified
        if self.negative_prototype_directory and (self._cached_negative_prototype is None or force_recalculate):
            try:
                if notify_callback is not None:
                    notify_callback(_("Loading negative embedding prototype from {0}...").format(self.negative_prototype_directory))
                self._cached_negative_prototype = EmbeddingPrototype.calculate_prototype_from_directory(
                    self.negative_prototype_directory,
                    force_recalculate=force_recalculate,
                    notify_callback=notify_callback
                )
                if self._cached_negative_prototype is None:
                    logger.error(
                        _("Failed to load negative prototype from {0}").format(self.negative_prototype_directory)
                    )
            except Exception as e:
                logger.error(
                    _("Error loading negative prototype from {0}: {1}").format(self.negative_prototype_directory, e)
                )
                self._cached_negative_prototype = None
    
    def _check_prototype_validation(self, image_path):
        """Check if image matches the prototype embedding.
        
        Uses formula: Final Score = sim(query, positive_proto) - λ * sim(query, negative_proto)
        If negative prototype is not set, uses only positive similarity.
        """
        if not self.use_prototype or self._cached_prototype is None:
            return False
        
        try:
            # Use ClassifierAction name as session_cache_key for efficient result caching
            # Calculate similarity to positive prototype (prototype_type=0)
            positive_similarity = EmbeddingPrototype.compare_with_prototype(
                image_path, self._cached_prototype, session_cache_key=self.name
            )
            if config.debug2:
                logger.info(self.name + " Positive similarity: " + str(positive_similarity))
            # If negative prototype is set, subtract weighted negative similarity (prototype_type=1)
            if self._cached_negative_prototype is not None:
                negative_similarity = EmbeddingPrototype.compare_with_prototype(
                    image_path, self._cached_negative_prototype, session_cache_key=self.name, negative_prototype=1
                )
                if config.debug2:
                    logger.info(self.name + " Negative similarity: " + str(negative_similarity))
                final_score = positive_similarity - self.negative_prototype_lambda * negative_similarity
                if config.debug2:
                    logger.info(self.name + " Final score: " + str(final_score))
            else:
                final_score = positive_similarity
                if config.debug2:
                    logger.info(self.name + " Final score: " + str(final_score))
            return final_score >= self.prototype_threshold
        except Exception as e:
            logger.error(
                _("Error checking prototype validation for {0}: {1}").format(image_path, e)
            )
            return False
    
    def _run_with_batch_prototype_validation(
        self,
        directory_paths: list[str],
        callbacks: ActionCallbacks,
        max_images_per_batch: Optional[int] = None,
        on_complete: Optional[Callable[[dict], None]] = None,
    ):
        """
        Run classifier action with batch prototype validation for efficiency.

        Delegates batch processing to EmbeddingPrototype, then runs actions on matching images.
        Runs the entire process (batch validation + action execution) in a separate thread.

        Args:
            directory_paths: List of directory paths to process
            hide_callback: Callback for hiding images
            notify_callback: Callback for notifications
            add_mark_callback: Optional callback for marking images
            max_images_per_batch: Optional maximum number of images to process per batch
            on_complete: Optional callback invoked once with a summary dict when the
                job finishes (or fails outright), e.g. to show a completion toast.
        """
        if not self.use_prototype or self._cached_prototype is None:
            return

        def batch_validation_worker():
            """Worker function to run batch validation and actions in a separate thread."""
            outcomes = 0
            errors = 0
            matching_paths = []
            try:
                # Use EmbeddingPrototype to batch validate images from directories
                matching_paths = EmbeddingPrototype.batch_validate_with_prototypes(
                    directories=directory_paths,
                    positive_prototype=self._cached_prototype,
                    threshold=self.prototype_threshold,
                    negative_prototype=self._cached_negative_prototype,
                    negative_lambda=self.negative_prototype_lambda,
                    notify_callback=callbacks.notify_callback,
                    max_images_per_batch=max_images_per_batch
                )

                # Run actions on matching images
                for image_path in matching_paths:
                    try:
                        self.run_action(image_path, callbacks)
                        outcomes += 1
                    except Exception as e:
                        errors += 1
                        logger.error(_("Error running action on {0}: {1}").format(image_path, e))
            except Exception as e:
                logger.error(_("Error in batch prototype validation: {0}").format(e))
            finally:
                self._invoke_on_complete(
                    on_complete,
                    files_checked=len(matching_paths),
                    outcomes=outcomes,
                    errors=errors,
                )

        # Start batch validation and action execution in a separate thread
        start_thread(batch_validation_worker, use_asyncio=False)

    @property
    def is_running(self) -> bool:
        """Whether a media sweep of this action is running (see cancel_run)."""
        return self._run_cancel is not None

    def cancel_run(self) -> bool:
        """Stop a running media sweep after the current file; an LLM request
        in flight for it is cancelled. False if no sweep is running."""
        token = self._run_cancel
        if token is None:
            return False
        token.cancel()
        return True

    def _invoke_on_complete(
        self,
        on_complete,
        *,
        files_checked: int,
        outcomes: int,
        errors: int,
        llm_calls: int = 0,
        cancelled: bool = False,
    ) -> None:
        """Build and dispatch the job-summary dict every run path finishes with.
        moves/copies/deletes are derived from self.action, since a single
        ClassifierAction always executes the same action type for every match —
        only the target category subdirectory varies per file."""
        if on_complete is None:
            return
        moves = outcomes if self.action == ClassifierActionType.MOVE else 0
        copies = outcomes if self.action == ClassifierActionType.COPY else 0
        deletes = outcomes if self.action == ClassifierActionType.DELETE else 0
        try:
            on_complete({
                "action_name": self.name,
                "files_checked": files_checked,
                "outcomes": outcomes,
                "moves": moves,
                "copies": copies,
                "deletes": deletes,
                "errors": errors,
                "llm_calls": llm_calls,
                "cancelled": cancelled,
            })
        except Exception:
            logger.exception(
                _("Error in classifier action completion callback for {0!r}").format(self.name)
            )

    def run(
        self,
        directory_paths: list[str],
        callbacks: ActionCallbacks,
        profile_name_or_path: Optional[str] = None,
        max_images_per_batch: Optional[int] = None,
        media_paths: Optional[list[tuple[str, str]]] = None,
        on_complete: Optional[Callable[[dict], None]] = None,
    ):
        """Run the classifier action on the given directory paths.

        Args:
            directory_paths: List of directory paths to process (used for the
                vectorized prototype-only fast path, and to record the last-used
                profile/directory)
            hide_callback: Callback for hiding images
            notify_callback: Callback for notifications
            add_mark_callback: Optional callback for marking images
            profile_name_or_path: Optional profile name or directory path to store as last used
            max_images_per_batch: Optional maximum number of images to process per batch
            media_paths: Pre-gathered, pre-sorted (media_path, base_directory) pairs,
                required for any validation type other than prototype-only matching.
                base_directory must be the top-level directory the file was
                discovered under (not os.path.dirname(media_path)) — otherwise a
                MOVE/COPY action re-evaluating a file already sitting in its
                category subdirectory from a prior run will nest it again
                (target/category/category) instead of recognizing it's already in
                place. This class does no directory walking itself — callers must
                resolve directory_paths via
                ClassifierActionsManager.gather_sorted_media_paths() first, since
                only that layer knows a directory's cached sort preference.
            on_complete: Optional callback invoked once from the background thread
                when the job finishes, with a summary dict (action_name,
                files_checked, outcomes, moves, copies, deletes, errors,
                llm_calls, cancelled) — e.g. to show a completion toast.
        """
        if not self.is_active:
            logger.info(f"Classifier action {self.name} is disabled, skipping")
            return
        if not self.can_run:
            if not self._blocked_run_logged:
                logger.warning(
                    _("Classifier action {0!r} is skipped (runtime init failed): {1}").format(self.name, self.initialization_error or _("unknown error"))
                )
                self._blocked_run_logged = True
            return
        if self.is_running:
            logger.warning(_("Classifier action {0} is already running").format(self.name))
            return

        # Store the last used profile or directory path
        if profile_name_or_path:
            self._last_used_profile = profile_name_or_path
        elif directory_paths:
            # If no profile name provided, use the first directory path
            self._last_used_profile = directory_paths[0]

        logger.info(f"Running classifier action {self.name} on {len(directory_paths)} directories")

        # Pre-load image classifier and prototype before processing images
        self.ensure_image_classifier_loaded(callbacks.notify_callback)
        self.ensure_prototype_loaded(callbacks.notify_callback)

        # The vectorized batch path only checks prototype similarity, bypassing
        # _evaluate_image_path_match entirely — correct only when prototype is
        # the sole enabled validation type. Any other enabled type (image
        # classifier, embedding, prompts, filename-contains, base-stem) needs
        # per-file OR-combined evaluation via the media_paths sweep below.
        # Given media_paths (e.g. files of a profile's lists, which the batch
        # path can't see), the sweep runs for prototype-only rules too.
        if self.use_prototype and not self.has_non_prototype_validation() and media_paths is None:
            self._run_with_batch_prototype_validation(
                directory_paths, callbacks, max_images_per_batch, on_complete=on_complete
            )
        elif media_paths is not None:
            self._run_media_paths_sweep(media_paths, callbacks, on_complete=on_complete)
        else:
            logger.error(
                _(
                    "Classifier action {0!r} needs media_paths for its enabled validation type(s); "
                    "caller must resolve directory_paths via "
                    "ClassifierActionsManager.gather_sorted_media_paths() before calling run()."
                ).format(self.name)
            )

    def has_non_prototype_validation(self) -> bool:
        return bool(
            self.use_embedding
            or self.use_image_classifier
            or self.use_prompts
            or self.use_filename_contains
            or self.use_base_stem_match
            or self.use_llm_question
        )

    def has_frame_level_validation(self) -> bool:
        """Any enabled type that judges dynamic media frame by frame: all but
        the LLM question and an LLM classifier, which judge the file as a whole."""
        return bool(
            self.use_prototype
            or self.use_embedding
            or (self.use_image_classifier and not self.uses_llm_classifier())
            or self.use_prompts
            or self.use_filename_contains
            or self.use_base_stem_match
        )

    def _run_media_paths_sweep(
        self,
        media_paths: list[tuple[str, str]],
        callbacks: ActionCallbacks,
        on_complete: Optional[Callable[[dict], None]] = None,
    ):
        """Evaluate/act on each (media_path, base_directory) pair via the full
        OR-combined validation logic in run_on_media_path. Runs in a background
        thread, matching _run_with_batch_prototype_validation's behavior.

        base_directory must be the top-level directory the file was gathered
        under, not its own immediate parent — see run()'s docstring."""
        from Weidr.compare.llm_question import cancel_scope, track_llm_calls
        from extensions.llm import CancelToken

        token = CancelToken()
        self._run_cancel = token

        def sweep_worker():
            outcomes = 0
            errors = 0
            files_checked = 0
            tracker = None
            try:
                total = len(media_paths)
                if callbacks.notify_callback:
                    callbacks.notify_callback(_("Evaluating {0} files...").format(total))
                with cancel_scope(token), track_llm_calls() as tracker:
                    for media_path, base_directory in media_paths:
                        if token.is_cancelled:
                            break
                        files_checked += 1
                        try:
                            result = self.run_on_media_path(
                                media_path, callbacks, base_directory=base_directory
                            )
                            if result is not None:
                                outcomes += 1
                        except Exception as e:
                            errors += 1
                            logger.error(
                                _("Error running action on {0}: {1}").format(media_path, e)
                            )
            except Exception as e:
                logger.error(_("Error in classifier action media sweep: {0}").format(e))
            finally:
                if self._run_cancel is token:
                    self._run_cancel = None
                if token.is_cancelled:
                    logger.info(_("Classifier action {0} was cancelled after {1} files").format(
                        self.name, files_checked))
                self._invoke_on_complete(
                    on_complete,
                    files_checked=files_checked,
                    outcomes=outcomes,
                    errors=errors,
                    llm_calls=tracker.model_calls if tracker is not None else 0,
                    cancelled=token.is_cancelled,
                )

        start_thread(sweep_worker, use_asyncio=False)

    def _evaluate_image_path_match(
        self, image_path: str, lookahead_eval_cache=None, _detail_out: Optional[list] = None
    ) -> tuple[bool, Optional[str]]:
        # Note: Image classifier and prototype should be loaded before calling this method
        # (see ClassifierActionsWindow.run_classifier_action for pre-loading)
        #
        # _detail_out: optional single-element list. When provided, _detail_out[0] is set
        # to a TriggerDetail describing what triggered. Used only for the manual seek flow;
        # all normal callers leave it None.
        if not self.can_run:
            return False, None

        # Check each enabled validation type with short-circuit OR logic
        if self.use_prototype:
            if self._check_prototype_validation(image_path):
                if _detail_out is not None:
                    _detail_out[0] = TriggerDetail(trigger_type="prototype")
                return True, None

        # Check lookaheads first - if any pass, skip this prevalidation
        if self._check_lookaheads(image_path, lookahead_eval_cache=lookahead_eval_cache):
            return False, None

        if self.use_embedding:
            if CompareEmbeddingClip.multi_text_compare(image_path, self.positives, self.negatives, self.text_embedding_threshold):
                if _detail_out is not None:
                    _detail_out[0] = TriggerDetail(trigger_type="embedding")
                return True, None

        if self.use_image_classifier and not self.uses_llm_classifier():
            if self.image_classifier is None and self.image_classifier_name:
                # Lazy attempt; no notify callback here.
                self.ensure_image_classifier_loaded(None)
            if self.image_classifier is not None:
                if self.classification_mode == ClassifierClassificationMode.MODEL_STRATEGY:
                    predicted_category = self._classify_with_classifier(image_path)
                    positive_categories = self._resolve_model_strategy_positive_categories()
                    if predicted_category in positive_categories:
                        if _detail_out is not None:
                            _detail_out[0] = self._build_classifier_detail(image_path, predicted_category)
                        return True, predicted_category
                else:
                    if self._test_categories_with_classifier(
                        image_path, self.image_classifier_selected_categories
                    ):
                        try:
                            predicted_category = self._classify_with_classifier(image_path)
                        except Exception:
                            predicted_category = None
                        if _detail_out is not None:
                            _detail_out[0] = self._build_classifier_detail(image_path, predicted_category)
                        if predicted_category in self.image_classifier_selected_categories:
                            return True, predicted_category
                        return True, None
            else:
                if not self._missing_image_classifier_logged:
                    logger.error(_("Classifier {0} not found for classifier action {1}").format(
                        self.image_classifier_name, self.name))
                    self._missing_image_classifier_logged = True

        if self.use_prompts:
            if self._check_prompt_validation(image_path):
                if _detail_out is not None:
                    _detail_out[0] = TriggerDetail(trigger_type="prompt")
                return True, None

        if self.use_filename_contains:
            if self._check_filename_contains(image_path):
                if _detail_out is not None:
                    _detail_out[0] = TriggerDetail(trigger_type="filename")
                return True, None

        if self.use_base_stem_match:
            if self._check_base_stem_match(image_path):
                if _detail_out is not None:
                    _detail_out[0] = TriggerDetail(trigger_type="base_stem_match")
                return True, None

        # Last: a model call costs the most, and any earlier match saves it.
        if self.has_whole_media_validation() and not _is_whole_media_deferred():
            matched, category = self._check_whole_media_types(image_path, False, _detail_out)
            if matched:
                return True, category

        # No validation type passed
        return False, None

    def _evaluate_image_path_match_and(
        self, image_path: str, lookahead_eval_cache=None, _detail_out: Optional[list] = None
    ) -> tuple[bool, Optional[str]]:
        """AND-mode counterpart to _evaluate_image_path_match(): every enabled
        validation type must match, rather than short-circuiting on the first
        one that does. Kept as a fully separate method (mirroring the OR
        method's structure type-by-type) rather than adding branches inside
        _evaluate_image_path_match() -- short-circuit-on-first-True and
        require-all-True don't share enough control flow to interleave
        cleanly, and this way the existing OR method stays byte-for-byte
        untouched.

        Lookaheads keep their existing veto semantics: any lookahead passing
        means "do not match this rule" in both AND and OR mode, checked
        before any validation type (a lookahead is a veto, not one of the
        types being AND-combined).

        If no validation type is enabled at all, returns (False, None) --
        matching the OR method's behavior for the same degenerate case,
        rather than vacuously satisfying an empty AND.

        _detail_out (when provided) ends up describing the last enabled type
        evaluated (in the same fixed order as the OR method), since with AND
        semantics every enabled type must match and there's no single
        "the one that triggered it" answer the way there is for OR.
        """
        if not self.can_run:
            return False, None

        # Lookaheads are a veto, not a type to AND together -- same
        # short-circuit-to-no-match semantics as the OR method.
        if self._check_lookaheads(image_path, lookahead_eval_cache=lookahead_eval_cache):
            return False, None

        matched_category: Optional[str] = None
        any_type_enabled = False

        if self.use_prototype:
            any_type_enabled = True
            if not self._check_prototype_validation(image_path):
                return False, None
            if _detail_out is not None:
                _detail_out[0] = TriggerDetail(trigger_type="prototype")

        if self.use_embedding:
            any_type_enabled = True
            if not CompareEmbeddingClip.multi_text_compare(
                image_path, self.positives, self.negatives, self.text_embedding_threshold
            ):
                return False, None
            if _detail_out is not None:
                _detail_out[0] = TriggerDetail(trigger_type="embedding")

        if self.use_image_classifier and self.uses_llm_classifier():
            any_type_enabled = True  # checked last, below
        elif self.use_image_classifier:
            any_type_enabled = True
            if self.image_classifier is None and self.image_classifier_name:
                self.ensure_image_classifier_loaded(None)
            if self.image_classifier is None:
                if not self._missing_image_classifier_logged:
                    logger.error(_("Classifier {0} not found for classifier action {1}").format(
                        self.image_classifier_name, self.name))
                    self._missing_image_classifier_logged = True
                return False, None
            if self.classification_mode == ClassifierClassificationMode.MODEL_STRATEGY:
                predicted_category = self._classify_with_classifier(image_path)
                positive_categories = self._resolve_model_strategy_positive_categories()
                if predicted_category not in positive_categories:
                    return False, None
                if _detail_out is not None:
                    _detail_out[0] = self._build_classifier_detail(image_path, predicted_category)
                matched_category = predicted_category
            else:
                if not self._test_categories_with_classifier(
                    image_path, self.image_classifier_selected_categories
                ):
                    return False, None
                try:
                    predicted_category = self._classify_with_classifier(image_path)
                except Exception:
                    predicted_category = None
                if _detail_out is not None:
                    _detail_out[0] = self._build_classifier_detail(image_path, predicted_category)
                if predicted_category in self.image_classifier_selected_categories:
                    matched_category = predicted_category

        if self.use_prompts:
            any_type_enabled = True
            if not self._check_prompt_validation(image_path):
                return False, None
            if _detail_out is not None:
                _detail_out[0] = TriggerDetail(trigger_type="prompt")

        if self.use_filename_contains:
            any_type_enabled = True
            if not self._check_filename_contains(image_path):
                return False, None
            if _detail_out is not None:
                _detail_out[0] = TriggerDetail(trigger_type="filename")

        if self.use_base_stem_match:
            any_type_enabled = True
            if not self._check_base_stem_match(image_path):
                return False, None
            if _detail_out is not None:
                _detail_out[0] = TriggerDetail(trigger_type="base_stem_match")

        # Last, so a cheaper type that fails saves the model call.
        if self.has_whole_media_validation():
            any_type_enabled = True
            if not _is_whole_media_deferred():
                matched, category = self._check_whole_media_types(image_path, True, _detail_out)
                if not matched:
                    return False, None
                matched_category = category or matched_category

        if not any_type_enabled:
            # No validation type enabled -- mirror the OR method's "no
            # validation type passed" result rather than vacuously matching
            # everything (an empty AND is trivially true otherwise).
            return False, None

        return True, matched_category

    def _evaluate_image_path_match_for_mode(
        self, *args, **kwargs
    ) -> tuple[bool, Optional[str]]:
        """Dispatch to the OR (default) or AND evaluator per validation_combine_mode.

        Forwards args/kwargs transparently (not re-declared as named
        parameters with defaults) so callers -- and tests that patch
        _evaluate_image_path_match or _evaluate_image_path_match_and with a
        narrower signature matching only the kwargs a given call site
        actually passes -- see exactly the same call shape as calling the
        target method directly.
        """
        if self.validation_combine_mode == ValidationCombineMode.AND:
            return self._evaluate_image_path_match_and(*args, **kwargs)
        return self._evaluate_image_path_match(*args, **kwargs)

    def _build_classifier_detail(self, image_path: str, category: Optional[str]) -> "TriggerDetail":
        """Build a TriggerDetail for a classifier match (image or audio domain),
        including ranked predictions. predict_image/predict_audio cache internally
        so this is effectively free after classify_image/classify_audio ran."""
        top_preds = None
        try:
            if self.image_classifier:
                top_preds = self._predict_ranked_with_classifier(image_path)
        except Exception:
            pass
        trigger_type = "audio_classifier" if self.classifier_domain == "audio" else "image_classifier"
        return TriggerDetail(trigger_type=trigger_type, category=category, top_predictions=top_preds)

    def media_type_allowed(self, path: str) -> bool:
        """Return False when applies_to_media_types is set and path's type is not in it."""
        if self.applies_to_media_types is None:
            return True
        return get_media_type_for_path(path) in self.applies_to_media_types

    def describe_image_prediction(self, image_path: str) -> Optional["TriggerDetail"]:
        """Ranked classifier predictions for *image_path*, match or no match.

        find_first_trigger_slot() reports detail only when something triggered,
        so it cannot answer why an image did NOT classify as expected. This
        runs the classifier and reports what it saw, with no threshold applied.

        Returns None when this action has no image classifier to consult.
        """
        if not self.use_image_classifier:
            return None
        if self.image_classifier is None and self.image_classifier_name:
            self.ensure_image_classifier_loaded(None)
        if self.image_classifier is None:
            return None
        try:
            predicted_category = self._classify_with_classifier(image_path)
        except Exception:
            logger.exception(_("describe_image_prediction failed for {0}").format(image_path))
            return None
        return self._build_classifier_detail(image_path, predicted_category)

    def find_first_trigger_slot(
        self, media_path: str, start_slot: int = 0, sample_ratio: Optional[float] = None
    ) -> Optional["TriggerFrameResult"]:
        """Scan sampled frames of a media file and return the position of the
        first matching frame, provided the action's positive-frame threshold is met.

        A still image is treated as a single-slot scan: it either matches or it
        does not, with no frame-ratio threshold to apply. There is nothing to
        seek to, but the returned detail is what makes the manual check useful
        on stills -- see describe_image_prediction() for the no-match case.

        Mirrors run_on_media_path() sampling and threshold logic but returns seek
        info instead of dispatching. Does not touch any prevalidation cache.
        Returns None if the threshold is not met.

        start_slot: skip all slots before this index, enabling "next trigger" cycling.
            Call with start_slot = last_result.slot_index + 1 and wrap to 0 on None.

        sample_ratio: when provided, overrides self.dynamic_content_sample_ratio and
            disables the configured max-samples cap, sampling up to every available
            frame. Use 1.0 for interactive seeks where precision matters more than speed.

        For a rule with an LLM question the result can concern the whole file
        (TriggerFrameResult.whole_media); see _find_trigger_with_llm().
        """
        if not self.media_type_allowed(media_path):
            return None

        if not is_classifier_dynamic_media_path(media_path):
            # Still image: one slot, no threshold, nothing to seek to. start_slot
            # past the only slot means the caller already cycled through it.
            if start_slot > 0:
                return None
            detail_out: list = [None]
            try:
                is_match, _unused = self._evaluate_image_path_match_for_mode(
                    media_path, _detail_out=detail_out
                )
            except Exception:
                logger.exception(
                    _("find_first_trigger_slot failed for still {0}").format(media_path)
                )
                return None
            if not is_match:
                return None
            return TriggerFrameResult(
                slot_index=0,
                total_planned_slots=1,
                frame_path=media_path,
                detail=detail_out[0],
            )

        if self.has_whole_media_validation():
            return self._find_trigger_with_llm(media_path, start_slot, sample_ratio)
        return self._find_first_frame_trigger_slot(media_path, start_slot, sample_ratio)

    def _find_trigger_with_llm(
        self, media_path: str, start_slot: int, sample_ratio: Optional[float]
    ) -> Optional["TriggerFrameResult"]:
        """find_first_trigger_slot() for dynamic media and a rule with an LLM
        question or LLM classifier, combined as in
        _evaluate_dynamic_media_with_llm(). A match found by the frame-level
        types keeps its frame position (AND also needs the whole-media types to
        match); a match resting on the whole-media types alone is
        returned with whole_media set, and only for start_slot 0, so cycling
        through triggers wraps back to it."""
        and_mode = self.validation_combine_mode == ValidationCombineMode.AND
        frame_result = None
        if self.has_frame_level_validation():
            with _whole_media_deferred():
                frame_result = self._find_first_frame_trigger_slot(media_path, start_slot, sample_ratio)
            if frame_result is not None and not and_mode:
                return frame_result
            if frame_result is None and and_mode:
                return None
        if frame_result is None and start_slot > 0:
            return None
        detail_out: list = [None]
        try:
            if self.lookahead_names and self._check_lookaheads(FrameCache.get_image_path(media_path)):
                return None
            matched, _category = self._check_whole_media_types(media_path, and_mode, detail_out)
            if not matched:
                return None
        except Exception:
            logger.exception(_("find_first_trigger_slot failed for {0}").format(media_path))
            return None
        if frame_result is not None:
            frame_result.detail = detail_out[0] or frame_result.detail
            return frame_result
        return TriggerFrameResult(
            slot_index=0,
            total_planned_slots=1,
            frame_path=media_path,
            detail=detail_out[0],
            whole_media=True,
        )

    def _find_first_frame_trigger_slot(
        self, media_path: str, start_slot: int, sample_ratio: Optional[float]
    ) -> Optional["TriggerFrameResult"]:
        """The frame scan of find_first_trigger_slot() for dynamic media."""
        if sample_ratio is not None:
            # Interactive/manual seek: sample densely with no artificial frame-count cap.
            # _compute_sample_indices will still clamp to total_items, preventing runaway.
            planned_slots, sample_iter = FrameCache.stream_frame_samples(
                media_path,
                sample_ratio=sample_ratio,
                detect_pseudostatic=False,
                max_samples=2 ** 31 - 1,
            )
        else:
            planned_slots, sample_iter = FrameCache.stream_frame_samples(
                media_path,
                sample_ratio=self.dynamic_content_sample_ratio,
                detect_pseudostatic=False,
            )
        if planned_slots <= 0:
            return None

        if start_slot > 0:
            # Materialize (almost certainly already cached) and take the sub-range.
            all_frames = list(sample_iter)
            planned_slots = len(all_frames)
            if start_slot >= planned_slots:
                return None
            scan_frames = all_frames[start_slot:]
            slot_offset = start_slot
        else:
            scan_frames = sample_iter   # stay lazy when scanning from the beginning
            slot_offset = 0

        n = len(scan_frames) if hasattr(scan_frames, "__len__") else planned_slots
        result = count_sample_matches(
            scan_frames,
            n,
            max(1, math.ceil(n * self.dynamic_content_positive_ratio)),
            self._evaluate_image_path_match_for_mode,
            slot_offset=slot_offset,
        )
        if not result.threshold_met:
            return None
        # Seek to the first positive frame, not the one that crossed the threshold.
        # Re-evaluate it with detail capture; predict_image caches results
        # internally so this extra call is effectively free.
        detail_out: list = [None]
        try:
            self._evaluate_image_path_match_for_mode(result.first_match_path, _detail_out=detail_out)
        except Exception:
            pass
        return TriggerFrameResult(
            slot_index=result.first_match_index,
            total_planned_slots=planned_slots,
            frame_path=result.first_match_path,
            detail=detail_out[0],
        )

    def run_on_media_path(
        self,
        media_path,
        callbacks: ActionCallbacks,
        base_directory: Optional[str] = None,
        dry_run: bool = False,
    ) -> Optional[ClassifierActionType]:
        """Evaluate this action against *media_path* and (unless *dry_run*)
        execute it. With dry_run=True, matching returns the would-be action
        type without invoking run_action — no file I/O, callbacks, or
        FileAction history."""
        if not self.can_run:
            return None
        if not self.media_type_allowed(media_path):
            return None
        hide_callback = callbacks.hide_callback
        notify_callback = callbacks.notify_callback
        add_mark_callback = callbacks.add_mark_callback
        blur_callback = callbacks.blur_callback
        if is_classifier_dynamic_media_path(media_path) and self.has_whole_media_validation():
            matched, category = self._evaluate_dynamic_media_with_llm(media_path)
            if not matched:
                return None
            if dry_run:
                return self.action
            return self.run_action(
                media_path,
                callbacks,
                base_directory=base_directory or os.path.dirname(media_path),
                resolved_category=category,
            )
        if is_classifier_dynamic_media_path(media_path):
            lookahead_eval_cache = {}
            result = evaluate_dynamic_media(
                media_path,
                lambda sampled_path: self._evaluate_image_path_match_for_mode(
                    sampled_path, lookahead_eval_cache=lookahead_eval_cache
                ),
                sample_ratio=self.dynamic_content_sample_ratio,
                positive_ratio=self.dynamic_content_positive_ratio,
                detect_pseudostatic=self.use_pseudostatic_dynamic_media,
            )
            if result is not None:
                if config.debug:
                    stats = FrameCache.get_dynamic_media_stats(media_path)
                    media_type = stats.media_type if stats else "dynamic"
                    total_items = stats.total_items if stats else None
                    duration_seconds = stats.duration_seconds if stats else None
                    logger.debug(
                        "Dynamic prevalidation summary | action=%s media=%s type=%s "
                        "sample_idx=%s/%s tested=%s positives=%s required=%s met=%s reached_last=%s "
                        "total_items=%s duration_s=%s",
                        self.name,
                        media_path,
                        media_type,
                        result.last_processed_index + 1,
                        result.planned_slots,
                        result.processed_samples,
                        result.positive_count,
                        result.required_positive_count,
                        result.threshold_met,
                        result.reached_last_sample,
                        total_items,
                        f"{duration_seconds:.2f}" if isinstance(duration_seconds, (int, float)) else "n/a",
                    )
                pseudostatic_match = (
                    self.use_pseudostatic_dynamic_media
                    and FrameCache.is_pseudostatic_dynamic_media(media_path)
                )
                if result.threshold_met or pseudostatic_match:
                    if dry_run:
                        return self.action
                    return self.run_action(
                        media_path,
                        callbacks,
                        base_directory=base_directory or os.path.dirname(media_path),
                        resolved_category=result.matched_category,
                    )
                return None

        try:
            return self.run_on_image_path(
                media_path,
                callbacks,
                base_directory=base_directory or os.path.dirname(media_path),
                dry_run=dry_run,
            )
        except Exception as e:
            # For non-image media, fall back to first extracted frame.
            # TODO: Extend dynamic multi-sample handling to additional media
            # types (HTML/audio and others) instead of first-frame fallback.
            actual_image_path = FrameCache.get_image_path(media_path)
            if actual_image_path == media_path:
                raise e
            return self.run_on_image_path(
                actual_image_path,
                callbacks,
                base_directory=base_directory or os.path.dirname(media_path),
                dry_run=dry_run,
            )

    def _evaluate_dynamic_media_with_llm(
        self, media_path: str, _detail_out: Optional[list] = None
    ) -> tuple[bool, Optional[str]]:
        """Match a dynamic media file for a rule with an LLM question or LLM
        classifier.

        The other enabled types judge sampled frames as usual and give one
        result for the file; the LLM types are asked once, about the whole
        file. OR asks only when the frames do not match, AND only when they
        do. With no other type enabled the frames are not sampled. Lookahead
        vetoes are checked on the first frame or page before the LLM.
        """
        and_mode = self.validation_combine_mode == ValidationCombineMode.AND
        # Without frame-level types the frames are neutral: no match for OR,
        # no veto for AND.
        frames_matched = and_mode
        category: Optional[str] = None
        lookahead_eval_cache: dict = {}
        if self.has_frame_level_validation():
            with _whole_media_deferred():
                result = evaluate_dynamic_media(
                    media_path,
                    lambda sampled_path: self._evaluate_image_path_match_for_mode(
                        sampled_path, lookahead_eval_cache=lookahead_eval_cache
                    ),
                    sample_ratio=self.dynamic_content_sample_ratio,
                    positive_ratio=self.dynamic_content_positive_ratio,
                    detect_pseudostatic=self.use_pseudostatic_dynamic_media,
                )
                if result is None:
                    # No samples planned: the first frame or page stands in.
                    frames_matched, category = self._evaluate_image_path_match_for_mode(
                        FrameCache.get_image_path(media_path), lookahead_eval_cache=lookahead_eval_cache
                    )
                else:
                    frames_matched = result.threshold_met or (
                        self.use_pseudostatic_dynamic_media
                        and FrameCache.is_pseudostatic_dynamic_media(media_path)
                    )
                    category = result.matched_category
        if frames_matched != and_mode:
            # OR: the frames matched; AND: they did not. The question cannot
            # change the outcome.
            return frames_matched, category
        if self.lookahead_names and self._check_lookaheads(
                FrameCache.get_image_path(media_path), lookahead_eval_cache=lookahead_eval_cache):
            return False, None
        matched, llm_category = self._check_whole_media_types(media_path, and_mode, _detail_out)
        if not matched:
            return False, None
        return True, llm_category or category

    def run_on_image_path(
        self,
        image_path,
        callbacks: ActionCallbacks,
        base_directory: Optional[str] = None,
        dry_run: bool = False,
    ) -> Optional[ClassifierActionType]:
        if not self.can_run:
            return None
        is_match, matched_category = self._evaluate_image_path_match_for_mode(image_path)
        if is_match:
            if dry_run:
                return self.action
            return self.run_action(
                image_path,
                callbacks,
                base_directory=base_directory,
                resolved_category=matched_category,
            )
        return None

    def _resolve_classifier_target_category(self, image_path: str) -> Optional[str]:
        if not self.use_image_classifier:
            return None
        if self.image_classifier is None and self.image_classifier_name:
            self.ensure_image_classifier_loaded(None)
        if self.image_classifier is None:
            return None
        predicted_category = self._classify_with_classifier(image_path)
        if predicted_category is None:
            return None
        if self.classification_mode == ClassifierClassificationMode.MODEL_STRATEGY:
            positive_categories = self._resolve_model_strategy_positive_categories()
            return predicted_category if predicted_category in positive_categories else None
        if self.image_classifier_selected_categories:
            return (
                predicted_category
                if predicted_category in self.image_classifier_selected_categories
                else None
            )
        return None

    def _resolve_action_target_directory(
        self,
        image_path: str,
        base_directory: Optional[str] = None,
        resolved_category: Optional[str] = None,
    ) -> Optional[str]:
        if self.action_modifier:
            return self.action_modifier
        if not self.is_move_action():
            return None
        category = resolved_category or self._resolve_classifier_target_category(image_path)
        if not category:
            return None
        resolved_base_dir = (base_directory or os.path.dirname(image_path) or "").strip()
        if not resolved_base_dir:
            return None
        return os.path.join(resolved_base_dir, category)

    def _resolve_rotation_degrees(
        self,
        image_path: str,
        resolved_category: Optional[str] = None,
    ) -> Optional[int]:
        """Resolve how many degrees clockwise to rotate for a ROTATE action.

        A static ``action_modifier`` (e.g. "90") wins if set, the same way a
        static action_modifier overrides the classifier-derived MOVE target
        directory in :meth:`_resolve_action_target_directory`. Otherwise the
        degrees are parsed straight from the classifier's own predicted
        category label -- the orientation-detection model's categories already
        *are* the rotation amount needed to correct the image.
        """
        if self.action_modifier:
            return parse_rotation_label(self.action_modifier)
        category = resolved_category or self._resolve_classifier_target_category(image_path)
        if not category:
            return None
        return parse_rotation_label(category)

    def run_action(
        self,
        image_path,
        callbacks: ActionCallbacks,
        base_directory: Optional[str] = None,
        resolved_category: Optional[str] = None,
    ):
        hide_callback = callbacks.hide_callback
        notify_callback = callbacks.notify_callback
        add_mark_callback = callbacks.add_mark_callback
        blur_callback = callbacks.blur_callback
        generate_callback = callbacks.generate_callback
        base_message = self.name + _(" detected")
        if self.action == ClassifierActionType.SKIP:
            notify_callback("\n" + base_message + _(" - skipped"), base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
        elif self.action == ClassifierActionType.HIDE:
            hide_callback(image_path)
            notify_callback("\n" + base_message + _(" - hidden"), base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
        elif self.action == ClassifierActionType.NOTIFY:
            notify_callback("\n" + base_message, base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
        elif self.action == ClassifierActionType.ADD_MARK:
            add_mark_callback(image_path)
            notify_callback("\n" + base_message + _(" - marked"), base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
        elif self.action == ClassifierActionType.ROTATE:
            degrees = self._resolve_rotation_degrees(image_path, resolved_category=resolved_category)
            if degrees is None:
                notify_callback("\n" + base_message + _(" - could not determine rotation angle, skipped"),
                                base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
            elif degrees == 0:
                notify_callback("\n" + base_message + _(" - already correctly oriented"),
                                base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
            else:
                media_type = get_media_type_for_path(image_path)
                result = None
                if media_type == CompareMediaType.IMAGE:
                    notify_callback("\n" + base_message + _(" - rotating {0} degrees (new file)").format(degrees),
                                    base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
                    result = ImageOps.rotate_image_to_degrees(image_path, degrees)
                elif media_type == CompareMediaType.GIF:
                    notify_callback("\n" + base_message + _(" - rotating {0} degrees (new file)").format(degrees),
                                    base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
                    result = ImageOps.rotate_gif_to_degrees(image_path, degrees)
                elif media_type == CompareMediaType.VIDEO:
                    notify_callback("\n" + base_message + _(" - rotating {0} degrees (new file)").format(degrees),
                                    base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
                    try:
                        result = VideoOps.rotate_video(image_path, degrees)
                    except Exception as e:
                        logger.error(
                            _("Error rotating video at {0} for classifier action {1}: {2}").format(image_path, self.name, e)
                        )
                else:
                    # SVG/HTML/PDF/ePub can't be rotated in their own format -- render a
                    # raster stand-in (reusing the existing FrameCache extraction
                    # used for classification) and write the rotated result as a
                    # new sibling file next to the real source. Never touches the
                    # source file or overwrites the FrameCache temp render itself.
                    true_source_path, frame_path = resolve_rendered_frame_source(image_path)
                    if true_source_path is None:
                        notify_callback("\n" + base_message + _(" - rotation not supported for this file type, skipped"),
                                        base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
                    else:
                        out_path = rotated_sibling_output_path(true_source_path, frame_path)
                        notify_callback(
                            "\n" + base_message + _(" - rotating {0} degrees, saving rendered preview: {1}").format(
                                degrees, os.path.basename(out_path)
                            ),
                            base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False,
                        )
                        result = ImageOps.rotate_image_to_degrees(frame_path, degrees, output_path=out_path)
                if result is None:
                    logger.error(
                        _("Error rotating file at {0} for classifier action {1}").format(image_path, self.name)
                    )
        elif self.action.requires_target_directory():
            target_directory = self._resolve_action_target_directory(
                image_path,
                base_directory=base_directory,
                resolved_category=resolved_category,
            )
            if target_directory is not None and len(target_directory) > 0:
                if not os.path.exists(target_directory):
                    try:
                        os.makedirs(target_directory, exist_ok=True)
                        logger.info(
                            _(
                                "Created missing action target directory for classifier action "
                                "{0}: {1}"
                            ).format(self.name, target_directory)
                        )
                    except Exception as e:
                        raise Exception(
                            "Invalid move target directory for classifier action "
                            + self.name + ": " + target_directory + f" ({e})"
                        )
                already_at_target = (
                    os.path.normpath(os.path.dirname(image_path))
                    == os.path.normpath(target_directory)
                )
                if not already_at_target:
                    action_modifier_name = Utils.get_relative_dirpath(target_directory, levels=2)
                    action_type = ActionType.MOVE_FILE if self.action == ClassifierActionType.MOVE else ActionType.COPY_FILE
                    specific_message = _("Moving file: ") + os.path.basename(image_path) + " -> " + action_modifier_name
                    notify_callback("\n" + specific_message, base_message=base_message,
                                    action_type=action_type, is_manual=False)
                    try:
                        FileAction.add_file_action(
                            Utils.move_file if self.action == ClassifierActionType.MOVE else Utils.copy_file,
                            image_path, target_directory
                        )
                    except Exception as e:
                        if (self.action == ClassifierActionType.MOVE and
                            "File already exists:" in str(e) and
                            os.path.exists(image_path)):
                            target_path = os.path.join(target_directory, os.path.basename(image_path))
                            if Utils.calculate_hash(image_path) == Utils.calculate_hash(target_path):
                                # The file already exists in target, so we need to remove it from the source
                                # NOTE: this is a hack to avoid an error that sometimes happens where a file gets stranded
                                # possibly due to the Teikr application re-saving it after the move, but it could 
                                # technically happen for other more valid reasons. Ideally need to identify why this error
                                # occurs and fix it.
                                try:
                                    with Utils.file_operation_lock:
                                        os.remove(image_path)
                                        logger.info(
                                            _("Removed file from source: {0}").format(image_path)
                                        )
                                except Exception as e:
                                    logger.error(
                                        _("Error removing file from source: {0}: {1}").format(image_path, e)
                                    )
                            elif ImageOps.compare_image_content_without_exif(image_path, target_path):
                                # Hash comparison failed, but image content is identical
                                # (different EXIF data but same visual content)
                                logger.info(f"File hashes differ but image content matches: {image_path} <> {target_path}")
                                logger.info(
                                    _(
                                        "Replacing target file with source file (source has more "
                                        "EXIF data)"
                                    )
                                )
                                try:
                                    # Replace target with source file (source has more information)
                                    FileAction.add_file_action(
                                        Utils.move_file if self.action == ClassifierActionType.MOVE else Utils.copy_file,
                                        image_path, target_directory, auto=True, overwrite_existing=True
                                    )
                                    logger.info(
                                        _("Replaced target file with source: {0}").format(image_path)
                                    )
                                except Exception as e:
                                    logger.error(
                                        _("Error replacing target file with source: {0}: {1}").format(image_path, e)
                                    )
                            else:
                                logger.error(e)
                        else:
                            logger.error(e)
            else:
                raise Exception("Target directory not defined on classifier action "  + self.name)
        elif self.action == ClassifierActionType.DELETE:
            notify_callback("\n" + _("Deleting file: ") + os.path.basename(image_path), base_message=base_message,
                            action_type=ActionType.REMOVE_FILE, is_manual=False)
            try:
                with Utils.file_operation_lock:
                    os.remove(image_path)
                    logger.info(_("Deleted file at {0}").format(image_path))
            except Exception as e:
                logger.error(_("Error deleting file at {0}: {1}").format(image_path, e))
        elif self.action == ClassifierActionType.BLUR:
            notify_callback("\n" + base_message + _(" - blurred"), base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
            if blur_callback is not None:
                blur_callback(image_path)
        elif self.action == ClassifierActionType.GENERATE:
            if self.related_image_edit_suffix:
                from Weidr.files.related_image import should_run_generate_action
                search_dir = self.action_modifier or base_directory or os.path.dirname(image_path)
                if not should_run_generate_action(image_path, self.related_image_edit_suffix, search_dir):
                    return None
            notify_callback("\n" + base_message + _(" - generating"), base_message=base_message, action_type=ActionType.GENERATE_IMAGE, is_manual=False)
            if generate_callback is not None:
                target_dir = os.path.dirname(image_path) if self.move_to_same_dir else None
                generate_callback(image_path, self.related_image_edit_suffix or None, target_dir=target_dir)
        elif self.action == ClassifierActionType.SCRAMBLE:
            notify_callback("\n" + base_message + _(" - scrambling"), base_message=base_message, action_type=ActionType.SYSTEM, is_manual=False)
            scramble_callback = callbacks.scramble_callback
            if scramble_callback is not None:
                scramble_callback(image_path, self.related_image_edit_suffix or None)
        return self.action

    def get_negatives_str(self):
        if len(self.negatives) > 0:
            out = ""
            for i in range(len(self.negatives)):
                out += self.negatives[i].replace(",", "\\,") + ", " if i < len(self.negatives)-1 else self.negatives[i]
            return out
        else:
            return ClassifierAction.NO_NEGATIVES_STR

    def validate(self):
        if self.name is None or len(self.name) == 0:
            raise Exception('Classifier action name is None or empty')
        
        # Check if at least one validation type is enabled
        if not (
            self.use_embedding
            or self.use_image_classifier
            or self.use_prompts
            or self.use_blacklist
            or self.use_prototype
            or self.use_pseudostatic_dynamic_media
            or self.use_filename_contains
            or self.use_base_stem_match
            or self.use_llm_question
        ):
            raise Exception(
                "At least one validation type (embedding, image classifier, prompts, "
                "prompts blacklist, prototype, pseudo-static dynamic media, filename contains, "
                "base stem match or LLM question) must be enabled."
            )

        if self.use_filename_contains and not self.filename_contains_patterns:
            raise Exception("At least one filename pattern must be set when using filename contains validation.")

        if self.use_llm_question:
            if not self.llm_question.strip():
                raise Exception(_("A question must be set when using LLM question validation."))
            if self.applies_to_media_types is not None and all(
                mt == CompareMediaType.AUDIO for mt in self.applies_to_media_types
            ):
                raise Exception(_("LLM question validation cannot be used for audio."))
        
        # Validate prototype settings if enabled
        if self.use_prototype:
            if not self.prototype_directory or not self.prototype_directory.strip():
                raise Exception("Prototype directory must be set when using prototype validation.")
            if not os.path.isdir(self.prototype_directory):
                raise Exception(f"Prototype directory does not exist: {self.prototype_directory}")
            # Validate negative prototype directory if set
            if self.negative_prototype_directory and self.negative_prototype_directory.strip():
                if not os.path.isdir(self.negative_prototype_directory):
                    raise Exception(f"Negative prototype directory does not exist: {self.negative_prototype_directory}")
        
        # Check if positives/negatives are set when needed
        if (self.use_embedding or self.use_prompts) and (self.positives is None or len(self.positives) == 0) and \
                (self.negatives is None or len(self.negatives) == 0):
            raise Exception("At least one of positive or negative texts must be set when using embedding or prompt validation.")
        
        # Validate image classifier settings if enabled (registry only — no lazy load here;
        # wrappers load lazily during prevalidation via ensure_image_classifier_loaded).
        if self.use_image_classifier:
            domain_label = "audio" if self.classifier_domain == "audio" else "image"
            manager = self._classifier_domain_manager()
            name = (self.image_classifier_name or "").strip()
            if name:
                resolved = manager.resolve_registered_model_name(self.image_classifier_name)
                if resolved is None:
                    keys = list(manager.classifier_metadata.keys())
                    raise Exception(
                        f"The {domain_label} classifier \"{self.image_classifier_name}\" was not found in the available {domain_label} classifiers. "
                        f"Registered model_name keys: {keys}. "
                        f"If this is a Hugging Face repo id, ensure the model config sets hf_repo_id to match."
                    )
                model_cfg = manager.classifier_metadata[resolved]
                allowed = set(model_cfg.model_categories)
                if self.image_classifier_selected_categories:
                    bad = [c for c in self.image_classifier_selected_categories if c not in allowed]
                    if bad:
                        raise Exception(
                            f"One or more selected categories {bad} were not found in the {domain_label} classifier's "
                            f"category options (model \"{resolved}\": {list(model_cfg.model_categories)})"
                        )
            if self.classification_mode == ClassifierClassificationMode.MODEL_STRATEGY:
                self._resolve_model_strategy_positive_categories()
        
        if self.is_move_action():
            if self.action_modifier and not os.path.isdir(self.action_modifier):
                raise Exception('Action modifier must be a valid directory')
            if not self.action_modifier and not self.use_image_classifier:
                raise Exception('Action modifier must be set when image classifier is disabled')
            if (
                not self.action_modifier
                and self.use_image_classifier
                and self.classification_mode == ClassifierClassificationMode.SELECTED_CATEGORIES
                and not self.image_classifier_selected_categories
            ):
                raise Exception(
                    "Action modifier may be empty only when image classifier selected categories are provided."
                )

    def validate_dirs(self):
        errors = []
        if self.action_modifier and self.action_modifier != "" and not os.path.isdir(self.action_modifier):
            errors.append(_("Action modifier is not a valid directory: ") + self.action_modifier)
        if len(errors) > 0:
            logger.error(_("Invalid classifier action {0}, may cause errors or be unable to run!").format(self.name))
            for error in errors:
                logger.warning(error)

    def is_move_action(self):
        return self.action is not None and self.action.requires_target_directory()

    def move_index(self, idx, direction_count=1):
        """Move a classifier action in the list by the specified number of positions.
        
        Args:
            idx: Current index of the classifier action to move
            direction_count: Positive to move down (higher index), negative to move up (lower index)
        """
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager

        classifier_actions = ClassifierActionsManager.classifier_actions
        ClassifierAction.do_move_index(idx, classifier_actions, direction_count)
    
    @staticmethod
    def do_move_index(idx, classifier_actions, direction_count=1):
        list_len = len(classifier_actions)
        if list_len <= 1:
            return  # Nothing to move
        
        # Calculate target index with wrapping
        target_idx = (idx + direction_count) % list_len
        if target_idx < 0:
            target_idx += list_len
        
        # If target is the same as current, no move needed
        if target_idx == idx:
            return
        
        # Simple approach: remove the item and insert it at the target position
        move_item = classifier_actions.pop(idx)
        classifier_actions.insert(target_idx, move_item)

    def to_dict(self):
        return {
            "name": self.name,
            "positives": self.positives,
            "negatives": self.negatives,
            "threshold": self.text_embedding_threshold,  # Keep for backward compatibility
            "text_embedding_threshold": self.text_embedding_threshold,
            "prototype_threshold": self.prototype_threshold,
            "action": self.action.value,
            "action_modifier": self.action_modifier,
            "related_image_edit_suffix": self.related_image_edit_suffix,
            "is_active": self.is_active,
            "image_classifier_name": self.image_classifier_name,
            "image_classifier_selected_categories": self.image_classifier_selected_categories,
            "classification_mode": self.classification_mode.value,
            "classifier_domain": self.classifier_domain,
            "use_embedding": self.use_embedding,
            "use_image_classifier": self.use_image_classifier,
            "use_prompts": self.use_prompts,
            "use_blacklist": self.use_blacklist,
            "use_pseudostatic_dynamic_media": self.use_pseudostatic_dynamic_media,
            "move_to_same_dir": self.move_to_same_dir,
            "use_prototype": self.use_prototype,
            "prototype_directory": self.prototype_directory,
            "negative_prototype_directory": self.negative_prototype_directory,
            "negative_prototype_lambda": self.negative_prototype_lambda,
            "dynamic_content_sample_ratio": self.dynamic_content_sample_ratio,
            "dynamic_content_positive_ratio": self.dynamic_content_positive_ratio,
            "_last_used_profile": self._last_used_profile,
            "lookahead_names": self.lookahead_names,
            "use_filename_contains": self.use_filename_contains,
            "filename_contains_patterns": self.filename_contains_patterns,
            "filename_contains_case_sensitive": self.filename_contains_case_sensitive,
            "use_base_stem_match": self.use_base_stem_match,
            "base_stem_match_require_match": self.base_stem_match_require_match,
            "validation_combine_mode": self.validation_combine_mode.value,
            "applies_to_media_types": (
                [mt.value for mt in self.applies_to_media_types]
                if self.applies_to_media_types is not None
                else None
            ),
            **self._llm_question_dict(),
            }

    def _llm_question_dict(self) -> dict:
        # Written only once a question is in use: to_dict() feeds the
        # prevalidation cache signature, and rules saved without these keys
        # keep their cached results.
        if not (self.use_llm_question or self.llm_question):
            return {}
        return {
            "use_llm_question": self.use_llm_question,
            "llm_question": self.llm_question,
            "llm_trigger_on": self.llm_trigger_on,
            "llm_min_confidence": self.llm_min_confidence,
            "llm_model": self.llm_model,
        }

    @staticmethod
    def from_dict(d):
        # Handle backward compatibility - detect original type based on data presence
        if 'use_embedding' not in d:
            # If image_classifier_name is set, it was an image classifier action
            if 'image_classifier_name' in d and d['image_classifier_name'] and d['image_classifier_name'].strip():
                d['use_embedding'] = False
                d['use_image_classifier'] = True
            else:
                # Otherwise it was an embedding action
                d['use_embedding'] = True
                d['use_image_classifier'] = False
        if 'use_image_classifier' not in d:
            d['use_image_classifier'] = False
        if 'classification_mode' not in d:
            d['classification_mode'] = ClassifierClassificationMode.SELECTED_CATEGORIES.value
        if 'classifier_domain' not in d:
            d['classifier_domain'] = "image"
        if 'lookahead_names' not in d:
            d['lookahead_names'] = []
        if 'use_prompts' not in d:
            d['use_prompts'] = False
        if 'use_blacklist' not in d:
            d['use_blacklist'] = False
        if 'use_pseudostatic_dynamic_media' not in d:
            d['use_pseudostatic_dynamic_media'] = False
        if 'move_to_same_dir' not in d:
            d['move_to_same_dir'] = False
        if 'is_active' not in d:
            d['is_active'] = True
        if 'use_prototype' not in d:
            d['use_prototype'] = False
        if 'prototype_directory' not in d:
            d['prototype_directory'] = ""
        if 'negative_prototype_directory' not in d:
            d['negative_prototype_directory'] = ""
        if 'negative_prototype_lambda' not in d:
            d['negative_prototype_lambda'] = 0.5
        if 'dynamic_content_sample_ratio' not in d:
            d['dynamic_content_sample_ratio'] = 0.1
        if 'dynamic_content_positive_ratio' not in d:
            d['dynamic_content_positive_ratio'] = 0.1
        if '_last_used_profile' not in d:
            d['_last_used_profile'] = None
        if 'use_filename_contains' not in d:
            d['use_filename_contains'] = False
        if 'filename_contains_patterns' not in d:
            d['filename_contains_patterns'] = None
        if 'filename_contains_case_sensitive' not in d:
            d['filename_contains_case_sensitive'] = False
        if 'use_base_stem_match' not in d:
            d['use_base_stem_match'] = False
        if 'base_stem_match_require_match' not in d:
            d['base_stem_match_require_match'] = True
        if 'validation_combine_mode' not in d:
            d['validation_combine_mode'] = ValidationCombineMode.OR.value
        if 'applies_to_media_types' not in d:
            d['applies_to_media_types'] = None
        if 'related_image_edit_suffix' not in d:
            d['related_image_edit_suffix'] = ""
        # Handle threshold backward compatibility
        if 'text_embedding_threshold' not in d:
            # Use existing threshold as text_embedding_threshold
            d['text_embedding_threshold'] = d.get('threshold', 0.23)
        if 'prototype_threshold' not in d:
            # Use existing threshold as prototype_threshold for backward compatibility
            d['prototype_threshold'] = d.get('threshold', 0.23)
        d.pop("can_run", None)
        d.pop("initialization_error", None)

        return ClassifierAction(**d)

    def _resolve_model_strategy_positive_categories(self) -> frozenset[str]:
        domain_label = "Audio" if self.classifier_domain == "audio" else "Image"
        name = (self.image_classifier_name or "").strip()
        if not name:
            raise Exception(
                f"{domain_label} classifier name must be set when using model strategy classification mode."
            )
        manager = self._classifier_domain_manager()
        resolved = manager.resolve_registered_model_name(name)
        cfg = (
            manager.classifier_metadata.get(resolved)
            if resolved
            else None
        )
        groups_sig = tuple(
            tuple(g)
            for g in ((cfg.positive_groups if cfg else None) or [])
            if isinstance(g, list) and g
        )
        # classifier_domain is part of the cache key -- it can change without a
        # set_image_classifier() call (e.g. the UI's domain toggle), which is the
        # only other thing that invalidates this cache.
        sig = (self.classifier_domain, resolved, groups_sig)
        if sig == self._model_strategy_sig and self._model_strategy_positives is not None:
            return self._model_strategy_positives

        if cfg is None:
            raise Exception(
                f'{domain_label} classifier model config "{name}" is invalid or unavailable; '
                "objects depending on this model strategy are invalid."
            )
        if not groups_sig:
            raise Exception(
                f'{domain_label} classifier model config "{name}" must define positive_groups '
                "for model strategy classification mode."
            )
        positives = model_strategy_positive_categories(groups_sig)
        if not positives:
            raise Exception(
                f'{domain_label} classifier model config "{name}" has no usable positive categories.'
            )
        self._model_strategy_sig = sig
        self._model_strategy_positives = positives
        return positives

    def __str__(self) -> str:
        out = self.name
        validation_types = []
        if self.use_embedding:
            validation_types.append(_("embedding"))
        if self.use_image_classifier and self.image_classifier_name and self.image_classifier_name.strip():
            if self.classifier_domain == "audio":
                validation_types.append(_("audio classifier {0}").format(self.image_classifier_name))
            else:
                validation_types.append(_("classifier {0}").format(self.image_classifier_name))
        if self.use_prompts:
            validation_types.append(_("prompts"))
        if self.use_prototype:
            validation_types.append(_("prototype"))
        if self.use_pseudostatic_dynamic_media:
            validation_types.append(_("pseudo-static dynamic media"))
        if self.use_llm_question:
            validation_types.append(_("LLM question"))

        if validation_types:
            # Build the description parts
            description_parts = []
            
            # Add categories if image classifier is enabled and has categories
            if self.use_image_classifier and self.image_classifier_selected_categories:
                description_parts.append(_("categories: {0}").format(", ".join(self.image_classifier_selected_categories)))
            
            # Add positives/negatives if any are set
            if self.positives or self.negatives:
                description_parts.append(_("{0} positives, {1} negatives").format(len(self.positives), len(self.negatives)))
            
            # Combine all parts
            if description_parts:
                out += _(" using {0} ({1})").format(", ".join(validation_types), "; ".join(description_parts))
            else:
                out += _(" using {0}").format(", ".join(validation_types))
        else:
            out += _(" ({0} positives, {1} negatives)").format(len(self.positives), len(self.negatives))

        if not self.is_active:
            out += " [" + _("disabled") + "]"
        if not self.can_run:
            out += " [" + _("cannot run") + "]"

        return out



@dataclass(eq=False, repr=False)
class Prevalidation(ClassifierAction):
    # Prevalidation-specific serializable field
    profile_name: Optional[str] = None

    # Runtime-only: populated by update_profile_instance(), never serialized
    profile: Optional[DirectoryProfile] = field(init=False, default=None)

    def __post_init__(self):
        super().__post_init__()
        # profile starts as None; update_profile_instance() populates it once
        # the DirectoryProfile registry is available.

    def __eq__(self, other):
        """Check equality based on name (prevalidations are uniquely identified by name)."""
        if not isinstance(other, Prevalidation):
            return False
        return self.name == other.name

    def __hash__(self):
        """Hash based on name (prevalidations are uniquely identified by name)."""
        return hash(self.name)

    def update_profile_instance(self, profile_name=None, directory_path=None):
        """
        Resolve the held profile from profile_name (see
        DirectoryProfile.resolve_reference).

        Args:
            profile_name: None keeps the current profile_name; "" clears it
                (global scope); any other value selects that profile.
            directory_path: When the named profile doesn't exist, create it
                with this one directory (legacy run_on_folder data).
        """
        if profile_name is not None:
            # An explicit choice replaces whatever was held.
            self.profile_name = profile_name or None
            self.profile = None

        if not self.profile_name and self.profile is None:
            return

        self.profile, self.profile_name = DirectoryProfile.resolve_reference(
            self.profile_name, self.profile
        )
        if self.profile is not None:
            return

        if directory_path:
            # Create DirectoryProfile for backward compatibility
            if not os.path.isdir(directory_path):
                logger.warning(_("Invalid directory in run_on_folder for prevalidation {0}: {1}. Skipping profile creation.").format(
                    self.name, directory_path))
                self.profile = None
                self.profile_name = None
                return

            # Use the directory path as the name to ensure uniqueness
            temp_profile = DirectoryProfile(name=self.profile_name, directories=[directory_path])
            # Registered so it can be reused by other prevalidations
            DirectoryProfile.add_profile(temp_profile)
            logger.info(_("Created profile {0} for prevalidation {1} from its legacy run_on_folder setting").format(
                self.profile_name, self.name))
            self.profile = temp_profile
        else:
            # Fails closed: applicable_prevalidations() matches no directory
            # for a named profile that does not resolve.
            logger.error(_("Prevalidation {0} is scoped to profile {1}, which does not exist. "
                           "It will not run until that profile exists again or the prevalidation "
                           "is saved with another profile.").format(self.name, self.profile_name))

    def is_profile_unresolved(self) -> bool:
        """Scoped to a named profile that is not registered: runs nowhere."""
        if not self.profile_name:
            return False
        if self.profile is not None:
            return self.profile.removed
        return DirectoryProfile.get_profile_by_name(self.profile_name) is None

    def run_on_image_path(
        self,
        image_path,
        callbacks: ActionCallbacks,
        base_directory: Optional[str] = None,
        dry_run: bool = False,
    ) -> Optional[ClassifierActionType]:
        # Lazy load the image classifier if needed
        super().ensure_image_classifier_loaded(callbacks.notify_callback)
        return super().run_on_image_path(
            image_path, callbacks, base_directory=base_directory, dry_run=dry_run
        )

    def run_on_media_path(
        self,
        media_path,
        callbacks: ActionCallbacks,
        base_directory: Optional[str] = None,
        dry_run: bool = False,
    ) -> Optional[ClassifierActionType]:
        # Keep lazy image-classifier loading behavior for sampled media paths too.
        super().ensure_image_classifier_loaded(callbacks.notify_callback)
        return super().run_on_media_path(
            media_path, callbacks, base_directory=base_directory, dry_run=dry_run
        )

    def validate_dirs(self):
        super().validate_dirs()
        # Add prevalidation-specific profile directory validation
        errors = []
        if self.profile is not None:
            for directory in self.profile.directories:
                if not os.path.isdir(directory):
                    errors.append(_("Profile directory is not a valid directory: ") + directory)
        if len(errors) > 0:
            logger.error(_("Invalid prevalidation {0}, may cause errors or be unable to run!").format(self.name))
            for error in errors:
                logger.warning(error)

    def move_index(self, idx, direction_count=1):
        """Move a prevalidation in the list by the specified number of positions.
        
        Args:
            idx: Current index of the prevalidation to move
            direction_count: Positive to move down (higher index), negative to move up (lower index)
        """
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager

        prevalidations = ClassifierActionsManager.prevalidations
        ClassifierAction.do_move_index(idx, prevalidations, direction_count)

    def to_dict(self):
        d = super().to_dict()
        d.update({
            "profile_name": self.profile_name,
            # is_active is already in parent's dict, no need to duplicate
            # Prototype properties (use_prototype, prototype_directory, negative_prototype_directory, 
            # negative_prototype_lambda) are already in parent's dict, no need to duplicate
            "lookahead_names": self.lookahead_names,
        })
        return d

    @staticmethod
    def from_dict(d):
        # Handle backward compatibility - detect original type based on data presence
        if 'use_embedding' not in d:
            # If image_classifier_name is set, it was an image classifier prevalidation
            if 'image_classifier_name' in d and d['image_classifier_name'] and d['image_classifier_name'].strip():
                d['use_embedding'] = False
                d['use_image_classifier'] = True
            else:
                # Otherwise it was an embedding prevalidation
                d['use_embedding'] = True
                d['use_image_classifier'] = False
        if 'use_image_classifier' not in d:
            d['use_image_classifier'] = False
        if 'classification_mode' not in d:
            d['classification_mode'] = ClassifierClassificationMode.SELECTED_CATEGORIES.value
        if 'classifier_domain' not in d:
            d['classifier_domain'] = "image"
        if 'use_prompts' not in d:
            d['use_prompts'] = False
        if 'use_blacklist' not in d:
            d['use_blacklist'] = False
        if 'use_pseudostatic_dynamic_media' not in d:
            d['use_pseudostatic_dynamic_media'] = False
        if 'use_prototype' not in d:
            d['use_prototype'] = False
        if 'prototype_directory' not in d:
            d['prototype_directory'] = ""
        if 'negative_prototype_directory' not in d:
            d['negative_prototype_directory'] = ""
        if 'negative_prototype_lambda' not in d:
            d['negative_prototype_lambda'] = 0.5
        if 'dynamic_content_sample_ratio' not in d:
            d['dynamic_content_sample_ratio'] = 0.1
        if 'dynamic_content_positive_ratio' not in d:
            d['dynamic_content_positive_ratio'] = 0.1
        if 'lookahead_names' not in d:
            d['lookahead_names'] = []
        if 'profile_name' not in d:
            d['profile_name'] = None
        if 'is_active' not in d:
            d['is_active'] = True  # Default to active for prevalidations
        if 'validation_combine_mode' not in d:
            d['validation_combine_mode'] = ValidationCombineMode.OR.value
        # Handle threshold backward compatibility
        if 'text_embedding_threshold' not in d:
            # Use existing threshold as text_embedding_threshold
            d['text_embedding_threshold'] = d.get('threshold', 0.23)
        if 'prototype_threshold' not in d:
            # Use existing threshold as prototype_threshold for backward compatibility
            d['prototype_threshold'] = d.get('threshold', 0.23)
        d.pop("can_run", None)
        d.pop("initialization_error", None)

        # Handle backward compatibility: if run_on_folder exists but no profile_name, create temporary profile.
        # Pop run_on_folder so it is not forwarded to the dataclass __init__.
        run_on_folder = d.pop('run_on_folder', None)
        if run_on_folder and not d.get('profile_name'):
            pv = Prevalidation(**d)
            # Use update_profile_instance to handle profile lookup/creation
            pv.update_profile_instance(profile_name=run_on_folder, directory_path=run_on_folder)
            return pv

        return Prevalidation(**d)

    def __str__(self) -> str:
        # Use parent's __str__ implementation and append lookahead info
        out = super().__str__()

        if self.is_profile_unresolved():
            out += " [" + _("profile not found: {0}").format(self.profile_name) + "]"

        if self.lookahead_names:
            out += " <" + _("lookaheads: {0}").format(", ".join(self.lookahead_names)) + ">"
        
        return out

