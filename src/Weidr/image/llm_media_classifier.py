"""An image classifier answered by the configured LLM: the model sorts a
media file into one of the user's categories, given only their names and
optional descriptions.

It is an ImageClassifierWrapper backend ("llm"), so everything built on
image classifiers works with it. Scores come from the token probabilities
of the category letters where the backend reports them, else 1.0 for the
chosen category and 0.0 for the rest.
"""

from __future__ import annotations

import math
import re
import string
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from extensions.llm import GenerationRequest, LLMGenerationCancelled, LLMResponseException, LLMUnavailable, Message
from extensions.llm.client import PRIORITY_BACKGROUND
from extensions.llm.json_extract import find_key
from extensions.llm.refusal import REPLY_UNCLEAR, reply_kind
from extensions.llm.types import TokenLogprob
from extensions.llm.yes_no import answer_start_index
from Weidr.image.image_classifier import BaseImageClassifier
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("llm_media_classifier")

# Bounded by top_logprobs, which OpenAI-compatible servers and Ollama cap at
# 20: every category then gets a score.
MAX_CATEGORIES = 20
MIN_CATEGORIES = 2
CATEGORY_IDS = string.ascii_uppercase[:MAX_CATEGORIES]

# Instruction to the model, not text shown to the user: English whatever the
# UI locale, like the yes/no question's prompt. Category names and
# descriptions are the user's and may be in any language.
SYSTEM_PROMPT = (
    "You are shown a media file and sort it into exactly one of the listed "
    "categories. Several attached images are frames or pages of that one "
    "file, in order; a video is the file itself. Answer with the letter of "
    "the category only, nothing else."
)

# A letter, or a short category name the model wrote out instead.
MAX_ANSWER_TOKENS = 32
REASONING_MODEL_MAX_TOKENS = 1024

# "B", "B.", "B:", "B) dog", "**B**"
_ID_ANSWER = re.compile(r"^\W*([A-Z])(?:\W|$)")


class LLMClassificationNoResult(Exception):
    """predict_image produced no scores; nothing is cached."""


class LLMClassificationUnavailable(LLMClassificationNoResult):
    """The model could not be asked or did not answer: LLM switched off,
    server down, timeout, cancellation. A later pass may succeed."""


class LLMClassificationFallback(Exception):
    """The answer was a refusal or named no category, and the classifier's
    fallback category stands in. *scores* (category -> score) count for this
    evaluation only: they are never cached, so a later pass asks again.
    *reply_kind* is REPLY_REFUSAL or REPLY_UNCLEAR."""

    def __init__(self, scores: Dict[str, float], reply_kind: str):
        super().__init__(reply_kind)
        self.scores = scores
        self.reply_kind = reply_kind


class LLMClassificationUnclear(LLMClassificationNoResult):
    """The model answered, but with nothing that names a category, and the
    classifier has no fallback category."""


def category_ids(count: int) -> str:
    return CATEGORY_IDS[:count]


def build_user_text(categories: Sequence[str], descriptions: Dict[str, str], instructions: str) -> str:
    lines = []
    if instructions.strip():
        lines += [instructions.strip(), ""]
    lines.append("Categories:")
    for cid, name in zip(category_ids(len(categories)), categories):
        description = (descriptions.get(name) or "").strip()
        lines.append(f"{cid}: {name}" + (f" - {description}" if description else ""))
    return "\n".join(lines)


def parse_category(text: str, categories: Sequence[str]) -> Optional[str]:
    """The category *text* names: its exact name (any case), its letter,
    then the closest spelling. The name goes first so that a category such
    as "A cat" is not read as letter A. None if nothing matches."""
    first_line = next((line for line in (text or "").strip().splitlines() if line.strip()), "")
    if not first_line:
        return None
    cleaned = first_line.strip().strip("*_`'\".").strip()
    by_name = {name.lower(): name for name in categories}
    if cleaned.lower() in by_name:
        return by_name[cleaned.lower()]
    ids = category_ids(len(categories))
    match = _ID_ANSWER.match(first_line)
    if match and match.group(1) in ids:
        return categories[ids.index(match.group(1))]
    return find_key({name: None for name in categories}, cleaned)


def scores_from_logprobs(logprobs: Sequence[TokenLogprob], categories: Sequence[str]) -> Optional[Dict[str, float]]:
    """Probabilities of the category letters at the first answer token that
    is a letter, normalized over the categories. Letters outside the top
    alternatives get 0. None when no such token is found."""
    ids = category_ids(len(categories))
    for token in logprobs[answer_start_index(logprobs):]:
        if token.token.strip() not in set(ids):
            continue
        totals = dict.fromkeys(ids, 0.0)
        for alt_token, alt_logprob in token.top or [(token.token, token.logprob)]:
            alt = alt_token.strip()
            if alt in totals:
                totals[alt] += math.exp(alt_logprob)
        total = sum(totals.values())
        if total <= 0:
            return None
        return {name: totals[cid] / total for cid, name in zip(ids, categories)}
    return None


def one_hot(categories: Sequence[str], chosen: str) -> Dict[str, float]:
    return {name: 1.0 if name == chosen else 0.0 for name in categories}


@dataclass(frozen=True)
class LLMClassifierTestResult:
    """One uncached classification, for the model manager's test."""
    scores: Dict[str, float]
    chosen: str
    raw_text: str
    from_logprobs: bool
    seconds: float
    # REPLY_REFUSAL or REPLY_UNCLEAR when the fallback category stands in.
    fallback_reason: str = ""
    # Requests made, retries included.
    attempts: int = 1

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda item: item[1], reverse=True)


class LLMMediaClassifier(BaseImageClassifier):
    """Reads the whole media file (a video, or frames and pages) despite
    its image classifier base, which it has to plug into the wrapper.
    *model_path* is unused; the model is the LLM server's."""

    def __init__(self, model_path: str, model_categories: List[str], llm_options: Optional[dict] = None,
                 model_name: str = ""):
        super().__init__(model_path)
        self.model_categories = list(model_categories)
        options = llm_options or {}
        self.instructions = str(options.get("instructions") or "")
        self.category_descriptions = dict(options.get("category_descriptions") or {})
        self.model = str(options.get("model") or "").strip()
        self.fallback_category = options.get("fallback_category") or None
        self.model_name = model_name
        self._unclear_logged = False
        self._lock = threading.Lock()

    def load_model(self) -> bool:
        # Nothing to load; whether the server is up is checked per request.
        self.is_loaded = True
        return True

    def preprocess_image(self, image_path: str) -> str:
        return image_path

    def predict(self, preprocessed_image: str, batch_size: int = 32) -> np.ndarray:
        scores = self.classify(preprocessed_image)
        return np.array([[scores[name] for name in self.model_categories]], dtype=float)

    def classify(self, media_path: str) -> Dict[str, float]:
        """Category -> score for *media_path*. Raises LLMClassificationUnavailable
        or LLMClassificationUnclear instead of inventing scores, and
        LLMClassificationFallback with the fallback category's scores."""
        from Weidr.compare.llm_question import (
            _note_model_call,
            _note_unanswered,
            _note_unreadable,
            scoped_cancel_token,
        )

        try:
            result, scores, _from_logprobs, reason, _attempts = self._ask_with_retries(
                media_path, scoped_cancel_token(), _note_model_call)
        except LLMClassificationUnavailable:
            _note_unanswered()
            raise
        if scores is not None:
            return scores
        _note_unreadable()
        raise LLMClassificationFallback(self._fallback_scores(result), reason)

    def test(self, media_path: str) -> LLMClassifierTestResult:
        """Classify *media_path* as a run would, retries included, outside any
        cache and run, with the details the model manager shows."""
        started = time.monotonic()
        result, scores, from_logprobs, reason, attempts = self._ask_with_retries(
            media_path, None, lambda: None)
        seconds = time.monotonic() - started
        if scores is None:
            scores = self._fallback_scores(result)
        chosen = max(self.model_categories, key=lambda name: scores[name])
        return LLMClassifierTestResult(scores, chosen, result.raw_text or result.text or "", from_logprobs, seconds,
                                       reason, attempts)

    def _ask_with_retries(self, media_path: str, cancel, note_model_call):
        """``(result, scores, from_logprobs, reason, attempts)`` of the last
        request. *scores* is None, with REPLY_REFUSAL or REPLY_UNCLEAR as
        *reason*, when no reply named a category. A refusal or unreadable
        reply is asked again per the llm_refusal_retry settings, as a new
        request, on the retry server when one is configured; a failed retry
        leaves the reply already read. Raises LLMClassificationUnavailable
        when the first request fails."""
        from Weidr.utils.llm_config import (PURPOSE_CLASSIFIER, PURPOSE_REFUSAL_RETRY,
                                            note_refusal_retry_unavailable, refusal_retry)

        retry = refusal_retry()
        retry_purpose = PURPOSE_REFUSAL_RETRY if retry.separate_server else PURPOSE_CLASSIFIER
        result = None
        reason = ""
        attempts = 0
        for attempt in range(1 + retry.retries):
            if attempt and cancel is not None and cancel.is_cancelled:
                raise LLMClassificationUnavailable(_("Cancelled"))
            try:
                if attempt == 0:
                    reply = self._ask(media_path, cancel, note_model_call)
                else:
                    reply = self._ask(media_path, cancel, note_model_call, purpose=retry_purpose,
                                      model=retry.model, temperature=retry.temperature)
            except LLMClassificationUnavailable as e:
                if attempt == 0 or (cancel is not None and cancel.is_cancelled):
                    raise
                if isinstance(e.__cause__, LLMUnavailable) and retry.separate_server:
                    note_refusal_retry_unavailable(e.__cause__)
                logger.debug("LLM classifier %s: retry on %s failed: %s", self.model_name, media_path, e)
                break
            result = reply
            attempts += 1
            scores, from_logprobs, reason = self._read(result)
            if scores is not None:
                return result, scores, from_logprobs, "", attempts
        return result, None, False, reason, attempts

    def _scores(self, result) -> tuple[Dict[str, float], bool, str]:
        """Scores of a generation result, whether they come from logprobs, and
        why the fallback category stands in (empty when it does not). Raises
        LLMClassificationUnclear when the answer names no category and there
        is no fallback category."""
        scores, from_logprobs, reason = self._read(result)
        if scores is not None:
            return scores, from_logprobs, ""
        return self._fallback_scores(result), False, reason

    def _read(self, result) -> tuple[Optional[Dict[str, float]], bool, str]:
        """Scores of a generation result and whether they come from logprobs;
        or None and REPLY_REFUSAL or REPLY_UNCLEAR. A refusal is recognized
        before any category letter is read, so "I can't ..." is not taken
        for category I."""
        categories = self.model_categories
        reason = reply_kind(result.text)
        if reason is None:
            scores = scores_from_logprobs(result.logprobs, categories)
            if scores is not None:
                return scores, True, ""
            chosen = parse_category(result.text, categories)
            if chosen is not None:
                return one_hot(categories, chosen), False, ""
            reason = REPLY_UNCLEAR
        return None, False, reason

    def _fallback_scores(self, result) -> Dict[str, float]:
        """The fallback category's scores; raises LLMClassificationUnclear
        without a fallback category."""
        if self.fallback_category:
            return one_hot(self.model_categories, self.fallback_category)
        with self._lock:
            first = not self._unclear_logged
            self._unclear_logged = True
        if first:
            logger.warning(_("The LLM classifier {0} got an answer that names no category: {1}").format(
                self.model_name, (result.text or "").strip()[:200]))
        raise LLMClassificationUnclear(
            _("The LLM answer names no category: {0}").format((result.text or "").strip()[:200]))

    def _ask(self, media_path: str, cancel, note_model_call, *, purpose: str = "",
             model: str = "", temperature: float = 0):
        """One request to the client for *purpose* (default: the classifier).
        This classifier's own model is a model of the classifier server, so
        on the refusal retry server an empty *model* is that server's own."""
        from Weidr.compare.llm_question import scoped_history_tags
        from Weidr.utils.llm_config import PURPOSE_CLASSIFIER, PURPOSE_REFUSAL_RETRY, get_llm_client, with_task_context
        from Weidr.utils.llm_media import media_attachment

        if cancel is not None and cancel.is_cancelled:
            raise LLMClassificationUnavailable(_("Cancelled"))
        try:
            client = get_llm_client(purpose or PURPOSE_CLASSIFIER)
            if purpose == PURPOSE_REFUSAL_RETRY:
                model = model or client.settings.model
            else:
                model = model or self.model or client.settings.model
            attachment = media_attachment(media_path, client)
            caps = client.backend.capabilities
            thinking = client.is_thinking_model(model) if model else client.settings.thinking_model is True
            text = build_user_text(self.model_categories, self.category_descriptions, self.instructions)
            req = GenerationRequest(
                [Message.system(with_task_context(SYSTEM_PROMPT)), Message.user(text, *attachment.parts)],
                model=model or None,
                max_tokens=REASONING_MODEL_MAX_TOKENS if thinking else MAX_ANSWER_TOKENS,
                temperature=temperature,
                stream=False,
                reasoning_effort="none" if caps.reasoning_effort else None,
                top_logprobs=len(self.model_categories) if caps.logprobs else None,
                history_tags=scoped_history_tags(),
            )
            note_model_call()
            return client.generate(req, cancel=cancel, priority=PRIORITY_BACKGROUND, redundancy_policy=None)
        except LLMGenerationCancelled as e:
            raise LLMClassificationUnavailable(_("Cancelled")) from e
        except LLMResponseException as e:
            raise LLMClassificationUnavailable(str(e)) from e
