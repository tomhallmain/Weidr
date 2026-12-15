"""Asking the configured LLM a yes/no question about one image.

Used by the LLM question validation of ClassifierAction and Prevalidation.
Answers are cached per file version, question and server, so several rules
with the same question, and repeated passes over the same file, cost one
model call.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

from extensions.llm import (
    CancelToken,
    GenerationRequest,
    LLMGenerationCancelled,
    LLMResponseException,
    Message,
    YesNo,
    parse_yes_no,
)
from extensions.llm.client import PRIORITY_BACKGROUND
from extensions.llm.media import image_part
from utils.audio_media import is_audio_for_display
from utils.llm_config import PURPOSE_CLASSIFIER, get_llm_client
from utils.logging_setup import get_logger
from utils.translations import I18N

_ = I18N._

logger = get_logger("llm_question")

# Instruction to the model, not text shown to the user: it stays English
# whatever the UI locale, because parse_yes_no reads the reply and English
# is the instruction language local models follow most reliably. The
# user's question itself may be in any language.
SYSTEM_PROMPT = (
    "You are shown an image and asked a question about it. "
    "Answer with exactly one word, yes or no, and nothing else."
)

# Enough for "yes"/"no" plus stray punctuation.
MAX_ANSWER_TOKENS = 16
# A reasoning model that ignores reasoning_effort spends tokens on reasoning
# before the answer; a cap of a few tokens would cut it off unanswered.
REASONING_MODEL_MAX_TOKENS = 1024
TOP_LOGPROBS = 5
CACHE_MAX_ENTRIES = 5000


@dataclass(frozen=True)
class LLMQuestionOutcome:
    """*answer* is None when the model could not be asked or did not
    answer; *error* then says why."""

    answer: Optional[YesNo]
    error: str = ""
    seconds: float = 0.0
    cached: bool = False


_cache_lock = threading.Lock()
_cache: "OrderedDict[Tuple, YesNo]" = OrderedDict()


class LLMCallTracker:
    """Counts, for questions asked on this thread while it is active, the
    requests sent to the model and the questions that got no answer. A
    result that depends on an unanswered question must not be cached: the
    server may answer on the next pass."""

    def __init__(self) -> None:
        self.unanswered = 0
        self.model_calls = 0


_local = threading.local()


@contextmanager
def track_llm_calls() -> Iterator[LLMCallTracker]:
    trackers: List[LLMCallTracker] = getattr(_local, "trackers", None)
    if trackers is None:
        trackers = _local.trackers = []
    tracker = LLMCallTracker()
    trackers.append(tracker)
    try:
        yield tracker
    finally:
        trackers.remove(tracker)


def _note_unanswered() -> None:
    for tracker in getattr(_local, "trackers", ()):
        tracker.unanswered += 1


def _note_model_call() -> None:
    for tracker in getattr(_local, "trackers", ()):
        tracker.model_calls += 1


@contextmanager
def cancel_scope(token: CancelToken) -> Iterator[CancelToken]:
    """Questions asked on this thread inside the block, without a token of
    their own, are cancelled with *token*: a batch run cancels the request
    in flight along with the run."""
    previous = getattr(_local, "cancel", None)
    _local.cancel = token
    try:
        yield token
    finally:
        _local.cancel = previous


def scoped_cancel_token() -> Optional[CancelToken]:
    return getattr(_local, "cancel", None)


def clear_llm_question_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _cache_key(image_path: str, question: str, model: str, base_url: str) -> Optional[Tuple]:
    try:
        st = os.stat(image_path)
    except OSError:
        return None
    return (os.path.normcase(os.path.abspath(image_path)), st.st_mtime_ns, st.st_size,
            question, model, base_url)


def _cache_get(key) -> Optional[YesNo]:
    with _cache_lock:
        answer = _cache.get(key)
        if answer is not None:
            _cache.move_to_end(key)
        return answer


def _cache_put(key, answer: YesNo) -> None:
    with _cache_lock:
        _cache[key] = answer
        _cache.move_to_end(key)
        while len(_cache) > CACHE_MAX_ENTRIES:
            _cache.popitem(last=False)


def _raster_path(media_path: str) -> str:
    """A raster the model can read: the file itself for images, the first
    frame or page (rendered by FrameCache) for other media."""
    from image.frame_cache import FrameCache
    return FrameCache.get_image_path(media_path)


def ask_about_media(
    media_path: str,
    question: str,
    *,
    model: str = "",
    cancel: Optional[CancelToken] = None,
    use_cache: bool = True,
) -> LLMQuestionOutcome:
    """Ask *question* about *media_path* and read the reply as yes or no.

    Never raises for LLM or media problems: those come back as an outcome
    without an answer, and count for any active track_llm_calls(). Without
    *cancel*, the token of the enclosing cancel_scope() applies.
    """
    if cancel is None:
        cancel = scoped_cancel_token()
    if cancel is not None and cancel.is_cancelled:
        outcome = LLMQuestionOutcome(None, _("Cancelled"))
    else:
        outcome = _ask(media_path, question, model, cancel, use_cache)
    if outcome.answer is None:
        _note_unanswered()
    return outcome


def _ask(
    media_path: str,
    question: str,
    model: str,
    cancel: Optional[CancelToken],
    use_cache: bool,
) -> LLMQuestionOutcome:
    question = (question or "").strip()
    if not question:
        return LLMQuestionOutcome(None, _("No question is set"))
    if is_audio_for_display(media_path):
        return LLMQuestionOutcome(None, _("LLM questions are not available for audio"))
    started = time.monotonic()
    try:
        client = get_llm_client(PURPOSE_CLASSIFIER)
        model = (model or "").strip() or client.settings.model
        raster = _raster_path(media_path)
        key = _cache_key(raster, question, model, client.settings.resolved_base_url)
        if use_cache and key is not None:
            cached = _cache_get(key)
            if cached is not None:
                return LLMQuestionOutcome(cached, cached=True)

        from utils.pillow_plugins import ensure_pillow_plugins_registered
        ensure_pillow_plugins_registered()
        part = image_part(raster, client.settings.image_max_dim, source_path=media_path)
        caps = client.backend.capabilities
        thinking = client.is_thinking_model(model) if model else client.settings.thinking_model is True
        req = GenerationRequest(
            [Message.system(SYSTEM_PROMPT), Message.user(question, part)],
            model=model or None,
            max_tokens=REASONING_MODEL_MAX_TOKENS if thinking else MAX_ANSWER_TOKENS,
            temperature=0,
            stream=False,
            reasoning_effort="none" if caps.reasoning_effort else None,
            top_logprobs=TOP_LOGPROBS if caps.logprobs else None,
        )
        _note_model_call()
        result = client.generate(req, cancel=cancel, priority=PRIORITY_BACKGROUND, redundancy_policy=None)
    except LLMGenerationCancelled:
        return LLMQuestionOutcome(None, _("Cancelled"), time.monotonic() - started)
    except LLMResponseException as e:
        return LLMQuestionOutcome(None, str(e), time.monotonic() - started)
    except Exception as e:
        # FrameCache can fail to render a frame (missing codec, disabled type).
        logger.debug("LLM question on %s failed: %s", media_path, e, exc_info=True)
        return LLMQuestionOutcome(None, str(e), time.monotonic() - started)

    answer = parse_yes_no(result.raw_text, result.logprobs)
    if key is not None:
        _cache_put(key, answer)
    logger.debug("LLM question on %s: %r -> %s", media_path, result.text, answer.answer)
    return LLMQuestionOutcome(answer, seconds=time.monotonic() - started)
