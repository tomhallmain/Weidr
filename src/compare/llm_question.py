"""Asking the configured LLM a yes/no question about one media file.

The file goes as a whole: one image, the whole video where the backend reads
video, else sampled frames or pages in one message. Audio files go to the
audio service instead, which answers with the probability of yes.

Used by the LLM question validation of ClassifierAction and Prevalidation.
Yes and no answers are cached per file version, question and server, so
several rules with the same question, and repeated passes over the same
file, cost one model call. A refusal or an unclear reply is asked again.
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
    yes_no_from_probability,
)
from extensions.llm.client import PRIORITY_BACKGROUND
from utils.audio_media import is_audio_for_display
from utils.llm_config import (
    PURPOSE_AUDIO,
    PURPOSE_CLASSIFIER,
    get_llm_client,
    llm_audio_enabled,
    llm_task_context,
    refusal_retry,
    with_task_context,
)
from utils.llm_media import audio_attachment, media_attachment
from utils.logging_setup import get_logger
from utils.translations import _

logger = get_logger("llm_question")

# Instruction to the model, not text shown to the user: it stays English
# whatever the UI locale, because parse_yes_no reads the reply and English
# is the instruction language local models follow most reliably. The
# user's question itself may be in any language.
SYSTEM_PROMPT = (
    "You are shown a media file and asked a question about it. Several "
    "attached images are frames or pages of that one file, in order; a video "
    "is the file itself. Answer about the file as a whole, with exactly one "
    "word, yes or no, and nothing else."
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
    # The model that answered; empty when it is unknown (no answer, server
    # default).
    model: str = ""
    # Requests made, the first one included; from the cache, those made when
    # the answer was stored.
    attempts: int = 1
    # Kind of each reply read (KIND_YES, ...), in order; empty from the cache.
    attempt_kinds: Tuple[str, ...] = ()


@dataclass(frozen=True)
class _CachedAnswer:
    """A yes/no answer, stored under the question as first asked (the key
    names the model of the first request), with the model that answered and
    the number of requests. A later pass thus gets an answer that took a
    retry without being refused again; with retries turned off it is not
    used."""
    answer: YesNo
    model: str
    attempts: int


_cache_lock = threading.Lock()
_cache: "OrderedDict[Tuple, _CachedAnswer]" = OrderedDict()


class LLMCallTracker:
    """Counts, for questions asked on this thread while it is active, the
    requests sent to the model and the questions that got no answer. A
    result that depends on an unanswered question must not be cached: the
    server may answer on the next pass."""

    def __init__(self) -> None:
        self.unanswered = 0
        # Replies that were a refusal or neither yes nor no (or, for an LLM
        # classifier, named no category). A later pass, or a retry, may get
        # an answer, so a result depending on one is not cached either.
        self.unreadable = 0
        self.model_calls = 0

    @property
    def cacheable(self) -> bool:
        return self.unanswered == 0 and self.unreadable == 0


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


def _note_unreadable() -> None:
    for tracker in getattr(_local, "trackers", ()):
        tracker.unreadable += 1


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


@contextmanager
def history_scope(**tags: str) -> Iterator[None]:
    """Requests sent on this thread inside the block carry *tags* (added to
    those of enclosing scopes) into the prompt/response history."""
    previous = getattr(_local, "history_tags", None)
    _local.history_tags = {**(previous or {}), **{k: str(v) for k, v in tags.items() if v}}
    try:
        yield
    finally:
        _local.history_tags = previous


def scoped_history_tags() -> Optional[dict]:
    tags = getattr(_local, "history_tags", None)
    return dict(tags) if tags else None


def clear_llm_question_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _cache_key(media_path: str, question: str, model: str, base_url: str) -> Optional[Tuple]:
    try:
        st = os.stat(media_path)
    except OSError:
        return None
    return (os.path.normcase(os.path.abspath(media_path)), st.st_mtime_ns, st.st_size,
            question, model, base_url, llm_task_context())


def _cache_get(key, *, allow_retried: bool) -> Optional[_CachedAnswer]:
    """The stored answer for *key*; one got by a retry only if *allow_retried*."""
    with _cache_lock:
        entry = _cache.get(key)
        if entry is None or (entry.attempts > 1 and not allow_retried):
            return None
        _cache.move_to_end(key)
        return entry


def _cache_put(key, answer: _CachedAnswer) -> None:
    with _cache_lock:
        _cache[key] = answer
        _cache.move_to_end(key)
        while len(_cache) > CACHE_MAX_ENTRIES:
            _cache.popitem(last=False)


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
    elif outcome.answer.answer is None:
        _note_unreadable()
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
    # Audio files go to the audio service, everything else to the
    # classification LLM.
    audio = is_audio_for_display(media_path)
    if audio and not llm_audio_enabled():
        return LLMQuestionOutcome(
            None, _("LLM questions about audio need the audio service, which is switched off"))
    started = time.monotonic()
    retry = refusal_retry()
    try:
        client = get_llm_client(PURPOSE_AUDIO if audio else PURPOSE_CLASSIFIER)
        model = (model or "").strip() or client.settings.model
        key = _cache_key(media_path, question, model, client.settings.resolved_base_url)
        if use_cache and key is not None:
            cached = _cache_get(key, allow_retried=retry.retries > 0)
            if cached is not None:
                return LLMQuestionOutcome(cached.answer, cached=True, model=cached.model or model,
                                          attempts=cached.attempts)

        attachment = (audio_attachment if audio else media_attachment)(media_path, client)
        messages = [Message.system(with_task_context(SYSTEM_PROMPT)), Message.user(question, *attachment.parts)]
        # The audio service has its own models; a retry there keeps the model.
        retry_model = model if audio else (retry.model or model)
        kinds: List[str] = []
        answer = None
        answered_by = model
        for attempt in range(1 + retry.retries):
            if attempt and cancel is not None and cancel.is_cancelled:
                return LLMQuestionOutcome(None, _("Cancelled"), time.monotonic() - started)
            attempt_model = model if attempt == 0 else retry_model
            try:
                result = _generate(client, messages, attempt_model,
                                   0 if attempt == 0 else retry.temperature, cancel)
            except LLMGenerationCancelled:
                raise
            except Exception as e:
                if attempt == 0:
                    raise
                # A failed retry leaves the reply already read.
                logger.debug("LLM question retry on %s failed: %s", media_path, e)
                break
            answer = _read_answer(result)
            answered_by = result.model or attempt_model
            kinds.append(answer.kind)
            logger.debug("LLM question on %s (attempt %d): %r -> %s",
                         media_path, attempt + 1, result.text, answer.kind)
            if answer.answer is not None:
                break
    except LLMGenerationCancelled:
        return LLMQuestionOutcome(None, _("Cancelled"), time.monotonic() - started)
    except LLMResponseException as e:
        return LLMQuestionOutcome(None, str(e), time.monotonic() - started)
    except Exception as e:
        # FrameCache can fail to render a frame (missing codec, disabled type).
        logger.debug("LLM question on %s failed: %s", media_path, e, exc_info=True)
        return LLMQuestionOutcome(None, str(e), time.monotonic() - started)

    # A refusal or an unclear reply is asked again next time.
    if key is not None and answer.answer is not None:
        _cache_put(key, _CachedAnswer(answer, answered_by, len(kinds)))
    return LLMQuestionOutcome(answer, seconds=time.monotonic() - started, model=answered_by,
                              attempts=len(kinds), attempt_kinds=tuple(kinds))


def _generate(client, messages, model: str, temperature: float, cancel):
    caps = client.backend.capabilities
    thinking = client.is_thinking_model(model) if model else client.settings.thinking_model is True
    req = GenerationRequest(
        messages,
        model=model or None,
        max_tokens=REASONING_MODEL_MAX_TOKENS if thinking else MAX_ANSWER_TOKENS,
        temperature=temperature,
        stream=False,
        reasoning_effort="none" if caps.reasoning_effort else None,
        top_logprobs=TOP_LOGPROBS if caps.logprobs else None,
        history_tags=scoped_history_tags(),
    )
    _note_model_call()
    return client.generate(req, cancel=cancel, priority=PRIORITY_BACKGROUND, redundancy_policy=None)


def _read_answer(result) -> YesNo:
    if result.yes_probability is not None:
        return yes_no_from_probability(result.yes_probability)
    return parse_yes_no(result.raw_text, result.logprobs)
