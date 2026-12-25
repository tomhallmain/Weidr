"""Asking the configured LLM a yes/no question about one media file.

The file goes as a whole: one image, the whole video where the backend reads
video, else sampled frames or pages in one message. Audio files go to the
audio service instead, which answers with the probability of yes.

Used by the LLM question validation of ClassifierAction and Prevalidation.
Yes and no answers are cached per file version, question and server, so
several rules with the same question, and repeated passes over the same
file, cost one model call. A refusal or an unclear reply is asked again.

A question asked with allow_unsure may also be answered "unsure": the system
prompt then names the three words, and "unsure" is a final answer, cached
and not asked again.

The fallback model (llm_refusal_retry_model) may be on a server of its own
(llm_refusal_retry_backend, llm_refusal_retry_base_url): retries then go to
that server, with the media attached as that server's model can read them.

Inside a refusal_binding_scope() (a pipeline's evaluation of one file), a
file whose question the model refused and the fallback model then answered
is bound to the fallback: every later question about that file that would
go to the refusing model goes to the fallback first, at temperature 0,
however many questions follow.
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
    KIND_REFUSAL,
    CancelToken,
    GenerationRequest,
    LLMGenerationCancelled,
    LLMResponseException,
    LLMUnavailable,
    Message,
    YesNo,
    parse_yes_no,
    yes_no_from_probability,
)
from extensions.llm.client import PRIORITY_BACKGROUND
from Weidr.utils.audio_media import is_audio_for_display
from Weidr.utils.llm_config import (
    PURPOSE_AUDIO,
    PURPOSE_CLASSIFIER,
    PURPOSE_REFUSAL_RETRY,
    get_llm_client,
    llm_audio_enabled,
    llm_task_context,
    note_refusal_retry_unavailable,
    refusal_retry,
    with_task_context,
)
from Weidr.utils.llm_media import audio_attachment, media_attachment
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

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
# The same for a question that allows "unsure"; the allowed words are named
# here only, so the question needs no instruction about them.
SYSTEM_PROMPT_WITH_UNSURE = (
    "You are shown a media file and asked a question about it. Several "
    "attached images are frames or pages of that one file, in order; a video "
    "is the file itself. Answer about the file as a whole, with exactly one "
    "word, yes, no or unsure, and nothing else. Answer unsure only when the "
    "file does not show enough to decide."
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
    # Asked first of the fallback model because an earlier question about
    # the file was refused (refusal_binding_scope).
    bound: bool = False


@dataclass(frozen=True)
class _CachedAnswer:
    """A yes, no or unsure answer, stored under the question as first asked
    (the key names the model of the first request), with the model that
    answered and the number of requests. A later pass thus gets an answer
    that took a retry without being refused again; with retries turned off
    it is not used."""
    answer: YesNo
    model: str
    attempts: int
    # (server URL, model) of the fallback, when the first model refused and
    # the fallback gave this answer; it binds the file in a
    # refusal_binding_scope().
    fallback_after_refusal: Optional[Tuple[str, str]] = None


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
def refusal_binding_scope() -> Iterator[None]:
    """Inside the block, on this thread: once a question about a file was
    refused by the model asked (M) and answered by the fallback model (F,
    llm_refusal_retry_model on its server), every later question about the same file that
    would go to M goes to F first, at temperature 0, and its retries stay
    with F. Only a refusal binds; an unclear reply or a failed request does
    not, and nothing binds without a fallback model. A question naming
    another model keeps it. A nested block shares the outer block's
    bindings, which end with the outer block."""
    if getattr(_local, "bindings", None) is not None:
        yield
        return
    _local.bindings = {}
    try:
        yield
    finally:
        _local.bindings = None


def _binding_key(media_path: str, base_url: str, model: str) -> Tuple:
    return (os.path.normcase(os.path.abspath(media_path)), base_url, model)


def _bound_target(media_path: str, base_url: str, model: str) -> Optional[Tuple[str, str]]:
    """(server URL, model) of the fallback the file is bound to, or None."""
    bindings = getattr(_local, "bindings", None)
    if not bindings:
        return None
    return bindings.get(_binding_key(media_path, base_url, model))


def _bind(media_path: str, base_url: str, model: str, fallback: Optional[Tuple[str, str]]) -> None:
    bindings = getattr(_local, "bindings", None)
    if bindings is not None and fallback and fallback != (base_url, model):
        bindings[_binding_key(media_path, base_url, model)] = fallback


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


def _cache_key(media_path: str, question: str, model: str, base_url: str,
               allow_unsure: bool = False) -> Optional[Tuple]:
    """*allow_unsure* is part of the key: it changes the system prompt."""
    try:
        st = os.stat(media_path)
    except OSError:
        return None
    return (os.path.normcase(os.path.abspath(media_path)), st.st_mtime_ns, st.st_size,
            question, model, base_url, llm_task_context(), bool(allow_unsure))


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
    allow_unsure: bool = False,
) -> LLMQuestionOutcome:
    """Ask *question* about *media_path* and read the reply as yes or no,
    or, with *allow_unsure*, also unsure (KIND_UNSURE): the system prompt
    names the three words, and an unsure reply is final, cached and not
    asked again. Audio questions answer with a probability of yes and are
    never unsure.

    Never raises for LLM or media problems: those come back as an outcome
    without an answer, and count for any active track_llm_calls(). Without
    *cancel*, the token of the enclosing cancel_scope() applies.
    """
    if cancel is None:
        cancel = scoped_cancel_token()
    if cancel is not None and cancel.is_cancelled:
        outcome = LLMQuestionOutcome(None, _("Cancelled"))
    else:
        outcome = _ask(media_path, question, model, cancel, use_cache, allow_unsure)
    if outcome.answer is None:
        _note_unanswered()
    elif not outcome.answer.final:
        _note_unreadable()
    return outcome


def _ask(
    media_path: str,
    question: str,
    model: str,
    cancel: Optional[CancelToken],
    use_cache: bool,
    allow_unsure: bool = False,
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
        base_url = client.settings.resolved_base_url
        # The audio service has its own models; a retry there keeps the model.
        # A retry server of its own is connected when first needed.
        separate = retry.separate_server and not audio
        if audio:
            retry_model = model
        else:
            retry_model = retry.model if separate else (retry.model or model)
        retry_client = None if separate else client
        bound_to = None if audio else _bound_target(media_path, base_url, model)
        first_client, first_url, first_model = client, base_url, model
        if bound_to is not None:
            first_url, first_model = bound_to
            if first_url != base_url:
                retry_client = first_client = get_llm_client(PURPOSE_REFUSAL_RETRY)
        key = _cache_key(media_path, question, first_model, first_url, allow_unsure)
        if use_cache and key is not None:
            cached = _cache_get(key, allow_retried=retry.retries > 0)
            if cached is not None:
                if cached.fallback_after_refusal:
                    _bind(media_path, base_url, model, cached.fallback_after_refusal)
                return LLMQuestionOutcome(cached.answer, cached=True,
                                          model=cached.model or first_model,
                                          attempts=cached.attempts, bound=bound_to is not None)

        system_prompt = SYSTEM_PROMPT_WITH_UNSURE if allow_unsure and not audio else SYSTEM_PROMPT
        system_message = Message.system(with_task_context(system_prompt))
        # Per client: what is attached depends on what its model reads.
        messages_by_client = {}

        def messages_for(c) -> List[Message]:
            if id(c) not in messages_by_client:
                attachment = (audio_attachment if audio else media_attachment)(media_path, c)
                messages_by_client[id(c)] = [system_message, Message.user(question, *attachment.parts)]
            return messages_by_client[id(c)]

        kinds: List[str] = []
        answer = None
        answered_by = first_model
        for attempt in range(1 + retry.retries):
            if attempt and cancel is not None and cancel.is_cancelled:
                return LLMQuestionOutcome(None, _("Cancelled"), time.monotonic() - started)
            if attempt == 0:
                attempt_client, attempt_model = first_client, first_model
            else:
                if retry_client is None:
                    try:
                        retry_client = get_llm_client(PURPOSE_REFUSAL_RETRY)
                    except LLMUnavailable as e:
                        note_refusal_retry_unavailable(e)
                        break
                attempt_client, attempt_model = retry_client, retry_model
            try:
                result = _generate(attempt_client, messages_for(attempt_client), attempt_model,
                                   0 if attempt == 0 else retry.temperature, cancel)
            except LLMGenerationCancelled:
                raise
            except Exception as e:
                if attempt == 0:
                    raise
                # A failed retry leaves the reply already read.
                logger.debug("LLM question retry on %s failed: %s", media_path, e)
                break
            answer = _read_answer(result, allow_unsure)
            answered_by = result.model or attempt_model
            kinds.append(answer.kind)
            logger.debug("LLM question on %s (attempt %d): %r -> %s",
                         media_path, attempt + 1, result.text, answer.kind)
            if answer.final:
                break
    except LLMGenerationCancelled:
        return LLMQuestionOutcome(None, _("Cancelled"), time.monotonic() - started)
    except LLMResponseException as e:
        return LLMQuestionOutcome(None, str(e), time.monotonic() - started)
    except Exception as e:
        # FrameCache can fail to render a frame (missing codec, disabled type).
        logger.debug("LLM question on %s failed: %s", media_path, e, exc_info=True)
        return LLMQuestionOutcome(None, str(e), time.monotonic() - started)

    # The first model refused and the fallback gave the final answer.
    fallback = None
    if (bound_to is None and retry_client is not None and answer.final and len(kinds) > 1
            and kinds[0] == KIND_REFUSAL):
        target = (retry_client.settings.resolved_base_url, retry_model)
        if target != (base_url, model):
            fallback = target
            _bind(media_path, base_url, model, fallback)
    # A refusal or an unclear reply is asked again next time.
    if key is not None and answer.final:
        _cache_put(key, _CachedAnswer(answer, answered_by, len(kinds), fallback))
        # A question bound to the fallback looks it up under the fallback's key.
        if fallback:
            fallback_url, fallback_model = fallback
            fallback_key = _cache_key(media_path, question, fallback_model, fallback_url, allow_unsure)
            _cache_put(fallback_key, _CachedAnswer(answer, answered_by, len(kinds)))
    return LLMQuestionOutcome(answer, seconds=time.monotonic() - started, model=answered_by,
                              attempts=len(kinds), attempt_kinds=tuple(kinds), bound=bound_to is not None)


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


def _read_answer(result, allow_unsure: bool = False) -> YesNo:
    if result.yes_probability is not None:
        return yes_no_from_probability(result.yes_probability)
    return parse_yes_no(result.raw_text, result.logprobs, allow_unsure=allow_unsure)
