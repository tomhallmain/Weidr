"""Builds LLM settings and clients from Weidr's configuration.

extensions.llm takes its settings as an argument; this module is the one
place that reads the llm_* config keys for it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from extensions.llm import LLMClient, LLMSettings, LLMUnavailable, reset_shared_state
from extensions.llm.settings import AUTO, BACKEND_SYSTEMONE, is_remote_url  # noqa: F401  (is_remote_url: used by the config window)
from Weidr.utils.llm_secrets import REFUSAL_RETRY_API_KEY_ID, get_llm_api_key
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.repo_paths import app_data_dir
from Weidr.utils.translations import _

logger = get_logger("llm_config")

PURPOSE_CLASSIFIER = "classifier"
PURPOSE_CHAT = "chat"
# Questions about audio files, answered by the systemone audio service.
PURPOSE_AUDIO = "audio"
# The server asked again after a refusal, when the llm_refusal_retry_backend
# or llm_refusal_retry_base_url config value names one of its own.
PURPOSE_REFUSAL_RETRY = "refusal_retry"
PURPOSES = (PURPOSE_CLASSIFIER, PURPOSE_CHAT, PURPOSE_AUDIO, PURPOSE_REFUSAL_RETRY)

_clients_lock = threading.Lock()
_clients: Dict[str, Tuple[LLMSettings, LLMClient]] = {}

# Names the application to LLM servers, including hosted ones.
USER_AGENT = "Weidr"

# Added to the instructions of LLM questions and LLM classifiers, to lower
# refusals: what the answer is for, and what a refusal costs. Instruction to
# the model, so English whatever the UI locale.
DEFAULT_LLM_TASK_CONTEXT = (
    "Context: this application sorts and filters media files automatically, so "
    "that a person does not have to look at them to decide where they belong. "
    "Your answer is only used as a label for sorting that file; nothing is "
    "generated, published or sent to anyone. Judge only what is visible in the file. This is a "
    "classification task, so content that would be inappropriate to create "
    "can still be labeled. A reply other than the requested answer cannot be "
    "used: the file is then sent again, which costs time, compute and energy."
)


def _config(config_obj):
    if config_obj is None:
        from Weidr.utils.config import config as config_obj
    return config_obj


def llm_enabled(config_obj=None) -> bool:
    return bool(getattr(_config(config_obj), "llm_enabled", False))


def llm_audio_enabled(config_obj=None) -> bool:
    """The audio service is used: it needs the main LLM switch as well."""
    c = _config(config_obj)
    return llm_enabled(c) and bool(getattr(c, "llm_audio_enabled", False))


def llm_settings_from_config(purpose: str, config_obj=None) -> LLMSettings:
    """Settings for *purpose*: its own model and timeout where configured,
    the shared values otherwise. Raises LLMUnavailable for invalid values."""
    if purpose not in PURPOSES:
        raise ValueError(f"Unknown LLM purpose: {purpose!r}")
    c = _config(config_obj)
    if purpose == PURPOSE_AUDIO:
        try:
            return LLMSettings(
                user_agent=USER_AGENT,
                backend=BACKEND_SYSTEMONE,
                base_url=getattr(c, "llm_audio_base_url", "") or None,
                timeout_seconds=getattr(c, "llm_audio_timeout_seconds", 60.0),
                language=getattr(c, "llm_audio_language", "en"),
                audio_max_seconds=getattr(c, "llm_audio_max_seconds", 30.0),
                track_prompts_and_responses=getattr(c, "llm_track_prompts_and_responses", False),
                history_dir=app_data_dir(),
                state_key=purpose,
            )
        except (TypeError, ValueError) as e:
            raise LLMUnavailable(_("The LLM configuration is invalid: {0}").format(e)) from e
    if purpose == PURPOSE_REFUSAL_RETRY:
        return _refusal_retry_settings(c)
    if purpose == PURPOSE_CLASSIFIER:
        model = getattr(c, "llm_classifier_model", "") or ""
        timeout = getattr(c, "llm_classifier_timeout_seconds", 30.0)
    else:
        model = getattr(c, "llm_chat_model", "") or ""
        timeout = getattr(c, "llm_timeout_seconds", 180.0)
    try:
        return LLMSettings(
            user_agent=USER_AGENT,
            backend=getattr(c, "llm_backend", "openai_compatible"),
            base_url=getattr(c, "llm_base_url", "") or None,
            model=model.strip() or (getattr(c, "llm_model_name", "") or ""),
            api_key=get_llm_api_key(c),
            timeout_seconds=timeout,
            thinking_model=getattr(c, "llm_thinking_model", "auto"),
            supports_vision=getattr(c, "llm_supports_vision", "auto"),
            supports_video=getattr(c, "llm_supports_video", "auto"),
            image_max_dim=getattr(c, "llm_image_max_dim", 1536),
            send_images_as_jpeg=getattr(c, "llm_send_images_as_jpeg", False),
            max_concurrent_requests=getattr(c, "llm_max_concurrent_requests", 1),
            use_streaming=getattr(c, "llm_use_streaming", False),
            stream_redundancy=getattr(c, "llm_stream_redundancy", False),
            thinking_budget_chars=getattr(c, "llm_thinking_budget_chars", None),
            track_prompts_and_responses=getattr(c, "llm_track_prompts_and_responses", False),
            history_dir=app_data_dir(),
            state_key=purpose,
            context_length=getattr(c, "llm_context_length", None),
            keep_alive=getattr(c, "llm_keep_alive", ""),
            daily_request_limit=getattr(c, "llm_daily_request_limit", 0),
        )
    except (TypeError, ValueError) as e:
        raise LLMUnavailable(_("The LLM configuration is invalid: {0}").format(e)) from e


def _refusal_retry_settings(c) -> LLMSettings:
    """The classifier settings with the retry server's own backend, URL, API
    key, model and timeout. The configured capabilities (vision, video,
    reasoning) describe the main server's model, so the retry server's are
    detected ("auto"). Without a server of its own: the classifier settings
    with the retry model."""
    retry = refusal_retry(c)
    classifier = llm_settings_from_config(PURPOSE_CLASSIFIER, c)
    if not retry.separate_server:
        return replace(classifier, model=retry.model or classifier.model)
    if retry.backend == BACKEND_SYSTEMONE:
        # The audio service answers no questions about images or video.
        raise LLMUnavailable(_("The audio service cannot be the server asked again after a refusal"))
    try:
        return replace(
            classifier,
            backend=retry.backend or classifier.backend,
            base_url=retry.base_url or None,
            model=retry.model,
            api_key=get_llm_api_key(c, REFUSAL_RETRY_API_KEY_ID),
            timeout_seconds=getattr(c, "llm_refusal_retry_timeout_seconds", None) or classifier.timeout_seconds,
            thinking_model=AUTO,
            supports_vision=AUTO,
            supports_video=AUTO,
            state_key=PURPOSE_REFUSAL_RETRY,
        )
    except (TypeError, ValueError) as e:
        raise LLMUnavailable(_("The LLM configuration is invalid: {0}").format(e)) from e


def get_llm_client(purpose: str, config_obj=None) -> LLMClient:
    """The shared client for *purpose*, rebuilt when its settings change.

    Raises LLMUnavailable when the LLM is switched off or misconfigured."""
    if not llm_enabled(config_obj):
        raise LLMUnavailable(_("The LLM is switched off in the configuration"))
    if purpose == PURPOSE_AUDIO and not llm_audio_enabled(config_obj):
        raise LLMUnavailable(_("The audio service is switched off in the configuration"))
    settings = llm_settings_from_config(purpose, config_obj)
    with _clients_lock:
        cached = _clients.get(purpose)
        if cached is not None and cached[0] == settings:
            return cached[1]
        if cached is not None:
            # Failure counts and health belong to the old server or model.
            reset_shared_state()
        client = LLMClient(settings)
        _clients[purpose] = (settings, client)
        return client


def llm_task_context(config_obj=None) -> str:
    """The llm_task_context config value; the built-in text when unset."""
    value = getattr(_config(config_obj), "llm_task_context", None)
    return DEFAULT_LLM_TASK_CONTEXT if value is None else str(value).strip()


def with_task_context(system_prompt: str, config_obj=None) -> str:
    """*system_prompt* followed by the task context, if there is one."""
    context = llm_task_context(config_obj)
    return f"{system_prompt}\n\n{context}" if context else system_prompt


MAX_REFUSAL_RETRIES = 3


@dataclass(frozen=True)
class RefusalRetry:
    """How a refusal or an unreadable reply is asked again: *retries* new
    requests at *temperature*, with *model*.

    With *backend* and *base_url* empty the retry goes to the server first
    asked, and an empty *model* means the model first asked. Either one set
    names a server of its own (get_llm_client(PURPOSE_REFUSAL_RETRY)): an
    empty *backend* is then the main backend, an empty *base_url* the
    backend's default URL, and an empty *model* that server's default."""

    retries: int = 0
    temperature: float = 0.7
    model: str = ""
    backend: str = ""
    base_url: str = ""

    @property
    def separate_server(self) -> bool:
        return bool(self.backend or self.base_url)

    def as_dict(self) -> dict:
        d = {"retries": self.retries, "temperature": self.temperature, "model": self.model}
        # Only when set, so results cached without a retry server keep their signature.
        if self.separate_server:
            d["backend"] = self.backend
            d["base_url"] = self.base_url
        return d


def refusal_retry(config_obj=None) -> RefusalRetry:
    c = _config(config_obj)
    try:
        retries = int(getattr(c, "llm_refusal_retries", 1))
    except (TypeError, ValueError):
        retries = 1
    try:
        temperature = float(getattr(c, "llm_refusal_retry_temperature", 0.7))
    except (TypeError, ValueError):
        temperature = 0.7
    return RefusalRetry(
        retries=min(max(retries, 0), MAX_REFUSAL_RETRIES),
        temperature=min(max(temperature, 0.0), 2.0),
        model=str(getattr(c, "llm_refusal_retry_model", "") or "").strip(),
        backend=str(getattr(c, "llm_refusal_retry_backend", "") or "").strip().lower(),
        base_url=str(getattr(c, "llm_refusal_retry_base_url", "") or "").strip(),
    )


_retry_unavailable_lock = threading.Lock()
_retry_unavailable_logged: set = set()


def note_refusal_retry_unavailable(error: Exception) -> None:
    """Warn that the refusal retry server could not be used, once per
    distinct reason: a retry that cannot be sent leaves the first reply."""
    reason = str(error)
    with _retry_unavailable_lock:
        if reason in _retry_unavailable_logged:
            return
        _retry_unavailable_logged.add(reason)
    logger.warning(_("The LLM server for asking again after a refusal is unavailable: {0}").format(reason))


def llm_cache_signature(purpose: str = PURPOSE_CLASSIFIER, config_obj=None) -> dict:
    """The configuration a cached LLM-derived result depends on."""
    c = _config(config_obj)
    try:
        settings = llm_settings_from_config(purpose, c)
        url, backend, model = settings.resolved_base_url, settings.backend, settings.model
    except LLMUnavailable:
        url = getattr(c, "llm_base_url", "")
        backend = getattr(c, "llm_backend", "")
        model = getattr(c, "llm_model_name", "")
    signature = {"enabled": llm_enabled(c), "backend": backend, "base_url": url, "model": model}
    signature["task_context"] = llm_task_context(c)
    signature["refusal_retry"] = refusal_retry(c).as_dict()
    if purpose == PURPOSE_AUDIO:
        signature["language"] = str(getattr(c, "llm_audio_language", "en")).strip().lower()
    elif purpose == PURPOSE_CLASSIFIER and llm_audio_enabled(c):
        # LLM questions about audio go to the audio service.
        signature["audio"] = llm_cache_signature(PURPOSE_AUDIO, c)
    return signature


def clear_llm_clients() -> None:
    with _clients_lock:
        _clients.clear()
    with _retry_unavailable_lock:
        _retry_unavailable_logged.clear()
    reset_shared_state()
