"""Builds LLM settings and clients from Weidr's configuration.

extensions.llm takes its settings as an argument; this module is the one
place that reads the llm_* config keys for it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from extensions.llm import LLMClient, LLMSettings, LLMUnavailable, reset_shared_state
from extensions.llm.settings import BACKEND_SYSTEMONE, is_remote_url  # noqa: F401  (is_remote_url: used by the config window)
from utils.llm_secrets import get_llm_api_key
from utils.logging_setup import get_logger
from utils.repo_paths import app_data_dir
from utils.translations import _

logger = get_logger("llm_config")

PURPOSE_CLASSIFIER = "classifier"
PURPOSE_CHAT = "chat"
# Questions about audio files, answered by the systemone audio service.
PURPOSE_AUDIO = "audio"
PURPOSES = (PURPOSE_CLASSIFIER, PURPOSE_CHAT, PURPOSE_AUDIO)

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
        from utils.config import config as config_obj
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
    requests at *temperature*, with *model* (empty: the model first asked)."""

    retries: int = 0
    temperature: float = 0.7
    model: str = ""

    def as_dict(self) -> dict:
        return {"retries": self.retries, "temperature": self.temperature, "model": self.model}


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
    )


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
    reset_shared_state()
