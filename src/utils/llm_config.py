"""Builds LLM settings and clients from Weidr's configuration.

extensions.llm takes its settings as an argument; this module is the one
place that reads the llm_* config keys for it.
"""

from __future__ import annotations

import ipaddress
import threading
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

from extensions.llm import LLMClient, LLMSettings, LLMUnavailable, reset_shared_state
from extensions.llm.settings import BACKEND_SYSTEMONE
from utils.logging_setup import get_logger
from utils.repo_paths import app_data_dir
from utils.translations import I18N

_ = I18N._

logger = get_logger("llm_config")

PURPOSE_CLASSIFIER = "classifier"
PURPOSE_CHAT = "chat"
# Questions about audio files, answered by the systemone audio service.
PURPOSE_AUDIO = "audio"
PURPOSES = (PURPOSE_CLASSIFIER, PURPOSE_CHAT, PURPOSE_AUDIO)

_clients_lock = threading.Lock()
_clients: Dict[str, Tuple[LLMSettings, LLMClient]] = {}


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
            backend=getattr(c, "llm_backend", "openai_compatible"),
            base_url=getattr(c, "llm_base_url", "") or None,
            model=model.strip() or (getattr(c, "llm_model_name", "") or ""),
            api_key=getattr(c, "llm_api_key", "") or "",
            timeout_seconds=timeout,
            thinking_model=getattr(c, "llm_thinking_model", "auto"),
            supports_vision=getattr(c, "llm_supports_vision", "auto"),
            supports_video=getattr(c, "llm_supports_video", "auto"),
            image_max_dim=getattr(c, "llm_image_max_dim", 1536),
            max_concurrent_requests=getattr(c, "llm_max_concurrent_requests", 1),
            use_streaming=getattr(c, "llm_use_streaming", False),
            stream_redundancy=getattr(c, "llm_stream_redundancy", False),
            thinking_budget_chars=getattr(c, "llm_thinking_budget_chars", None),
            track_prompts_and_responses=getattr(c, "llm_track_prompts_and_responses", False),
            history_dir=app_data_dir(),
            state_key=purpose,
            context_length=getattr(c, "llm_context_length", None),
            keep_alive=getattr(c, "llm_keep_alive", ""),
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


def is_remote_url(url: str) -> bool:
    """True if *url* points at another machine, so media sent there leaves
    this computer. Unparseable URLs count as remote."""
    try:
        host = urlparse(url if "://" in url else "http://" + url).hostname
    except ValueError:
        return True
    if not host:
        return True
    if host.lower() == "localhost":
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:
        return True
