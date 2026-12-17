"""Tests for src/utils/llm_config.py, with a stand-in config object."""

from types import SimpleNamespace

import pytest

from extensions.llm import LLMUnavailable
from utils.llm_config import (
    PURPOSE_CHAT,
    PURPOSE_CLASSIFIER,
    clear_llm_clients,
    get_llm_client,
    is_remote_url,
    llm_settings_from_config,
)


@pytest.fixture(autouse=True)
def _no_cached_clients():
    clear_llm_clients()
    yield
    clear_llm_clients()


def _config(**overrides):
    values = dict(
        llm_enabled=True,
        llm_backend="openai_compatible",
        llm_base_url="",
        llm_api_key="",
        llm_model_name="shared",
        llm_classifier_model="",
        llm_chat_model="",
        llm_supports_vision="auto",
        llm_supports_video="auto",
        llm_thinking_model="auto",
        llm_timeout_seconds=180.0,
        llm_classifier_timeout_seconds=30.0,
        llm_image_max_dim=1536,
        llm_max_concurrent_requests=1,
        llm_use_streaming=False,
        llm_stream_redundancy=False,
        llm_thinking_budget_chars=None,
        llm_track_prompts_and_responses=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_purposes_get_their_own_timeout_and_state_key():
    c = _config()
    classifier = llm_settings_from_config(PURPOSE_CLASSIFIER, c)
    chat = llm_settings_from_config(PURPOSE_CHAT, c)
    assert (classifier.timeout_seconds, classifier.state_key) == (30.0, "classifier")
    assert (chat.timeout_seconds, chat.state_key) == (180.0, "chat")
    assert classifier.model == chat.model == "shared"


def test_purpose_model_overrides_shared_model():
    c = _config(llm_classifier_model="small", llm_chat_model=" big ")
    assert llm_settings_from_config(PURPOSE_CLASSIFIER, c).model == "small"
    assert llm_settings_from_config(PURPOSE_CHAT, c).model == "big"


def test_values_are_passed_through():
    c = _config(llm_backend="ollama", llm_base_url="http://box:11434", llm_supports_video="false",
                llm_thinking_budget_chars=4000, llm_max_concurrent_requests=2,
                llm_send_images_as_jpeg=True)
    s = llm_settings_from_config(PURPOSE_CHAT, c)
    assert s.send_images_as_jpeg is True
    assert llm_settings_from_config(PURPOSE_CHAT, _config()).send_images_as_jpeg is False
    assert s.backend == "ollama"
    assert s.resolved_base_url == "http://box:11434"
    assert s.supports_video is False
    assert s.thinking_budget_chars == 4000
    assert s.max_concurrent_requests == 2
    assert s.history_dir


def test_ollama_options_are_passed_through():
    s = llm_settings_from_config(PURPOSE_CHAT, _config(llm_context_length=16384, llm_keep_alive=" -1 "))
    assert (s.context_length, s.keep_alive) == (16384, "-1")
    s = llm_settings_from_config(PURPOSE_CHAT, _config(llm_context_length=0, llm_keep_alive=""))
    assert (s.context_length, s.keep_alive) == (None, "")


def test_invalid_configuration_is_unavailable():
    with pytest.raises(LLMUnavailable):
        llm_settings_from_config(PURPOSE_CHAT, _config(llm_backend="nope"))
    with pytest.raises(LLMUnavailable):
        llm_settings_from_config(PURPOSE_CHAT, _config(llm_supports_vision="maybe"))


def test_unknown_purpose_is_a_programming_error():
    with pytest.raises(ValueError):
        llm_settings_from_config("poetry", _config())


def test_disabled_llm_has_no_client():
    with pytest.raises(LLMUnavailable):
        get_llm_client(PURPOSE_CHAT, _config(llm_enabled=False))


def test_client_is_reused_until_settings_change():
    c = _config()
    first = get_llm_client(PURPOSE_CHAT, c)
    assert get_llm_client(PURPOSE_CHAT, c) is first
    assert get_llm_client(PURPOSE_CLASSIFIER, c) is not first
    c.llm_model_name = "other"
    assert get_llm_client(PURPOSE_CHAT, c) is not first


@pytest.mark.parametrize(
    "url, remote",
    [
        ("http://127.0.0.1:8080/v1", False),
        ("http://localhost:11434", False),
        ("http://[::1]:8080", False),
        ("127.0.0.1:8080", False),
        ("http://192.168.1.20:8080/v1", True),
        ("https://api.example.com/v1", True),
        ("", True),
    ],
)
def test_is_remote_url(url, remote):
    assert is_remote_url(url) is remote
