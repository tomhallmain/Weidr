"""Tests for src/Weidr/utils/llm_config.py, with a stand-in config object."""

from types import SimpleNamespace

import pytest

from extensions.llm import LLMUnavailable
from Weidr.utils.llm_config import (
    PURPOSE_CHAT,
    PURPOSE_CLASSIFIER,
    PURPOSE_REFUSAL_RETRY,
    refusal_retry,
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


def test_refusal_retry_without_a_server_of_its_own_uses_the_classifier_server():
    c = _config(llm_base_url="https://api.example.com/v1", llm_api_key="sk-main",
                llm_refusal_retry_model="other")
    assert not refusal_retry(c).separate_server
    s = llm_settings_from_config(PURPOSE_REFUSAL_RETRY, c)
    assert (s.resolved_base_url, s.model, s.api_key) == ("https://api.example.com/v1", "other", "sk-main")


def test_refusal_retry_server_has_its_own_connection():
    c = _config(llm_backend="anthropic", llm_api_key="sk-main", llm_supports_vision="true",
                llm_refusal_retry_backend="ollama", llm_refusal_retry_model="local",
                llm_refusal_retry_timeout_seconds=90.0)
    retry = refusal_retry(c)
    assert retry.separate_server
    assert retry.as_dict()["backend"] == "ollama"
    s = llm_settings_from_config(PURPOSE_REFUSAL_RETRY, c)
    assert (s.backend, s.resolved_base_url, s.model) == ("ollama", "http://127.0.0.1:11434", "local")
    # The main server's key and capabilities do not go to the retry server.
    assert s.api_key == ""
    assert s.supports_vision == "auto"
    assert (s.timeout_seconds, s.state_key) == (90.0, PURPOSE_REFUSAL_RETRY)


def test_refusal_retry_server_url_keeps_the_main_backend_and_has_its_own_key():
    c = _config(llm_api_key="sk-main", llm_refusal_retry_base_url="http://box:8081/v1",
                llm_refusal_retry_api_key="sk-retry")
    s = llm_settings_from_config(PURPOSE_REFUSAL_RETRY, c)
    assert (s.backend, s.resolved_base_url, s.api_key) == ("openai_compatible", "http://box:8081/v1", "sk-retry")
    # Blank model: the retry server's default, not the main server's model.
    assert s.model == ""
    assert s.timeout_seconds == 30.0


def test_refusal_retry_signature_is_unchanged_without_a_server_of_its_own():
    assert set(refusal_retry(_config()).as_dict()) == {"retries", "temperature", "model"}


def test_invalid_refusal_retry_server_is_unavailable():
    with pytest.raises(LLMUnavailable):
        llm_settings_from_config(PURPOSE_REFUSAL_RETRY, _config(llm_refusal_retry_backend="nope"))
    with pytest.raises(LLMUnavailable):
        llm_settings_from_config(PURPOSE_REFUSAL_RETRY, _config(llm_refusal_retry_backend="systemone"))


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
