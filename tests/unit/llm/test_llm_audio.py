"""Tests for LLM questions about audio files: the audio purpose of
llm_config, the soundtrack sent, and the routing in llm_question."""

import os
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from Weidr.compare import llm_question
from Weidr.compare.llm_question import ask_about_media, clear_llm_question_cache
from extensions.llm import ContentPart, LLMClient, LLMSettings, LLMUnavailable
from extensions.llm.types import BackendCapabilities, Delta, Final
from Weidr.image.video_ops import VideoOps
from tests.unit.llm.fakes import FakeBackend
from Weidr.utils import llm_media
from Weidr.utils.llm_config import (
    PURPOSE_AUDIO,
    PURPOSE_CLASSIFIER,
    clear_llm_clients,
    get_llm_client,
    llm_audio_enabled,
    llm_cache_signature,
    llm_settings_from_config,
)
from Weidr.utils.llm_media import MediaAttachment, audio_attachment


def _config(**overrides):
    values = dict(
        llm_enabled=True, llm_backend="openai_compatible", llm_base_url="", llm_api_key="",
        llm_model_name="m", llm_classifier_model="", llm_chat_model="",
        llm_supports_vision="auto", llm_supports_video="auto", llm_thinking_model="auto",
        llm_timeout_seconds=180.0, llm_classifier_timeout_seconds=30.0, llm_image_max_dim=1536,
        llm_max_concurrent_requests=1, llm_use_streaming=False, llm_stream_redundancy=False,
        llm_thinking_budget_chars=None, llm_track_prompts_and_responses=False,
        llm_audio_enabled=True, llm_audio_base_url="", llm_audio_language="pl",
        llm_audio_timeout_seconds=45.0, llm_audio_max_seconds=12.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture(autouse=True)
def _no_cached_clients():
    clear_llm_clients()
    clear_llm_question_cache()
    yield
    clear_llm_clients()
    clear_llm_question_cache()


# -- Configuration ------------------------------------------------------------------

def test_audio_settings():
    s = llm_settings_from_config(PURPOSE_AUDIO, _config())
    assert (s.backend, s.resolved_base_url, s.language) == ("systemone", "http://127.0.0.1:8000", "pl")
    assert (s.timeout_seconds, s.audio_max_seconds, s.state_key) == (45.0, 12.0, "audio")


def test_audio_needs_both_switches():
    assert llm_audio_enabled(_config())
    assert not llm_audio_enabled(_config(llm_enabled=False))
    assert not llm_audio_enabled(_config(llm_audio_enabled=False))
    with pytest.raises(LLMUnavailable):
        get_llm_client(PURPOSE_AUDIO, _config(llm_audio_enabled=False))
    assert get_llm_client(PURPOSE_AUDIO, _config()).settings.backend == "systemone"


def test_invalid_audio_values_are_unavailable():
    with pytest.raises(LLMUnavailable):
        llm_settings_from_config(PURPOSE_AUDIO, _config(llm_audio_max_seconds=0))


def test_classifier_signature_covers_the_audio_service_only_when_on():
    assert "audio" not in llm_cache_signature(PURPOSE_CLASSIFIER, _config(llm_audio_enabled=False))
    audio = llm_cache_signature(PURPOSE_CLASSIFIER, _config())["audio"]
    assert (audio["backend"], audio["language"]) == ("systemone", "pl")


# -- Soundtrack sent ------------------------------------------------------------------

def _client(max_seconds=12.0):
    return SimpleNamespace(settings=LLMSettings(backend="systemone", audio_max_seconds=max_seconds))


def test_soundtrack_is_decoded_by_ffmpeg(monkeypatch):
    monkeypatch.setattr(VideoOps, "find_ffmpeg_executable", staticmethod(lambda: "ffmpeg"))
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        with open(cmd[-1], "wb") as f:
            f.write(b"RIFF" + b"\0" * 100)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(llm_media.subprocess, "run", fake_run)
    attachment = audio_attachment("/m/clip.mp4", _client(7.5))
    part = attachment.parts[0]
    assert (part.kind, part.mime_type, part.source_path) == ("audio", "audio/wav", "/m/clip.mp4")
    assert part.data.startswith(b"RIFF")
    cmd = seen["cmd"]
    assert cmd[cmd.index("-t") + 1] == "7.5"
    assert cmd[cmd.index("-ar") + 1] == "16000"
    assert "-vn" in cmd
    assert not os.path.exists(cmd[-1])


def test_missing_ffmpeg_or_audio_track(monkeypatch):
    monkeypatch.setattr(VideoOps, "find_ffmpeg_executable", staticmethod(lambda: None))
    with pytest.raises(LLMUnavailable):
        audio_attachment("/m/a.mp3", _client())
    monkeypatch.setattr(VideoOps, "find_ffmpeg_executable", staticmethod(lambda: "ffmpeg"))
    monkeypatch.setattr(llm_media.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, b"", b"no stream"))
    with pytest.raises(LLMUnavailable):
        audio_attachment("/m/silent.mp4", _client())


# -- Routing in llm_question --------------------------------------------------------------

@pytest.fixture
def media(tmp_path):
    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"ID3")
    image = tmp_path / "cat.png"
    Image.new("RGB", (8, 8), "gray").save(image)
    return str(audio), str(image)


@pytest.fixture
def routed(monkeypatch, media):
    """llm_question with an audio service that answers 0.8, and records
    which purpose each question asked for."""
    audio_path, _image = media
    purposes = []
    audio_backend = FakeBackend(
        [Delta(text="yes"), Final("stop", yes_probability=0.8)],
        capabilities=BackendCapabilities(streaming=False, system_role=False, audio=True,
                                         yes_no_probability=True),
    )
    audio_client = LLMClient(LLMSettings(backend="systemone", model="systemone", state_key="audio"),
                             audio_backend)

    def fake_client(purpose):
        purposes.append(purpose)
        if purpose == PURPOSE_AUDIO:
            return audio_client
        raise LLMUnavailable("classifier LLM not used here")

    monkeypatch.setattr(llm_question, "get_llm_client", fake_client)
    monkeypatch.setattr(llm_question, "is_audio_for_display", lambda path: path == audio_path)
    monkeypatch.setattr(llm_question, "llm_audio_enabled", lambda: True)
    monkeypatch.setattr(llm_question, "audio_attachment", lambda path, client: MediaAttachment(
        [ContentPart.of_audio(b"RIFF", "audio/wav", source_path=path)]))
    return purposes, audio_backend


def test_audio_question_goes_to_the_audio_service(media, routed):
    audio_path, _image = media
    purposes, backend = routed
    outcome = ask_about_media(audio_path, "Is someone singing?")
    assert (outcome.answer.answer, outcome.answer.confidence, outcome.answer.raw) == (True, 0.8, "yes=0.8000")
    assert purposes == [PURPOSE_AUDIO]
    user = backend.calls[0]["req"].messages[-1]
    assert user.text == "Is someone singing?"
    assert [p.kind for p in user.media_parts] == ["audio"]
    # Cached like any other answer.
    assert ask_about_media(audio_path, "Is someone singing?").cached


def test_other_media_stay_with_the_classifier_llm(media, routed):
    _audio, image_path = media
    purposes, _backend = routed
    outcome = ask_about_media(image_path, "A cat?")
    assert outcome.answer is None
    assert purposes == [PURPOSE_CLASSIFIER]


def test_audio_without_the_service_has_no_answer(media, routed, monkeypatch):
    audio_path, _image = media
    purposes, _backend = routed
    monkeypatch.setattr(llm_question, "llm_audio_enabled", lambda: False)
    outcome = ask_about_media(audio_path, "Is someone singing?")
    assert outcome.answer is None and outcome.error
    assert purposes == []
