"""What is sent to the LLM for one media file: the whole video, sampled
frames or pages, or one image; for the audio service, the start of the
soundtrack. Shared by the media chat and the LLM question, which both judge
a media file as a whole."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List

from extensions.llm import ContentPart, LLMUnavailable
from extensions.llm.media import frame_parts, image_part, video_fits, video_part
from Weidr.utils.audio_media import is_audio_for_display
from Weidr.utils.translations import _

# Frames or pages sent for video, GIF and paged documents when the whole
# file cannot go as video.
MAX_MEDIA_FRAMES = 8
# PDFs up to this size go to a backend that reads documents as they are;
# larger ones are rendered to page images. The Messages API takes 32 MB per
# request, including the base64 overhead.
MAX_DOCUMENT_BYTES = 20 * 1024 * 1024

# The format of the audio module the audio service was built with.
AUDIO_SAMPLE_RATE = 16000
AUDIO_MIME_TYPE = "audio/wav"
AUDIO_DECODE_TIMEOUT_SECONDS = 120


@dataclass
class MediaAttachment:
    parts: List[ContentPart]
    # Number of frames or pages when the media went as images of several;
    # 0 for one image or a whole video.
    frame_count: int = 0
    as_video: bool = False


def media_attachment(media_path: str, client) -> MediaAttachment:
    """What is sent for *media_path*: the PDF itself when the backend reads
    documents, the whole video when the backend reads video and the file is
    small enough, sampled frames or pages for other
    dynamic media, else one image (the first frame or page for formats that
    are not rasters). Raises LLMUnavailable for audio and unreadable media."""
    from Weidr.image.frame_cache import FrameCache
    from Weidr.utils.media_utils import (
        is_classifier_dynamic_media_path,
        is_video_path_by_extension,
        load_tolerating_truncation,
    )

    if is_audio_for_display(media_path):
        raise LLMUnavailable(_("The LLM cannot read audio files"))
    # A server on another machine gets no embedded metadata: images are
    # re-encoded, and PDFs (author, producer) go as page images.
    remote = client.settings.is_remote
    if (not remote and client.backend.capabilities.documents and media_path.lower().endswith(".pdf")
            and os.path.getsize(media_path) <= MAX_DOCUMENT_BYTES):
        return MediaAttachment([ContentPart.of_document(
            "application/pdf", path=media_path, source_path=media_path)])
    max_dim = client.settings.image_max_dim
    as_jpeg = client.settings.send_images_as_jpeg
    try:
        from Weidr.utils.pillow_plugins import ensure_pillow_plugins_registered
        ensure_pillow_plugins_registered()
        if is_classifier_dynamic_media_path(media_path):
            if (client.backend.capabilities.video and is_video_path_by_extension(media_path)
                    and video_fits(media_path)):
                return MediaAttachment([video_part(media_path)], as_video=True)
            _planned, frames = FrameCache.stream_frame_samples(media_path, max_samples=MAX_MEDIA_FRAMES)
            paths = []
            for path in frames:
                paths.append(path)
                if len(paths) >= MAX_MEDIA_FRAMES:
                    break
            if hasattr(frames, "close"):
                frames.close()
            if len(paths) > 1:
                return MediaAttachment(frame_parts(paths, max_dim, source_path=media_path, strip_metadata=remote,
                                                   as_jpeg=as_jpeg, load_image=load_tolerating_truncation),
                                       frame_count=len(paths))
        raster = FrameCache.get_image_path(media_path)
        return MediaAttachment([image_part(raster, max_dim, source_path=media_path, strip_metadata=remote,
                                           as_jpeg=as_jpeg, load_image=load_tolerating_truncation)])
    except LLMUnavailable:
        raise
    except Exception as e:
        raise LLMUnavailable(_("Cannot read {0}: {1}").format(os.path.basename(media_path), e)) from e


def audio_attachment(media_path: str, client) -> MediaAttachment:
    """The soundtrack of *media_path* (an audio or video file) for the audio
    service: its first client.settings.audio_max_seconds as 16 kHz mono WAV,
    decoded by ffmpeg. Raises LLMUnavailable when ffmpeg is missing or the
    file has no readable audio."""
    from Weidr.image.video_ops import VideoOps
    from Weidr.utils.subprocess_flags import NO_CONSOLE_WINDOW

    name = os.path.basename(media_path)
    ffmpeg = VideoOps.find_ffmpeg_executable()
    if not ffmpeg:
        raise LLMUnavailable(_("ffmpeg was not found; it is needed to send audio to the audio service"))
    fd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="weidr_llm_audio_")
    os.close(fd)
    try:
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", media_path,
            "-t", str(client.settings.audio_max_seconds),
            "-vn", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(AUDIO_SAMPLE_RATE),
            wav_path,
        ]
        try:
            proc = subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                timeout=AUDIO_DECODE_TIMEOUT_SECONDS, creationflags=NO_CONSOLE_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise LLMUnavailable(_("Cannot read the audio of {0}: {1}").format(name, e)) from e
        if proc.returncode != 0 or os.path.getsize(wav_path) <= 44:
            detail = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[:300]
            raise LLMUnavailable(_("Cannot read the audio of {0}: {1}").format(
                name, detail or _("no audio track")))
        with open(wav_path, "rb") as f:
            data = f.read()
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass
    return MediaAttachment([ContentPart.of_audio(data, AUDIO_MIME_TYPE, source_path=media_path)])
