"""What is sent to the LLM for one media file: the whole video, sampled
frames or pages, or one image. Shared by the media chat and the LLM question,
which both judge a media file as a whole."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from extensions.llm import ContentPart, LLMUnavailable
from extensions.llm.media import frame_parts, image_part, video_fits, video_part
from utils.audio_media import is_audio_for_display
from utils.translations import I18N

_ = I18N._

# Frames or pages sent for video, GIF and paged documents when the whole
# file cannot go as video.
MAX_MEDIA_FRAMES = 8


@dataclass
class MediaAttachment:
    parts: List[ContentPart]
    # Number of frames or pages when the media went as images of several;
    # 0 for one image or a whole video.
    frame_count: int = 0
    as_video: bool = False


def media_attachment(media_path: str, client) -> MediaAttachment:
    """What is sent for *media_path*: the whole video when the backend reads
    video and the file is small enough, sampled frames or pages for other
    dynamic media, else one image (the first frame or page for formats that
    are not rasters). Raises LLMUnavailable for audio and unreadable media."""
    from image.frame_cache import FrameCache
    from utils.media_utils import is_classifier_dynamic_media_path, is_video_path_by_extension

    if is_audio_for_display(media_path):
        raise LLMUnavailable(_("The LLM cannot read audio files"))
    max_dim = client.settings.image_max_dim
    try:
        from utils.pillow_plugins import ensure_pillow_plugins_registered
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
                return MediaAttachment(frame_parts(paths, max_dim, source_path=media_path),
                                       frame_count=len(paths))
        raster = FrameCache.get_image_path(media_path)
        return MediaAttachment([image_part(raster, max_dim, source_path=media_path)])
    except LLMUnavailable:
        raise
    except Exception as e:
        raise LLMUnavailable(_("Cannot read {0}: {1}").format(os.path.basename(media_path), e)) from e
