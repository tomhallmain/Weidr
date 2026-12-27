"""
VLC audio-only playback for :class:`~Weidr.ui.app_window.media_frame.MediaFrame`.

Keeps audio routing and placeholder setup out of ``media_frame.py`` (import
``show_in_frame`` from there only on the audio branch).
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

from Weidr.image.frame_cache import FrameCache
from Weidr.image.video_ops import VideoOps
from Weidr.utils.audio_media import audio_placeholder_title, is_audio_for_display
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

if TYPE_CHECKING:
    from Weidr.ui.app_window.media_frame import MediaFrame

logger = get_logger("audio_playback")


def _show_cover_or_placeholder(frame: "MediaFrame", path: str) -> None:
    """Show extracted cover art for *path* if present, else a text placeholder."""
    cover_path = VideoOps.extract_attached_pic(path, FrameCache.get_cache_dir())
    if cover_path:
        frame._show_image_in_view(cover_path)
        if frame.media_displayed:
            return
    frame._graphics_view.hide()
    frame._placeholder_label.setText(audio_placeholder_title(path))
    frame._placeholder_label.show()


def show_in_frame(frame: "MediaFrame", path: str) -> None:
    """
    Play *path* as audio on *frame*'s VLC instance, showing embedded cover art
    (or a text placeholder when none exists).

    No-op when *path* is not an enabled audio file.
    """
    if not is_audio_for_display(path):
        return

    from Weidr.ui.app_window.media_frame import (
        VideoUI,
        _VLC_AVAILABLE,
        _matroska_missing_cues_paths,
    )

    if not _VLC_AVAILABLE or not frame.vlc_media_player:
        frame.clear()
        _show_cover_or_placeholder(frame, path)
        return

    if frame._pending_blur_path == path:
        frame._show_black_frame()
        return

    frame.clear()
    frame._graphics_view.set_interaction_enabled(False)
    frame._graphics_view.reset_interaction()

    has_cues = path not in _matroska_missing_cues_paths
    frame._video_ui = VideoUI(path, has_video=False, has_cues=has_cues)
    frame.path = path
    frame.vlc_media = frame.vlc_instance.media_new(path)
    frame.vlc_media_player.set_media(frame.vlc_media)
    frame._video_started_monotonic = time.monotonic()

    if frame.vlc_media_player.play() == -1:
        frame._show_placeholder(audio_placeholder_title(path))
        logger.warning(_("VLC failed to play audio path={0}").format(path))
        return

    _show_cover_or_placeholder(frame, path)
    frame._controls_overlay.set_audio_controls_visible(True)
    from PySide6.QtCore import Qt
    frame.setCursor(Qt.CursorShape.ArrowCursor)
    frame.media_displayed = True
    frame.on_track_changed()
    frame._controls_overlay.set_no_seek_index(not has_cues)
    frame._sync_overlay_volume_state(force=True)
    frame._playback_timer.start()
