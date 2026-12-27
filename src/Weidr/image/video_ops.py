"""
Video file operations (ffmpeg), kept separate from :mod:`Weidr.image.image_ops`.

Container metadata is format-specific (MP4 ``moov`` atoms, Matroska tags, etc.).
Remuxing with stream copy plus ``-map_metadata -1`` strips global/container tags
without re-encoding; use :func:`ffprobe_json` (or ``ffprobe`` in a shell) later
for a details UI and to verify strips.

Rich tags can be read through **ffprobe** (same install as ffmpeg) or ExifTool.

Use :meth:`VideoOps.merge_ffprobe_tag_dicts`, :meth:`VideoOps.ffprobe_video_mode_and_dims`,
and :meth:`VideoOps.ffprobe_prompt_fields_from_tags` to interpret :meth:`VideoOps.ffprobe_json` output.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from enum import Enum
from typing import Any

from Weidr.utils.logging_setup import get_logger
from Weidr.utils.media_utils import is_video_file
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils
from Weidr.utils.subprocess_flags import NO_CONSOLE_WINDOW

logger = get_logger("video_ops")


class VideoCutSide(Enum):
    """Which half of a video to keep when cutting at a single position."""
    KEEP_BEGINNING = "before"
    KEEP_END = "after"


class VideoOps:
    """Static helpers for video processing."""

    @staticmethod
    def find_ffmpeg_executable() -> str | None:
        """Return the ``ffmpeg`` executable path if it is on PATH, else ``None``."""
        return shutil.which("ffmpeg")

    @staticmethod
    def default_output_path_copy_without_metadata(video_path: str) -> str:
        """
        ``dir/foo.ext`` → ``dir/foo_nometa.ext``, or ``foo_nometa_N.ext`` if that exists.
        """
        return Utils.unique_sibling_path(video_path, "_nometa")

    @staticmethod
    def default_output_path_copy_without_audio(video_path: str) -> str:
        """
        ``dir/foo.ext`` → ``dir/foo_noaudio.ext``, or ``foo_noaudio_N.ext`` if that exists.
        """
        return Utils.unique_sibling_path(video_path, "_noaudio")

    @staticmethod
    def default_output_path_audio_only(video_path: str) -> str:
        """
        ``dir/foo.ext`` → ``dir/foo_audio.mka``, or ``foo_audio_N.mka`` if that exists.

        Always uses Matroska audio (``.mka``): it accepts an audio stream copy
        (``-c:a copy``) regardless of source codec, unlike containers such as
        MP4 that only allow specific audio codecs.
        """
        mka_stem = os.path.splitext(video_path)[0] + ".mka"
        return Utils.unique_sibling_path(mka_stem, "_audio")

    @staticmethod
    def _reencoded_output_path(video_path: str, suffix: str) -> str:
        """Collision-safe sibling path for an H.264/AAC re-encoded output.

        Always uses ``.mp4`` regardless of the source container: re-encoded
        H.264 video / AAC audio streams are not valid in every container (e.g.
        WebM only allows VP8/VP9/AV1 video and Vorbis/Opus/WebVTT streams), so
        standardizing on MP4 avoids "Only ... supported for <container>"
        ffmpeg failures for crop/box/background-box outputs.
        """
        mp4_stem = os.path.splitext(video_path)[0] + ".mp4"
        return Utils.unique_sibling_path(mp4_stem, suffix)

    @staticmethod
    def default_output_path_crop(video_path: str) -> str:
        """``dir/foo.ext`` → ``dir/foo_crop.mp4`` (collision-safe; always MP4, see :meth:`_reencoded_output_path`)."""
        return VideoOps._reencoded_output_path(video_path, "_crop")

    @staticmethod
    def default_output_path_box(video_path: str) -> str:
        """``dir/foo.ext`` → ``dir/foo_box.mp4`` (collision-safe; always MP4, see :meth:`_reencoded_output_path`)."""
        return VideoOps._reencoded_output_path(video_path, "_box")

    @staticmethod
    def default_output_path_rotate(video_path: str) -> str:
        """``dir/foo.ext`` → ``dir/foo_rot.mp4`` (collision-safe; always MP4, see :meth:`_reencoded_output_path`)."""
        return VideoOps._reencoded_output_path(video_path, "_rot")

    @staticmethod
    def rotate_video(video_path: str, degrees: int, output_path: str | None = None) -> str:
        """Write a new sibling file with the video rotated clockwise by *degrees*
        (must be a multiple of 90: 0, 90, 180, or 270).

        Uses FFmpeg's ``transpose`` filter with libx264/AAC re-encode into MP4
        (see :meth:`_reencoded_output_path` for why the container is fixed).
        Never overwrites *video_path* -- re-encoding is lossy, so (like
        :meth:`crop_video` and every other VideoOps mutation) this always
        produces a new file. Returns the output path on success.

        Raises RuntimeError if ffmpeg is missing, inputs are invalid, or ffmpeg fails.
        """
        if not is_video_file(video_path):
            raise RuntimeError("Not a video file")
        normalized_degrees = degrees % 360
        if normalized_degrees % 90 != 0:
            raise RuntimeError(f"Invalid rotation angle: {degrees}, must be a multiple of 90")
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")

        out_path = output_path or VideoOps.default_output_path_rotate(video_path)
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError as e:
                raise RuntimeError(f"Could not remove existing output file: {e}") from e

        if normalized_degrees == 0:
            shutil.copyfile(video_path, out_path)
            return out_path

        transpose_filter = {
            90: "transpose=1",
            180: "transpose=1,transpose=1",
            270: "transpose=2",
        }[normalized_degrees]

        cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", video_path,
            "-vf", transpose_filter,
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac",
            out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired as e:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            raise RuntimeError("ffmpeg timed out while rotating video") from e
        except OSError as e:
            raise RuntimeError(f"Failed to run ffmpeg: {e}") from e

        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            detail = f": {stderr}" if stderr else ""
            raise RuntimeError(f"ffmpeg rotate failed{detail}")

        logger.info(_("Wrote rotated video: {0}").format(out_path))
        return out_path

    @staticmethod
    def default_output_path_background_box(video_path: str) -> str:
        """``dir/foo.ext`` → ``dir/foo_bgbox.mp4`` (collision-safe; always MP4, see :meth:`_reencoded_output_path`)."""
        return VideoOps._reencoded_output_path(video_path, "_bgbox")

    @staticmethod
    def crop_video(
        video_path: str,
        x: int,
        y: int,
        w: int,
        h: int,
        output_path: str | None = None,
    ) -> str:
        """Write a new sibling file spatially cropped to the rectangle (x, y, w, h).

        Uses FFmpeg's ``crop`` filter with libx264/AAC re-encode into MP4
        (see :meth:`_reencoded_output_path` for why the container is fixed).
        Returns the output path on success.
        Raises RuntimeError if ffmpeg is missing, inputs are invalid, or ffmpeg fails.
        """
        if not is_video_file(video_path):
            raise RuntimeError("Not a video file")
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Invalid crop dimensions: w={w} h={h}")
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")

        out_path = output_path or VideoOps.default_output_path_crop(video_path)
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError as e:
                raise RuntimeError(f"Could not remove existing output file: {e}") from e

        cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", video_path,
            "-vf", f"crop={w}:{h}:{x}:{y}",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac",
            out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired as e:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            raise RuntimeError("ffmpeg timed out while cropping video") from e
        except OSError as e:
            raise RuntimeError(f"Failed to run ffmpeg: {e}") from e

        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            detail = f": {stderr}" if stderr else ""
            raise RuntimeError(f"ffmpeg crop failed{detail}")

        logger.info(_("Wrote cropped video: {0}").format(out_path))
        return out_path

    @staticmethod
    def _random_box_color() -> str:
        """Random opaque fill color in FFmpeg ``0xRRGGBB`` form."""
        return "0x{:02X}{:02X}{:02X}".format(*(random.randint(0, 255) for _ in range(3)))

    @staticmethod
    def draw_box_on_video(
        video_path: str,
        x: int,
        y: int,
        w: int,
        h: int,
        output_path: str | None = None,
    ) -> str:
        """Write a new sibling file with a solid random-color box painted over the
        rectangle (x, y, w, h) for the whole duration of the video.

        Uses FFmpeg's ``drawbox`` filter (filled) with libx264/AAC re-encode into MP4
        (see :meth:`_reencoded_output_path` for why the container is fixed).
        Returns the output path on success.
        Raises RuntimeError if ffmpeg is missing, inputs are invalid, or ffmpeg fails.
        """
        if not is_video_file(video_path):
            raise RuntimeError("Not a video file")
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Invalid box dimensions: w={w} h={h}")
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")

        out_path = output_path or VideoOps.default_output_path_box(video_path)
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError as e:
                raise RuntimeError(f"Could not remove existing output file: {e}") from e

        color = VideoOps._random_box_color()
        cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", video_path,
            "-vf", f"drawbox=x={x}:y={y}:w={w}:h={h}:color={color}:t=fill",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac",
            out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired as e:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            raise RuntimeError("ffmpeg timed out while drawing box on video") from e
        except OSError as e:
            raise RuntimeError(f"Failed to run ffmpeg: {e}") from e

        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            detail = f": {stderr}" if stderr else ""
            raise RuntimeError(f"ffmpeg box draw failed{detail}")

        logger.info(_("Wrote video with box: {0}").format(out_path))
        return out_path

    @staticmethod
    def draw_background_box_on_video(
        video_path: str,
        x: int,
        y: int,
        w: int,
        h: int,
        output_path: str | None = None,
    ) -> str:
        """Write a new sibling file with a solid random-color fill painted over
        everything *outside* the rectangle (x, y, w, h) -- the video's "background"
        -- leaving the rectangle's interior unchanged, for the whole duration of
        the video.

        Uses four chained FFmpeg ``drawbox`` filters (top/bottom/left/right strips
        tiling the frame minus the kept rectangle) with libx264/AAC re-encode into
        MP4 (see :meth:`_reencoded_output_path` for why the container is fixed).
        Returns the output path on success.
        Raises RuntimeError if ffmpeg is missing, inputs are invalid, or ffmpeg fails.
        """
        if not is_video_file(video_path):
            raise RuntimeError("Not a video file")
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Invalid box dimensions: w={w} h={h}")
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")

        out_path = output_path or VideoOps.default_output_path_background_box(video_path)
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError as e:
                raise RuntimeError(f"Could not remove existing output file: {e}") from e

        color = VideoOps._random_box_color()
        # Tile the frame minus the kept (x, y, w, h) rectangle with four strips:
        # full-width top/bottom bands, plus left/right bands spanning just the
        # rectangle's row. `iw`/`ih` are FFmpeg's input-width/height expression vars.
        strips = (
            f"drawbox=x=0:y=0:w=iw:h={y}:color={color}:t=fill,"
            f"drawbox=x=0:y={y + h}:w=iw:h=ih-{y + h}:color={color}:t=fill,"
            f"drawbox=x=0:y={y}:w={x}:h={h}:color={color}:t=fill,"
            f"drawbox=x={x + w}:y={y}:w=iw-{x + w}:h={h}:color={color}:t=fill"
        )
        cmd = [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", video_path,
            "-vf", strips,
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac",
            out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired as e:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            raise RuntimeError("ffmpeg timed out while drawing background box on video") from e
        except OSError as e:
            raise RuntimeError(f"Failed to run ffmpeg: {e}") from e

        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            detail = f": {stderr}" if stderr else ""
            raise RuntimeError(f"ffmpeg background box draw failed{detail}")

        logger.info(_("Wrote video with background box: {0}").format(out_path))
        return out_path

    @staticmethod
    def copy_video_without_audio(
        video_path: str, output_path: str | None = None
    ) -> str:
        """
        Write a new file with audio streams removed (ffmpeg video stream copy, ``-an``).

        Does not modify *video_path*. Default output is a sibling like ``foo_noaudio.ext``
        (see :meth:`default_output_path_copy_without_audio`).

        Returns:
            Path to the written file on success.

        Raises:
            RuntimeError: If the file is not a video, ffmpeg is missing, or processing fails.
        """
        if not is_video_file(video_path):
            raise RuntimeError("Not a video file")
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")

        out_path = output_path or VideoOps.default_output_path_copy_without_audio(
            video_path
        )
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError as e:
                raise RuntimeError(f"Could not remove existing output file: {e}") from e

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            video_path,
            "-c:v",
            "copy",
            "-an",
            out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired as e:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            raise RuntimeError("ffmpeg timed out while stripping audio") from e
        except OSError as e:
            raise RuntimeError(f"Failed to run ffmpeg: {e}") from e

        if proc.returncode != 0:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            err = (proc.stderr or proc.stdout or "").strip()
            detail = f": {err}" if err else ""
            raise RuntimeError(f"ffmpeg failed{detail}")

        logger.info(_("Wrote video without audio: {0}").format(out_path))
        return out_path

    @staticmethod
    def extract_audio_only(
        video_path: str, output_path: str | None = None
    ) -> str:
        """
        Write a new file containing only the audio stream(s) (ffmpeg audio stream copy, ``-vn``).

        Does not modify *video_path*. Default output is a sibling like ``foo_audio.mka``
        (see :meth:`default_output_path_audio_only`).

        Returns:
            Path to the written file on success.

        Raises:
            RuntimeError: If the file is not a video, ffmpeg is missing, or processing fails.
        """
        if not is_video_file(video_path):
            raise RuntimeError("Not a video file")
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")

        out_path = output_path or VideoOps.default_output_path_audio_only(video_path)
        if os.path.exists(out_path):
            try:
                os.unlink(out_path)
            except OSError as e:
                raise RuntimeError(f"Could not remove existing output file: {e}") from e

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            video_path,
            "-vn",
            "-c:a",
            "copy",
            out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired as e:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            raise RuntimeError("ffmpeg timed out while extracting audio") from e
        except OSError as e:
            raise RuntimeError(f"Failed to run ffmpeg: {e}") from e

        if proc.returncode != 0:
            try:
                if os.path.isfile(out_path):
                    os.unlink(out_path)
            except OSError:
                pass
            err = (proc.stderr or proc.stdout or "").strip()
            detail = f": {err}" if err else ""
            raise RuntimeError(f"ffmpeg failed{detail}")

        logger.info(_("Wrote audio-only file: {0}").format(out_path))
        return out_path

    @staticmethod
    def copy_video_without_metadata(
        video_path: str,
        output_path: str | None = None,
    ) -> str:
        """
        Write a **new file** next to the source with container metadata stripped.

        Uses ffmpeg stream copy (no re-encode): ``-map_metadata -1`` removes global
        tags; ``-map_chapters -1`` drops chapters. Does not modify *video_path*.

        If *output_path* is omitted, uses :meth:`default_output_path_copy_without_metadata`.

        Returns:
            Path to the written file.

        Raises:
            RuntimeError: If validation fails, ffmpeg is missing, or ffmpeg errors.
        """
        if not is_video_file(video_path):
            raise RuntimeError("Not a video file")
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH")

        out = output_path or VideoOps.default_output_path_copy_without_metadata(
            video_path
        )
        out = os.path.abspath(out)
        if os.path.abspath(video_path) == out:
            raise RuntimeError("Output path must differ from the source file")
        if os.path.exists(out):
            raise RuntimeError(f"Output file already exists: {out}")

        out_dir = os.path.dirname(out)
        if out_dir and not os.path.isdir(out_dir):
            raise RuntimeError(f"Output directory does not exist: {out_dir}")

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            video_path,
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-c",
            "copy",
            out,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired:
            try:
                if os.path.isfile(out):
                    os.unlink(out)
            except OSError:
                pass
            raise RuntimeError("ffmpeg timed out while copying video") from None
        except OSError as e:
            raise RuntimeError(f"Failed to run ffmpeg: {e}") from e

        if proc.returncode != 0:
            try:
                if os.path.isfile(out):
                    os.unlink(out)
            except OSError:
                pass
            err = (proc.stderr or proc.stdout or "").strip()
            detail = f": {err}" if err else ""
            raise RuntimeError(f"ffmpeg failed{detail}")

        logger.info(_("Wrote video without metadata: {0} -> {1}").format(video_path, out))
        return out

    @staticmethod
    def _time_tag_ms(ms: int) -> str:
        """*ms* as a filename-safe ``MMmSSsFFF`` tag, e.g. ``01m23s456``."""
        total_s, msec = divmod(ms, 1000)
        total_m, s = divmod(total_s, 60)
        return f"{total_m:02d}m{s:02d}s{msec:03d}"

    @staticmethod
    def default_output_path_cut(video_path: str, side: "VideoCutSide", cut_ms: int) -> str:
        """
        ``dir/foo.ext`` → ``dir/foo_cut_before_01m23s456.ext`` (keep beginning)
        or ``dir/foo_cut_after_01m23s456.ext`` (keep end), collision-safe.
        """
        dirname = os.path.dirname(os.path.abspath(video_path)) or "."
        stem, ext = os.path.splitext(os.path.basename(video_path))
        tag = VideoOps._time_tag_ms(cut_ms)
        label = "before" if side == VideoCutSide.KEEP_BEGINNING else "after"
        base = os.path.join(dirname, f"{stem}_cut_{label}_{tag}")
        candidate = f"{base}{ext}"
        n = 1
        while os.path.exists(candidate):
            candidate = f"{base}_{n}{ext}"
            n += 1
        return candidate

    @staticmethod
    def cut_video_at_ms(
        video_path: str,
        cut_ms: int,
        side: "VideoCutSide",
        duration_ms: int,
        output_path: str | None = None,
    ) -> str:
        """
        Write a new sibling file trimmed at *cut_ms* milliseconds.

        *side* controls which segment is kept:

        - ``KEEP_BEGINNING`` — ``[0, cut_ms]`` via output-side ``-to`` (output from start).
        - ``KEEP_END`` — ``[cut_ms, duration_ms]`` via input-side ``-ss`` + ``-t`` duration.

        Stream copy (no re-encode); keyframe snapping applies.
        The source file is never modified.

        Returns:
            Path to the written output file.

        Raises:
            RuntimeError: Validation failure, missing ffmpeg, or ffmpeg error.
        """
        if not is_video_file(video_path):
            raise RuntimeError(_("Not a video file"))
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError(_("ffmpeg not found on PATH"))

        if cut_ms <= 0:
            raise RuntimeError(_("Cut position must be after the start of the video"))
        if cut_ms >= duration_ms:
            raise RuntimeError(_("Cut position must be before the end of the video"))

        out = output_path or VideoOps.default_output_path_cut(video_path, side, cut_ms)
        out = os.path.abspath(out)
        if os.path.abspath(video_path) == out:
            raise RuntimeError(_("Output path must differ from the source file"))
        if os.path.exists(out):
            raise RuntimeError(_("Output file already exists: {0}").format(out))

        t_sec = cut_ms / 1000.0

        # Map only video/audio, not the whole input: iPhone .MOV files carry
        # auxiliary timed-metadata tracks (HDR/exposure telemetry) that ffmpeg
        # can't stream-copy-trim — it degrades them into empty placeholder
        # tracks that keep their *original*, untrimmed duration. Per the
        # QuickTime/MP4 spec the container's overall duration is the max of
        # all track durations, so a leftover full-length metadata track makes
        # the whole file report the original duration even though picture and
        # sound correctly stop at the cut point (only noticeable on players,
        # e.g. macOS/AVFoundation, that trust that container-level duration).
        if side == VideoCutSide.KEEP_BEGINNING:
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", video_path,
                "-to", str(t_sec),
                "-map", "0:v", "-map", "0:a?", "-c", "copy",
                out,
            ]
        else:
            remain_sec = (duration_ms - cut_ms) / 1000.0
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-ss", str(t_sec), "-i", video_path,
                "-t", str(remain_sec),
                "-map", "0:v", "-map", "0:a?", "-c", "copy",
                out,
            ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired:
            try:
                if os.path.isfile(out):
                    os.unlink(out)
            except OSError:
                pass
            raise RuntimeError(_("ffmpeg timed out while cutting video")) from None
        except OSError as e:
            raise RuntimeError(_("Failed to run ffmpeg: {0}").format(e)) from e

        if proc.returncode != 0:
            try:
                if os.path.isfile(out):
                    os.unlink(out)
            except OSError:
                pass
            err = (proc.stderr or proc.stdout or "").strip()
            detail = f": {err}" if err else ""
            raise RuntimeError(f"ffmpeg failed{detail}")

        logger.info(_("Cut video ({0}) at {1} ms → {2}").format(side.value, cut_ms, out))
        return out

    @staticmethod
    def default_output_path_mute_audio(video_path: str, start_ms: int, end_ms: int) -> str:
        """
        ``dir/foo.ext`` → ``dir/foo_muted_00m20s500-00m21s500.ext``, collision-safe.
        """
        dirname = os.path.dirname(os.path.abspath(video_path)) or "."
        stem, ext = os.path.splitext(os.path.basename(video_path))
        tag = f"{VideoOps._time_tag_ms(start_ms)}-{VideoOps._time_tag_ms(end_ms)}"
        base = os.path.join(dirname, f"{stem}_muted_{tag}")
        candidate = f"{base}{ext}"
        n = 1
        while os.path.exists(candidate):
            candidate = f"{base}_{n}{ext}"
            n += 1
        return candidate

    @staticmethod
    def mute_audio_range_ms(
        video_path: str,
        start_ms: int,
        end_ms: int,
        output_path: str | None = None,
    ) -> str:
        """
        Write a new sibling file with the audio silenced between *start_ms* and *end_ms*.

        Video is stream-copied untouched; only the audio track is re-encoded (as AAC),
        since running it through a volume filter rules out ``-c:a copy``.
        The source file is never modified.

        Returns:
            Path to the written output file.

        Raises:
            RuntimeError: Validation failure, missing ffmpeg, or ffmpeg error.
        """
        if not is_video_file(video_path):
            raise RuntimeError(_("Not a video file"))
        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            raise RuntimeError(_("ffmpeg not found on PATH"))

        if start_ms < 0:
            raise RuntimeError(_("Mute range must start at or after the beginning of the video"))
        if end_ms <= start_ms:
            raise RuntimeError(_("Mute range end must be after its start"))

        out = output_path or VideoOps.default_output_path_mute_audio(video_path, start_ms, end_ms)
        out = os.path.abspath(out)
        if os.path.abspath(video_path) == out:
            raise RuntimeError(_("Output path must differ from the source file"))
        if os.path.exists(out):
            raise RuntimeError(_("Output file already exists: {0}").format(out))

        start_s = start_ms / 1000.0
        end_s = end_ms / 1000.0

        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", video_path,
            "-af", f"volume=enable='between(t,{start_s},{end_s})':volume=0",
            "-c:v", "copy", "-c:a", "aac",
            out,
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=3600, creationflags=NO_CONSOLE_WINDOW,
            )
        except subprocess.TimeoutExpired:
            try:
                if os.path.isfile(out):
                    os.unlink(out)
            except OSError:
                pass
            raise RuntimeError(_("ffmpeg timed out while muting audio")) from None
        except OSError as e:
            raise RuntimeError(_("Failed to run ffmpeg: {0}").format(e)) from e

        if proc.returncode != 0:
            try:
                if os.path.isfile(out):
                    os.unlink(out)
            except OSError:
                pass
            err = (proc.stderr or proc.stdout or "").strip()
            detail = f": {err}" if err else ""
            raise RuntimeError(f"ffmpeg failed{detail}")

        logger.info(_("Muted audio [{0}, {1}) ms in video → {2}").format(start_ms, end_ms, out))
        return out

    @staticmethod
    def find_ffprobe_executable() -> str | None:
        """Return ``ffprobe`` on PATH if present (pairs with ffmpeg installs)."""
        return shutil.which("ffprobe")

    @staticmethod
    def ffprobe_json(video_path: str) -> dict[str, Any]:
        """
        Run ffprobe and return parsed JSON (format + streams). For future details UI.

        Raises:
            RuntimeError: If ffprobe is missing, the path is invalid, or JSON parse fails.
        """
        if not video_path or not os.path.isfile(video_path):
            raise RuntimeError("Not a file")
        ffprobe = VideoOps.find_ffprobe_executable()
        if not ffprobe:
            raise RuntimeError("ffprobe not found on PATH")

        cmd = [
            ffprobe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            video_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
                timeout=120, creationflags=NO_CONSOLE_WINDOW,
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            raise RuntimeError(f"ffprobe failed: {e}") from e

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            detail = f": {err}" if err else ""
            raise RuntimeError(f"ffprobe failed{detail}")

        try:
            data = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Invalid ffprobe JSON: {e}") from e
        return data if isinstance(data, dict) else {}

    @staticmethod
    def probe_has_audio_stream(video_path: str) -> bool:
        """Return True if ffprobe reports at least one audio stream in *video_path*."""
        try:
            probe = VideoOps.ffprobe_json(video_path)
        except RuntimeError:
            return False
        return any(s.get("codec_type") == "audio" for s in probe.get("streams") or [])

    @staticmethod
    def merge_ffprobe_tag_dicts(probe: dict[str, Any]) -> dict[str, str]:
        """Lowercased keys from format tags + first video stream tags."""
        merged: dict[str, str] = {}
        fmt_tags = (probe.get("format") or {}).get("tags") or {}
        for k, v in fmt_tags.items():
            merged[str(k).lower()] = str(v)
        for s in probe.get("streams") or []:
            if s.get("codec_type") != "video":
                continue
            for k, v in (s.get("tags") or {}).items():
                lk = str(k).lower()
                if lk not in merged:
                    merged[lk] = str(v)
            break
        return merged

    @staticmethod
    def ffprobe_audio_info(
        probe: dict[str, Any],
    ) -> tuple[str, str, str, str, str, str, str]:
        """Extract display strings from an audio ffprobe result.

        Returns ``(codec, duration_str, bitrate_str, sample_rate_str,
        title, artist, album)``.  Any field may be an empty string when
        the information is absent.
        """
        codec = ""
        sample_rate_str = ""
        for s in probe.get("streams") or []:
            if s.get("codec_type") == "audio":
                codec = str(s.get("codec_name") or "")
                sr = s.get("sample_rate")
                if sr:
                    try:
                        sample_rate_str = f"{int(sr):,} Hz"
                    except (ValueError, TypeError):
                        pass
                break

        fmt = probe.get("format") or {}

        duration_str = ""
        raw_dur = fmt.get("duration")
        if raw_dur:
            try:
                total_secs = float(raw_dur)
                mins = int(total_secs // 60)
                secs = int(total_secs % 60)
                duration_str = f"{mins}:{secs:02d}"
            except (ValueError, TypeError):
                pass

        bitrate_str = ""
        raw_br = fmt.get("bit_rate")
        if raw_br:
            try:
                bitrate_str = f"{int(raw_br) // 1000} kbps"
            except (ValueError, TypeError):
                pass

        tags: dict[str, str] = {}
        for k, v in ((fmt.get("tags") or {}).items()):
            tags[str(k).lower()] = str(v)
        # Also pick up any audio-stream-level tags not present at format level
        for s in probe.get("streams") or []:
            if s.get("codec_type") == "audio":
                for k, v in (s.get("tags") or {}).items():
                    lk = str(k).lower()
                    if lk not in tags:
                        tags[lk] = str(v)
                break

        title = tags.get("title", "")
        artist = tags.get("artist", "") or tags.get("album_artist", "")
        album = tags.get("album", "")

        return codec, duration_str, bitrate_str, sample_rate_str, title, artist, album

    @staticmethod
    def ffprobe_video_mode_and_dims(probe: dict[str, Any]) -> tuple[str, str]:
        """Display strings for first video stream: label (translated) and ``WxH``."""
        vcodec = ""
        width = height = None
        for s in probe.get("streams") or []:
            if s.get("codec_type") == "video":
                vcodec = str(s.get("codec_name") or "")
                width = s.get("width")
                height = s.get("height")
                break
        mode = _("Video ({0})").format(vcodec) if vcodec else _("Video")
        dims = ""
        if width and height:
            dims = f"{int(width)}x{int(height)}"
        return mode, dims

    @staticmethod
    def ffprobe_prompt_fields_from_tags(
        probe: dict[str, Any],
    ) -> tuple[str, str, list[str], list[str], bool]:
        """
        Map container / stream tags to positive & negative prompt fields.

        Returns (positive, negative, models, loras, extraction_failed).
        """
        tags = VideoOps.merge_ffprobe_tag_dicts(probe)
        if not tags:
            return "", "", [], [], True

        positive = (
            tags.get("comment")
            or tags.get("description")
            or tags.get("title")
            or ""
        )
        negative = (
            tags.get("negative")
            or tags.get("negative prompt")
            or tags.get("com.apple.quicktime.description.negative")
            or ""
        )
        if not positive.strip():
            lines = [f"{k}: {v}" for k, v in sorted(tags.items())]
            positive = "\n".join(lines)
        return positive, negative, [], [], False

    @staticmethod
    def extract_attached_pic(media_path: str, cache_dir: str) -> str | None:
        """
        Extract the first ``attached_pic`` stream from *media_path* into *cache_dir*.

        Returns the path to the extracted JPEG, or ``None`` if there is no
        such stream, ffmpeg/ffprobe is unavailable, or extraction fails.
        Cached: a previously-extracted file for the same path is reused.
        """
        stem = os.path.splitext(os.path.basename(media_path))[0]
        out_path = os.path.join(cache_dir, f"{stem}_cover.jpg")
        if os.path.isfile(out_path):
            return out_path

        try:
            probe = VideoOps.ffprobe_json(media_path)
        except Exception:
            return None
        streams = probe.get("streams") or []
        has_attached_pic = any(
            s.get("codec_type") == "video"
            and (s.get("disposition") or {}).get("attached_pic", 0)
            for s in streams
        )
        if not has_attached_pic:
            return None

        ffmpeg = VideoOps.find_ffmpeg_executable()
        if not ffmpeg:
            return None

        try:
            os.makedirs(cache_dir, exist_ok=True)
        except OSError:
            return None

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            media_path,
            "-map",
            "0:v:0",
            "-vframes",
            "1",
            "-update",
            "1",
            out_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=60, creationflags=NO_CONSOLE_WINDOW,
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            logger.debug("ffmpeg attached_pic extraction failed for %s: %s", media_path, e)
            return None

        if proc.returncode != 0 or not os.path.isfile(out_path):
            return None
        return out_path


# Caches probe_has_video_stream() results keyed by (path, mtime) so repeated
# calls during a single playback session don't re-run ffprobe.
_has_video_stream_cache: dict[tuple[str, float], bool] = {}


def probe_has_video_stream(path: str) -> bool:
    """
    Return True if *path* contains at least one real (non-cover-art) video stream.

    A stream with ``disposition.attached_pic == 1`` (e.g. an embedded MP3/FLAC
    cover) is a still image, not a video, and is excluded. Checks via ffprobe
    first; falls back to PyAV then OpenCV (existing logic) when ffprobe is
    unavailable or fails. Falls back to True when nothing is available, so
    the stream is treated as video when it can't be checked.
    """
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    cache_key = (path, mtime)
    cached = _has_video_stream_cache.get(cache_key)
    if cached is not None:
        return cached

    result = _probe_has_video_stream_uncached(path)
    _has_video_stream_cache[cache_key] = result
    return result


def _probe_has_video_stream_uncached(path: str) -> bool:
    try:
        probe = VideoOps.ffprobe_json(path)
        streams = probe.get("streams") or []
        if streams:  # ffprobe succeeded — trust it
            real_video = [
                s for s in streams
                if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic", 0)
            ]
            return bool(real_video)
    except Exception:
        pass

    try:
        import av as _av

        container = _av.open(path, metadata_errors="ignore")
        try:
            return bool(container.streams.video)
        finally:
            container.close()
    except Exception:
        pass
    try:
        import cv2 as _cv2

        cap = _cv2.VideoCapture(path)
        try:
            return cap.isOpened() and cap.get(_cv2.CAP_PROP_FRAME_HEIGHT) > 0
        finally:
            cap.release()
    except Exception:
        pass
    return True
