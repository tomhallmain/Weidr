"""
Shared helpers for classifying video (and related) media paths.

Centralizes extension checks, container sniffing, and a few shared media helpers.
"""

from __future__ import annotations

import functools
import os
import re
import threading
from typing import TYPE_CHECKING

from Weidr.utils.audio_media import (
    has_real_video_stream,
    is_ambiguous_audio_video_extension,
    is_audio_for_display,
    is_audio_path_by_extension,
)
from Weidr.utils.config import config
from Weidr.utils.constants import MediaType
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

if TYPE_CHECKING:
    from PIL import Image as PILImage

logger = get_logger("media_utils")

# Held while Pillow's process-wide LOAD_TRUNCATED_IMAGES is switched on.
_truncated_loading_lock = threading.Lock()

# Used when ``config.video_types`` is missing or empty (matches media_frame fallback).
DEFAULT_VIDEO_EXTENSIONS = (
    ".mp4", ".mkv", ".avi", ".wmv", ".mov", ".flv",
    ".webm", ".m4v", ".ogv", ".mpeg", ".mpg",
)

# Matroska/WebM containers where VLC stop() may hang without a Cues index.
MATROSKA_EXTENSIONS = frozenset({".webm", ".mkv", ".mka", ".mks"})

EPUB_EXTENSION = ".epub"

# Extensions that may use QMovie when Qt reports animation (see MediaFrame).
ANIMATED_IMAGE_SUFFIXES = (
    ".gif", ".webp", ".apng", ".jpg", ".jpeg", ".jpe", ".jfif",
)


def get_video_extensions() -> tuple[str, ...]:
    """Configured video extensions, lowercased. Missing attribute uses :data:`DEFAULT_VIDEO_EXTENSIONS`; an empty list stays empty."""
    vt = getattr(config, "video_types", None)
    if vt is None:
        return DEFAULT_VIDEO_EXTENSIONS
    return tuple(str(e).lower() for e in vt)


def is_video_path_by_extension(path: str) -> bool:
    """
    True if *path*'s suffix matches a configured video extension.

    Does not require the path to exist or ``enable_videos`` to be set — use for
    routing/display logic (e.g. media frame, frame cache when combined with
    ``enable_videos``) — except for an ambiguous audio/video extension (e.g.
    ``.m4a``), which is probed via :func:`~Weidr.utils.audio_media.has_real_video_stream`
    and requires the file to exist.
    """
    if not path:
        return False
    if is_ambiguous_audio_video_extension(path):
        return has_real_video_stream(path)
    if is_audio_path_by_extension(path):
        return False
    path_lower = path.lower()
    return any(path_lower.endswith(ext) for ext in get_video_extensions())


def is_video_container_signature(path: str) -> bool:
    """
    Detect common video containers from file signatures, regardless of extension.

    Useful for mislabeled files (e.g. MP4 payload with a wrong suffix).
    """
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(64)
    except OSError:
        return False
    if len(head) < 12:
        return False

    # ISO BMFF / MP4 family: [size:4][ftyp:4][major_brand:4]
    if head[4:8] == b"ftyp":
        major_brand = head[8:12].lower()
        image_brands = {
            b"heic", b"heix", b"hevc", b"hevx",
            b"mif1", b"msf1",
            b"avif", b"avis",
        }
        if major_brand in image_brands:
            return False

        compatible = head[12:64].lower()
        video_markers = (
            b"isom", b"iso2", b"avc1", b"hvc1", b"hev1",
            b"mp41", b"mp42", b"m4v ", b"3gp", b"qt  ",
        )
        return major_brand in video_markers or any(m in compatible for m in video_markers)

    # WebM / Matroska (EBML)
    if head.startswith(b"\x1A\x45\xDF\xA3"):
        return True

    # Ogg container
    if head.startswith(b"OggS"):
        return True

    return False


def is_video_for_display(path: str) -> bool:
    """Extension match or container signature (media frame / VLC routing)."""
    if is_audio_path_by_extension(path):
        return False
    return is_video_path_by_extension(path) or is_video_container_signature(path)


def get_media_type_for_path(path: str) -> MediaType:
    """
    Classify *path* by suffix and config flags (videos, GIF, PDF, ePub, SVG, HTML).

    Returns :data:`~Weidr.utils.constants.MediaType.UNCONFIGURED` when *path* is missing or
    not a string, when a video extension is present but videos are disabled, or when
    the suffix matches GIF/PDF/ePub/SVG/HTML but that category is disabled in config.

    Otherwise returns a concrete type; generic raster/unknown extensions map to ``IMAGE``.
    """
    if not path or not isinstance(path, str):
        return MediaType.UNCONFIGURED

    lower = path.lower()

    if is_audio_path_by_extension(path):
        if getattr(config, "enable_audio", False):
            return MediaType.AUDIO
        return MediaType.UNCONFIGURED

    if is_video_path_by_extension(path):
        if config.enable_videos:
            return MediaType.VIDEO
        return MediaType.UNCONFIGURED

    if lower.endswith(".gif"):
        if config.enable_gifs:
            return MediaType.GIF
        return MediaType.UNCONFIGURED

    if lower.endswith(".pdf"):
        if config.enable_pdfs:
            return MediaType.PDF
        return MediaType.UNCONFIGURED

    if lower.endswith(EPUB_EXTENSION):
        if getattr(config, "enable_epubs", False):
            return MediaType.EPUB
        return MediaType.UNCONFIGURED

    if lower.endswith(".svg"):
        if config.enable_svgs:
            return MediaType.SVG
        return MediaType.UNCONFIGURED

    if lower.endswith(".html") or lower.endswith(".htm"):
        if config.enable_html:
            return MediaType.HTML
        return MediaType.UNCONFIGURED

    # TODO: unlike every branch above, this fallback never checks
    # config.enable_images, so raster images still resolve to MediaType.IMAGE
    # (instead of UNCONFIGURED) even after Image is disabled in the type
    # configuration window. Affects classifier pipeline/action gating,
    # context menu building, and media details for the IMAGE type.
    return MediaType.IMAGE


def is_video_file(path: str) -> bool:
    """
    True when *path* is an existing file, videos are enabled, and the suffix is a
    configured video type — suitable for file operations (e.g. strip audio).
    """
    if not path or not os.path.isfile(path):
        return False
    if not config.enable_videos:
        return False
    if is_ambiguous_audio_video_extension(path):
        return has_real_video_stream(path)
    if is_audio_path_by_extension(path):
        return False
    ext = os.path.splitext(path)[1].lower()
    return ext in set(get_video_extensions())


@functools.lru_cache(maxsize=128)
def _pdf_page_count_cached(path: str, mtime_ns: int) -> int:
    try:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]
    except ImportError:
        return 0
    from Weidr.image.frame_cache import FrameCache
    try:
        with FrameCache.pdfium_lock:
            pdf = pdfium.PdfDocument(path)
            try:
                return max(0, len(pdf))
            finally:
                close = getattr(pdf, "close", None)
                if callable(close):
                    close()
    except Exception:
        return 0


def is_epub_path(path: str) -> bool:
    """True if *path* has an ePub suffix (config flags not checked)."""
    return bool(path) and path.lower().endswith(EPUB_EXTENSION)


def is_paged_document_path(path: str) -> bool:
    """True for a PDF or ePub path whose type is enabled in config.

    Both go through the same page-based flows (page viewer, page sampling,
    page dwell); an ePub is paged through a PDF rendered from it, see
    :func:`get_paged_document_pdf`.
    """
    if not path:
        return False
    lower = path.lower()
    if lower.endswith(".pdf"):
        return bool(config.enable_pdfs)
    if lower.endswith(EPUB_EXTENSION):
        return bool(getattr(config, "enable_epubs", False))
    return False


def get_paged_document_pdf(path: str, build: bool = True) -> str | None:
    """The PDF to read pages of *path* from: *path* itself for a PDF, the derived
    PDF for an ePub.

    Building an ePub's PDF renders the whole book and can take a while; with
    ``build=False`` an ePub whose PDF isn't built yet gives None. Raises
    :class:`~Weidr.image.epub_document.EpubError` when the ePub can't be paged (DRM,
    broken archive, render failure).
    """
    if not is_epub_path(path):
        return path
    from Weidr.image.frame_cache import FrameCache
    if build:
        return FrameCache.get_epub_pdf(path)
    return FrameCache.get_cached_epub_pdf(path)


def get_pdf_page_count(path: str, build: bool = True) -> int:
    """Page count for a PDF or ePub, or 0 if missing/unreadable (callers gate on
    config flags). ``build=False`` gives 0 for an ePub whose PDF isn't built yet."""
    if not path or not (path.lower().endswith(".pdf") or is_epub_path(path)):
        return 0
    if not os.path.isfile(path):
        return 0
    try:
        path = get_paged_document_pdf(path, build=build)
    except Exception:
        return 0
    if not path or not os.path.isfile(path):
        return 0
    try:
        mtime_ns = int(os.stat(path).st_mtime_ns)
    except OSError:
        return 0
    return _pdf_page_count_cached(os.path.normcase(os.path.abspath(path)), mtime_ns)


def is_animated_image_candidate(path: str) -> bool:
    """True for paths that may carry animation frames (GIF/WebP/APNG, etc.)."""
    if not path:
        return False
    return path.lower().endswith(ANIMATED_IMAGE_SUFFIXES)


def scale_dims(
    dims: tuple[int, int],
    max_dims: tuple[int, int],
    maximize: bool = False,
) -> tuple[int, int]:
    """Return (width, height) to fit *dims* inside *max_dims*. If *maximize*, fill when smaller.

    Only the smaller of the two axis ratios keeps the result inside the box:
    growing to meet one side alone overflows the other whenever the source
    aspect ratio is more extreme than the box's. Degenerate input (a zero or
    negative dimension) yields the box rather than dividing by zero, and each
    returned dimension is at least 1 so an extreme ratio cannot collapse a
    side to nothing.
    """
    x, y = int(dims[0]), int(dims[1])
    max_x, max_y = max(1, int(max_dims[0])), max(1, int(max_dims[1]))
    if x <= 0 or y <= 0:
        return (max_x, max_y)
    scale = min(max_x / x, max_y / y)
    if scale >= 1 and not maximize:
        return (x, y)
    return (max(1, int(x * scale)), max(1, int(y * scale)))


def large_image_dim_threshold() -> int:
    return max(1, int(getattr(config, "large_image_dim_threshold_px", 5000)))


def large_preview_overscan() -> float:
    return max(1.0, float(getattr(config, "large_image_preview_overscan", 1.5)))


def large_preview_max_dim() -> int:
    return max(512, int(getattr(config, "large_image_preview_max_dim", 4096)))


def large_hq_downscale_enabled() -> bool:
    return bool(getattr(config, "large_image_enable_hq_idle_downscale", True))


def large_hq_downscale_ratio_threshold() -> float:
    return max(1.1, float(getattr(config, "large_image_hq_downscale_ratio_threshold", 1.8)))


def large_image_full_res_promotion_enabled() -> bool:
    return bool(getattr(config, "large_image_enable_full_res_promotion", True))


def large_image_promotion_min_free_ram_gb() -> float:
    return max(0.0, float(getattr(config, "large_image_promotion_min_free_ram_gb", 1.0)))


def large_image_promotion_max_estimated_mb() -> int:
    return max(64, int(getattr(config, "large_image_promotion_max_estimated_mb", 512)))


def large_image_promotion_available_ram_fraction() -> float:
    value = float(getattr(config, "large_image_promotion_available_ram_fraction", 0.25))
    return min(max(value, 0.05), 0.9)


def is_large_image_dims(dims: tuple[int, int]) -> bool:
    w, h = dims
    if w <= 0 or h <= 0:
        return False
    threshold = large_image_dim_threshold()
    return w > threshold or h > threshold


def get_image_dimensions(path: str) -> tuple[int, int] | None:
    """Return (width, height) for a PIL-readable image, or None if the file
    cannot be opened as an image (video, audio, missing, corrupt, etc.)."""
    try:
        from PIL import Image
        with Image.open(path) as img:
            return img.size
    except Exception:
        return None


def load_tolerating_truncation(path: str) -> tuple[PILImage.Image, bool]:
    """Load *path* fully decoded, in its own mode; return ``(image, was_truncated)``.

    A file missing bytes at its end is decoded as far as its data goes, as
    image viewers do. Any other failure raises. For analysis only: saving
    the image would turn the missing part into image content.
    """
    from PIL import Image, ImageFile

    def _load():
        img = Image.open(path)
        try:
            img.load()
        except BaseException:
            img.close()
            raise
        return img

    try:
        return _load(), False
    except OSError as e:
        if "truncated" not in str(e).lower():
            raise
    with _truncated_loading_lock:
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            img = _load()
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous
    logger.warning(_("Image {0} is truncated; using the part that could be decoded").format(path))
    return img, True


def open_tolerating_truncation(path: str) -> PILImage.Image:
    """The image of :func:`load_tolerating_truncation`, for use in a ``with`` statement."""
    return load_tolerating_truncation(path)[0]


def is_unreadable_image(path: str) -> bool:
    """True when *path* is an image file of which not even a part can be decoded.

    A file that cannot be accessed, or that exceeds Pillow's pixel limit, may
    still have content and doesn't count.
    """
    if get_media_type_for_path(path) != MediaType.IMAGE:
        return False
    from Weidr.image.frame_cache import FrameCache
    try:
        # Formats Pillow cannot read are rendered to an image it can.
        with open_tolerating_truncation(FrameCache.get_image_path(path)):
            return False
    except OSError as e:
        # File system errors carry an errno, Pillow's decoding errors don't.
        return e.errno is None
    except SyntaxError:
        # Raised by Pillow for a broken PNG.
        return True
    except Exception:
        return False


def is_classifier_dynamic_media_path(path: str) -> bool:
    """True when *path* is an existing video, GIF, PDF or ePub file with that type enabled in config."""
    if not path or not os.path.isfile(path):
        return False
    lower = path.lower()
    if config.enable_videos and is_video_path_by_extension(path):
        return True
    if config.enable_gifs and lower.endswith(".gif"):
        return True
    return is_paged_document_path(path)


# ---------------------------------------------------------------------------
# ClassifierActionType.ROTATE resolution
#
# Always writes a new "_rot"-suffixed sibling; the source is never overwritten.
#   - Images: lossless rot90 (image_ops.py).
#   - GIF/video (dynamic media, real source path): GIF frame-by-frame via PIL
#     (duration/loop kept); video via ffmpeg transpose, re-encoded to H.264.
#   - PDF/ePub/SVG/HTML: a rendered raster stand-in is rotated. PDF/ePub render
#     their first page (ePub: cover) on demand. SVG/HTML arrive already
#     substituted by a FrameCache temp render; resolve_rendered_frame_source()
#     recovers the true source. That substitution also affects MOVE/DELETE for
#     these two types (a separate, unfixed issue).
#   - Audio/unmatched: skipped with a notification.
# For every type, an angle of 0 is a no-op notify and an unparseable angle
# (classifier label or action_modifier) is skipped.
# ---------------------------------------------------------------------------


def is_frame_cache_path(image_path: str) -> bool:
    """True when *image_path* lives inside FrameCache's temp directory -- i.e. it's
    a rendered raster stand-in for an SVG/HTML source (see
    :func:`resolve_rendered_frame_source`), not a genuine standalone file.

    Lazily imports FrameCache (image/frame_cache.py imports from this module at
    top level, so the reverse import has to happen inside the function)."""
    from Weidr.image.frame_cache import FrameCache
    try:
        cache_dir = os.path.realpath(FrameCache.temporary_directory.name)
        target = os.path.realpath(image_path)
    except Exception:
        return False
    return target == cache_dir or target.startswith(cache_dir + os.sep)


def resolve_rendered_frame_source(image_path: str) -> tuple[str | None, str | None]:
    """For SVG/HTML/PDF/ePub -- which can't be rotated (or otherwise raster-edited)
    in their own format -- resolve ``(true_source_path, rendered_frame_path)``.

    PDF and ePub reach classifier action dispatch with their own real path (both
    are "dynamic" media, see :func:`is_classifier_dynamic_media_path`), so the frame
    is fetched on demand via FrameCache. SVG/HTML are not "dynamic": by the time
    a match reaches action dispatch, the path has already been substituted with
    a FrameCache-extracted temp render (see ClassifierAction.run_on_media_path's
    exception fallback), so true_source_path has to be recovered by reverse
    lookup in FrameCache.cache.

    Returns ``(None, None)`` if the source can't be determined.
    """
    from Weidr.image.frame_cache import FrameCache

    lower = image_path.lower()
    if lower.endswith((".pdf", EPUB_EXTENSION, ".svg", ".html", ".htm")):
        try:
            frame_path = FrameCache.get_image_path(image_path)
        except Exception as e:
            logger.error(_("Error rendering frame for {0}: {1}").format(image_path, e))
            return None, None
        if frame_path == image_path:
            return None, None
        return image_path, frame_path
    if is_frame_cache_path(image_path):
        true_source_path = next(
            (src for src, frame in FrameCache.cache.items() if frame == image_path),
            None,
        )
        if true_source_path is None:
            return None, None
        return true_source_path, image_path
    return None, None


def parse_rotation_label(label: str) -> int | None:
    """Parse a leading integer out of a rotation label (e.g. "90_cw", "180") into degrees.

    Assumes clockwise rotation, matching the orientation-detection suggested
    model's category naming ("0"/"90_cw"/"180"/"270_cw"). Returns None if the
    label doesn't start with a multiple of 90.
    """
    match = re.match(r"^(\d+)", label.strip())
    if not match:
        return None
    degrees = int(match.group(1))
    if degrees % 90 != 0:
        return None
    return degrees % 360


def rotated_sibling_output_path(true_source_path: str, frame_path: str) -> str:
    """Collision-safe output path for a rotated SVG/HTML/PDF/ePub render: same
    directory and stem as the real source, but the rendered frame's own raster
    extension (e.g. .png for SVG, .jpg for PDF/ePub/HTML), with a "_rot" suffix --
    never the source's own (non-raster) extension."""
    from Weidr.utils.utils import Utils

    raster_ext = os.path.splitext(frame_path)[1]
    raster_target = os.path.splitext(true_source_path)[0] + raster_ext
    return Utils.unique_sibling_path(raster_target, "_rot")
