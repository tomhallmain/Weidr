"""
Text recognition results, shared by the pipeline condition and "Run OCR".

recognize() is the one way to Surya: it runs one image at a time, because
Surya's predictors are module singletons whose thread safety is not
established, and keeps the results in memory until the file changes.
Recognized text can be sensitive, so nothing is written to disk.
"""

from __future__ import annotations

import importlib.util
import threading
from collections import OrderedDict
from typing import Optional

from lib.file_invalidation_cache import FileMtimeInvalidationCache
from Weidr.utils.translations import _

MAX_CACHED_RESULTS = 5000

_run_lock = threading.Lock()
_cache_lock = threading.Lock()
# (file, frame id) -> result; the frame id is "" for a file recognized as it is.
_cache: "OrderedDict[tuple[str, str], FileMtimeInvalidationCache]" = OrderedDict()


def clear_ocr_results() -> None:
    with _cache_lock:
        _cache.clear()


def surya_is_installed() -> bool:
    """Whether a surya package can be found. Cheap: it is not imported, so
    this doesn't tell whether its version is usable."""
    try:
        return importlib.util.find_spec("surya") is not None
    except (ImportError, ValueError):
        return False


def ocr_unavailable_reason() -> Optional[str]:
    """Why text recognition can't run, for display, or None if it can.
    Imports surya (and PyTorch) on the first call."""
    from Weidr.image.image_ops import ImageOps
    if ImageOps.is_surya_ocr_available():
        return None
    if surya_is_installed():
        return _("the installed Surya OCR version is not supported (see requirements-optional.txt)")
    return _("Surya OCR is not installed")


def _cache_key(image_path: str) -> tuple[str, str]:
    """A rendered frame or page is keyed by its source file and frame id: it
    can be rendered again under the same name while the source is unchanged."""
    from Weidr.image.frame_cache import FrameCache
    return FrameCache.source_and_frame_id(image_path) or (image_path, "")


def _cached(key: tuple[str, str]):
    with _cache_lock:
        entry = _cache.get(key)
        if entry is None:
            return None
        valid, result = entry.try_get((key[0],))
        if not valid:
            del _cache[key]
            return None
        _cache.move_to_end(key)
        return result


def recognize(image_path: str):
    """The SuryaOCRResult for *image_path*, from memory if the file is
    unchanged. Blocks while another image is being recognized."""
    key = _cache_key(image_path)
    result = _cached(key)
    if result is not None:
        return result
    with _run_lock:
        # Another thread may have recognized the file while this one waited.
        result = _cached(key)
        if result is not None:
            return result
        from extensions.surya_ocr_client import run_ocr
        result = run_ocr(image_path)
    entry = FileMtimeInvalidationCache()
    try:
        entry.set((key[0],), result, "")
    except OSError:
        return result  # the file is gone; nothing to check the entry against
    with _cache_lock:
        _cache[key] = entry
        while len(_cache) > MAX_CACHED_RESULTS:
            _cache.popitem(last=False)
    return result
