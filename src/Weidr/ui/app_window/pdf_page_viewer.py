"""
PdfPageViewer — manages PDF and ePub page-by-page navigation within a MediaFrameQt.

All page rendering logic and page state live here; MediaFrameQt only calls
``show(path)`` on new files, ``navigate(delta)`` for Up/Down and
``go_to_page(index)`` for a direct jump.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import QLabel

from Weidr.files import document_positions
from Weidr.ui.app_style import AppStyle
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.media_utils import get_pdf_page_count, is_epub_path
from Weidr.utils.translations import _

if TYPE_CHECKING:
    from Weidr.ui.app_window.media_frame import MediaFrameQt

logger = get_logger("pdf_page_viewer")

_LABEL_STYLE = (
    f"background: rgba(0,0,0,160); color: {AppStyle.FG_COLOR}; "
    "border-radius: 4px; padding: 4px 10px; font-size: 11pt;"
)


class _EpubBuildWorker(QThread):
    """Builds one ePub's derived PDF (FrameCache.get_epub_pdf) off the UI thread."""

    finished_build = Signal(str)

    def __init__(self, epub_path: str, parent=None):
        super().__init__(parent)
        self._epub_path = epub_path

    def run(self) -> None:
        from Weidr.image.frame_cache import FrameCache
        try:
            FrameCache.get_epub_pdf(self._epub_path)
        except Exception as exc:
            logger.warning(_("ePub build failed path={0}: {1}").format(self._epub_path, exc))
        self.finished_build.emit(self._epub_path)


class PdfPageViewer:
    """Controller that renders PDF and ePub pages into a MediaFrameQt on demand.

    Page JPEGs are written to FrameCache's temp directory and reused on
    revisits; the PDF document itself is not kept open between renders.

    An ePub is paged through a PDF rendered from the whole book. Until that
    build lands, the cover is shown, the label has no page total, and Up/Down
    presses are queued and applied once it finishes.

    A document opens at the page it was last left on. Only page turns made by
    the user are stored, so opening a document leaves its stored page as it is.
    """

    def __init__(self, media_frame: MediaFrameQt) -> None:
        self._frame = media_frame
        self._path: str | None = None
        self._page_index: int = 0
        self._total_pages: int = 0
        self._current_jpeg: str | None = None
        self._building_path: str | None = None
        self._queued_delta: int = 0
        # Running workers are kept referenced until they finish; a QThread
        # destroyed while running aborts the process.
        self._workers: set[_EpubBuildWorker] = set()

        self._label = QLabel(media_frame)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet(_LABEL_STYLE)
        self._label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._label.hide()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        return self._total_pages > 0

    @property
    def is_building(self) -> bool:
        return self._building_path is not None

    @property
    def page_count(self) -> int:
        """Pages of the displayed document, 0 when inactive or still building."""
        return self._total_pages

    def show(self, path: str) -> None:
        """Open *path* at its last viewed page, or at the first one."""
        self._path = path
        self._page_index = 0
        self._building_path = None
        self._queued_delta = 0
        if is_epub_path(path) and self._start_epub_build(path):
            return
        start = self._start_page(path)
        if not self._render(start) and start > 0:
            self._render(0)

    def navigate(self, delta: int) -> None:
        """Advance by *delta* pages (+1 forward, -1 back). No-op when inactive."""
        if self.is_building:
            self._queued_delta += 1 if delta > 0 else -1
            return
        if not self.is_active:
            return
        target = (min(self._page_index + 1, self._total_pages - 1) if delta > 0
                  else max(self._page_index - 1, 0))
        self._turn_to(target)

    def go_to_page(self, page_index: int) -> bool:
        """Jump to the 0-based *page_index*. False when inactive, out of range
        or the page can't be rendered."""
        if self.is_building or not 0 <= page_index < self._total_pages:
            return False
        return self._turn_to(page_index)

    def current_jpeg_path(self) -> str | None:
        """Return the JPEG path of the currently displayed page, or None if inactive."""
        return self._current_jpeg if self.is_active else None

    def deactivate(self) -> None:
        """Hide the page label and mark as inactive. A pending ePub build's result is discarded."""
        self._total_pages = 0
        self._current_jpeg = None
        self._building_path = None
        self._queued_delta = 0
        self._label.hide()

    def reposition_label(self) -> None:
        """Re-place the page label after the parent widget is resized."""
        if self._label.isVisible():
            self._place_label()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _start_page(path: str) -> int:
        """The stored page of *path*, clamped to its current page count."""
        stored = document_positions.get_page(path)
        if stored == 0:
            return 0
        return max(0, min(stored, get_pdf_page_count(path, build=False) - 1))

    def _turn_to(self, page_index: int) -> bool:
        """Render the page the user asked for and store it as the last viewed one."""
        if not self._render(page_index):
            return False
        # A failed ePub build leaves one page, the cover; storing that would
        # drop the page reached when the book could be rendered.
        if self._total_pages > 1:
            document_positions.set_page(self._path, page_index)
        return True

    def _start_epub_build(self, path: str) -> bool:
        """Show the cover and build the ePub's PDF in the background.

        Returns False when there is nothing to wait for (already built, or known
        to be unpageable) and the caller should render the page directly.
        """
        from Weidr.image.frame_cache import FrameCache
        if FrameCache.get_cached_epub_pdf(path) or FrameCache.is_epub_unpageable(path):
            return False
        cover = FrameCache.get_epub_cover_path(path)
        if FrameCache.is_epub_unpageable(path):
            return False
        self._building_path = path
        if cover:
            self._frame._show_image_in_view(cover)
        else:
            self._frame._show_placeholder(_("Rendering ePub…"))
        self._label.setText(_("Page {0} / …").format(1))
        self._label.adjustSize()
        self._place_label()
        self._label.show()
        self._label.raise_()

        worker = _EpubBuildWorker(path, parent=self._frame)
        worker.finished_build.connect(self._on_epub_build_finished)
        worker.finished.connect(lambda w=worker: self._release_worker(w))
        self._workers.add(worker)
        worker.start()
        return True

    def _release_worker(self, worker: _EpubBuildWorker) -> None:
        self._workers.discard(worker)
        worker.deleteLater()

    def _on_epub_build_finished(self, path: str) -> None:
        if path != self._building_path or path != self._path:
            return  # the user moved on; the build stays cached for a revisit
        from Weidr.image.frame_cache import FrameCache
        self._building_path = None
        queued = self._queued_delta
        self._queued_delta = 0
        self._label.hide()
        stats = FrameCache.media_stats_cache.get(path)
        total = (stats.total_items or 1) if stats else 1
        target = max(0, min(document_positions.get_page(path) + queued, total - 1))
        if queued:
            self._turn_to(target)
        else:
            self._render(target)

    def _render(self, page_index: int) -> bool:
        """Display *page_index*. False, with the display unchanged, on failure."""
        from Weidr.image.frame_cache import FrameCache
        try:
            jpeg_path = FrameCache.get_pdf_page(self._path, page_index)
        except Exception as exc:
            logger.warning(
                _("PDF page render failed path={0} page={1}: {2}").format(self._path, page_index, exc)
            )
            return False
        stats = FrameCache.media_stats_cache.get(self._path)
        self._total_pages = (stats.total_items or 0) if stats else 0
        self._page_index = page_index
        self._current_jpeg = jpeg_path
        self._frame._show_image_in_view(jpeg_path)
        self._update_label()
        return True

    def _update_label(self) -> None:
        if self._total_pages < 2:
            self._label.hide()
            return
        self._label.setText(
            _("Page {0} / {1}").format(self._page_index + 1, self._total_pages)
        )
        self._label.adjustSize()
        self._place_label()
        self._label.show()
        self._label.raise_()

    def _place_label(self) -> None:
        hint = self._label.sizeHint()
        x = max(0, (self._frame.width() - hint.width()) // 2)
        y = max(0, self._frame.height() - hint.height() - 14)
        self._label.setGeometry(x, y, hint.width(), hint.height())
