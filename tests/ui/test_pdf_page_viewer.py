"""
Tests for PdfPageViewer and the MediaFrame / AppWindow PDF integration.

Covers:
- PdfPageViewer.navigate(): forward, backward, clamping at boundaries
- PdfPageViewer.deactivate(): resets state and hides label
- PdfPageViewer.current_jpeg_path(): tracks the displayed page JPEG
- PdfPageViewer.go_to_page() and the page a document reopens at
- MediaFrame.show_media PDF dispatch (with pypdfium2 mocked)
- MediaFrame.pdf_navigate / pdf_current_page_path delegation
- _copy_cached_media_to_clipboard: prefers current page over page-0 cache
- interactive_crop: routes PDF through current page JPEG
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication

from Weidr.files import document_positions
from Weidr.image.frame_cache import FrameCache
from Weidr.ui.app_window.pdf_page_viewer import PdfPageViewer, _EpubBuildWorker
from Weidr.utils.constants import MediaType
from Weidr.utils.translations import _


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_viewer(media_frame):
    """Return a PdfPageViewer wired to *media_frame* with _show_image_in_view stubbed."""
    media_frame._show_image_in_view = MagicMock()
    viewer = PdfPageViewer(media_frame)
    return viewer


@contextmanager
def _mock_frame_cache(path: str, jpeg: str, total_pages: int):
    """Patch FrameCache at the source so _render() sees mocked get_pdf_page + stats."""
    stats = MagicMock()
    stats.total_items = total_pages
    with patch.object(FrameCache, "get_pdf_page", return_value=jpeg), \
         patch.object(FrameCache, "media_stats_cache", {path: stats}):
        yield


def _activate_viewer(viewer, path="fake.pdf", total_pages=5):
    """Simulate a successful render of page 0 so the viewer is 'active'."""
    jpeg = f"/tmp/{path}_page_0.jpg"
    with _mock_frame_cache(path, jpeg, total_pages):
        viewer.show(path)
    return jpeg


# ---------------------------------------------------------------------------
# PdfPageViewer unit tests
# ---------------------------------------------------------------------------

class TestPdfPageViewerState:
    def test_initially_inactive(self, media_frame):
        viewer = _make_viewer(media_frame)
        assert not viewer.is_active

    def test_active_after_successful_show(self, media_frame):
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer)
        assert viewer.is_active

    def test_current_jpeg_path_none_when_inactive(self, media_frame):
        viewer = _make_viewer(media_frame)
        assert viewer.current_jpeg_path() is None

    def test_current_jpeg_path_set_after_show(self, media_frame):
        viewer = _make_viewer(media_frame)
        jpeg = _activate_viewer(viewer, path="doc.pdf")
        assert viewer.current_jpeg_path() == jpeg

    def test_deactivate_clears_state(self, media_frame):
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer)
        viewer.deactivate()
        assert not viewer.is_active
        assert viewer.current_jpeg_path() is None

    def test_deactivate_hides_label(self, media_frame):
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, total_pages=3)
        viewer.deactivate()
        assert not viewer._label.isVisible()


class TestPdfPageViewerNavigation:
    def test_navigate_forward_increments_page(self, media_frame):
        path = "fake.pdf"
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, path=path, total_pages=5)

        with _mock_frame_cache(path, "/tmp/page_1.jpg", 5):
            viewer.navigate(1)

        assert viewer._page_index == 1

    def test_navigate_backward_decrements_page(self, media_frame):
        path = "fake.pdf"
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, path=path, total_pages=5)

        for page in [1, 2]:
            with _mock_frame_cache(path, f"/tmp/page_{page}.jpg", 5):
                viewer.navigate(1)

        with _mock_frame_cache(path, "/tmp/page_1.jpg", 5):
            viewer.navigate(-1)

        assert viewer._page_index == 1

    def test_navigate_forward_clamped_at_last_page(self, media_frame):
        path = "fake.pdf"
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, path=path, total_pages=2)

        with _mock_frame_cache(path, "/tmp/page_1.jpg", 2):
            viewer.navigate(1)
        assert viewer._page_index == 1

        with _mock_frame_cache(path, "/tmp/page_1.jpg", 2):
            viewer.navigate(1)
        assert viewer._page_index == 1

    def test_navigate_backward_clamped_at_first_page(self, media_frame):
        path = "fake.pdf"
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, path=path, total_pages=3)

        with _mock_frame_cache(path, "/tmp/page_0.jpg", 3):
            viewer.navigate(-1)
        assert viewer._page_index == 0

    def test_navigate_no_op_when_inactive(self, media_frame):
        viewer = _make_viewer(media_frame)
        with patch.object(FrameCache, "get_pdf_page") as mock_gpdf:
            viewer.navigate(1)
            mock_gpdf.assert_not_called()

    def test_navigate_updates_current_jpeg_path(self, media_frame):
        path = "fake.pdf"
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, path=path, total_pages=3)

        new_jpeg = "/tmp/page_1.jpg"
        with _mock_frame_cache(path, new_jpeg, 3):
            viewer.navigate(1)

        assert viewer.current_jpeg_path() == new_jpeg

    def test_failed_render_leaves_page_unchanged(self, media_frame):
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, total_pages=3)

        with patch.object(FrameCache, "get_pdf_page", side_effect=OSError("disk full")):
            viewer.navigate(1)

        assert viewer._page_index == 0

    def test_label_hidden_for_single_page_pdf(self, media_frame):
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, total_pages=1)
        assert not viewer._label.isVisible()

    def test_label_visible_for_multipage_pdf(self, media_frame):
        viewer = _make_viewer(media_frame)
        _activate_viewer(viewer, total_pages=3)
        QApplication.processEvents()
        assert viewer._label.isVisible()


# ---------------------------------------------------------------------------
# Direct jump and last viewed page
# ---------------------------------------------------------------------------

def _show(viewer, path, total_pages):
    with _mock_frame_cache(path, "/tmp/page.jpg", total_pages), \
         patch("Weidr.ui.app_window.pdf_page_viewer.get_pdf_page_count",
               return_value=total_pages):
        viewer.show(path)


class TestGoToPage:
    def test_jumps_and_stores_the_page(self, media_frame):
        viewer = _make_viewer(media_frame)
        _show(viewer, "doc.pdf", 100)
        with _mock_frame_cache("doc.pdf", "/tmp/page.jpg", 100):
            assert viewer.go_to_page(86) is True
        assert viewer._page_index == 86
        assert document_positions.get_page("doc.pdf") == 86

    @pytest.mark.parametrize("page_index", [-1, 5])
    def test_out_of_range_is_refused(self, media_frame, page_index):
        viewer = _make_viewer(media_frame)
        _show(viewer, "doc.pdf", 5)
        assert viewer.go_to_page(page_index) is False
        assert viewer._page_index == 0

    def test_refused_when_inactive(self, media_frame):
        assert _make_viewer(media_frame).go_to_page(0) is False


class TestReopenAtLastPage:
    def test_reopens_at_the_page_left(self, media_frame):
        viewer = _make_viewer(media_frame)
        _show(viewer, "doc.pdf", 5)
        with _mock_frame_cache("doc.pdf", "/tmp/page.jpg", 5):
            viewer.navigate(1)
            viewer.navigate(1)
        _show(viewer, "other.pdf", 5)
        assert viewer._page_index == 0
        _show(viewer, "doc.pdf", 5)
        assert viewer._page_index == 2

    def test_clamped_when_the_document_got_shorter(self, media_frame):
        document_positions.set_page("doc.pdf", 86)
        viewer = _make_viewer(media_frame)
        _show(viewer, "doc.pdf", 40)
        assert viewer._page_index == 39
        assert document_positions.get_page("doc.pdf") == 86

    def test_falls_back_to_the_first_page_when_the_stored_one_fails(self, media_frame):
        document_positions.set_page("doc.pdf", 3)
        viewer = _make_viewer(media_frame)

        def render(_path, page_index):
            if page_index:
                raise OSError("bad page")
            return "/tmp/page.jpg"

        stats = MagicMock(total_items=5)
        with patch.object(FrameCache, "get_pdf_page", side_effect=render), \
             patch.object(FrameCache, "media_stats_cache", {"doc.pdf": stats}), \
             patch("Weidr.ui.app_window.pdf_page_viewer.get_pdf_page_count", return_value=5):
            viewer.show("doc.pdf")
        assert viewer.is_active
        assert viewer._page_index == 0


# ---------------------------------------------------------------------------
# MediaFrame.pdf_navigate / pdf_current_page_path
# ---------------------------------------------------------------------------

class TestMediaFramePdfDelegation:
    def test_pdf_navigate_no_op_when_no_viewer(self, media_frame):
        media_frame.pdf_navigate(1)  # must not raise

    def test_pdf_current_page_path_none_when_no_viewer(self, media_frame):
        assert media_frame.pdf_current_page_path() is None

    def test_pdf_navigate_delegates_to_viewer(self, media_frame):
        mock_viewer = MagicMock()
        media_frame._pdf_viewer = mock_viewer
        media_frame.pdf_navigate(1)
        mock_viewer.navigate.assert_called_once_with(1)

    def test_pdf_current_page_path_delegates_to_viewer(self, media_frame):
        mock_viewer = MagicMock()
        mock_viewer.current_jpeg_path.return_value = "/tmp/page_2.jpg"
        media_frame._pdf_viewer = mock_viewer
        assert media_frame.pdf_current_page_path() == "/tmp/page_2.jpg"

    def test_show_media_pdf_deactivates_previous_viewer(self, media_frame, monkeypatch):
        """Switching away from PDF deactivates the viewer."""
        mock_viewer = MagicMock()
        mock_viewer.is_active = True
        media_frame._pdf_viewer = mock_viewer

        monkeypatch.setattr("Weidr.ui.app_window.media_frame.has_imported_pypdfium2", False)
        with patch("os.path.exists", return_value=True):
            media_frame.show_media("image.png")

        mock_viewer.deactivate.assert_called()


# ---------------------------------------------------------------------------
# ePub: cover first, derived-PDF build in the background
# ---------------------------------------------------------------------------

@contextmanager
def _epub_not_built(cover="/tmp/cover.jpg", unpageable=False):
    """FrameCache state for an ePub whose derived PDF isn't built; the worker never starts."""
    with patch.object(FrameCache, "get_cached_epub_pdf", return_value=None), \
         patch.object(FrameCache, "is_epub_unpageable", return_value=unpageable), \
         patch.object(FrameCache, "get_epub_cover_path", return_value=cover), \
         patch.object(_EpubBuildWorker, "start") as start:
        yield start


class TestPdfPageViewerEpub:
    def test_show_displays_cover_and_starts_build(self, media_frame):
        viewer = _make_viewer(media_frame)
        with _epub_not_built() as start:
            viewer.show("book.epub")
        start.assert_called_once()
        media_frame._show_image_in_view.assert_called_once_with("/tmp/cover.jpg")
        assert viewer.is_building
        assert not viewer.is_active
        assert viewer._label.text() == _("Page {0} / …").format(1)

    def test_navigation_while_building_is_queued_and_applied(self, media_frame):
        path = "book.epub"
        viewer = _make_viewer(media_frame)
        with _epub_not_built():
            viewer.show(path)
        viewer.navigate(1)
        viewer.navigate(1)

        stats = MagicMock()
        stats.total_items = 5
        with patch.object(FrameCache, "get_pdf_page", return_value="/tmp/p2.jpg") as get_page, \
             patch.object(FrameCache, "media_stats_cache", {path: stats}):
            viewer._on_epub_build_finished(path)

        get_page.assert_called_once_with(path, 2)
        assert viewer._page_index == 2
        assert not viewer.is_building
        assert viewer.is_active

    def test_queued_navigation_clamped_to_page_count(self, media_frame):
        path = "book.epub"
        viewer = _make_viewer(media_frame)
        with _epub_not_built():
            viewer.show(path)
        for _i in range(4):
            viewer.navigate(1)

        stats = MagicMock()
        stats.total_items = 2
        with patch.object(FrameCache, "get_pdf_page", return_value="/tmp/p1.jpg") as get_page, \
             patch.object(FrameCache, "media_stats_cache", {path: stats}):
            viewer._on_epub_build_finished(path)

        get_page.assert_called_once_with(path, 1)

    def test_build_opens_at_stored_page_plus_queued_navigation(self, media_frame):
        path = "book.epub"
        document_positions.set_page(path, 10)
        viewer = _make_viewer(media_frame)
        with _epub_not_built():
            viewer.show(path)
        viewer.navigate(1)
        with _mock_frame_cache(path, "/tmp/p.jpg", 50):
            viewer._on_epub_build_finished(path)
        assert viewer._page_index == 11
        assert document_positions.get_page(path) == 11

    def test_failed_build_keeps_the_stored_page(self, media_frame):
        path = "book.epub"
        document_positions.set_page(path, 10)
        viewer = _make_viewer(media_frame)
        with _epub_not_built():
            viewer.show(path)
        viewer.navigate(1)
        with _mock_frame_cache(path, "/tmp/cover.jpg", 1):
            viewer._on_epub_build_finished(path)
        assert viewer._page_index == 0
        assert document_positions.get_page(path) == 10

    def test_result_discarded_after_moving_to_another_file(self, media_frame):
        path = "book.epub"
        viewer = _make_viewer(media_frame)
        with _epub_not_built():
            viewer.show(path)
        viewer.deactivate()  # MediaFrame.show_media does this for the next file

        with patch.object(FrameCache, "get_pdf_page") as get_page:
            viewer._on_epub_build_finished(path)

        get_page.assert_not_called()

    def test_unpageable_epub_renders_directly(self, media_frame):
        path = "book.epub"
        viewer = _make_viewer(media_frame)
        with _epub_not_built(unpageable=True) as start, \
             _mock_frame_cache(path, "/tmp/cover.jpg", 1):
            viewer.show(path)
        start.assert_not_called()
        assert not viewer.is_building
        assert viewer.current_jpeg_path() == "/tmp/cover.jpg"

    def test_missing_cover_shows_rendering_placeholder(self, media_frame):
        viewer = _make_viewer(media_frame)
        media_frame._show_placeholder = MagicMock()
        with _epub_not_built(cover=None):
            viewer.show("book.epub")
        media_frame._show_placeholder.assert_called_once_with(_("Rendering ePub…"))


# ---------------------------------------------------------------------------
# _copy_cached_media_to_clipboard: current page preferred over page-0 cache
# ---------------------------------------------------------------------------

class TestCopyClipboardCurrentPage:
    def test_uses_current_pdf_page_not_page_zero(self, window_with_dir, monkeypatch):
        """When a PDF viewer is active on a non-zero page, that page's JPEG is
        copied — not the page-0 entry in FrameCache.cache."""
        win, media_dir = window_with_dir
        import os
        import tempfile

        from PIL import Image

        page0_path = os.path.join(tempfile.gettempdir(), "weidr_test_page0.png")
        page3_path = os.path.join(tempfile.gettempdir(), "weidr_test_page3.png")
        Image.new("RGB", (8, 8), color=(255, 0, 0)).save(page0_path)
        Image.new("RGB", (8, 8), color=(0, 255, 0)).save(page3_path)

        fake_pdf = "multi.pdf"
        FrameCache.cache[fake_pdf] = page0_path

        monkeypatch.setattr(win.media_frame, "pdf_current_page_path", lambda: page3_path)

        ok, err = win._copy_cached_media_to_clipboard(fake_pdf)
        assert ok, err

        from PySide6.QtGui import QColor
        clipboard_img = QApplication.clipboard().image()
        pix = QColor(clipboard_img.pixel(0, 0))
        assert pix.green() > pix.red(), "Expected current page (green) not page-0 (red)"

    def test_falls_back_to_cache_when_no_pdf_viewer_active(self, window_with_dir, monkeypatch):
        """When pdf_current_page_path() returns None, the normal cache path is used."""
        win, _ = window_with_dir
        png_path = win.file_browser.get_files()[0]

        monkeypatch.setattr(win.media_frame, "pdf_current_page_path", lambda: None)
        FrameCache.cache["fallback.pdf"] = png_path

        ok, err = win._copy_cached_media_to_clipboard("fallback.pdf")
        assert ok, err


# ---------------------------------------------------------------------------
# interactive_crop: PDF source path uses current page
# ---------------------------------------------------------------------------

class TestInteractiveCropPdfPage:
    def test_crop_uses_current_pdf_page_not_get_image_path(
        self, window_with_dir, monkeypatch, bypass_password
    ):
        """interactive_crop should use pdf_current_page_path() for PDFs, not
        FrameCache.get_image_path(), so the crop operates on the visible page."""
        win, media_dir = window_with_dir
        import os
        import tempfile

        from PIL import Image

        current_page_jpeg = os.path.join(tempfile.gettempdir(), "weidr_current_page.jpg")
        page0_jpeg = os.path.join(tempfile.gettempdir(), "weidr_page0.jpg")
        for p in (current_page_jpeg, page0_jpeg):
            Image.new("RGB", (8, 8)).save(p)

        fake_pdf = os.path.join(media_dir, "test.pdf")
        open(fake_pdf, "wb").close()

        monkeypatch.setattr(win, "media_path", fake_pdf)
        monkeypatch.setattr(
            "Weidr.utils.media_utils.get_media_type_for_path", lambda p: MediaType.PDF
        )
        monkeypatch.setattr(
            win.media_frame, "pdf_current_page_path", lambda: current_page_jpeg
        )
        get_image_path_calls = []
        monkeypatch.setattr(
            FrameCache, "get_image_path",
            lambda p: get_image_path_calls.append(p) or page0_jpeg,
        )
        monkeypatch.setattr(win.media_frame, "_show_image_in_view", MagicMock())
        monkeypatch.setattr(win.media_frame._graphics_view, "start_crop_mode", MagicMock())

        win.window_launcher.interactive_crop()

        assert not get_image_path_calls, (
            "FrameCache.get_image_path was called but should have been bypassed "
            "in favour of pdf_current_page_path()"
        )
