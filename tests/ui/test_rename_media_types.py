"""Renaming the displayed file, for every media type the app shows.

The types are released before the rename and shown again after it in different
ways: VLC for video and audio, QMovie for animated images, the page viewer for
PDF and ePub, a still image for the others.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest
from PIL import Image

from Weidr.files import document_positions, file_rename
from Weidr.files.file_action import FileAction
from Weidr.ui.app_window import audio_playback, media_frame
from Weidr.ui.app_window.media_frame import VideoUI
from Weidr.ui.app_window.pdf_page_viewer import PdfPageViewer
from Weidr.ui.files.rename_file_dialog_qt import RenameFileDialog
from Weidr.utils.config import config

SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
       '<rect width="20" height="20" fill="#336699"/></svg>')


def _frames(count):
    return [Image.new("RGB", (32, 24), (60 * i, 80, 120)) for i in range(count)]


def _write(path):
    extension = os.path.splitext(path)[1]
    if extension in (".gif", ".webp"):
        first, *rest = _frames(3)
        first.save(path, save_all=True, append_images=rest, duration=100, loop=0)
    elif extension == ".pdf":
        first, *rest = _frames(3)
        first.save(path, save_all=True, append_images=rest)
    elif extension in (".jpg", ".bmp"):
        _frames(1)[0].save(path)
    else:
        text = {".svg": SVG, ".html": "<html><body>test</body></html>"}.get(extension, "")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


@pytest.fixture(autouse=True)
def _clean_history():
    saved = FileAction.action_history[:]
    FileAction.action_history.clear()
    yield
    FileAction.action_history[:] = saved


@pytest.fixture
def show(window_with_dir, monkeypatch):
    """Create a file of the given type and display it. Playback, Chromium and
    the ePub build are replaced; everything else is the real display."""
    win, media_dir = window_with_dir
    frame = win.media_frame
    monkeypatch.setattr(config, "enable_epubs", True)
    config._rebuild_file_types()

    def _play(path, freeze_frame=False):
        frame._video_ui = VideoUI(path)

    def _stop():
        frame._video_ui = None

    monkeypatch.setattr(media_frame, "_VLC_AVAILABLE", True)
    monkeypatch.setattr(frame, "vlc_media_player", frame.vlc_media_player or MagicMock())
    monkeypatch.setattr(frame, "show_video", _play)
    monkeypatch.setattr(frame, "video_stop", _stop)
    monkeypatch.setattr(audio_playback, "show_in_frame", lambda _frame, path: _play(path))
    monkeypatch.setattr(media_frame, "has_imported_pyppeteer", False)

    def _show(name):
        path = os.path.join(media_dir, name)
        _write(path)
        win.file_browser.refresh()
        win.file_browser.go_to_file(path)
        assert win.file_browser.current_file() == path
        win.media_navigator.create_media(path)
        return win, path
    return _show


@pytest.fixture
def rename_to(monkeypatch):
    """Rename the displayed file through the dialog."""
    def _rename(win, stem):
        def _exec(dialog):
            dialog.references_checkbox.setChecked(False)
            dialog.name_entry.setText(stem)
            dialog.accept()
        monkeypatch.setattr(RenameFileDialog, "exec", _exec)
        win.rename_ctrl.rename_current_media()
    return _rename


@pytest.fixture
def at_rename(monkeypatch):
    """Collect what the given function returns when the media file is renamed."""
    def _collect(state):
        states = []
        real_rename = os.rename

        def _rename(source, target):
            if os.path.basename(target).startswith("renamed."):
                states.append(state())
            real_rename(source, target)
        monkeypatch.setattr(file_rename.os, "rename", _rename)
        return states
    return _collect


@pytest.mark.parametrize("extension", [
    ".jpg", ".bmp", ".gif", ".webp", ".svg", ".html", ".pdf", ".epub", ".mp4", ".mkv", ".mp3", ".flac"])
def test_rename_and_undo(show, rename_to, monkeypatch, extension):
    if extension == ".epub":
        monkeypatch.setattr(media_frame, "has_imported_pypdfium2", True)
        monkeypatch.setattr(PdfPageViewer, "show", lambda *_args: None)
    win, path = show("file" + extension)
    renamed = os.path.join(os.path.dirname(path), "renamed" + extension)

    rename_to(win, "renamed")
    assert os.path.isfile(renamed) and not os.path.exists(path)
    for shown in (win.media_path, win.media_frame.path, win.file_browser.current_file()):
        assert shown == renamed

    assert win.rename_ctrl.undo_rename(FileAction.action_history[0]) is None
    assert os.path.isfile(path) and not os.path.exists(renamed)
    for shown in (win.media_path, win.media_frame.path, win.file_browser.current_file()):
        assert shown == path


@pytest.mark.parametrize("name", ["clip.mp4", "song.mp3"])
def test_playback_stops_before_the_rename_and_starts_again(show, rename_to, at_rename, name):
    win, path = show(name)
    assert win.media_frame._video_ui.filepath == path
    playing = at_rename(lambda: win.media_frame._video_ui)
    rename_to(win, "renamed")
    assert playing == [None]
    assert win.media_frame._video_ui.filepath == win.media_path != path


@pytest.mark.parametrize("name", ["anim.gif", "anim.webp"])
def test_animation_is_released_and_starts_again(show, rename_to, at_rename, name):
    win, path = show(name)
    if win.media_frame._gif_movie is None:
        pytest.skip("Qt cannot play this format in this environment")
    movies = at_rename(lambda: win.media_frame._gif_movie)
    rename_to(win, "renamed")
    assert movies == [None]
    assert os.path.normpath(win.media_frame._gif_movie.fileName()) == os.path.normpath(win.media_path)


def test_pdf_stays_on_its_page(show, rename_to):
    pytest.importorskip("pypdfium2")
    win, path = show("doc.pdf")
    assert win.media_frame.pdf_go_to_page(2)
    rename_to(win, "renamed")
    assert win.media_frame.pdf_page_count() == 3
    assert win.media_frame._pdf_viewer._page_index == 2
    assert document_positions.get_page(win.media_path) == 2
    assert document_positions.get_page(path) == 0


def test_failed_rename_resumes_the_playback(show, rename_to, monkeypatch):
    win, path = show("clip.mp4")

    def _refuse(*_args):
        raise PermissionError("in use")
    monkeypatch.setattr(file_rename.os, "rename", _refuse)
    rename_to(win, "renamed")
    assert win.media_path == path
    assert win.media_frame._video_ui.filepath == path
    assert FileAction.action_history == []
