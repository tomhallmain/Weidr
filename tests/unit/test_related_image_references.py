"""References in images' metadata following a renamed file."""

import json
import os

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from Weidr.files import related_image_references as references
from Weidr.files.related_image_references import (
    reference_candidates, renamed_reference, update_references,
)
from Weidr.image.image_data_extractor import image_data_extractor
from Weidr.utils.path_utils import PathRename

OLD_MTIME = 1_600_000_000


@pytest.fixture
def rename(tmp_path):
    """source.png, already renamed on disk to renamed.png."""
    directory = tmp_path / "pics"
    directory.mkdir()
    Image.new("RGB", (4, 4)).save(directory / "renamed.png")
    return PathRename(str(directory / "source.png"), str(directory / "renamed.png"))


def _make(rename, name, texts, *, itxt=(), compressed=()):
    path = os.path.join(os.path.dirname(rename.new_path), name)
    info = PngInfo()
    for key, value in texts.items():
        if key in itxt:
            info.add_itxt(key, value)
        else:
            info.add_text(key, value, zip=key in compressed)
    image = Image.new("RGB", (8, 8))
    image.putdata([(i, 255 - i, i * 2) for i in range(64)])
    image.save(path, pnginfo=info)
    os.utime(path, (OLD_MTIME, OLD_MTIME))
    return path


def _info(path):
    with Image.open(path) as image:
        image.load()
        return dict(image.info), list(image.getdata())


def _graph(value):
    return {"1": {"class_type": "LoadImage", "inputs": {"image": value, "scale": 1e-05}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": value}}}


def _workflow(value):
    return {"nodes": [{"type": "LoadImage", "widgets_values": [value, "image"]},
                      {"type": "Note", "widgets_values": [value]}]}


class TestRenamedReference:
    def test_bare_name(self, rename):
        assert renamed_reference("source.png", rename) == "renamed.png"

    def test_full_path_keeps_its_directory(self, rename):
        assert renamed_reference(rename.old_path, rename) == rename.new_path

    def test_other_directory(self, rename):
        assert renamed_reference("/somewhere/else/source.png", rename) is None

    def test_changed_drive_letter(self, rename):
        parent = os.path.basename(os.path.dirname(os.path.dirname(rename.old_path)))
        value = f"X:\\{parent}\\pics\\source.png"
        assert renamed_reference(value, rename) == f"X:\\{parent}\\pics\\renamed.png"

    @pytest.mark.parametrize("value", [None, ["4", 0], "", "other.png", "my_source.png", "source.png.bak"])
    def test_not_a_reference(self, rename, value):
        assert renamed_reference(value, rename) is None


class TestUpdate:
    @pytest.mark.parametrize("storage", [{}, {"itxt": ("related_image",)}, {"compressed": ("related_image",)}])
    def test_related_image_entry(self, rename, storage):
        path = _make(rename, "derived.png", {"related_image": rename.old_path, "note": "keep"}, **storage)
        _before, pixels = _info(path)
        changed = []
        result = update_references(rename, [path], changed_files=changed)
        info, pixels_after = _info(path)
        assert result.changed == changed == [path]
        assert info["related_image"] == rename.new_path
        assert info["note"] == "keep"
        assert pixels_after == pixels
        assert os.stat(path).st_mtime == OLD_MTIME
        assert image_data_extractor.get_related_image_path(path) == rename.new_path

    def test_both_graphs_change_only_at_the_reference(self, rename):
        prompt, workflow = json.dumps(_graph("source.png")), json.dumps(_workflow("source.png"))
        path = _make(rename, "derived.png", {"prompt": prompt, "workflow": workflow})
        assert update_references(rename, [path]).changed == [path]
        info, _pixels = _info(path)
        assert info["prompt"] == prompt.replace("source.png", "renamed.png", 1)
        assert info["workflow"] == workflow.replace("source.png", "renamed.png", 1)
        assert image_data_extractor.get_related_image_path(path) == "renamed.png"

    def test_name_outside_latin1(self, tmp_path, rename):
        path = _make(rename, "derived.png", {"related_image": "source.png"})
        to_japanese = PathRename(rename.old_path, os.path.join(os.path.dirname(rename.old_path), "日本.png"))
        update_references(to_japanese, [path])
        assert _info(path)[0]["related_image"] == "日本.png"

    def test_other_directory_is_untouched(self, rename):
        path = _make(rename, "derived.png", {"related_image": "/somewhere/else/source.png"})
        before = open(path, "rb").read()
        assert update_references(rename, [path]).changed == []
        assert open(path, "rb").read() == before

    def test_undo_restores_the_file_exactly(self, rename):
        path = _make(rename, "derived.png", {"prompt": json.dumps(_graph("source.png"))})
        before = open(path, "rb").read()
        update_references(rename, [path])
        update_references(PathRename(rename.new_path, rename.old_path), [path])
        assert open(path, "rb").read() == before

    def test_failure_is_reported_and_leaves_no_temp_file(self, rename, monkeypatch):
        first = _make(rename, "d1.png", {"related_image": "source.png"})
        second = _make(rename, "d2.png", {"related_image": "source.png"})
        before = open(first, "rb").read()
        real_replace = os.replace

        def _replace(source, target):
            if target == first:
                raise PermissionError("in use")
            real_replace(source, target)
        monkeypatch.setattr(references.os, "replace", _replace)
        result = update_references(rename, [first, second])
        assert (result.failed, result.changed) == ([first], [second])
        assert open(first, "rb").read() == before
        assert not [n for n in os.listdir(os.path.dirname(first)) if n.endswith(".tmp")]

    @pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores the read-only mode")
    def test_read_only_file_is_not_changed(self, rename):
        path = _make(rename, "derived.png", {"related_image": "source.png"})
        os.chmod(path, 0o444)
        try:
            assert update_references(rename, [path]).failed == [path]
            assert _info(path)[0]["related_image"] == "source.png"
        finally:
            os.chmod(path, 0o644)

    def test_cancel_stops_before_the_next_image(self, rename):
        paths = [_make(rename, f"d{i}.png", {"related_image": "source.png"}) for i in range(3)]
        done = []
        result = update_references(
            rename, paths, progress=done.append, is_cancelled=lambda: len(done) == 1)
        assert result.cancelled
        assert result.changed == paths[:1]

    def test_files_that_are_no_png(self, rename):
        path = os.path.join(os.path.dirname(rename.new_path), "text.png")
        with open(path, "wb") as f:
            f.write(b"source.png")
        result = update_references(rename, [path])
        assert (result.changed, result.failed) == ([], [])


def test_candidates_leave_out_the_file_itself_and_subdirectories(rename):
    path = _make(rename, "derived.png", {})
    subdirectory = os.path.join(os.path.dirname(path), "sub")
    os.mkdir(subdirectory)
    Image.new("RGB", (2, 2)).save(os.path.join(subdirectory, "deep.png"))
    assert reference_candidates(rename.new_path) == [path]
