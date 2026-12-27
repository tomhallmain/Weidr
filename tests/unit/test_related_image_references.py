"""References in images' metadata following a renamed file."""

import json
import os

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from Weidr.files import related_image_references as references
from Weidr.files.related_image_references import (
    ReferenceChange, ReplacementNote, change_references, common_reference_directory,
    files_referring_into, files_with_dead_reference, move_references, read_references,
    reference_candidates, reference_directory, renamed_reference, replace_in_reference,
    survey_moved_references, survey_replacement, update_references,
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


class TestReferenceDirectory:
    @pytest.mark.parametrize("value, directory", [
        ("/a/b/x.png", "/a/b"), ("C:\\a\\b\\x.png", "C:\\a\\b"), ("C:/a/x.png", "C:/a"),
        ("/x.png", "/"), ("x.png", None), ("sub/x.png", None), ("", None), (None, None),
    ])
    def test_directory(self, value, directory):
        assert reference_directory(value) == directory


@pytest.fixture
def here(tmp_path):
    directory = tmp_path / "Y"
    directory.mkdir()
    return directory


def _image(directory, name, reference=None, key="related_image"):
    path = os.path.join(str(directory), name)
    info = PngInfo()
    if reference is not None:
        info.add_text(key, json.dumps(_graph(reference)) if key == "prompt" else reference)
    Image.new("RGB", (4, 4)).save(path, pnginfo=info)
    os.utime(path, (OLD_MTIME, OLD_MTIME))
    return path


class TestMovedReferences:
    def _survey(self, here, *paths):
        return survey_moved_references(str(here), list(paths))

    def test_largest_group_first_whatever_the_names(self, tmp_path, here):
        old, older = str(tmp_path / "X"), str(tmp_path / "W")
        _image(here, "x.png")
        _image(here, "w.png")
        first = _image(here, "ComfyUI_00012.png", os.path.join(old, "x.png"))
        second = _image(here, "x_edit.png", os.path.join(old, "x.png"), key="prompt")
        third = _image(here, "w_edit.png", os.path.join(older, "w.png"))
        survey = self._survey(here, first, second, third)
        assert [list(g.references) for g in survey.groups] == [[first, second], [third]]
        assert survey.largest() == survey.groups[:1]

        result = move_references(survey.groups[0], survey.directory)
        assert result.changed == [first, second]
        for path in (first, second):
            assert image_data_extractor.get_related_image_path(path) == os.path.join(str(here), "x.png")
            assert os.stat(path).st_mtime == OLD_MTIME
        assert image_data_extractor.get_related_image_path(third) == os.path.join(older, "w.png")

    def test_a_single_file_is_a_group(self, tmp_path, here):
        _image(here, "x.png")
        only = _image(here, "x_edit.png", str(tmp_path / "X" / "x.png"))
        assert [list(g.references) for g in self._survey(here, only).largest()] == [[only]]

    def test_groups_of_the_same_size(self, tmp_path, here):
        _image(here, "x.png")
        paths = [_image(here, f"d{d}.png", str(tmp_path / d / "x.png")) for d in "VW"]
        assert len(self._survey(here, *paths).largest()) == 2

    def test_separators_and_case_do_not_split_a_group(self, here):
        _image(here, "x.png")
        paths = [_image(here, f"d{i}.png", value)
                 for i, value in enumerate(("C:\\Pics\\X\\x.png", "c:/pics/x/x.png"))]
        (group,) = self._survey(here, *paths).groups
        assert list(group.references) == paths

    def test_size_counts_only_references_that_can_be_moved(self, tmp_path, here):
        _image(here, "x.png")
        gone = [_image(here, f"g{i}.png", str(tmp_path / "W" / "gone.png")) for i in range(3)]
        movable = _image(here, "x_edit.png", str(tmp_path / "X" / "x.png"))
        survey = self._survey(here, *gone, movable)
        assert [list(g.references) for g in survey.groups] == [[movable]]
        assert survey.original_not_here == 3

    def test_moved_directory(self, tmp_path):
        old = tmp_path / "X"
        old.mkdir()
        _image(old, "x.png")
        _image(old, "x_edit.png", str(old / "x.png"))
        new = tmp_path / "Y"
        os.rename(old, new)
        path = str(new / "x_edit.png")
        survey = survey_moved_references(str(new), [path])
        move_references(survey.groups[0], survey.directory)
        assert image_data_extractor.get_related_image_path(path) == str(new / "x.png")

    def test_left_alone(self, tmp_path, here):
        old = tmp_path / "X"
        old.mkdir()
        _image(old, "x.png")
        _image(here, "x.png")
        survey = self._survey(
            here,
            _image(here, "valid.png", str(old / "x.png")),
            _image(here, "own.png", str(here / "x.png")),
            _image(here, "bare.png", "x.png"),
            _image(here, "self.png", str(old / "self.png")),
            _image(here, "none.png"),
        )
        assert survey.groups == []
        assert (survey.still_valid, survey.without_directory, survey.original_not_here) == (1, 1, 1)

    def test_checked_again_when_changing(self, tmp_path, here):
        original = _image(here, "x.png")
        value = str(tmp_path / "X" / "x.png")
        path = _image(here, "x_edit.png", value)
        survey = self._survey(here, path)
        os.remove(original)
        assert move_references(survey.groups[0], survey.directory).changed == []
        assert image_data_extractor.get_related_image_path(path) == value


class TestFilesReferringInto:
    def test_exact_directory_and_subdirectories(self, here):
        inside = _image(here, "a.png", "/pics/X/x.png")
        below = _image(here, "b.png", "/pics/X/sub/x.png")
        similar = _image(here, "c.png", "/pics/X2/x.png")
        bare = _image(here, "d.png", "x.png")
        paths = [inside, below, similar, bare]
        found = files_referring_into("/pics/X/", paths)
        assert (found.matches, found.scanned, found.without_directory) == ([inside], 4, 1)
        assert files_referring_into("/pics/X", paths, include_subdirectories=True).matches == [inside, below]

    def test_cancel(self, here):
        paths = [_image(here, f"{i}.png", "/pics/X/x.png") for i in range(3)]
        done = []
        found = files_referring_into(
            "/pics/X", paths, progress=done.append, is_cancelled=lambda: bool(done))
        assert found.cancelled and found.scanned == 1


def test_files_with_dead_reference(here):
    original = _image(here, "x.png")
    valid = _image(here, "a.png", original)
    dead = _image(here, "b.png", str(here / "gone" / "x.png"))
    bare = _image(here, "c.png", "gone.png")
    found = files_with_dead_reference([original, valid, dead, bare])
    assert (found.matches, found.without_directory) == ([dead], 2)


class TestReplaceInReference:
    @pytest.mark.parametrize("value, find, replace, expected, notes", [
        ("/pics/X/x.png", "/pics/X", "/new", "/new/x.png", []),
        ("/pics/X/sub/a.png", "X", "Y", "/pics/Y/sub/a.png", []),
        ("/pics/X/x.png", "/pics/X/", "/new/", "/new/x.png", []),
        ("/PICS/x/a.png", "/pics/X", "/new", "/new/a.png", []),
        ("/pics/X/x.png", "\\pics\\X", "/new", "/new/x.png", []),
        ("/pics/X2/a.png", "/pics/X", "/new", "/new2/a.png", [ReplacementNote.PARTIAL_NAME]),
        ("/pics/a/cat.png", "at", "ow", "/pics/a/cow.png", [ReplacementNote.PARTIAL_NAME]),
        ("/X/b/X/a.png", "X", "Y", "/Y/b/Y/a.png", [ReplacementNote.SEVERAL]),
        ("/pics/a.png", "/pics", "/b\\1", "/b\\1/a.png", []),
        ("/pics/a+b/x.png", "a+b", "c", "/pics/c/x.png", []),
        ("/pics/X/x.png", "/other", "/new", None, []),
        ("/pics/X/a.png", "X", "X", None, []),
        ("/pics/X/x.png", "X", "Y", "/pics/Y/Y.png", [ReplacementNote.PARTIAL_NAME, ReplacementNote.SEVERAL]),
        ("/pics/X/x.png", "", "/new", None, []),
    ])
    def test_replace(self, value, find, replace, expected, notes):
        if os.name == "nt":
            expected = expected and os.path.normpath(expected)
        assert replace_in_reference(value, find, replace) == (expected, notes)


@pytest.mark.parametrize("values, expected", [
    (["/a/X/x.png", "/a/X/y.png"], "/a/X"),
    (["/a/X/x.png", "/a/X2/y.png"], "/a"),
    (["C:\\a\\X\\x.png", "c:/A/x/sub/y.png"], "C:\\a\\X"),
    (["/a/x.png", "/b/x.png"], ""),
    (["/a/x.png", "x.png", None], "/a"),
    (["x.png", None], ""),
])
def test_common_reference_directory(values, expected):
    assert common_reference_directory(values) == expected


class TestReplacement:
    def _survey(self, paths, find, replace):
        return survey_replacement(read_references(paths), str(find), str(replace))

    def test_survey_and_change(self, tmp_path, here):
        original = _image(here, "x.png")
        old = tmp_path / "X"
        path = _image(here, "a.png", str(old / "x.png"))
        graph = _image(here, "b.png", str(old / "x.png"), key="prompt")
        missing = _image(here, "c.png", str(old / "gone.png"))
        other = _image(here, "d.png", "/elsewhere/x.png")
        survey = self._survey([original, path, graph, missing, other], old, here)
        assert list(survey.changes) == [path, graph]
        assert list(survey.target_missing) == [missing]
        assert (survey.without_reference, survey.not_matching, survey.notes) == (1, 1, {})

        assert change_references(survey.changes).changed == [path, graph]
        for changed in (path, graph):
            assert image_data_extractor.get_related_image_path(changed) == original
            assert os.stat(changed).st_mtime == OLD_MTIME

    def test_still_valid_is_changed_with_a_note(self, tmp_path, here):
        old = tmp_path / "X"
        old.mkdir()
        _image(old, "x.png")
        original = _image(here, "x.png")
        path = _image(here, "a.png", str(old / "x.png"))
        survey = self._survey([path], old, here)
        assert survey.notes == {path: [ReplacementNote.STILL_VALID]}
        change_references(survey.changes)
        assert image_data_extractor.get_related_image_path(path) == original

    def test_an_image_does_not_refer_to_itself(self, tmp_path, here):
        path = _image(here, "a.png", str(tmp_path / "X" / "a.png"))
        assert list(self._survey([path], tmp_path / "X", here).target_missing) == [path]

    def test_checked_again_when_changing(self, tmp_path, here):
        original = _image(here, "x.png")
        value = str(tmp_path / "X" / "x.png")
        path = _image(here, "a.png", value)
        survey = self._survey([path], tmp_path / "X", here)
        os.remove(original)
        assert change_references(survey.changes).changed == []
        assert image_data_extractor.get_related_image_path(path) == value

    def test_only_the_previewed_reference_changes(self, here):
        original = _image(here, "x.png")
        path = _image(here, "a.png", "/now/y.png")
        assert change_references({path: ReferenceChange("/before/x.png", original)}).changed == []

    def test_cancel(self, here):
        assert read_references([_image(here, "a.png")], is_cancelled=lambda: True) is None
        assert survey_replacement({"a.png": "/x"}, "x", "y", is_cancelled=lambda: True).cancelled
