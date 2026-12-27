"""Truncated and unreadable images: decoding for analysis, and prevalidation results."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageFile

import lib.file_invalidation_cache as fic
from extensions.llm.media import encode_image
from tests.fixtures.damaged_images import write_jpeg, write_truncated_jpeg
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import Prevalidation
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.media_utils import (
    is_unreadable_image,
    load_tolerating_truncation,
    open_tolerating_truncation,
)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(ClassifierActionsManager, "prevalidated_cache", {})
    monkeypatch.setattr(ClassifierActionsManager, "list_prevalidated_cache", {})
    monkeypatch.setattr(ClassifierActionsManager, "directories_to_exclude", [])
    monkeypatch.setattr(ClassifierActionsManager, "user_prevalidation_overrides", set())
    monkeypatch.setattr(ClassifierActionsManager, "_prevalidations_initialized", True)
    monkeypatch.setattr(fic, "_file_buckets", {})
    fic.set_signature_memo(None)
    yield
    fic.set_signature_memo(None)


class TestTruncationTolerantLoading:
    def test_complete_file(self, tmp_path):
        path = tmp_path / "ok.jpg"
        write_jpeg(path)
        with open_tolerating_truncation(str(path)) as img:
            assert (img.size, img.mode) == ((64, 64), "RGB")

    def test_truncated_file_yields_its_decodable_part(self, tmp_path):
        ok, cut = tmp_path / "ok.jpg", tmp_path / "cut.jpg"
        write_jpeg(ok)
        write_truncated_jpeg(cut)
        with Image.open(cut) as plain, pytest.raises(OSError, match="truncated"):
            plain.load()
        with open_tolerating_truncation(str(ok)) as whole, open_tolerating_truncation(str(cut)) as part:
            top = (0, 0, 64, 16)
            assert part.size == (64, 64)
            assert part.crop(top).tobytes() == whole.crop(top).tobytes()
        assert ImageFile.LOAD_TRUNCATED_IMAGES is False

    def test_mostly_missing_file_still_loads(self, tmp_path):
        path = tmp_path / "cut.jpg"
        write_jpeg(path)
        write_truncated_jpeg(path, cut=int(path.stat().st_size * 0.85))
        img, truncated = load_tolerating_truncation(str(path))
        with img:
            assert (img.size, truncated) == ((64, 64), True)
        assert not is_unreadable_image(str(path))

    def test_unreadable_file_raises(self, tmp_path):
        path = tmp_path / "junk.jpg"
        path.write_bytes(b"not an image")
        with pytest.raises(OSError):
            open_tolerating_truncation(str(path))
        assert is_unreadable_image(str(path))

    def test_missing_file_is_not_an_unreadable_image(self, tmp_path):
        assert not is_unreadable_image(str(tmp_path / "missing.jpg"))

    def test_other_media_is_not_an_unreadable_image(self, tmp_path):
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"a video")
        assert not is_unreadable_image(str(path))


def test_truncated_image_is_reencoded_for_the_llm(tmp_path):
    ok, cut = tmp_path / "ok.jpg", tmp_path / "cut.jpg"
    write_jpeg(ok)
    write_truncated_jpeg(cut)
    assert encode_image(str(ok), 1024, load_image=load_tolerating_truncation)[0] == ok.read_bytes()
    data, mime = encode_image(str(cut), 1024, load_image=load_tolerating_truncation)
    assert mime == "image/jpeg"
    with Image.open(io.BytesIO(data)) as img:
        img.load()


def _rule(name, monkeypatch, run, action=ClassifierActionType.HIDE):
    rule = Prevalidation(name=name, action=action)
    monkeypatch.setattr(rule, "run_on_media_path", run)
    return rule


def _prevalidate(monkeypatch, path, *rules):
    monkeypatch.setattr(ClassifierActionsManager, "applicable_prevalidations",
                        staticmethod(lambda *a, **kw: list(rules)))
    monkeypatch.setattr(ClassifierActionsManager, "applicable_prevalidation_pipelines",
                        staticmethod(lambda *a, **kw: []))
    return ClassifierActionsManager.prevalidate_media(
        str(path), lambda: str(path.parent),
        ActionCallbacks(hide_callback=lambda *a: None, notify_callback=lambda *a: None,
                        add_mark_callback=lambda *a: None))


class TestPrevalidation:
    def test_unreadable_image_does_not_raise(self, tmp_path, monkeypatch):
        path = tmp_path / "junk.jpg"
        path.write_bytes(b"not an image")

        def run(media_path, *a, **kw):
            with open_tolerating_truncation(media_path):
                return ClassifierActionType.HIDE

        assert _prevalidate(monkeypatch, path, _rule("rule", monkeypatch, run)) is None

    def test_failing_rule_does_not_keep_later_rules_from_matching(self, tmp_path, monkeypatch):
        path = tmp_path / "a.jpg"
        write_jpeg(path)

        def fail(*a, **kw):
            raise ValueError("boom")

        failing = _rule("failing", monkeypatch, fail)
        matching = _rule("matching", monkeypatch, lambda *a, **kw: ClassifierActionType.HIDE)
        silent = _rule("silent", monkeypatch, lambda *a, **kw: None)
        with pytest.raises(ValueError, match="boom"):
            _prevalidate(monkeypatch, path, failing, silent)
        assert str(path) not in ClassifierActionsManager.prevalidated_cache
        assert _prevalidate(monkeypatch, path, failing, matching) is ClassifierActionType.HIDE


def test_prototype_comparison_without_session_cache_key(monkeypatch):
    prototype_module = pytest.importorskip("Weidr.compare.embedding_prototype")
    monkeypatch.setattr(prototype_module, "image_embeddings_clip", lambda path: [0.6, 0.8])
    score = prototype_module.EmbeddingPrototype.compare_with_prototype("a.jpg", np.array([0.6, 0.8]))
    assert score == pytest.approx(1.0)
