"""A rename drops only the cached scans that can contain the file."""

import os

import pytest

from Weidr.files import related_image as ri
from Weidr.files.related_image import forget_cached_relations


@pytest.fixture(autouse=True)
def _empty_caches(monkeypatch):
    for name in ("_downstream_cache", "_generate_gate_dir_cache", "_base_stem_dir_cache",
                 "_base_stem_dir_cursor", "_exact_stem_dir_cache", "_separated_stem_dir_cache"):
        monkeypatch.setattr(ri, name, {})


@pytest.fixture
def directories(tmp_path):
    """The renamed file's directory, its parent, a sibling with the same name
    prefix, and a subdirectory."""
    own = tmp_path / "parent" / "pics"
    return [str(p) for p in (own, own.parent, own.parent / "pics2", own / "sub")]


@pytest.mark.parametrize("cache_name", [
    "_generate_gate_dir_cache", "_base_stem_dir_cache", "_exact_stem_dir_cache"])
def test_directory_scans(directories, cache_name):
    own, parent, sibling, subdirectory = directories
    cache = getattr(ri, cache_name)
    cache.update((d, object()) for d in directories)
    forget_cached_relations(own)
    assert set(cache) == {sibling, subdirectory}


def test_downstream_results_go_by_the_searched_directory(directories):
    own, parent, sibling, subdirectory = directories
    image = os.path.join(own, "a.png")
    ri._downstream_cache.update(((image, d), []) for d in directories)
    forget_cached_relations(own)
    assert set(ri._downstream_cache) == {(image, sibling), (image, subdirectory)}


def test_other_spelling_of_the_directory(directories):
    own = directories[0]
    ri._base_stem_dir_cache[own + os.sep] = object()
    forget_cached_relations(own)
    assert ri._base_stem_dir_cache == {}
