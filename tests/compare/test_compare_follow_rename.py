"""Compare results keep a renamed file in its place."""

import os

import pytest

from Weidr.compare.base_compare import BaseCompare
from Weidr.compare.compare_args import CompareArgs
from Weidr.compare.compare_result import CompareResult
from Weidr.compare.compare_wrapper import CompareWrapper
from Weidr.utils.constants import CompareMode, Mode
from Weidr.utils.path_utils import PathRename

MODE = CompareMode.CLIP_EMBEDDING


class _Compare(BaseCompare):
    COMPARE_MODE = MODE
    CACHE_FILENAME = "test_follow_rename.pkl"


@pytest.fixture
def paths(tmp_path):
    return [str(tmp_path / name) for name in ("a.png", "b.png", "c.png", "d.png")]


@pytest.fixture
def rename(paths, tmp_path):
    return PathRename(paths[1], str(tmp_path / "z.png"))


def _wrapper(tmp_path, paths, **args):
    compare_args = CompareArgs()
    compare_args.base_dir = str(tmp_path)
    compare_args.compare_mode = MODE
    for key, value in args.items():
        setattr(compare_args, key, value)
    compare = _Compare(compare_args)
    compare.files = list(paths)
    compare.compare_data.files_found = list(paths)
    compare.compare_result = CompareResult(base_dir=str(tmp_path), files=paths, mode=MODE)
    wrapper = CompareWrapper(master=None, compare_mode=MODE, app_actions=None)
    wrapper._compare = compare
    return wrapper


def test_group_position_score_and_alignment(tmp_path, paths, rename):
    wrapper = _wrapper(tmp_path, paths)
    result = wrapper._compare.compare_result
    result.files_grouped = {0: (0, 0.1), 1: (0, 0.2), 2: (0, 0.2)}
    result.file_groups = {0: {paths[0]: 0.1, paths[1]: 0.2, paths[2]: 0.2}}
    result.store()
    wrapper.files_grouped, wrapper.file_groups = result.files_grouped, result.file_groups
    wrapper.group_indexes = [0]
    wrapper.current_group = wrapper.file_groups[0]
    wrapper.files_matched = paths[:3]
    wrapper.match_index = 1
    wrapper.hidden_media = [paths[1]]

    wrapper.follow_rename(rename)

    renamed = [paths[0], rename.new_path, paths[2]]
    assert wrapper.current_match() == rename.new_path
    assert wrapper.files_matched == renamed
    assert wrapper.current_group is wrapper.file_groups[0]
    assert wrapper._sorted_group_files(wrapper.current_group, Mode.GROUP) == renamed
    assert wrapper.file_groups[0][rename.new_path] == 0.2
    assert wrapper.hidden_media == [rename.new_path]
    assert wrapper._compare.compare_data.files_found[1] == rename.new_path
    assert not os.path.exists(CompareResult.cache_path(str(tmp_path), MODE))


def test_search_matches_and_search_media(tmp_path, paths, rename):
    wrapper = _wrapper(tmp_path, paths, search_media_path=paths[1])
    result = wrapper._compare.compare_result
    result.files_grouped = {paths[0]: 0.9, paths[1]: 0.8}
    wrapper.files_grouped = result.files_grouped
    wrapper.file_groups = {0: result.files_grouped}
    wrapper.files_matched = paths[:2]
    wrapper.search_media_path = paths[1]

    wrapper.follow_rename(rename)

    assert wrapper.search_media_path == rename.new_path
    assert wrapper._compare.args.search_media_path == rename.new_path
    assert list(wrapper.files_grouped.items()) == [(paths[0], 0.9), (rename.new_path, 0.8)]
    assert wrapper.files_matched == [paths[0], rename.new_path]


def test_per_file_values_of_a_mode(tmp_path, paths, rename):
    wrapper = _wrapper(tmp_path, paths)
    wrapper._compare._file_sizes = {paths[0]: (1, 1), paths[1]: (2, 2)}
    wrapper._compare._probable_duplicates = [(paths[0], paths[1])]
    wrapper.follow_rename(rename)
    assert wrapper._compare._file_sizes[rename.new_path] == (2, 2)
    assert wrapper._compare._probable_duplicates == [(paths[0], rename.new_path)]


def test_file_outside_the_compare_keeps_the_checkpoint(tmp_path, paths):
    wrapper = _wrapper(tmp_path, paths)
    wrapper._compare.compare_result.store()
    wrapper.follow_rename(PathRename("/elsewhere/b.png", "/elsewhere/z.png"))
    assert os.path.exists(CompareResult.cache_path(str(tmp_path), MODE))
