"""Weidr.files.related_image.filter_files_by_base_stem: the base-stem rule of
find_files_by_base_stem applied to given paths."""
import os

from Weidr.files.related_image import filter_files_by_base_stem


def test_matches_at_a_boundary_and_sorts_by_name():
    paths = [os.path.join("b", "abc_2.png"), os.path.join("a", "ABC.png"),
             os.path.join("a", "abc.png"), os.path.join("c", "abcd.png"),
             os.path.join("c", "abc1.png"), os.path.join("d", "xabc.png")]
    assert filter_files_by_base_stem(paths, "abc") == [
        os.path.join("a", "abc.png"), os.path.join("c", "abc1.png"), os.path.join("b", "abc_2.png")]


def test_no_paths_give_no_matches():
    assert filter_files_by_base_stem([], "abc") == []
