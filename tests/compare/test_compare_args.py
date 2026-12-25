"""
Tests for compare/compare_args.py.

Pure logic — no ML models, no file I/O.
"""

import pytest

from Weidr.compare.compare_args import CompareArgs
from Weidr.utils.constants import CompareMode, Mode


class TestNotSearching:
    def test_all_empty_returns_true(self):
        args = CompareArgs()
        assert args.not_searching() is True

    def test_search_media_path_set_returns_false(self):
        args = CompareArgs(search_media_path="/some/image.jpg")
        assert args.not_searching() is False

    def test_search_text_set_returns_false(self):
        args = CompareArgs(search_text="cat")
        assert args.not_searching() is False

    def test_search_text_negative_set_returns_false(self):
        args = CompareArgs(search_text_negative="dog")
        assert args.not_searching() is False

    def test_whitespace_only_string_is_empty(self):
        args = CompareArgs(search_text="   ")
        assert args.not_searching() is True

    def test_negative_search_media_path_set_returns_false(self):
        args = CompareArgs()
        args.negative_search_media_path = "/neg.jpg"
        assert args.not_searching() is False


class TestClone:
    def test_clone_is_independent_copy(self):
        args = CompareArgs(search_text="hello")
        clone = args.clone()
        clone.search_text = "world"
        assert args.search_text == "hello"

    def test_clone_does_not_copy_listener(self):
        sentinel = object()
        args = CompareArgs(listener=sentinel)
        clone = args.clone()
        assert clone.listener is None

    def test_clone_does_not_copy_app_actions(self):
        sentinel = object()
        args = CompareArgs(app_actions=sentinel)
        clone = args.clone()
        assert clone.app_actions is None

    def test_clone_preserves_compare_mode(self):
        args = CompareArgs(compare_mode=CompareMode.COLOR_MATCHING)
        clone = args.clone()
        assert clone.compare_mode == CompareMode.COLOR_MATCHING

    def test_clone_deep_copies_file_list(self):
        args = CompareArgs()
        args.file_list = ["/a.jpg", "/b.jpg"]
        clone = args.clone()
        clone.file_list.append("/c.jpg")
        assert args.file_list == ["/a.jpg", "/b.jpg"]

    def test_file_list_default_empty(self):
        assert CompareArgs().file_list == []


class TestIsNewDataRequestRequired:
    def _base(self):
        return CompareArgs()

    def test_identical_args_returns_false(self):
        a = self._base()
        b = self._base()
        assert a._is_new_data_request_required(b) is False

    def test_different_threshold_returns_true(self):
        a = self._base()
        b = self._base()
        b.threshold = a.threshold + 0.1
        assert a._is_new_data_request_required(b) is True

    def test_different_counter_limit_returns_true(self):
        a = self._base()
        b = self._base()
        b.counter_limit = a.counter_limit + 100
        assert a._is_new_data_request_required(b) is True

    def test_different_file_filter_returns_true(self):
        a = self._base()
        b = self._base()
        b.file_filter = "*.png"
        assert a._is_new_data_request_required(b) is True

    def test_different_recursive_returns_true(self):
        a = self._base()
        b = self._base()
        b.recursive = not a.recursive
        assert a._is_new_data_request_required(b) is True

    def test_overwrite_false_to_true_returns_true(self):
        a = self._base()
        a.overwrite = False
        b = self._base()
        b.overwrite = True
        assert a._is_new_data_request_required(b) is True

    def test_overwrite_true_to_false_returns_false(self):
        a = self._base()
        a.overwrite = True
        b = self._base()
        b.overwrite = False
        assert a._is_new_data_request_required(b) is False

    def test_different_file_list_returns_true(self):
        a = self._base()
        a.file_list = ["/l/a.png", "/l/b.png"]
        b = self._base()
        b.file_list = ["/l/a.png", "/l/c.png"]
        assert a._is_new_data_request_required(b) is True

    def test_list_after_directory_returns_true(self):
        a = self._base()
        b = self._base()
        b.file_list = ["/l/a.png"]
        assert a._is_new_data_request_required(b) is True

    def test_same_files_in_another_order_returns_false(self):
        a = self._base()
        a.file_list = ["/l/a.png", "/l/b.png"]
        b = self._base()
        b.file_list = ["/l/b.png", "/l/a.png"]
        assert a._is_new_data_request_required(b) is False


class TestUseBrowsedList:
    def test_browsed_list_becomes_the_corpus(self):
        args = CompareArgs()
        args.use_browsed_list(["/l/a.png"])
        assert args.file_list == ["/l/a.png"]

    def test_explicit_corpus_is_kept(self):
        args = CompareArgs()
        args.file_list = ["/s/x.png"]
        args.use_browsed_list(["/l/a.png"])
        assert args.file_list == ["/s/x.png"]

    def test_not_browsing_a_list_changes_nothing(self):
        args = CompareArgs()
        args.use_browsed_list(None)
        assert args.file_list == []
        assert args.file_list_setup is None

    def test_setup_comes_with_the_browsed_list(self):
        args = CompareArgs()
        args.use_browsed_list(["/l/a.png"], {"list_path": "/l/list.csv"})
        assert args.file_list_setup == {"list_path": "/l/list.csv"}

    def test_explicit_corpus_takes_no_setup(self):
        args = CompareArgs()
        args.file_list = ["/s/x.png"]
        args.use_browsed_list(["/l/a.png"], {"list_path": "/l/list.csv"})
        assert args.file_list_setup is None


class TestDefaults:
    def test_default_mode_is_group(self):
        assert CompareArgs().mode == Mode.GROUP

    def test_default_compare_mode_is_clip(self):
        assert CompareArgs().compare_mode == CompareMode.CLIP_EMBEDDING

    def test_default_recursive_is_true(self):
        assert CompareArgs().recursive is True

    def test_default_find_duplicates_is_false(self):
        assert CompareArgs().find_duplicates is False



class TestSearchOnlyReturnClosestOverride:
    def test_unset_follows_the_config(self, monkeypatch):
        from Weidr.compare.base_compare import BaseCompare
        from Weidr.utils.config import config
        monkeypatch.setattr(config, "search_only_return_closest", True)
        compare = BaseCompare.__new__(BaseCompare)
        compare.args = CompareArgs()
        assert compare.search_only_return_closest() is True

    def test_set_overrides_the_config(self, monkeypatch):
        from Weidr.compare.base_compare import BaseCompare
        from Weidr.utils.config import config
        monkeypatch.setattr(config, "search_only_return_closest", False)
        compare = BaseCompare.__new__(BaseCompare)
        compare.args = CompareArgs()
        compare.args.search_only_return_closest = True
        assert compare.search_only_return_closest() is True

    def test_clone_keeps_the_override(self):
        args = CompareArgs()
        args.search_only_return_closest = True
        assert args.clone().search_only_return_closest is True
