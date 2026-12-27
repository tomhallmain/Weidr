"""FileBrowser taking over a file renamed by the app."""

import os

import pytest

from Weidr.files.file_browser import FileBrowser
from Weidr.utils.constants import Sort, SortBy
from Weidr.utils.path_utils import PathRename


@pytest.fixture
def directory(tmp_path):
    path = tmp_path / "media"
    path.mkdir()
    for name in ("a.png", "b.png", "c.png"):
        (path / name).write_bytes(b"x")
    return str(path)


def _names(browser):
    return [os.path.basename(f) for f in browser.get_files()]


def _rename(browser, directory, old, new):
    rename = PathRename(os.path.join(directory, old), os.path.join(directory, new))
    os.rename(rename.old_path, rename.new_path)
    browser.follow_rename(rename)


@pytest.fixture
def browser(directory):
    browser = FileBrowser(directory=directory, sort_by=SortBy.NAME)
    browser.refresh()
    return browser


def test_cursor_follows_the_file_to_its_new_position(browser, directory):
    browser.go_to_file(os.path.join(directory, "a.png"))
    _rename(browser, directory, "a.png", "z.png")
    assert _names(browser) == ["b.png", "c.png", "z.png"]
    assert browser.current_file() == os.path.join(directory, "z.png")


def test_cursor_stays_on_another_file(browser, directory):
    browser.go_to_file(os.path.join(directory, "b.png"))
    _rename(browser, directory, "a.png", "z.png")
    assert browser.current_file() == os.path.join(directory, "b.png")


def test_random_order_is_kept(browser, directory):
    browser.sort = Sort.RANDOM
    browser.filepaths = [os.path.join(directory, n) for n in ("c.png", "a.png", "b.png")]
    _rename(browser, directory, "a.png", "z.png")
    assert _names(browser) == ["c.png", "z.png", "b.png"]


def test_explicit_list_keeps_the_file(browser, directory):
    browser.enable_explicit_file_list([os.path.join(directory, n) for n in ("a.png", "c.png")])
    _rename(browser, directory, "a.png", "z.png")
    browser.refresh()
    assert sorted(_names(browser)) == ["c.png", "z.png"]


class TestFilterExcludingTheNewName:
    @pytest.fixture(autouse=True)
    def _filtered(self, directory):
        for name in ("keep1.png", "keep2.png", "keep3.png"):
            with open(os.path.join(directory, name), "wb") as f:
                f.write(b"x")
        self.browser = FileBrowser(directory=directory, filter="keep*", sort_by=SortBy.NAME)
        self.browser.refresh()
        self.browser.go_to_file(os.path.join(directory, "keep2.png"))
        _rename(self.browser, directory, "keep2.png", "other.png")
        self.renamed = os.path.join(directory, "other.png")

    def test_stays_current_across_the_periodic_refresh(self):
        assert self.browser.is_kept_despite_filter()
        self.browser.refresh(refresh_cursor=False, file_check=True)
        assert self.browser.current_file() == self.renamed

    def test_is_gone_after_moving_on(self, directory):
        self.browser.go_to_file(os.path.join(directory, "keep1.png"))
        self.browser.refresh(refresh_cursor=False, file_check=True)
        assert _names(self.browser) == ["keep1.png", "keep3.png"]
        assert self.browser.current_file() == os.path.join(directory, "keep1.png")

    def test_a_matching_new_name_is_not_kept_specially(self, directory):
        self.browser.go_to_file(os.path.join(directory, "keep1.png"))
        _rename(self.browser, directory, "keep1.png", "keep9.png")
        assert not self.browser.is_kept_despite_filter()
