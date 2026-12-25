"""Lists open at the last store are reopened by AppWindow._restore_secondary_windows:
the main window's in place, a secondary's passed to the window restored for its
directory, and list windows without a directory reopened as new windows.

Driven on a stub, like the restore tests in test_large_directory_broker.py."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from Weidr.files.file_list_settings import OPEN_LISTS_KEY, list_state
from Weidr.files.file_list_source import ListSort, build_file_list

EXTS = (".png",)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """A CSV list of two PNGs; returns a function storing open-list entries."""
    import Weidr.utils.app_info_cache as aic
    from Weidr.utils.config import config

    monkeypatch.setattr(config, "file_types", [".png"])
    data = tmp_path / "data"
    data.mkdir()
    paths = []
    for name in ("a.png", "b.png"):
        Image.new("RGB", (4, 4)).save(data / name, format="PNG")
        paths.append(str(data / name))
    csv_path = tmp_path / "list.csv"
    csv_path.write_text("path\n" + "".join(p + "\n" for p in paths),
                        encoding="utf-8", newline="")
    state = list_state(build_file_list(str(csv_path), EXTS), ListSort(None, True))

    def store(*windows):
        aic.app_info_cache.set_meta(OPEN_LISTS_KEY, [
            dict(state, secondary=secondary, base_dir=base_dir)
            for secondary, base_dir in windows])
        return paths

    return store


@pytest.fixture
def restore(monkeypatch):
    """Run the real restore on a stub; returns (opened windows, main window lists)."""
    from Weidr.ui.app_window.app_window import AppWindow

    opened: list = []
    monkeypatch.setattr(
        "Weidr.ui.app_window.window_manager.WindowManager.add_secondary_window",
        staticmethod(lambda *a, **k: opened.append((a[0] if a else None, k))),
    )
    monkeypatch.setattr(
        "Weidr.ui.app_window.app_window.QTimer",
        SimpleNamespace(singleShot=lambda ms, fn: None),
    )
    main_lists: list = []

    def run(pending_dirs):
        stub = SimpleNamespace(
            _pending_restore_dirs=list(pending_dirs),
            _refocus_primary=lambda: None,
            open_file_list=lambda fl, ls=None: main_lists.append((fl, ls)),
        )
        AppWindow._restore_secondary_windows(stub)
        return opened, main_lists

    return run


def test_nothing_saved_restores_windows_as_before(restore):
    opened, main_lists = restore(["/x/a"])
    assert opened == [("/x/a", {})]
    assert main_lists == []


def test_main_window_list_is_reopened(saved, restore):
    paths = saved((False, "/base"))
    opened, main_lists = restore([])
    assert opened == []
    file_list, list_sort = main_lists[0]
    assert file_list.paths == paths
    assert list_sort == ListSort(None, True)


def test_secondary_with_a_directory_gets_its_list(saved, restore):
    paths = saved((True, "/x/a"))
    opened, _main = restore(["/x/a", "/x/b"])
    assert [d for d, _k in opened] == ["/x/a", "/x/b"]
    assert opened[0][1]["loaded_file_list"].paths == paths
    assert opened[0][1]["list_sort"] == ListSort(None, True)
    assert opened[1][1] == {}


def test_list_window_without_a_directory_is_reopened(saved, restore):
    paths = saved((True, None))
    opened, _main = restore([])
    assert len(opened) == 1
    base_dir, kwargs = opened[0]
    assert base_dir is None
    assert kwargs["loaded_file_list"].paths == paths


def test_secondary_whose_directory_was_not_restored_loses_its_list(saved, restore):
    saved((True, "/declined"))
    opened, _main = restore([])
    assert opened == []
