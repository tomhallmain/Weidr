"""Utils.remove_path with a trash folder on another drive: os.rename fails with
EXDEV (WinError 17 on Windows), and the move falls back to copy-then-remove."""
import errno
import os

import pytest

from Weidr.utils.utils import Utils


@pytest.fixture
def cross_drive(monkeypatch):
    """os.rename fails as it does between drives."""
    def rename(src, dst):
        raise OSError(errno.EXDEV, "The system cannot move the file to a different disk drive")
    monkeypatch.setattr(os, "rename", rename)


@pytest.fixture
def dirs(tmp_path):
    work = tmp_path / "work"
    trash = tmp_path / "trash"
    work.mkdir()
    trash.mkdir()
    return work, trash


def test_same_drive_file_is_moved(dirs):
    work, trash = dirs
    src = work / "a.png"
    src.write_bytes(b"data")
    Utils.remove_path(str(src), trash_folder=str(trash))
    assert not src.exists()
    assert (trash / "a.png").read_bytes() == b"data"


def test_cross_drive_file_is_copied_then_removed(dirs, cross_drive):
    work, trash = dirs
    src = work / "a.png"
    src.write_bytes(b"data")
    Utils.remove_path(str(src), trash_folder=str(trash))
    assert not src.exists()
    assert (trash / "a.png").read_bytes() == b"data"


def test_cross_drive_directory_is_copied_then_removed(dirs, cross_drive):
    work, trash = dirs
    src = work / "sub"
    (src / "inner").mkdir(parents=True)
    (src / "inner" / "b.png").write_bytes(b"b")
    Utils.remove_path(str(src), trash_folder=str(trash), is_directory=True)
    assert not src.exists()
    assert (trash / "sub" / "inner" / "b.png").read_bytes() == b"b"


def test_cross_drive_existing_trash_file_is_not_overwritten(dirs, cross_drive):
    work, trash = dirs
    src = work / "a.png"
    src.write_bytes(b"new")
    (trash / "a.png").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        Utils.remove_path(str(src), trash_folder=str(trash))
    assert src.read_bytes() == b"new"
    assert (trash / "a.png").read_bytes() == b"old"


def test_cross_drive_failed_copy_leaves_source_and_no_partial(dirs, cross_drive, monkeypatch):
    work, trash = dirs
    src = work / "a.png"
    src.write_bytes(b"data")

    def failing_copy(s, d, **kwargs):
        with open(d, "wb") as f:
            f.write(b"da")
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr("shutil.copy2", failing_copy)
    with pytest.raises(OSError):
        Utils.remove_path(str(src), trash_folder=str(trash))
    assert src.read_bytes() == b"data"
    assert not (trash / "a.png").exists()


def test_cross_drive_failed_source_removal_removes_the_copy(dirs, cross_drive, monkeypatch):
    work, trash = dirs
    src = work / "a.png"
    src.write_bytes(b"data")
    real_remove = os.remove

    def remove(path):
        if os.path.normpath(path) == os.path.normpath(str(src)):
            raise PermissionError(errno.EACCES, "in use", path)
        real_remove(path)
    monkeypatch.setattr(os, "remove", remove)
    with pytest.raises(PermissionError):
        Utils.remove_path(str(src), trash_folder=str(trash))
    assert src.read_bytes() == b"data"
    assert not (trash / "a.png").exists()


def test_other_rename_errors_are_raised(dirs, monkeypatch):
    work, trash = dirs
    src = work / "a.png"
    src.write_bytes(b"data")

    def rename(s, d):
        raise PermissionError(errno.EACCES, "in use")
    monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(PermissionError):
        Utils.remove_path(str(src), trash_folder=str(trash))
    assert src.exists()
    assert not (trash / "a.png").exists()
