"""CompareHistory / CompareRunSettings persistence."""

from Weidr.compare.compare_args import CompareArgs
from Weidr.compare.compare_history import CompareHistory, CompareRunSettings, list_entry
from Weidr.files.file_list_settings import describe_setup
from Weidr.compare.compare_manager import CompareManager, CombinationLogic
from Weidr.utils.constants import CompareMode
from Weidr.utils.translations import _


def test_run_settings_round_trip_json():
    rs = CompareRunSettings(
        overwrite=True,
        store_checkpoints=True,
        use_matrix_comparison=False,
        threshold=0.88,
        counter_limit=5000,
    )
    assert CompareRunSettings.from_json(rs.to_json()) == rs


def test_history_from_json_legacy_top_level_matrix_flag():
    h = CompareHistory.from_json({
        "directory": "/tmp/pics",
        "timestamp": "2026-01-01T00:00:00",
        "instances": [],
        "combination_logic": "AND",
        "filter_dict": None,
        "use_matrix_comparison": False,
    })
    assert h is not None
    assert h.run_settings.use_matrix_comparison is False


def test_manager_snapshot_restores_run_settings():
    mgr = CompareManager()
    mgr.set_overwrite(True)
    mgr.set_store_checkpoints(True)
    mgr.set_use_matrix_comparison(False)
    mgr.set_threshold(0.91)
    mgr.set_counter_limit(1234)

    snap = mgr.snapshot(CompareArgs(base_dir="/data/photos"))
    assert snap.run_settings.use_matrix_comparison is False
    assert snap.run_settings.threshold == 0.91
    assert snap.run_settings.counter_limit == 1234

    mgr2 = CompareManager()
    mgr2.apply_snapshot(snap)
    assert mgr2.get_overwrite() is True
    assert mgr2.get_store_checkpoints() is True
    assert mgr2.get_use_matrix_comparison() is False
    assert mgr2.get_threshold() == 0.91
    assert mgr2.get_counter_limit() == 1234


def test_snapshot_stores_the_mode_name():
    mgr = CompareManager()
    mgr.set_primary_mode(CompareMode.SIZE)  # added to the instances already there
    snap = mgr.snapshot(CompareArgs(base_dir="/data/photos"))
    stored = [i["compare_mode"] for i in snap.instances]
    assert "SIZE" in stored
    assert all(name in CompareMode.__members__ for name in stored)
    assert CompareMode.SIZE.get_text() in snap.label()


def test_entry_with_a_translated_mode_label_loads():
    """Older entries hold the label of whatever locale was active."""
    entry = {
        "directory": "/tmp", "timestamp": "t", "combination_logic": "AND", "filter_dict": None,
        "instances": [{"compare_mode": "Farbanpassung", "weight": 1.0}],
    }
    h = CompareHistory.from_json(entry)
    assert h.instances == [{"compare_mode": "COLOR_MATCHING", "weight": 1.0}]
    mgr = CompareManager()
    mgr.apply_snapshot(h)
    assert mgr.compare_mode == CompareMode.COLOR_MATCHING


def test_entry_with_an_unknown_mode_still_loads():
    h = CompareHistory.from_json({
        "directory": "/tmp", "timestamp": "t", "combination_logic": "AND", "filter_dict": None,
        "instances": [{"compare_mode": "not a mode"}],
    })
    assert h.instances == [{"compare_mode": "not a mode"}]
    assert "not a mode" in h.label()


def test_file_filter_serialises_under_new_key():
    h = CompareHistory(
        directory="/tmp",
        timestamp="2026-01-01T00:00:00",
        instances=[],
        combination_logic="AND",
        filter_dict=None,
        file_filter="cats",
    )
    d = h.to_json()
    assert d["file_filter"] == "cats"
    assert "inclusion_pattern" not in d


def test_file_filter_round_trips_via_from_json():
    h = CompareHistory(
        directory="/tmp",
        timestamp="2026-01-01T00:00:00",
        instances=[],
        combination_logic="AND",
        filter_dict=None,
        file_filter="cats;!_edit",
    )
    h2 = CompareHistory.from_json(h.to_json())
    assert h2.file_filter == "cats;!_edit"


def test_legacy_inclusion_pattern_key_loads_correctly():
    d = {
        "directory": "/tmp",
        "timestamp": "2026-01-01T00:00:00",
        "instances": [],
        "combination_logic": "AND",
        "filter_dict": None,
        "inclusion_pattern": "cats",
    }
    h = CompareHistory.from_json(d)
    assert h is not None
    assert h.file_filter == "cats"


def test_file_filter_key_takes_precedence_over_legacy_key():
    d = {
        "directory": "/tmp",
        "timestamp": "2026-01-01T00:00:00",
        "instances": [],
        "combination_logic": "AND",
        "filter_dict": None,
        "file_filter": "new_value",
        "inclusion_pattern": "old_value",
    }
    h = CompareHistory.from_json(d)
    assert h.file_filter == "new_value"


def test_history_json_identity_includes_run_settings():
    h1 = CompareHistory(
        directory="/a",
        timestamp="t1",
        instances=[{"compare_mode": CompareMode.CLIP_EMBEDDING.name}],
        combination_logic=CombinationLogic.AND.value,
        filter_dict=None,
        run_settings=CompareRunSettings(use_matrix_comparison=False),
    )
    h2 = CompareHistory(
        directory="/a",
        timestamp="t2",
        instances=[{"compare_mode": CompareMode.CLIP_EMBEDDING.name}],
        combination_logic=CombinationLogic.AND.value,
        filter_dict=None,
        run_settings=CompareRunSettings(use_matrix_comparison=True),
    )
    assert h1._identity_key() != h2._identity_key()


# ----------------------------------------------------------------------
# Compares over a browsed list
# ----------------------------------------------------------------------
_SETUP = {"list_path": "/lists/shots.csv", "path_column": "path", "filter_column": None,
          "filter_value": None, "list_sort": None}


def _list_history(files, setup, timestamp="t"):
    return CompareHistory(
        directory="/cache/no_dir", timestamp=timestamp,
        instances=[{"compare_mode": CompareMode.CLIP_EMBEDDING.name}],
        combination_logic=CombinationLogic.AND.value, filter_dict=None,
        file_list=list_entry(files, setup))


def test_snapshot_records_the_browsed_list():
    args = CompareArgs(base_dir="/cache/no_dir")
    args.use_browsed_list(["/x/a.png", "/x/b.png"], dict(_SETUP))
    snap = CompareManager().snapshot(args)
    assert snap.file_list["count"] == 2
    assert snap.file_list["setup"] == _SETUP


def test_directory_snapshot_has_no_list():
    snap = CompareManager().snapshot(CompareArgs(base_dir="/data/photos"))
    assert snap.file_list is None


def test_list_entry_round_trips_via_json():
    h = _list_history(["/x/a.png"], dict(_SETUP))
    h2 = CompareHistory.from_json(h.to_json())
    assert h2.file_list == h.file_list
    assert h2._identity_key() == h._identity_key()


def test_entry_without_list_still_loads():
    h = CompareHistory.from_json({
        "directory": "/tmp", "timestamp": "t", "instances": [],
        "combination_logic": "AND", "filter_dict": None,
    })
    assert h is not None
    assert h.file_list is None


def test_two_lists_with_the_same_settings_are_kept_apart():
    other = dict(_SETUP, list_path="/lists/other.csv")
    assert (_list_history(["/x/a.png"], dict(_SETUP))._identity_key()
            != _list_history(["/x/a.png"], other)._identity_key())
    assert (_list_history(["/x/a.png"], None)._identity_key()
            != _list_history(["/x/b.png"], None)._identity_key())


def test_a_setup_is_the_same_entry_when_its_files_change():
    assert (_list_history(["/x/a.png"], dict(_SETUP), "t1")._identity_key()
            == _list_history(["/x/a.png", "/x/b.png"], dict(_SETUP), "t2")._identity_key())


def test_label_names_the_list_setup():
    label = _list_history(["/x/a.png"], dict(_SETUP)).label()
    assert label.startswith(_("File list: {0}").format(describe_setup(_SETUP)))
    assert "no_dir" not in label


def test_label_of_a_list_without_setup_gives_its_size():
    label = _list_history(["/x/a.png", "/x/b.png"], None).label()
    assert label.startswith(_("File list of {0} files").format(2))
