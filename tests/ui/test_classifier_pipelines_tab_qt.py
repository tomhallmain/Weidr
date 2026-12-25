"""
UI tests for ClassifierPipelinesTab (Phase 4a).

These tests cover what the unit tests in test_classifier_pipelines_manager.py
cannot: widget construction, row rendering, and the tab methods that mutate
the manager and rebuild the UI.

qt_alert calls are monkeypatched to a no-op so QMessageBox.exec() never
blocks the test runner.

Run with:
    pytest tests/ui/test_classifier_pipelines_tab_qt.py -v
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QCheckBox

from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.classifier_pipeline import (
    ClassifierPipeline,
    ClassifierPipelines,
    EmbeddingCondition,
    NodeOutcome,
    OutcomeType,
    PipelineNode,
    PrevalidationPipeline,
)
from Weidr.files.directory_profile import DirectoryProfile
from Weidr.ui.compare.classifier_pipelines_tab_qt import ClassifierPipelinesTab


# ---------------------------------------------------------------------------
# File-level isolation
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_editor_window():
    """Ensure the class-level editor window reference is cleared before/after
    each test regardless of whether reset_app_globals manages to import the
    module (it uses try/except, so this is belt-and-suspenders)."""
    ClassifierPipelinesTab._editor_window = None
    yield
    ClassifierPipelinesTab._editor_window = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeActions:
    current_media_path = None


def _make_pipeline(name: str, is_active: bool = True) -> ClassifierPipeline:
    p = ClassifierPipeline(name=name, is_active=is_active)
    cond = EmbeddingCondition(positives=["cat"], negatives=[], threshold=0.3)
    node = PipelineNode(
        name="n1",
        condition=cond,
        on_match=NodeOutcome(OutcomeType.ACCEPT),
        on_no_match=NodeOutcome(OutcomeType.REJECT),
    )
    p.nodes = [node]
    return p


def _make_tab(qtbot, actions=None) -> ClassifierPipelinesTab:
    tab = ClassifierPipelinesTab(None, actions or _FakeActions())
    qtbot.addWidget(tab)
    return tab


def _make_prevalidation_pipeline(
    name: str, is_active: bool = True, profile_name: str | None = None
) -> PrevalidationPipeline:
    return PrevalidationPipeline(name=name, is_active=is_active, profile_name=profile_name)


def _row_count(tab: ClassifierPipelinesTab) -> int:
    """Pipeline rows only (excludes header row; works with the single QGridLayout)."""
    grid_item = tab._scroll_layout.itemAt(0)
    if grid_item is None:
        return 0
    grid = grid_item.layout()
    if grid is None:
        return 0
    return max(0, grid.rowCount() - 1)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestTabConstruction:
    def test_tab_constructs_with_no_pipelines(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        assert tab is not None

    def test_tab_constructs_with_pipelines(self, qtbot, isolated_singletons):
        ClassifierPipelines.add_pipeline(_make_pipeline("a"))
        ClassifierPipelines.add_pipeline(_make_pipeline("b"))
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        assert _row_count(tab) == 2

    def test_empty_tab_has_header_and_stretch_only(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        # layout: header (1) + stretch (1) = 2
        assert tab._scroll_layout.count() == 2


# ---------------------------------------------------------------------------
# Row rendering
# ---------------------------------------------------------------------------

class TestRowRendering:
    def test_row_count_matches_pipeline_count(self, qtbot, isolated_singletons):
        for i in range(3):
            ClassifierPipelines.add_pipeline(_make_pipeline(f"pipe_{i}"))
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        assert _row_count(tab) == 3

    def test_active_checkbox_reflects_pipeline_state(self, qtbot, isolated_singletons):
        ClassifierPipelines.add_pipeline(_make_pipeline("active_one", is_active=True))
        ClassifierPipelines.add_pipeline(_make_pipeline("inactive_one", is_active=False))
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        grid = tab._scroll_layout.itemAt(0).layout()
        # Grid row 0 is header; row 1 is the first pipeline
        first_checkbox = grid.itemAtPosition(1, ClassifierPipelinesTab._COL_ACTIVE).widget()
        assert isinstance(first_checkbox, QCheckBox)
        assert first_checkbox.isChecked() is True

    def test_prevalidation_type_label_shown(self, qtbot, isolated_singletons):
        from PySide6.QtWidgets import QLabel
        from Weidr.utils.translations import _
        pv = PrevalidationPipeline(profile_name="portraits")
        pv.name = "pv_pipe"
        ClassifierPipelines.add_pipeline(pv)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        grid = tab._scroll_layout.itemAt(0).layout()
        type_lbl = grid.itemAtPosition(1, ClassifierPipelinesTab._COL_TYPE).widget()
        assert isinstance(type_lbl, QLabel)
        assert type_lbl.text() == _("Prevalidation")

    def test_general_type_label_shown(self, qtbot, isolated_singletons):
        from PySide6.QtWidgets import QLabel
        from Weidr.utils.translations import _
        ClassifierPipelines.add_pipeline(_make_pipeline("gen_pipe"))
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        grid = tab._scroll_layout.itemAt(0).layout()
        type_lbl = grid.itemAtPosition(1, ClassifierPipelinesTab._COL_TYPE).widget()
        assert isinstance(type_lbl, QLabel)
        assert type_lbl.text() == _("General")


# ---------------------------------------------------------------------------
# refresh()
# ---------------------------------------------------------------------------

class TestRefresh:
    def test_refresh_adds_new_row(self, qtbot, isolated_singletons):
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        assert _row_count(tab) == 0
        ClassifierPipelines.add_pipeline(_make_pipeline("new_one"))
        ClassifierPipelines.store()
        tab.refresh()
        assert _row_count(tab) == 1

    def test_refresh_removes_deleted_row(self, qtbot, isolated_singletons):
        p = _make_pipeline("removable")
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        assert _row_count(tab) == 1
        ClassifierPipelines.remove_pipeline("removable")
        ClassifierPipelines.store()  # persist removal so load() sees explicit []
        tab.refresh()
        assert _row_count(tab) == 0

    def test_refresh_reloads_from_cache(self, qtbot, isolated_singletons):
        p = _make_pipeline("cached")
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)  # load() restores from cache: 1 pipeline
        assert _row_count(tab) == 1
        # Clear in-memory; refresh() should reload from cache
        ClassifierPipelines.pipelines = []
        tab.refresh()
        assert _row_count(tab) == 1


# ---------------------------------------------------------------------------
# _toggle_active
# ---------------------------------------------------------------------------

class TestToggleActive:
    def test_toggle_active_sets_attribute(self, qtbot, isolated_singletons):
        p = _make_pipeline("toggle_me", is_active=True)
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)
        tab._toggle_active(p, False)
        assert p.is_active is False

    def test_toggle_active_stores_to_cache(self, qtbot, isolated_singletons):
        p = _make_pipeline("store_test", is_active=True)
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        # _make_tab calls load(), replacing p with a freshly-deserialized object;
        # fetch the live reference so _toggle_active modifies the right instance.
        live_p = ClassifierPipelines.get_pipeline_by_name("store_test")
        assert live_p is not None
        tab._toggle_active(live_p, False)
        # Reload from cache and verify
        ClassifierPipelines.load()
        reloaded = ClassifierPipelines.get_pipeline_by_name("store_test")
        assert reloaded is not None
        assert reloaded.is_active is False

    def test_toggle_active_true(self, qtbot, isolated_singletons):
        p = _make_pipeline("activate_me", is_active=False)
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)
        tab._toggle_active(p, True)
        assert p.is_active is True


# ---------------------------------------------------------------------------
# _copy
# ---------------------------------------------------------------------------

class TestCopy:
    def test_copy_adds_pipeline(self, qtbot, isolated_singletons):
        p = _make_pipeline("original")
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._copy(p)
        assert len(ClassifierPipelines.get_all_pipelines()) == 2

    def test_copy_name_contains_copy(self, qtbot, isolated_singletons):
        p = _make_pipeline("source")
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._copy(p)
        names = [pip.name for pip in ClassifierPipelines.get_all_pipelines()]
        copies = [n for n in names if n != "source"]
        assert len(copies) == 1
        assert "copy" in copies[0].lower() or "source" in copies[0]

    def test_copy_avoids_name_collision(self, qtbot, isolated_singletons):
        p = _make_pipeline("base")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)
        tab._copy(p)
        tab._copy(p)
        names = [pip.name for pip in ClassifierPipelines.get_all_pipelines()]
        # All names must be unique
        assert len(names) == len(set(names))

    def test_copy_rebuilds_rows(self, qtbot, isolated_singletons):
        p = _make_pipeline("rebuild_test")
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        assert _row_count(tab) == 1
        tab._copy(p)
        assert _row_count(tab) == 2

    def test_copy_stores_to_cache(self, qtbot, isolated_singletons):
        p = _make_pipeline("dup_store")
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._copy(p)
        ClassifierPipelines.pipelines = []
        ClassifierPipelines.load()
        assert len(ClassifierPipelines.get_all_pipelines()) == 2


# ---------------------------------------------------------------------------
# _delete
# ---------------------------------------------------------------------------

class TestDelete:
    def test_delete_removes_pipeline(self, qtbot, isolated_singletons):
        p = _make_pipeline("to_delete")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)
        tab._delete(p)
        assert ClassifierPipelines.get_pipeline_by_name("to_delete") is None

    def test_delete_rebuilds_rows(self, qtbot, isolated_singletons):
        p = _make_pipeline("rebuild_del")
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        assert _row_count(tab) == 1
        tab._delete(p)
        assert _row_count(tab) == 0

    def test_delete_stores_to_cache(self, qtbot, isolated_singletons):
        p = _make_pipeline("del_store")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)
        tab._delete(p)
        ClassifierPipelines.pipelines = []
        ClassifierPipelines.load()
        assert ClassifierPipelines.get_pipeline_by_name("del_store") is None

    def test_delete_one_of_several(self, qtbot, isolated_singletons):
        a = _make_pipeline("keep_a")
        b = _make_pipeline("delete_b")
        c = _make_pipeline("keep_c")
        for pip in (a, b, c):
            ClassifierPipelines.add_pipeline(pip)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._delete(b)
        remaining = [p.name for p in ClassifierPipelines.get_all_pipelines()]
        assert remaining == ["keep_a", "keep_c"]


# ---------------------------------------------------------------------------
# Prevalidation-cache eviction parity with PrevalidationsTab (Defect 2/3 fix):
# PrevalidationPipeline mutations must evict the same cache a Prevalidation
# would, via the same shared ClassifierActionsManager helpers. Plain
# (non-prevalidation) ClassifierPipeline mutations must never touch it.
# ---------------------------------------------------------------------------

class TestPrevalidationCacheEvictionOnToggle:
    def test_toggle_profile_scoped_pipeline_evicts_targeted_dirs(self, qtbot, isolated_singletons, monkeypatch):
        DirectoryProfile.directory_profiles.append(
            DirectoryProfile(name="prof", directories=["/a", "/b"])
        )
        p = _make_prevalidation_pipeline("pv_toggle", profile_name="prof")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        targeted = []
        monkeypatch.setattr(
            ClassifierActionsManager, "invalidate_for_directories",
            lambda dirs, **kw: targeted.append((dirs, kw)),
        )
        tab._toggle_active(p, False)
        assert targeted == [({"/a", "/b"}, {"evict_buckets": False})]

    def test_toggle_global_pipeline_evicts_session_cache_only(self, qtbot, isolated_singletons, monkeypatch):
        p = _make_prevalidation_pipeline("pv_global_toggle")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        called = []
        monkeypatch.setattr(
            ClassifierActionsManager, "invalidate_session_cache_only",
            lambda: called.append(1),
        )
        tab._toggle_active(p, False)
        assert called == [1]

    def test_toggle_action_pipeline_triggers_no_eviction(self, qtbot, isolated_singletons, monkeypatch):
        """A plain ClassifierPipeline never gates prevalidation, so toggling
        it must never touch the prevalidation cache at all."""
        p = _make_pipeline("action_toggle")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        called = []
        monkeypatch.setattr(
            ClassifierActionsManager, "invalidate_for_directories",
            lambda *a, **kw: called.append("targeted"),
        )
        monkeypatch.setattr(
            ClassifierActionsManager, "invalidate_session_cache_only",
            lambda: called.append("session"),
        )
        tab._toggle_active(p, False)
        assert called == []


class TestPrevalidationCacheEvictionOnCopy:
    def test_copy_prevalidation_pipeline_triggers_full_eviction(self, qtbot, isolated_singletons, monkeypatch):
        p = _make_prevalidation_pipeline("pv_copy_src", profile_name="prof")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        cleared = []
        monkeypatch.setattr(
            ClassifierActionsManager, "clear_prevalidation_result_cache",
            lambda: cleared.append(1),
        )
        tab._copy(p)
        assert cleared == [1]

    def test_copy_action_pipeline_triggers_no_eviction(self, qtbot, isolated_singletons, monkeypatch):
        p = _make_pipeline("action_copy_src")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        cleared = []
        monkeypatch.setattr(
            ClassifierActionsManager, "clear_prevalidation_result_cache",
            lambda: cleared.append(1),
        )
        tab._copy(p)
        assert cleared == []


class TestPrevalidationCacheEvictionOnDelete:
    def test_delete_profile_scoped_pipeline_evicts_its_own_dirs(self, qtbot, isolated_singletons, monkeypatch):
        DirectoryProfile.directory_profiles.append(
            DirectoryProfile(name="prof", directories=["/x", "/y"])
        )
        p = _make_prevalidation_pipeline("pv_delete", profile_name="prof")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        targeted = []
        monkeypatch.setattr(
            ClassifierActionsManager, "invalidate_for_directories",
            lambda dirs, **kw: targeted.append(dirs),
        )
        tab._delete(p)
        assert targeted == [{"/x", "/y"}]

    def test_delete_global_pipeline_triggers_no_eviction(self, qtbot, isolated_singletons, monkeypatch):
        p = _make_prevalidation_pipeline("pv_global_delete")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        called = []
        monkeypatch.setattr(
            ClassifierActionsManager, "invalidate_for_directories",
            lambda *a, **kw: called.append(1),
        )
        monkeypatch.setattr(
            ClassifierActionsManager, "clear_prevalidation_result_cache",
            lambda: called.append(1),
        )
        tab._delete(p)
        assert called == []

    def test_delete_action_pipeline_triggers_no_eviction(self, qtbot, isolated_singletons, monkeypatch):
        p = _make_pipeline("action_delete")
        ClassifierPipelines.add_pipeline(p)
        tab = _make_tab(qtbot)

        called = []
        monkeypatch.setattr(
            ClassifierActionsManager, "invalidate_for_directories",
            lambda *a, **kw: called.append(1),
        )
        monkeypatch.setattr(
            ClassifierActionsManager, "clear_prevalidation_result_cache",
            lambda: called.append(1),
        )
        tab._delete(p)
        assert called == []


# ---------------------------------------------------------------------------
# _move_down
# ---------------------------------------------------------------------------

class TestMoveDown:
    def test_move_down_reorders_pipelines(self, qtbot, isolated_singletons):
        a = _make_pipeline("alpha")
        b = _make_pipeline("beta")
        ClassifierPipelines.add_pipeline(a)
        ClassifierPipelines.add_pipeline(b)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._move_down(0, a)
        names = [p.name for p in ClassifierPipelines.get_all_pipelines()]
        assert names == ["beta", "alpha"]

    def test_move_down_last_item_is_noop(self, qtbot, isolated_singletons):
        a = _make_pipeline("first")
        b = _make_pipeline("last")
        ClassifierPipelines.add_pipeline(a)
        ClassifierPipelines.add_pipeline(b)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._move_down(1, b)
        names = [p.name for p in ClassifierPipelines.get_all_pipelines()]
        assert names == ["first", "last"]

    def test_move_down_rebuilds_rows(self, qtbot, isolated_singletons):
        a = _make_pipeline("m1")
        b = _make_pipeline("m2")
        ClassifierPipelines.add_pipeline(a)
        ClassifierPipelines.add_pipeline(b)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._move_down(0, a)
        assert _row_count(tab) == 2

    def test_move_down_stores_to_cache(self, qtbot, isolated_singletons):
        a = _make_pipeline("mv_a")
        b = _make_pipeline("mv_b")
        ClassifierPipelines.add_pipeline(a)
        ClassifierPipelines.add_pipeline(b)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        tab._move_down(0, a)
        ClassifierPipelines.pipelines = []
        ClassifierPipelines.load()
        names = [p.name for p in ClassifierPipelines.get_all_pipelines()]
        assert names == ["mv_b", "mv_a"]


# ---------------------------------------------------------------------------
# _load_demo
# ---------------------------------------------------------------------------

class TestLoadDemo:
    def test_load_demo_inserts_pipeline(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        assert len(ClassifierPipelines.get_all_pipelines()) == 0
        tab._load_demo()
        assert len(ClassifierPipelines.get_all_pipelines()) == 1

    def test_load_demo_rebuilds_rows(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        assert _row_count(tab) == 0
        tab._load_demo()
        assert _row_count(tab) == 1

    def test_load_demo_stores_to_cache(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        tab._load_demo()
        ClassifierPipelines.pipelines = []
        ClassifierPipelines.load()
        assert len(ClassifierPipelines.get_all_pipelines()) == 1

    def test_load_demo_twice_deduplicates_name(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        tab._load_demo()
        tab._load_demo()
        names = [p.name for p in ClassifierPipelines.get_all_pipelines()]
        assert len(names) == len(set(names)), f"Duplicate names: {names}"
        assert len(names) == 2

    def test_load_demo_is_inactive(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        tab._load_demo()
        demo = ClassifierPipelines.get_all_pipelines()[0]
        assert demo.is_active is False


# ---------------------------------------------------------------------------
# JSON import / export and examples
# ---------------------------------------------------------------------------

def _capture_alerts(monkeypatch) -> list:
    """Patch the tab's qt_alert; returns the list of (message, kind) shown."""
    import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
    shown: list = []
    monkeypatch.setattr(_mod, "qt_alert",
                        lambda _parent, _title, msg, kind="info": shown.append((msg, kind)))
    return shown


def _patch_save_dialog(monkeypatch, chosen_path: str) -> None:
    """Replace the tab's QFileDialog with a stand-in whose save dialog
    returns *chosen_path* ("" = cancelled)."""
    import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod

    class _Dialog:
        @staticmethod
        def getSaveFileName(*_args, **_kwargs):
            return chosen_path, ""

    monkeypatch.setattr(_mod, "QFileDialog", _Dialog)


class TestImportExport:
    def test_import_file_adds_pipeline_inactive(self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        shown = _capture_alerts(monkeypatch)
        path = tmp_path / "p.json"
        ClassifierPipelines.write_json_file(_make_pipeline("imported", is_active=True), str(path))
        tab = _make_tab(qtbot)
        tab._import_file(str(path))
        (p,) = ClassifierPipelines.get_all_pipelines()
        assert p.name == "imported"
        assert p.is_active is False
        assert _row_count(tab) == 1
        assert shown and shown[0][1] == "info"

    def test_import_file_stores_to_cache(self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        _capture_alerts(monkeypatch)
        path = tmp_path / "p.json"
        ClassifierPipelines.write_json_file(_make_pipeline("imported"), str(path))
        _make_tab(qtbot)._import_file(str(path))
        ClassifierPipelines.pipelines = []
        ClassifierPipelines.load()
        assert [p.name for p in ClassifierPipelines.get_all_pipelines()] == ["imported"]

    def test_import_file_deduplicates_name(self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        _capture_alerts(monkeypatch)
        ClassifierPipelines.add_pipeline(_make_pipeline("same"))
        ClassifierPipelines.store()  # the tab reloads the list from the cache
        path = tmp_path / "p.json"
        ClassifierPipelines.write_json_file(_make_pipeline("same"), str(path))
        _make_tab(qtbot)._import_file(str(path))
        assert [p.name for p in ClassifierPipelines.get_all_pipelines()] == ["same", "same (2)"]

    def test_import_invalid_file_adds_nothing_and_reports_error(
            self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        shown = _capture_alerts(monkeypatch)
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        _make_tab(qtbot)._import_file(str(path))
        assert ClassifierPipelines.get_all_pipelines() == []
        assert shown and shown[0][1] == "error"

    def test_import_reports_validation_problems(self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        from Weidr.compare.classifier_pipeline import NodeResultCondition
        from Weidr.utils.translations import _
        shown = _capture_alerts(monkeypatch)
        p = _make_pipeline("broken")
        p.nodes[0].condition = NodeResultCondition(node_name="missing")
        path = tmp_path / "p.json"
        ClassifierPipelines.write_json_file(p, str(path))
        _make_tab(qtbot)._import_file(str(path))
        assert len(ClassifierPipelines.get_all_pipelines()) == 1
        msg, kind = shown[0]
        assert kind == "warning"
        assert _("Node {0}: NodeResultCondition references {1} which is not a prior node.").format(
            "n1", "missing") in msg

    def test_export_writes_readable_file(self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        target = tmp_path / "out.json"
        _patch_save_dialog(monkeypatch, str(target))
        tab = _make_tab(qtbot)
        tab._export(_make_pipeline("exported"))
        (p,) = ClassifierPipelines.read_json_file(str(target))
        assert p.name == "exported"

    def test_export_cancelled_writes_nothing(self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        _patch_save_dialog(monkeypatch, "")
        _make_tab(qtbot)._export(_make_pipeline("exported"))
        assert list(tmp_path.glob("*.json")) == []

    def test_example_menu_lists_every_example_file(self, qtbot, isolated_singletons):
        tab = _make_tab(qtbot)
        tab._populate_example_menu()
        labels = [a.text() for a in tab._example_menu.actions()]
        expected = [p.name for path in ClassifierPipelines.list_example_files()
                    for p in ClassifierPipelines.read_json_file(path)]
        assert labels == expected
        assert len(labels) >= 2

    def test_example_menu_action_imports_example(self, qtbot, isolated_singletons, monkeypatch):
        _capture_alerts(monkeypatch)
        tab = _make_tab(qtbot)
        tab._populate_example_menu()
        tab._example_menu.actions()[0].trigger()
        (p,) = ClassifierPipelines.get_all_pipelines()
        assert p.is_active is False


# ---------------------------------------------------------------------------
# Profile dropdown persistence
# ---------------------------------------------------------------------------

class TestProfileDropdownPersistence:
    def _add_profiles(self, names):
        from Weidr.files.directory_profile import DirectoryProfile
        for name in names:
            DirectoryProfile.directory_profiles.append(
                DirectoryProfile(name=name, directories=[])
            )

    def test_profile_combo_populated_from_profiles(self, qtbot, isolated_singletons):
        self._add_profiles(["Alpha", "Beta"])
        tab = _make_tab(qtbot)
        items = [tab._profile_combo.itemText(i) for i in range(tab._profile_combo.count())]
        assert "Alpha" in items
        assert "Beta" in items

    def test_initial_selection_restored_from_cache(self, qtbot, isolated_singletons):
        from Weidr.ui.compare.classifier_pipelines_tab_qt import _PROFILE_CACHE_KEY
        self._add_profiles(["X", "Y", "Z"])
        isolated_singletons.set_meta(_PROFILE_CACHE_KEY, "Y")
        tab = _make_tab(qtbot)
        assert tab._profile_combo.currentText() == "Y"

    def test_missing_cached_profile_falls_back_to_first(self, qtbot, isolated_singletons):
        from Weidr.ui.compare.classifier_pipelines_tab_qt import _PROFILE_CACHE_KEY
        self._add_profiles(["P1", "P2"])
        isolated_singletons.set_meta(_PROFILE_CACHE_KEY, "DoesNotExist")
        tab = _make_tab(qtbot)
        assert tab._profile_combo.currentText() == "P1"

    def test_selection_change_updates_cache(self, qtbot, isolated_singletons):
        from Weidr.ui.compare.classifier_pipelines_tab_qt import _PROFILE_CACHE_KEY
        self._add_profiles(["A", "B", "C"])
        tab = _make_tab(qtbot)
        tab._profile_combo.setCurrentText("C")
        assert isolated_singletons.get_meta(_PROFILE_CACHE_KEY) == "C"

    def test_empty_cache_does_not_change_selection(self, qtbot, isolated_singletons):
        self._add_profiles(["First", "Second"])
        tab = _make_tab(qtbot)
        assert tab._profile_combo.currentIndex() == 0


# ---------------------------------------------------------------------------
# _run_on_profile — confirmation message content
# ---------------------------------------------------------------------------

class TestRunOnProfile:
    """Tests for the confirmation dialog content in _run_on_profile.

    qt_alert is patched to capture the message without showing a real dialog.
    The worker (_run_pipeline_worker / QThread) is never started because we
    either patch qt_alert to return False (cancel) or intercept before it
    reaches the worker.
    """

    def _setup(self, qtbot, monkeypatch, isolated_singletons, profile_name="TestProfile",
               directories=None, seed_category="", category_map=None):
        """Create a tab with one profile and return (tab, pipeline, captured_msgs)."""
        from Weidr.files.directory_profile import DirectoryProfile
        profile = DirectoryProfile(
            name=profile_name,
            directories=directories or ["/some/dir"],
        )
        DirectoryProfile.directory_profiles.append(profile)

        pipeline = _make_pipeline("MyPipeline")
        pipeline.seed_category = seed_category
        if category_map is not None:
            pipeline.category_map = category_map
        ClassifierPipelines.add_pipeline(pipeline)
        ClassifierPipelines.store()

        captured: list[str] = []

        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        def _fake_alert(_parent, _title, msg, kind="info"):
            captured.append(msg)
            return False  # always cancel — prevents worker from starting
        monkeypatch.setattr(_mod, "qt_alert", _fake_alert)

        tab = _make_tab(qtbot)
        tab._profile_combo.setCurrentText(profile_name)
        return tab, pipeline, captured

    def test_confirmation_contains_pipeline_name(self, qtbot, monkeypatch, isolated_singletons):
        tab, pipeline, captured = self._setup(qtbot, monkeypatch, isolated_singletons)
        tab._run_on_profile(pipeline)
        assert len(captured) == 1
        assert "MyPipeline" in captured[0]

    def test_confirmation_contains_profile_name(self, qtbot, monkeypatch, isolated_singletons):
        tab, pipeline, captured = self._setup(qtbot, monkeypatch, isolated_singletons)
        tab._run_on_profile(pipeline)
        assert "TestProfile" in captured[0]

    def test_confirmation_contains_directories(self, qtbot, monkeypatch, isolated_singletons):
        tab, pipeline, captured = self._setup(
            qtbot, monkeypatch, isolated_singletons, directories=["/dir/a", "/dir/b"]
        )
        tab._run_on_profile(pipeline)
        assert "/dir/a" in captured[0]
        assert "/dir/b" in captured[0]

    def test_seed_category_shown_when_set(self, qtbot, monkeypatch, isolated_singletons):
        tab, pipeline, captured = self._setup(
            qtbot, monkeypatch, isolated_singletons,
            seed_category="Apple",
            category_map={"Apple": "_apple", "Banana": "_banana"},
        )
        tab._run_on_profile(pipeline)
        assert "Apple" in captured[0]
        assert "_apple" in captured[0]

    def test_seed_category_not_shown_when_empty(self, qtbot, monkeypatch, isolated_singletons):
        tab, pipeline, captured = self._setup(qtbot, monkeypatch, isolated_singletons)
        tab._run_on_profile(pipeline)
        assert "Seed category" not in captured[0]

    def test_seed_category_suffix_omitted_when_not_in_category_map(
        self, qtbot, monkeypatch, isolated_singletons
    ):
        # A seed category missing from category_map fails validate() and is
        # refused before the confirmation; an empty suffix passes validate().
        tab, pipeline, captured = self._setup(
            qtbot, monkeypatch, isolated_singletons,
            seed_category="Unknown",
            category_map={"Unknown": ""},
        )
        tab._run_on_profile(pipeline)
        assert pipeline.validate() == []
        assert "Unknown" in captured[0]
        assert "()" not in captured[0]  # no empty-suffix parentheses

    def test_pipeline_failing_validation_is_refused_without_confirmation(
        self, qtbot, monkeypatch, isolated_singletons
    ):
        from Weidr.compare import classifier_pipeline_batch as pipeline_batch
        from Weidr.utils.app_info_cache import app_info_cache
        from Weidr.compare.pipeline_profile_run import last_profile_meta_key
        tab, pipeline, captured = self._setup(
            qtbot, monkeypatch, isolated_singletons,
            seed_category="Unknown",
            category_map={},
        )
        errors = pipeline.validate()
        assert errors
        tab._run_on_profile(pipeline)
        assert captured == [str(pipeline_batch.PipelineValidationError(pipeline.name, errors))]
        assert app_info_cache.get_meta(last_profile_meta_key(pipeline.name), "") == ""

    def test_no_last_run_line_on_first_run(self, qtbot, monkeypatch, isolated_singletons):
        tab, pipeline, captured = self._setup(qtbot, monkeypatch, isolated_singletons)
        tab._run_on_profile(pipeline)
        assert "Last run on" not in captured[0]

    def test_last_run_shown_when_same_profile(self, qtbot, monkeypatch, isolated_singletons):
        from Weidr.utils.translations import _
        isolated_singletons.set_meta("pipeline_last_profile:MyPipeline", "TestProfile")
        tab, pipeline, captured = self._setup(qtbot, monkeypatch, isolated_singletons)
        tab._run_on_profile(pipeline)
        assert _("Last run on: {profile}").format(profile="TestProfile") in captured[0]
        assert _("Last run on: {profile} (now switching to: {current})").format(
            profile="TestProfile", current="TestProfile"
        ) not in captured[0]

    def test_last_run_flags_profile_switch(self, qtbot, monkeypatch, isolated_singletons):
        from Weidr.utils.translations import _
        isolated_singletons.set_meta("pipeline_last_profile:MyPipeline", "OldProfile")
        tab, pipeline, captured = self._setup(qtbot, monkeypatch, isolated_singletons)
        tab._run_on_profile(pipeline)
        assert _("Last run on: {profile} (now switching to: {current})").format(
            profile="OldProfile", current="TestProfile"
        ) in captured[0]

    def test_cancel_does_not_write_last_run_cache(self, qtbot, monkeypatch, isolated_singletons):
        tab, pipeline, captured = self._setup(qtbot, monkeypatch, isolated_singletons)
        tab._run_on_profile(pipeline)  # qt_alert returns False → cancelled
        assert isolated_singletons.get_meta("pipeline_last_profile:MyPipeline") is None

    def test_confirm_writes_last_run_cache(self, qtbot, monkeypatch, isolated_singletons):
        from Weidr.files.directory_profile import DirectoryProfile
        from Weidr.utils.constants import ImageGenerationType

        profile = DirectoryProfile(name="SaveProfile", directories=["/d"])
        DirectoryProfile.directory_profiles.append(profile)

        pipeline = _make_pipeline("SavePipe")
        # Set generation_type so the method doesn't need to import MediaDetails
        pipeline.generation_type = ImageGenerationType.IMG2IMG
        ClassifierPipelines.add_pipeline(pipeline)
        ClassifierPipelines.store()

        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        monkeypatch.setattr(_mod, "qt_alert", lambda *a, kind="info", **kw: True)
        # Prevent the background thread from starting
        monkeypatch.setattr("Weidr.utils.running_tasks_registry.start_thread", lambda fn, **kw: None)

        class _FullFakeActions:
            def __getattr__(self, name):
                return lambda *args, **kwargs: None

        tab = ClassifierPipelinesTab(None, _FullFakeActions())
        qtbot.addWidget(tab)
        tab._profile_combo.setCurrentText("SaveProfile")

        tab._run_on_profile(pipeline)

        assert isolated_singletons.get_meta("pipeline_last_profile:SavePipe") == "SaveProfile"


# ---------------------------------------------------------------------------
# _run_on_profile — Teikr pre-run check
# ---------------------------------------------------------------------------

def _make_pipeline_with_generate(name: str) -> ClassifierPipeline:
    """Pipeline that has a GENERATE node — triggers the Teikr pre-run check."""
    from Weidr.utils.constants import ClassifierActionType
    p = ClassifierPipeline(name=name, is_active=True)
    cond = EmbeddingCondition(positives=["cat"], negatives=[], threshold=0.3)
    node = PipelineNode(
        name="gen_node",
        condition=cond,
        on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.GENERATE),
        on_no_match=NodeOutcome(OutcomeType.REJECT),
    )
    p.nodes = [node]
    return p


class TestTeikrPreCheck:
    """The Teikr reachability probe fires only for pipelines with GENERATE nodes."""

    def _setup_with_generate(self, qtbot, monkeypatch, isolated_singletons, alert_returns):
        """
        Build a tab with a GENERATE pipeline. `alert_returns` is a list of booleans
        consumed in order by successive qt_alert calls (first = run-confirm, second =
        Teikr-unavailable warn).
        """
        from Weidr.files.directory_profile import DirectoryProfile
        from Weidr.utils.constants import ImageGenerationType

        profile = DirectoryProfile(name="GenProfile", directories=["/d"])
        DirectoryProfile.directory_profiles.append(profile)

        pipeline = _make_pipeline_with_generate("GenPipeline")
        pipeline.generation_type = ImageGenerationType.IMG2IMG
        ClassifierPipelines.add_pipeline(pipeline)
        ClassifierPipelines.store()

        return_iter = iter(alert_returns)
        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        monkeypatch.setattr(_mod, "qt_alert", lambda *a, kind="info", **kw: next(return_iter))
        monkeypatch.setattr("Weidr.utils.running_tasks_registry.start_thread", lambda fn, **kw: None)

        tab = ClassifierPipelinesTab(None, type("A", (), {"__getattr__": lambda s, n: (lambda *a, **kw: None)})())
        qtbot.addWidget(tab)
        tab._profile_combo.setCurrentText("GenProfile")
        return tab, pipeline

    def test_probe_not_called_for_non_generate_pipeline(
        self, qtbot, monkeypatch, isolated_singletons
    ):
        """Pipeline without GENERATE nodes never calls is_reachable."""
        from Weidr.files.directory_profile import DirectoryProfile

        profile = DirectoryProfile(name="NoGenProfile", directories=["/d"])
        DirectoryProfile.directory_profiles.append(profile)

        pipeline = _make_pipeline("NoGenPipe")
        ClassifierPipelines.add_pipeline(pipeline)
        ClassifierPipelines.store()

        probe_called = []
        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        monkeypatch.setattr(_mod, "qt_alert", lambda *a, kind="info", **kw: False)
        monkeypatch.setattr(
            "extensions.teikr_client.TeikrClient.is_reachable",
            staticmethod(lambda: probe_called.append(True) or True),
        )

        tab = _make_tab(qtbot)
        tab._profile_combo.setCurrentText("NoGenProfile")
        tab._run_on_profile(pipeline)

        assert probe_called == [], "is_reachable must not be called for non-GENERATE pipelines"

    def test_unreachable_teikr_shows_warning(
        self, qtbot, monkeypatch, isolated_singletons
    ):
        """When Teikr is unreachable a second alert (warning) is shown."""
        monkeypatch.setattr(
            "extensions.teikr_client.TeikrClient.is_reachable",
            staticmethod(lambda: False),
        )
        alerts: list[tuple] = []
        from Weidr.files.directory_profile import DirectoryProfile
        from Weidr.utils.constants import ImageGenerationType

        profile = DirectoryProfile(name="GenProfile2", directories=["/d"])
        DirectoryProfile.directory_profiles.append(profile)
        pipeline = _make_pipeline_with_generate("GenPipeline2")
        pipeline.generation_type = ImageGenerationType.IMG2IMG
        ClassifierPipelines.add_pipeline(pipeline)
        ClassifierPipelines.store()

        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        alert_values = iter([True, False])  # confirm run, then dismiss Teikr warning
        monkeypatch.setattr(
            _mod, "qt_alert",
            lambda _parent, title, msg, kind="info": alerts.append((title, msg)) or next(alert_values),
        )

        tab = ClassifierPipelinesTab(None, type("A", (), {"__getattr__": lambda s, n: (lambda *a, **kw: None)})())
        qtbot.addWidget(tab)
        tab._profile_combo.setCurrentText("GenProfile2")
        tab._run_on_profile(pipeline)

        from Weidr.utils.translations import _
        assert len(alerts) == 2, "Expected run-confirm + Teikr-unavailable alerts"
        titles = [t for t, _msg in alerts]
        assert any(t == _("Teikr Not Available") for t in titles)

    def test_unreachable_and_user_cancels_does_not_start_worker(
        self, qtbot, monkeypatch, isolated_singletons
    ):
        """User cancels the Teikr warning → worker thread never starts."""
        monkeypatch.setattr(
            "extensions.teikr_client.TeikrClient.is_reachable",
            staticmethod(lambda: False),
        )
        thread_started = []
        monkeypatch.setattr(
            "Weidr.utils.running_tasks_registry.start_thread",
            lambda fn, **kw: thread_started.append(True),
        )
        tab, pipeline = self._setup_with_generate(
            qtbot, monkeypatch, isolated_singletons,
            alert_returns=[True, False],  # confirm run, cancel Teikr warning
        )
        tab._run_on_profile(pipeline)
        assert thread_started == []

    def test_unreachable_but_user_continues_starts_worker(
        self, qtbot, monkeypatch, isolated_singletons
    ):
        """User dismisses the Teikr warning and continues → worker starts."""
        monkeypatch.setattr(
            "extensions.teikr_client.TeikrClient.is_reachable",
            staticmethod(lambda: False),
        )
        thread_started = []
        tab, pipeline = self._setup_with_generate(
            qtbot, monkeypatch, isolated_singletons,
            alert_returns=[True, True],  # confirm run, continue despite warning
        )
        monkeypatch.setattr(
            "Weidr.utils.running_tasks_registry.start_thread",
            lambda fn, **kw: thread_started.append(True),
        )
        tab._run_on_profile(pipeline)
        assert thread_started == [True]

    def test_reachable_teikr_starts_worker_without_warning(
        self, qtbot, monkeypatch, isolated_singletons
    ):
        """When Teikr is reachable no warning is shown and the worker starts."""
        monkeypatch.setattr(
            "extensions.teikr_client.TeikrClient.is_reachable",
            staticmethod(lambda: True),
        )
        alerts: list[str] = []
        thread_started = []
        tab, pipeline = self._setup_with_generate(
            qtbot, monkeypatch, isolated_singletons,
            alert_returns=[True],  # only the run-confirm dialog
        )
        monkeypatch.setattr(
            "Weidr.utils.running_tasks_registry.start_thread",
            lambda fn, **kw: thread_started.append(True),
        )
        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        monkeypatch.setattr(
            _mod, "qt_alert",
            lambda _parent, title, msg, kind="info": alerts.append(title) or True,
        )
        tab._run_on_profile(pipeline)

        assert not any("Teikr" in t for t in alerts)
        assert thread_started == [True]


# ---------------------------------------------------------------------------
# Activation refuses invalid pipelines
# ---------------------------------------------------------------------------

def _relative_move_pipeline(name: str = "RelativeMove") -> ClassifierPipeline:
    """Fails validate(): a relative MOVE target and no output root."""
    from Weidr.compare.classifier_pipeline import AlwaysCondition
    from Weidr.utils.constants import ClassifierActionType
    p = ClassifierPipeline(name=name, is_active=False)
    p.nodes = [PipelineNode(
        name="move", condition=AlwaysCondition(),
        on_match=NodeOutcome(OutcomeType.EXECUTE, action_type=ClassifierActionType.MOVE,
                             action_modifier="sorted"),
    )]
    return p


class TestActivationValidation:
    def test_invalid_pipeline_is_not_activated(self, qtbot, isolated_singletons, monkeypatch):
        shown = _capture_alerts(monkeypatch)
        p = _relative_move_pipeline()
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        p = ClassifierPipelines.get_all_pipelines()[0]
        tab._toggle_active(p, True)
        assert p.is_active is False
        assert [kind for _msg, kind in shown] == ["error"]
        ClassifierPipelines.load()
        assert ClassifierPipelines.get_all_pipelines()[0].is_active is False

    def test_row_checkbox_is_unchecked_again(self, qtbot, isolated_singletons, monkeypatch):
        _capture_alerts(monkeypatch)
        ClassifierPipelines.add_pipeline(_relative_move_pipeline())
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        grid = tab._scroll_layout.itemAt(0).layout()
        checkbox = grid.itemAtPosition(1, ClassifierPipelinesTab._COL_ACTIVE).widget()
        checkbox.setChecked(True)
        assert checkbox.isChecked() is False
        assert ClassifierPipelines.get_all_pipelines()[0].is_active is False

    def test_valid_pipeline_is_activated(self, qtbot, isolated_singletons, monkeypatch, tmp_path):
        shown = _capture_alerts(monkeypatch)
        p = _relative_move_pipeline()
        p.output_root = str(tmp_path)
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        p = ClassifierPipelines.get_all_pipelines()[0]
        tab._toggle_active(p, True)
        assert p.is_active is True
        assert shown == []

    def test_invalid_pipeline_can_be_deactivated(self, qtbot, isolated_singletons, monkeypatch):
        shown = _capture_alerts(monkeypatch)
        p = _relative_move_pipeline()
        p.is_active = True
        ClassifierPipelines.add_pipeline(p)
        ClassifierPipelines.store()
        tab = _make_tab(qtbot)
        p = ClassifierPipelines.get_all_pipelines()[0]
        tab._toggle_active(p, False)
        assert p.is_active is False
        assert shown == []


# ---------------------------------------------------------------------------
# Run history in the confirmation, resume, and start_batch_run registration
# ---------------------------------------------------------------------------

def _seed_run(name, directories, status, profile="OldProfile"):
    from Weidr.compare.pipeline_run_control import RunCheckpoint
    from Weidr.compare.pipeline_run_history import PipelineRunRecord, RunStatus, pipeline_run_history
    record = PipelineRunRecord.new(name, directories, profile_name=profile, source="gui",
                                   owner=pipeline_run_history.owner)
    pipeline_run_history.add_run(record)
    if status is not RunStatus.RUNNING:
        pipeline_run_history.finish_run(record.run_id, status,
                                        counters=RunCheckpoint(files_evaluated=3))
    return pipeline_run_history.get(record.run_id)


class TestRunOnProfileHistory:
    def _setup(self, qtbot, monkeypatch, answer=False, directories=("/data/a",)):
        from Weidr.files.directory_profile import DirectoryProfile
        DirectoryProfile.directory_profiles.append(
            DirectoryProfile(name="HistProfile", directories=list(directories)))
        pipeline = _make_pipeline("HistPipe")
        ClassifierPipelines.add_pipeline(pipeline)

        calls: list = []
        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod

        def _fake_alert(_parent, _title, msg, kind="info", **kw):
            calls.append({"msg": msg, "kind": kind, **kw})
            return answer
        monkeypatch.setattr(_mod, "qt_alert", _fake_alert)
        tab = _make_tab(qtbot)
        tab._profile_combo.setCurrentText("HistProfile")
        return tab, pipeline, calls

    def test_last_run_on_same_directories_is_shown_with_date_and_status(self, qtbot, monkeypatch):
        from Weidr.compare.pipeline_run_history import RunStatus, format_run_time
        from Weidr.utils.translations import _
        tab, pipeline, calls = self._setup(qtbot, monkeypatch)
        earlier = _seed_run("HistPipe", ["/data/a"], RunStatus.COMPLETED)
        tab._run_on_profile(pipeline)
        (call,) = calls
        assert call["kind"] == "askokcancel"
        assert _("Last run of this pipeline on these directories: {date} ({status}, profile '{profile}')").format(
            date=format_run_time(earlier.started_at), status=RunStatus.COMPLETED.label(),
            profile="OldProfile") in call["msg"]

    def test_overlapping_last_run_lists_the_overlap(self, qtbot, monkeypatch):
        from Weidr.compare.pipeline_run_history import RunStatus
        from Weidr.utils.translations import _
        tab, pipeline, calls = self._setup(qtbot, monkeypatch)
        _seed_run("HistPipe", ["/data"], RunStatus.COMPLETED)
        tab._run_on_profile(pipeline)
        msg = calls[0]["msg"]
        assert _("Last run of this pipeline on overlapping directories: {date} ({status}, profile '{profile}')").split("{")[0] in msg
        assert _("  Overlap: {0} ↔ {1}").format("/data/a", "/data") in msg

    def test_other_pipelines_last_run_is_not_shown(self, qtbot, monkeypatch):
        from Weidr.compare.pipeline_run_history import RunStatus
        tab, pipeline, calls = self._setup(qtbot, monkeypatch)
        _seed_run("SomethingElse", ["/data/a"], RunStatus.COMPLETED)
        tab._run_on_profile(pipeline)
        assert "OldProfile" not in calls[0]["msg"]

    def test_running_overlap_asks_with_default_no(self, qtbot, monkeypatch):
        from Weidr.compare.pipeline_run_history import RunStatus
        from Weidr.utils.translations import _
        tab, pipeline, calls = self._setup(qtbot, monkeypatch)
        _seed_run("SomethingElse", ["/data/a/sub"], RunStatus.RUNNING)
        tab._run_on_profile(pipeline)
        (call,) = calls
        assert call["kind"] == "askyesno"
        assert call["default_no"] is True
        assert call["yes_text"] == _("Run Anyway")
        assert "SomethingElse" in call["msg"]

    def test_unfinished_run_offers_resume(self, qtbot, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        from Weidr.compare.pipeline_run_history import RunStatus
        tab, pipeline, calls = self._setup(qtbot, monkeypatch, answer=QMessageBox.StandardButton.Yes)
        unfinished = _seed_run("HistPipe", ["/data/a"], RunStatus.INTERRUPTED)
        resumed = []
        monkeypatch.setattr(ClassifierPipelinesTab, "resume_run",
                            staticmethod(lambda parent, actions, run_id: resumed.append(run_id)))
        started = []
        monkeypatch.setattr(ClassifierPipelinesTab, "start_batch_run",
                            staticmethod(lambda *a, **kw: started.append(a)))
        tab._run_on_profile(pipeline)
        assert calls[0]["kind"] == "askyesnocancel"
        assert resumed == [unfinished.run_id]
        assert started == []

    def test_unfinished_run_start_new_starts_a_normal_run(self, qtbot, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        from Weidr.compare.pipeline_run_history import RunStatus
        tab, pipeline, _calls = self._setup(qtbot, monkeypatch, answer=QMessageBox.StandardButton.No)
        _seed_run("HistPipe", ["/data/a"], RunStatus.CANCELLED)
        started = []
        monkeypatch.setattr(ClassifierPipelinesTab, "start_batch_run",
                            staticmethod(lambda *a, **kw: started.append((a, kw))))
        tab._run_on_profile(pipeline)
        assert len(started) == 1
        assert started[0][1] == {}  # not a resume

    def test_unfinished_run_cancel_starts_nothing(self, qtbot, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        from Weidr.compare.pipeline_run_history import RunStatus
        tab, pipeline, _calls = self._setup(qtbot, monkeypatch, answer=QMessageBox.StandardButton.Cancel)
        _seed_run("HistPipe", ["/data/a"], RunStatus.CANCELLED)
        started = []
        monkeypatch.setattr(ClassifierPipelinesTab, "start_batch_run",
                            staticmethod(lambda *a, **kw: started.append(a)))
        tab._run_on_profile(pipeline)
        assert started == []


class TestResumeRun:
    def _alerts(self, monkeypatch, answer=True):
        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        calls = []

        def _fake_alert(_parent, _title, msg, kind="info", **kw):
            calls.append((msg, kind))
            return answer
        monkeypatch.setattr(_mod, "qt_alert", _fake_alert)
        return calls

    def test_resume_starts_batch_with_recorded_directories(self, qtbot, monkeypatch):
        from Weidr.compare.pipeline_run_history import RunStatus
        pipeline = _make_pipeline("ResPipe")
        ClassifierPipelines.add_pipeline(pipeline)
        record = _seed_run("ResPipe", ["/rec/a", "/rec/b"], RunStatus.INTERRUPTED, profile="Gone")
        calls = self._alerts(monkeypatch)
        started = []
        monkeypatch.setattr(ClassifierPipelinesTab, "start_batch_run",
                            staticmethod(lambda *a, **kw: started.append((a, kw))))
        assert ClassifierPipelinesTab.resume_run(None, _FakeActions(), record.run_id)
        (args, kwargs), = started
        assert args[2] is pipeline
        assert args[3] == ["/rec/a", "/rec/b"]
        assert args[4] == "Gone"
        assert kwargs == {"resume_from": record.run_id}
        # Profile "Gone" no longer exists; the recorded directories are used.
        assert "Gone" in calls[-1][0]

    def test_resume_of_completed_run_is_refused(self, qtbot, monkeypatch):
        from Weidr.compare.pipeline_run_history import RunStatus
        ClassifierPipelines.add_pipeline(_make_pipeline("ResPipe"))
        record = _seed_run("ResPipe", ["/rec/a"], RunStatus.COMPLETED)
        calls = self._alerts(monkeypatch)
        started = []
        monkeypatch.setattr(ClassifierPipelinesTab, "start_batch_run",
                            staticmethod(lambda *a, **kw: started.append(a)))
        assert not ClassifierPipelinesTab.resume_run(None, _FakeActions(), record.run_id)
        assert calls[-1][1] == "error"
        assert started == []


class TestStartBatchRunRegistration:
    def test_registers_a_running_record(self, qtbot, monkeypatch):
        from Weidr.compare import pipeline_run_service
        from Weidr.compare.pipeline_run_history import RunStatus, pipeline_run_history
        from Weidr.utils.constants import ImageGenerationType
        pipeline = _make_pipeline("RegPipe")
        pipeline.generation_type = ImageGenerationType.IMG2IMG
        workers = []
        monkeypatch.setattr("Weidr.utils.running_tasks_registry.start_thread",
                            lambda fn, **kw: workers.append(fn))
        ClassifierPipelinesTab.start_batch_run(None, _FakeActions(), pipeline, ["/reg"], "P")
        (record,) = pipeline_run_history.records()
        assert record.status is RunStatus.RUNNING
        assert record.source == "gui"
        assert record.directories == ["/reg"]
        assert pipeline_run_service.is_active(record.run_id)
        assert len(workers) == 1

    def test_refused_resume_shows_error_and_starts_nothing(self, qtbot, monkeypatch):
        from Weidr.utils.constants import ImageGenerationType
        import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
        shown = []
        monkeypatch.setattr(_mod, "qt_alert",
                            lambda _p, _t, msg, kind="info", **kw: shown.append(kind))
        workers = []
        monkeypatch.setattr("Weidr.utils.running_tasks_registry.start_thread",
                            lambda fn, **kw: workers.append(fn))
        pipeline = _make_pipeline("RegPipe")
        pipeline.generation_type = ImageGenerationType.IMG2IMG
        ClassifierPipelinesTab.start_batch_run(None, _FakeActions(), pipeline, ["/reg"], "P",
                                               resume_from="no-such-run")
        assert shown == ["error"]
        assert workers == []
