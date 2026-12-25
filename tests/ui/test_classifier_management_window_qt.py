"""
Tests for ClassifierManagementWindow.

Covers tab layout (count and labels) and last-selected-tab persistence via
app_info_cache.  All tabs are always enabled regardless of the global
enable_prevalidations setting; per-directory control is handled via the
prevalidations_running cache key and CompareManager, not the window UI.

Tab indices expected:
  0  Classifier Actions
  1  Pipelines
  2  History
  3  Prevalidations
  4  Seek to Trigger
  5  Lookaheads
  6  Directory Profiles
"""

from __future__ import annotations

from Weidr.utils.config import config

# Isolation (ClassifierManagementWindow._instance, app_info_cache, Lookahead.lookaheads,
# DirectoryProfile.directory_profiles, ClassifierActionsManager.prevalidations) is
# provided by the root conftest isolated_singletons and reset_app_globals fixtures.

_CACHE_KEY = "classifier_management_tab"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeActions:
    """Returns None for every app_actions call made during tab construction."""
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _make_window(qtbot):
    from Weidr.ui.compare.classifier_management_window_qt import ClassifierManagementWindow
    win = ClassifierManagementWindow(None, _FakeActions())
    qtbot.addWidget(win)
    return win


# ---------------------------------------------------------------------------
# Tab layout
# ---------------------------------------------------------------------------

class TestTabLayout:
    def test_seven_tabs(self, qtbot):
        win = _make_window(qtbot)
        assert win._tabs.count() == 7

    def test_tab_labels(self, qtbot):
        from Weidr.utils.translations import _
        win = _make_window(qtbot)
        labels = [win._tabs.tabText(i) for i in range(win._tabs.count())]
        assert labels[0] == _("Classifier Actions")
        assert labels[1] == _("Pipelines")
        assert labels[2] == _("History")
        assert labels[3] == _("Prevalidations")
        assert labels[4] == _("Seek to Trigger")
        assert labels[5] == _("Lookaheads")
        assert labels[6] == _("Profiles")

    def test_classifier_actions_tab_is_enabled(self, qtbot):
        win = _make_window(qtbot)
        assert win._tabs.isTabEnabled(0)

    def test_pipelines_tab_is_enabled(self, qtbot):
        win = _make_window(qtbot)
        assert win._tabs.isTabEnabled(1)

    def test_history_tab_is_enabled(self, qtbot):
        win = _make_window(qtbot)
        assert win._tabs.isTabEnabled(2)

    def test_seek_to_trigger_tab_is_enabled(self, qtbot):
        win = _make_window(qtbot)
        assert win._tabs.isTabEnabled(4)


# ---------------------------------------------------------------------------
# Tab enabled state — all tabs always accessible
# ---------------------------------------------------------------------------

class TestTabEnabledState:
    def test_all_tabs_enabled_when_prevalidations_on(self, qtbot, monkeypatch):
        monkeypatch.setattr(config, "enable_prevalidations", True)
        win = _make_window(qtbot)
        for i in range(win._tabs.count()):
            assert win._tabs.isTabEnabled(i), f"Tab {i} should be enabled"

    def test_all_tabs_enabled_when_prevalidations_off(self, qtbot, monkeypatch):
        """The global disable doesn't gate the window; the per-directory cache does."""
        monkeypatch.setattr(config, "enable_prevalidations", False)
        win = _make_window(qtbot)
        for i in range(win._tabs.count()):
            assert win._tabs.isTabEnabled(i), f"Tab {i} should be enabled regardless of global flag"


# ---------------------------------------------------------------------------
# Tab persistence
# ---------------------------------------------------------------------------

class TestTabPersistence:
    def test_defaults_to_prevalidations_tab_when_no_cached_value(self, qtbot):
        from Weidr.utils.translations import _
        win = _make_window(qtbot)
        assert win._tabs.currentIndex() == 3
        assert win._tabs.tabText(3) == _("Prevalidations")

    def test_restores_saved_tab_index(self, qtbot):
        import Weidr.ui.compare.classifier_management_window_qt as _cmw
        _cmw.app_info_cache.set_meta(_CACHE_KEY, 4)
        win = _make_window(qtbot)
        assert win._tabs.currentIndex() == 4

    def test_ignores_out_of_range_cached_index(self, qtbot):
        import Weidr.ui.compare.classifier_management_window_qt as _cmw
        _cmw.app_info_cache.set_meta(_CACHE_KEY, 99)
        win = _make_window(qtbot)
        assert win._tabs.currentIndex() == 0

    def test_ignores_non_integer_cached_value(self, qtbot):
        import Weidr.ui.compare.classifier_management_window_qt as _cmw
        _cmw.app_info_cache.set_meta(_CACHE_KEY, "bad")
        win = _make_window(qtbot)
        assert win._tabs.currentIndex() == 0

    def test_tab_change_writes_to_cache(self, qtbot):
        import Weidr.ui.compare.classifier_management_window_qt as _cmw
        win = _make_window(qtbot)
        win._tabs.setCurrentIndex(4)
        assert _cmw.app_info_cache.get_meta(_CACHE_KEY) == 4

    def test_tab_change_updates_cache_on_each_switch(self, qtbot):
        import Weidr.ui.compare.classifier_management_window_qt as _cmw
        win = _make_window(qtbot)
        win._tabs.setCurrentIndex(4)
        win._tabs.setCurrentIndex(0)
        assert _cmw.app_info_cache.get_meta(_CACHE_KEY) == 0

    def test_new_window_picks_up_cache_written_by_previous(self, qtbot):
        import Weidr.ui.compare.classifier_management_window_qt as _cmw
        win1 = _make_window(qtbot)
        win1.close()
        _cmw.app_info_cache.set_meta(_CACHE_KEY, 5)
        win2 = _make_window(qtbot)
        assert win2._tabs.currentIndex() == 5
