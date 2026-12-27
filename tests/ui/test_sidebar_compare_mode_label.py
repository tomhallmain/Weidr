"""The compare mode line in the sidebar's compare section."""

from Weidr.compare.compare_history import CompareHistory
from Weidr.compare.compare_manager import CombinationLogic
from Weidr.utils.constants import CompareMode
from Weidr.utils.translations import _


def _single(mode):
    return _("Compare mode: {0}").format(mode.get_text())


def test_label_shows_the_primary_mode(window):
    label = window.sidebar_panel.label_compare_mode
    window.compare_manager.set_compare_mode(CompareMode.SIZE)
    assert label.text() == _single(CompareMode.SIZE)
    assert label.toolTip() == ""


def test_label_notes_several_modes_and_lists_them(window):
    manager = window.compare_manager
    label = window.sidebar_panel.label_compare_mode
    manager.set_compare_mode(CompareMode.SIZE)
    added = manager.add_mode_instance(CompareMode.COLOR_MATCHING)
    assert label.text() == _("Multiple compare modes ({0})").format(2)
    assert label.toolTip().split("\n") == [
        CompareMode.SIZE.get_text(), CompareMode.COLOR_MATCHING.get_text()]

    manager.remove_mode_instance(added)
    assert label.text() == _single(CompareMode.SIZE)


def test_instances_of_one_mode_and_disabled_ones_are_not_several_modes(window):
    label = window.sidebar_panel.label_compare_mode
    window.compare_manager.replace_mode_instances([
        {"compare_mode": CompareMode.SIZE},
        {"compare_mode": CompareMode.SIZE},
        {"compare_mode": CompareMode.COLOR_MATCHING, "enabled": False},
    ])
    assert label.text() == _single(CompareMode.SIZE)


def test_loading_an_analysis_keeps_disabled_instances_disabled(window):
    manager = window.compare_manager
    manager.apply_snapshot(CompareHistory(
        directory="", timestamp="2026-01-01T00:00:00",
        instances=[
            {"compare_mode": CompareMode.SIZE.name},
            {"compare_mode": CompareMode.COLOR_MATCHING.name, "enabled": False},
        ],
        combination_logic=CombinationLogic.AND.value, filter_dict=None))
    assert [cfg.enabled for cfg in manager.get_mode_instances()] == [True, False]
    assert window.sidebar_panel.label_compare_mode.text() == _single(CompareMode.SIZE)


def test_reset_updates_the_label(window):
    window.compare_manager.set_compare_mode(CompareMode.SIZE)
    window.compare_manager.reset_to_default()
    assert window.sidebar_panel.label_compare_mode.text() == _single(CompareMode.CLIP_EMBEDDING)
