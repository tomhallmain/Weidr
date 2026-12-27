"""Unit tests for format_shortcut modifier localization."""

import pytest

from Weidr.utils.translations import I18N, format_shortcut


@pytest.fixture
def restore_locale():
    # Until install_locale runs, I18N.locale is "en" while translate holds the
    # system language's catalog, so the locale name alone cannot restore it.
    locale, translate = I18N.locale, I18N.translate
    yield
    I18N.locale, I18N.translate = locale, translate
    translate.install()


class TestFormatShortcut:
    def test_english_unchanged(self, restore_locale):
        I18N.install_locale("en", verbose=False)
        assert format_shortcut("Ctrl+Shift+Y") == "Ctrl+Shift+Y"
        assert format_shortcut("Ctrl+T") == "Ctrl+T"
        assert format_shortcut("Alt+Y") == "Alt+Y"

    def test_german_ctrl_to_strg(self, restore_locale):
        I18N.install_locale("de", verbose=False)
        assert format_shortcut("Ctrl+T") == "Strg+T"
        assert format_shortcut("Ctrl+Shift+Y") == "Strg+Umschalt+Y"
        assert format_shortcut("Ctrl+Alt+Return") == "Strg+Alt+Return"
        assert format_shortcut("Ctrl/Alt/Shift") == "Strg/Alt/Umschalt"

    def test_leaves_non_modifiers(self, restore_locale):
        I18N.install_locale("de", verbose=False)
        assert format_shortcut("Left/Right Arrow") == "Left/Right Arrow"
        assert format_shortcut("Command") == "Command"
        assert format_shortcut("0-9") == "0-9"

    def test_french_shift_to_maj(self, restore_locale):
        I18N.install_locale("fr", verbose=False)
        assert format_shortcut("Ctrl+Shift+G") == "Ctrl+Maj+G"
