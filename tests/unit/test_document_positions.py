"""Tests for Weidr.files.document_positions: the stored last page of a document."""

from __future__ import annotations

from Weidr.files import document_positions
from Weidr.utils import app_info_cache as aic


def test_unknown_document_is_on_the_first_page():
    assert document_positions.get_page("doc.pdf") == 0


def test_page_survives_a_reload():
    document_positions.set_page("doc.pdf", 86)
    aic.app_info_cache.store()
    reloaded = aic.AppInfoCache()
    assert reloaded.get_meta(document_positions.POSITIONS_KEY)[0][1] == 86


def test_first_page_drops_the_entry():
    document_positions.set_page("doc.pdf", 4)
    document_positions.set_page("doc.pdf", 0)
    assert document_positions.get_page("doc.pdf") == 0
    assert aic.app_info_cache.get_meta(document_positions.POSITIONS_KEY) == []


def test_oldest_entries_are_dropped_past_the_limit(monkeypatch):
    monkeypatch.setattr(document_positions, "MAX_POSITIONS", 2)
    document_positions.set_page("a.pdf", 1)
    document_positions.set_page("b.pdf", 1)
    document_positions.set_page("a.pdf", 2)
    document_positions.set_page("c.pdf", 1)
    assert [document_positions.get_page(p) for p in ("a.pdf", "b.pdf", "c.pdf")] == [2, 0, 1]


def test_malformed_entries_are_ignored():
    document_positions.set_page("doc.pdf", 3)
    good = aic.app_info_cache.get_meta(document_positions.POSITIONS_KEY)
    aic.app_info_cache.set_meta(
        document_positions.POSITIONS_KEY, [None, ["x"], ["y", "2"], *good])
    assert document_positions.get_page("doc.pdf") == 3
