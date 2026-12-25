"""
Unit tests for Weidr.files.related_image generate-action helpers.

Covers:
  - should_run_generate_action
  - get_image_edit_redo_params

All filesystem operations (related-image metadata lookup and directory scanning)
are mocked or use real temporary directories as appropriate.
"""
from unittest.mock import patch

import pytest

from Weidr.files.related_image import (
    _scan_dir_cached,
    clear_generate_gate_cache,
    get_image_edit_redo_params,
    should_run_generate_action,
)

IMAGE = "/base/source.jpg"
SEARCH_DIR = "/base"


def _patch_related(related_path=None):
    """Patch get_related_image_path for the derivative-check call inside should_run_generate_action."""
    return patch(
        "Weidr.files.related_image.get_related_image_path",
        return_value=(related_path, related_path is not None),
    )


def _patch_scan_dir(entries):
    """Patch _scan_dir_cached to return pre-built (filepath, related_or_None) entries."""
    return patch("Weidr.files.related_image._scan_dir_cached", return_value=entries)


# ---------------------------------------------------------------------------
# Derivative-check gate
# ---------------------------------------------------------------------------

class TestShouldRunGenerateActionDerivativeCheck:
    def test_derivative_with_source_in_search_dir_returns_false(self):
        """If image_path's source is present in search_dir, never generate."""
        entries = [("/base/parent.jpg", None)]
        with _patch_related("/base/parent.jpg"):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_derivative_with_source_outside_search_dir_proceeds(self):
        """A related-image pointer to a source NOT in search_dir does not block
        generation -- only downstream-ness relative to the current directory matters.
        With no downstream entries, the suffix-count check then allows generation."""
        with _patch_related("/elsewhere/parent.jpg"):
            with _patch_scan_dir([]):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is True

    def test_derivative_with_source_in_search_dir_matched_by_basename(self):
        """Source match also works via basename when the related-path string
        differs from the scanned filepath but the (long) basename matches."""
        entries = [("/base/sub/long_parent_name.jpg", None)]
        with _patch_related("/different/location/long_parent_name.jpg"):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_ignore_upstream_source_lifts_the_block(self):
        """A file chosen as generation source although it is a derivative of a
        file in search_dir is not blocked by that source."""
        entries = [("/base/parent.jpg", None)]
        with _patch_related("/base/parent.jpg"):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(
                    IMAGE, "_edit", SEARCH_DIR, ignore_upstream_source=True
                )
        assert result is True

    def test_ignore_upstream_source_still_counts_own_derivatives(self):
        entries = [("/base/parent.jpg", None), ("/base/source_edit.jpg", IMAGE)]
        with _patch_related("/base/parent.jpg"):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(
                    IMAGE, "_edit", SEARCH_DIR, ignore_upstream_source=True
                )
        assert result is False

    def test_non_derivative_proceeds_to_downstream_check(self):
        """No related path → derivative check passes; zero downstream → True."""
        with _patch_related(None):
            with _patch_scan_dir([]):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is True


# ---------------------------------------------------------------------------
# Suffix-count logic
# ---------------------------------------------------------------------------

class TestShouldRunGenerateActionSuffixCount:
    def test_no_downstream_returns_true(self):
        """suffix_count=0 < threshold=1 → generate is needed."""
        with _patch_related(None):
            with _patch_scan_dir([]):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is True

    def test_downstream_without_suffix_returns_true(self):
        """Downstream files exist but none end with the suffix → still needed.

        source_v.jpg and source_extra.jpg are caught by the stem-prefix heuristic
        (source stem + non-alphanumeric separator) but their stems do not match
        the configured edit suffix.
        """
        entries = [
            ("/base/source_v.jpg", None),
            ("/base/source_extra.jpg", None),
        ]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is True

    def test_downstream_with_suffix_via_stem_prefix(self):
        """Downstream detected by stem-prefix heuristic counts toward threshold."""
        # source_edit.jpg: stem-prefix heuristic matches; suffix ends with _edit
        entries = [("/base/source_edit.jpg", None)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_downstream_with_suffix_via_metadata_counts(self):
        """Downstream detected by related-path metadata also counts toward threshold."""
        entries = [("/base/source_edit.jpg", IMAGE)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_mixed_downstream_only_suffix_matches_counted(self):
        """Files without the suffix don't count; the one with the suffix tips threshold."""
        entries = [
            ("/base/source_v.jpg", None),    # downstream but no _edit suffix
            ("/base/source_edit.jpg", None), # downstream with _edit suffix
        ]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_suffix_must_be_at_end_of_stem(self):
        """A stem containing the suffix mid-string is not counted.

        source_edit_extra.jpg is a downstream (via metadata) but its stem
        ends with _extra, not _edit or _edit<int>.
        """
        entries = [("/base/source_edit_extra.jpg", IMAGE)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is True

    def test_suffix_followed_by_integer_is_counted(self):
        """Integer-suffixed variant counts.

        source_edit1.jpg ends with a digit so the stem-prefix heuristic won't
        catch it; it must be supplied with a related-path so it qualifies as a
        downstream.
        """
        entries = [("/base/source_edit1.jpg", IMAGE)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_suffix_followed_by_multi_digit_integer_is_counted(self):
        entries = [("/base/source_edit12.jpg", IMAGE)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_integer_variants_count_toward_threshold(self):
        """Both bare suffix and integer-suffixed variants contribute to the count."""
        entries = [
            ("/base/source_edit.jpg", None),   # caught by stem-prefix
            ("/base/source_edit1.jpg", IMAGE),  # caught by metadata (int suffix)
        ]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR, count_threshold=2)
        assert result is False

    def test_suffix_followed_by_separator_and_integer_is_counted(self):
        """'suffix_N' format (separator before index) is counted toward threshold.

        Some generators produce names like source_edit_2.jpg rather than
        source_edit2.jpg.  Both formats must be recognised.
        """
        entries = [("/base/source_edit_2.jpg", IMAGE)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_suffix_followed_by_separator_and_multi_digit_integer_is_counted(self):
        entries = [("/base/source_edit_12.jpg", IMAGE)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is False

    def test_separator_index_and_direct_index_both_count_toward_threshold(self):
        """Mixed naming styles are additive."""
        entries = [
            ("/base/source_edit.jpg", None),    # bare suffix, stem-prefix
            ("/base/source_edit_2.jpg", IMAGE), # separator-index, metadata
        ]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR, count_threshold=2)
        assert result is False

    def test_suffix_extra_text_after_separator_not_counted(self):
        """A stem of the form suffix_extra must NOT be counted — only suffix_<int> counts."""
        entries = [("/base/source_edit_extra.jpg", IMAGE)]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR)
        assert result is True

    def test_double_underscore_truncated_suffix_counts(self):
        """Teikr style names (double underscore + truncated word) block generation."""
        entries = [
            ("/base/CUI_17820535380315060.png", None),
            ("/base/CUI_17820535380315060__appl.png", None),
        ]
        image = "/base/CUI_17820535380315060.png"
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(image, "_apple", SEARCH_DIR)
        assert result is False

    def test_double_underscore_truncated_suffix_with_variant_index_counts(self):
        """Variant index after truncated suffix (e.g. __cher_2) still blocks generation."""
        entries = [
            ("/base/CUI_17820535380315060.png", None),
            ("/base/CUI_17820535380315060__cher_2.png", None),
        ]
        image = "/base/CUI_17820535380315060.png"
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(image, "_cherry", SEARCH_DIR)
        assert result is False


# ---------------------------------------------------------------------------
# Custom threshold
# ---------------------------------------------------------------------------

class TestShouldRunGenerateActionCustomThreshold:
    def test_suffix_count_below_custom_threshold_returns_true(self):
        entries = [("/base/source_edit.jpg", None)]  # 1 match < threshold 2
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR, count_threshold=2)
        assert result is True

    def test_suffix_count_at_custom_threshold_returns_false(self):
        entries = [
            ("/base/source_edit.jpg", None),
            ("/base/source_edit1.jpg", IMAGE),
        ]
        with _patch_related(None):
            with _patch_scan_dir(entries):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR, count_threshold=2)
        assert result is False

    def test_threshold_zero_always_returns_false(self):
        """suffix_count (0) >= threshold (0) → do not generate."""
        with _patch_related(None):
            with _patch_scan_dir([]):
                result = should_run_generate_action(IMAGE, "_edit", SEARCH_DIR, count_threshold=0)
        assert result is False


# ---------------------------------------------------------------------------
# search_dir forwarding
# ---------------------------------------------------------------------------

class TestShouldRunGenerateActionSearchDir:
    def test_search_dir_forwarded_to_scan(self):
        captured = []

        def fake_scan(directory):
            captured.append(directory)
            return []

        with _patch_related(None):
            with patch("Weidr.files.related_image._scan_dir_cached", side_effect=fake_scan):
                should_run_generate_action(IMAGE, "_edit", "/custom/search")

        assert captured == ["/custom/search"]


# ---------------------------------------------------------------------------
# Cache behaviour (_scan_dir_cached + clear_generate_gate_cache)
# ---------------------------------------------------------------------------

class TestGenerateGateCache:
    def setup_method(self):
        clear_generate_gate_cache()

    def teardown_method(self):
        clear_generate_gate_cache()

    def _mock_gather(self, monkeypatch, filepaths=None):
        """Patch FileBrowser._gather_files; returns a list accumulating scan-call dirs."""
        import Weidr.files.file_browser as fb_mod
        calls = []

        def fake_gather(browser_self):
            calls.append(browser_self.directory)
            browser_self.filepaths = filepaths or []

        monkeypatch.setattr(fb_mod.FileBrowser, "_gather_files", fake_gather)
        return calls

    def test_directory_scanned_once_across_multiple_calls(self, monkeypatch):
        calls = self._mock_gather(monkeypatch)

        _scan_dir_cached(SEARCH_DIR)
        _scan_dir_cached(SEARCH_DIR)

        assert len(calls) == 1

    def test_cached_result_is_same_object_on_second_call(self, monkeypatch):
        """The list returned on the second call is the exact same cached instance."""
        self._mock_gather(monkeypatch)

        first = _scan_dir_cached(SEARCH_DIR)
        second = _scan_dir_cached(SEARCH_DIR)

        assert first is second

    def test_different_directories_scanned_independently(self, monkeypatch):
        calls = self._mock_gather(monkeypatch)

        _scan_dir_cached("/dir/a")
        _scan_dir_cached("/dir/b")

        assert calls == ["/dir/a", "/dir/b"]

    def test_same_dir_not_rescanned_after_different_dir_call(self, monkeypatch):
        calls = self._mock_gather(monkeypatch)

        _scan_dir_cached(SEARCH_DIR)
        _scan_dir_cached("/other/dir")
        _scan_dir_cached(SEARCH_DIR)

        assert calls.count(SEARCH_DIR) == 1

    def test_clear_specific_dir_causes_rescan(self, monkeypatch):
        calls = self._mock_gather(monkeypatch)

        _scan_dir_cached(SEARCH_DIR)
        clear_generate_gate_cache(SEARCH_DIR)
        _scan_dir_cached(SEARCH_DIR)

        assert len(calls) == 2

    def test_clear_all_causes_rescan_for_previously_cached_dir(self, monkeypatch):
        calls = self._mock_gather(monkeypatch)

        _scan_dir_cached(SEARCH_DIR)
        clear_generate_gate_cache()
        _scan_dir_cached(SEARCH_DIR)

        assert len(calls) == 2

    def test_clear_other_dir_does_not_evict_cached_dir(self, monkeypatch):
        calls = self._mock_gather(monkeypatch)

        _scan_dir_cached(SEARCH_DIR)
        clear_generate_gate_cache("/other/dir")
        _scan_dir_cached(SEARCH_DIR)

        assert calls.count(SEARCH_DIR) == 1

    def test_clear_none_evicts_all_cached_dirs(self, monkeypatch):
        calls = self._mock_gather(monkeypatch)

        _scan_dir_cached("/dir/a")
        _scan_dir_cached("/dir/b")
        clear_generate_gate_cache()
        _scan_dir_cached("/dir/a")
        _scan_dir_cached("/dir/b")

        assert calls == ["/dir/a", "/dir/b", "/dir/a", "/dir/b"]


# ---------------------------------------------------------------------------
# get_image_edit_redo_params
# ---------------------------------------------------------------------------

def _patch_get_related(related_path):
    return patch(
        "Weidr.files.related_image.get_related_image_path",
        return_value=(related_path, related_path is not None),
    )


class TestGetImageEditRedoParams:
    def test_metadata_related_image_with_suffix(self):
        """Standard path: metadata supplies the source; suffix extracted from stem comparison."""
        with _patch_get_related("/base/CUI_12345.png"):
            related, suffix = get_image_edit_redo_params("/base/CUI_12345_edit.png")
        assert related == "/base/CUI_12345.png"
        assert suffix == "_edit"

    def test_numeric_suffix_rejected(self):
        """A purely numeric suffix like _12345 is not a valid category edit suffix."""
        with _patch_get_related("/base/source.png"):
            related, suffix = get_image_edit_redo_params("/base/source_12345.png")
        assert (related, suffix) == (None, None)

    def test_no_variant_suffix_returns_none(self):
        """A stem with no trailing _word has no edit suffix to extract."""
        with _patch_get_related("/base/other.png"):
            related, suffix = get_image_edit_redo_params("/base/plainimage.png")
        assert (related, suffix) == (None, None)

    def test_fallback_finds_unique_source_in_same_directory(self, tmp_path):
        """When metadata has no related image, base-stem search in the same dir finds the source."""
        source = tmp_path / "CUI_12345.png"
        edit = tmp_path / "CUI_12345_edit.png"
        source.write_bytes(b"")
        edit.write_bytes(b"")
        with _patch_get_related(None):
            related, suffix = get_image_edit_redo_params(str(edit))
        assert related == str(source)
        assert suffix == "_edit"

    def test_fallback_ambiguous_sources_returns_none(self, tmp_path):
        """Two files share the exact base stem — ambiguous, so return (None, None)."""
        (tmp_path / "CUI_12345.png").write_bytes(b"")
        (tmp_path / "CUI_12345.jpg").write_bytes(b"")
        edit = tmp_path / "CUI_12345_edit.png"
        edit.write_bytes(b"")
        with _patch_get_related(None):
            related, suffix = get_image_edit_redo_params(str(edit))
        assert (related, suffix) == (None, None)

    def test_fallback_no_source_in_directory_returns_none(self, tmp_path):
        """No metadata and no same-dir file with exact base stem → (None, None)."""
        edit = tmp_path / "CUI_12345_edit.png"
        edit.write_bytes(b"")
        with _patch_get_related(None):
            related, suffix = get_image_edit_redo_params(str(edit))
        assert (related, suffix) == (None, None)

    def test_stale_metadata_prefers_verified_same_dir_match(self, tmp_path):
        """Regression: metadata names a path that doesn't resolve to a real file
        anywhere (found_on_disk=False) -- e.g. the source was moved by a filtered
        move. A same-dir file with the exact base stem is filesystem-verified,
        so it must win over the stale, unverified metadata reference rather
        than the stale reference being used unconditionally."""
        source = tmp_path / "CUI_12345.png"
        edit = tmp_path / "CUI_12345_edit.png"
        source.write_bytes(b"")
        edit.write_bytes(b"")
        stale = "/some/other/place/CUI_12345.png"
        with patch(
            "Weidr.files.related_image.get_related_image_path",
            return_value=(stale, False),
        ):
            related, suffix = get_image_edit_redo_params(str(edit))
        assert related == str(source)
        assert suffix == "_edit"

    def test_stale_metadata_used_as_last_resort_when_no_same_dir_match(self, tmp_path):
        """Regression: when the metadata path can't be verified to exist AND the
        same-dir search finds no unique match either, the stale metadata
        reference must still be returned rather than dropped -- a sufficiently
        unique basename is still likely the correct source (see
        get_related_image_path's docstring), so this "valid, non-exact" case
        must not regress to (None, None)."""
        edit = tmp_path / "CUI_12345_edit.png"
        edit.write_bytes(b"")
        stale = "/some/other/place/CUI_12345.png"
        with patch(
            "Weidr.files.related_image.get_related_image_path",
            return_value=(stale, False),
        ):
            related, suffix = get_image_edit_redo_params(str(edit))
        assert related == stale
        assert suffix == "_edit"


# ---------------------------------------------------------------------------
# get_image_edit_redo_params(require_related=False) -- the "self" redo
# ---------------------------------------------------------------------------

def _patch_raw_related(related_path):
    return patch(
        "Weidr.files.related_image.get_related_image_path",
        return_value=(related_path, False),
    )


def _self_suffix(image_path):
    return get_image_edit_redo_params(image_path, require_related=False)[1]


class TestImageEditRedoWithoutRelated:
    def test_suffix_past_metadata_related_stem(self, tmp_path):
        with _patch_raw_related(str(tmp_path / "CUI_12345.png")):
            assert _self_suffix(str(tmp_path / "CUI_12345_edit.png")) == "_edit"

    def test_second_derivative_uses_last_edit_only(self, tmp_path):
        """The related image of a second derivative is the first derivative."""
        with _patch_raw_related(str(tmp_path / "CUI_12345_edit.png")):
            assert _self_suffix(str(tmp_path / "CUI_12345_edit_inco.png")) == "_inco"

    def test_seed_need_not_exist(self, tmp_path):
        """A metadata reference counts even when it resolves to no file."""
        with _patch_raw_related("/gone/elsewhere/CUI_12345.png"):
            assert _self_suffix(str(tmp_path / "CUI_12345_edit.png")) == "_edit"

    def test_no_metadata_and_no_source_uses_trailing_variant_suffix(self, tmp_path):
        with _patch_raw_related(None):
            related, suffix = get_image_edit_redo_params(
                str(tmp_path / "CUI_12345_edit_inco.png"), require_related=False
            )
        assert related is None
        assert suffix == "_inco"

    def test_no_metadata_uses_same_dir_source_like_redo(self, tmp_path):
        """The suffix is the one redo would use with the same source."""
        (tmp_path / "CUI_12345.png").write_bytes(b"")
        with _patch_raw_related(None):
            assert _self_suffix(str(tmp_path / "CUI_12345_edit.png")) == "_edit"

    def test_unrelated_metadata_name_uses_trailing_variant_suffix(self, tmp_path):
        with _patch_raw_related("/input/upload_999.png"):
            assert _self_suffix(str(tmp_path / "CUI_12345_edit.png")) == "_edit"

    def test_numeric_suffix_rejected(self, tmp_path):
        with _patch_raw_related(None):
            assert _self_suffix(str(tmp_path / "source_12345.png")) is None

    def test_no_variant_suffix_returns_none(self, tmp_path):
        with _patch_raw_related(None):
            assert _self_suffix(str(tmp_path / "plainimage.png")) is None
