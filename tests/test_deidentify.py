"""Generalisation, suppression and the derived feature set.

These are the primitives every later claim rests on. They are tested on
synthetic frames with values chosen so the expected answer can be worked out by
hand, because a test that recomputes the implementation proves nothing.

No test in this file touches `data/`. That directory is gitignored and holds
real student records, so the suite has to pass for anyone who clones the
repository without it.
"""
import numpy as np
import pandas as pd
import pytest

import deidentify as di

SEMESTERS = ["s1", "s2", "s3", "s4"]


@pytest.fixture
def simple_frame():
    """Four students, four semesters, values picked to make bands obvious."""
    return pd.DataFrame(
        {
            "s1": [2.87, 1.00, 3.50, 0.00],
            "s2": [2.10, 1.49, 3.99, 0.49],
            "s3": [2.50, 1.50, 3.00, 0.50],
            "s4": [2.99, 1.99, 3.25, 0.99],
        }
    )


class TestBandEdges:
    def test_should_floor_value_to_lower_edge_of_its_band(self):
        assert di.band_edges([2.87], 0.5)[0] == pytest.approx(2.5)

    def test_should_leave_value_unchanged_when_it_sits_on_a_band_edge(self):
        assert di.band_edges([2.5], 0.5)[0] == pytest.approx(2.5)

    def test_should_map_whole_band_to_the_same_edge(self):
        edges = di.band_edges([2.50, 2.75, 2.99], 0.5)
        assert len(set(np.round(edges, 9))) == 1

    def test_should_separate_values_that_straddle_a_band_boundary(self):
        low, high = di.band_edges([2.49, 2.51], 0.5)
        assert low != high


class TestGeneralise:
    def test_should_not_mutate_the_input_frame(self, simple_frame):
        before = simple_frame.copy()
        di.generalise(simple_frame, SEMESTERS, 0.5)
        pd.testing.assert_frame_equal(simple_frame, before)

    def test_should_never_increase_a_value(self, simple_frame):
        out = di.generalise(simple_frame, SEMESTERS, 0.5)
        assert (out[SEMESTERS].values <= simple_frame[SEMESTERS].values).all()

    def test_should_keep_missing_values_missing(self):
        frame = pd.DataFrame({"s1": [2.87, np.nan]})
        out = di.generalise(frame, ["s1"], 0.5)
        assert out["s1"].isna().sum() == 1

    def test_should_reduce_distinct_values_as_band_width_grows(self, simple_frame):
        narrow = di.generalise(simple_frame, SEMESTERS, 0.25)["s1"].nunique()
        wide = di.generalise(simple_frame, SEMESTERS, 2.0)["s1"].nunique()
        assert wide < narrow


class TestBandIntervals:
    def test_should_contain_the_original_value(self, simple_frame):
        low, high = di.band_intervals(simple_frame, SEMESTERS, 0.5)
        inside = (simple_frame[SEMESTERS] >= low[SEMESTERS]) & (
            simple_frame[SEMESTERS] < high[SEMESTERS]
        )
        assert inside.all().all()

    def test_should_produce_interval_exactly_one_band_wide(self, simple_frame):
        low, high = di.band_intervals(simple_frame, SEMESTERS, 0.5)
        widths = (high[SEMESTERS] - low[SEMESTERS]).values
        assert np.allclose(widths, 0.5)


class TestSuppress:
    def test_should_blank_records_below_the_class_size_threshold(self):
        # Three records share a value, one is alone. At k=2 the loner goes.
        frame = pd.DataFrame({"q": [1.0, 1.0, 1.0, 9.0]})
        out, n = di.suppress(frame, ["q"], 2)
        assert n == 1
        assert out["q"].isna().sum() == 1

    def test_should_keep_records_that_meet_the_threshold(self):
        frame = pd.DataFrame({"q": [1.0, 1.0, 1.0, 9.0]})
        out, _ = di.suppress(frame, ["q"], 2)
        assert (out["q"] == 1.0).sum() == 3

    def test_should_suppress_nothing_when_every_class_is_large_enough(self):
        frame = pd.DataFrame({"q": [1.0, 1.0, 2.0, 2.0]})
        _, n = di.suppress(frame, ["q"], 2)
        assert n == 0


class TestDeriveFeatures:
    def test_should_emit_exactly_the_documented_feature_set(self, simple_frame):
        out = di.derive_features(simple_frame, SEMESTERS)
        assert list(out.columns) == di.DERIVED_COLUMNS

    def test_should_compute_min_as_the_sequence_minimum(self, simple_frame):
        out = di.derive_features(simple_frame, SEMESTERS)
        assert out["gpa_min"].iloc[0] == pytest.approx(2.10)

    def test_should_compute_max_as_the_sequence_maximum(self, simple_frame):
        out = di.derive_features(simple_frame, SEMESTERS)
        assert out["gpa_max"].iloc[0] == pytest.approx(2.99)

    def test_should_compute_mean_over_observed_positions(self, simple_frame):
        out = di.derive_features(simple_frame, SEMESTERS)
        expected = (2.87 + 2.10 + 2.50 + 2.99) / 4
        assert out["gpa_mean"].iloc[0] == pytest.approx(expected)

    def test_should_compute_trend_as_final_half_minus_first_half(self, simple_frame):
        out = di.derive_features(simple_frame, SEMESTERS)
        expected = ((2.50 + 2.99) / 2) - ((2.87 + 2.10) / 2)
        assert out["gpa_trend"].iloc[0] == pytest.approx(expected)

    def test_should_give_zero_consistency_for_a_single_observed_semester(self):
        # Population standard deviation, so one observation gives 0 not NaN.
        frame = pd.DataFrame({"s1": [3.0], "s2": [np.nan]})
        out = di.derive_features(frame, ["s1", "s2"])
        assert out["gpa_consistency"].iloc[0] == pytest.approx(0.0)

    def test_should_count_semesters_below_the_weak_threshold(self):
        frame = pd.DataFrame(
            {"s1": [1.0], "s2": [1.9], "s3": [2.0], "s4": [3.0]}
        )
        out = di.derive_features(frame, ["s1", "s2", "s3", "s4"])
        assert out["n_weak_semesters"].iloc[0] == 2

    def test_should_skip_missing_positions_when_averaging(self):
        frame = pd.DataFrame({"s1": [3.0], "s2": [np.nan], "s3": [1.0], "s4": [np.nan]})
        out = di.derive_features(frame, ["s1", "s2", "s3", "s4"])
        assert out["gpa_mean"].iloc[0] == pytest.approx(2.0)

    def test_should_apply_the_prefix_to_every_emitted_column(self, simple_frame):
        out = di.derive_features(simple_frame, SEMESTERS, prefix="atk_")
        assert all(c.startswith("atk_") for c in out.columns)

    def test_constraining_columns_should_be_a_subset_of_derived_columns(self):
        assert set(di.CONSTRAINING_COLUMNS) <= set(di.DERIVED_COLUMNS)

    def test_constraining_columns_should_exclude_the_non_linear_features(self):
        # n_weak_semesters is a count and gpa_consistency is non-linear, so
        # neither can enter interval propagation.
        assert "n_weak_semesters" not in di.CONSTRAINING_COLUMNS
        assert "gpa_consistency" not in di.CONSTRAINING_COLUMNS


class TestDerivationIsScaleFree:
    """The same function is used on original and on generalised values.

    Experiment C depends on that being literally the same code path, so a
    difference in results cannot come from a difference in how features were
    computed.
    """

    def test_should_give_lower_or_equal_min_when_fed_generalised_values(
        self, simple_frame
    ):
        banded = di.generalise(simple_frame, SEMESTERS, 0.5)
        original = di.derive_features(simple_frame, SEMESTERS)
        protected = di.derive_features(banded, SEMESTERS)
        assert (protected["gpa_min"] <= original["gpa_min"] + 1e-9).all()

    def test_should_give_lower_or_equal_mean_when_fed_generalised_values(
        self, simple_frame
    ):
        banded = di.generalise(simple_frame, SEMESTERS, 0.5)
        original = di.derive_features(simple_frame, SEMESTERS)
        protected = di.derive_features(banded, SEMESTERS)
        assert (protected["gpa_mean"] <= original["gpa_mean"] + 1e-9).all()
