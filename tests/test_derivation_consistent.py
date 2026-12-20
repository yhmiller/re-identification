"""The engineered artefact: derivation-consistent generalisation.

The thesis makes one claim about this code, that the baseline and the proposed
arm differ in exactly one step. Everything here exists to hold that claim to
account, because if the two arms differ anywhere else then the measured
difference in disclosure risk is not attributable to the derivation source and
the contribution does not stand.
"""
import numpy as np
import pandas as pd
import pytest

import deidentify as di
import derivation_consistent as dc

SEMESTERS = ["s1", "s2", "s3", "s4"]


@pytest.fixture
def frame():
    rng = np.random.default_rng(20260819)
    return pd.DataFrame(
        rng.uniform(0.0, 4.0, size=(40, 4)).round(2), columns=SEMESTERS
    )


class TestModeValidation:
    def test_should_reject_an_unknown_mode(self, frame):
        with pytest.raises(ValueError):
            dc.build(frame, SEMESTERS, mode="sideways")

    def test_should_accept_the_legacy_leaky_alias_as_baseline(self, frame):
        release = dc.build(frame, SEMESTERS, band_width=0.5, mode="leaky")
        assert release.mode == dc.BASELINE

    def test_should_accept_the_legacy_safe_alias_as_proposed(self, frame):
        release = dc.build(frame, SEMESTERS, band_width=0.5, mode="safe")
        assert release.mode == dc.PROPOSED


class TestTheSingleModifiedStep:
    """Steps 1, 2 and 4 must be identical between the arms. Only step 3 differs."""

    def test_should_produce_identical_source_columns_in_both_arms(self, frame):
        base = dc.baseline(frame, SEMESTERS, band_width=0.5)
        prop = dc.proposed(frame, SEMESTERS, band_width=0.5)
        pd.testing.assert_frame_equal(
            base.frame[SEMESTERS], prop.frame[SEMESTERS]
        )

    def test_should_suppress_the_same_records_in_both_arms(self, frame):
        base = dc.baseline(frame, SEMESTERS, band_width=1.0, suppress_k=3)
        prop = dc.proposed(frame, SEMESTERS, band_width=1.0, suppress_k=3)
        assert base.records_suppressed == prop.records_suppressed

    def test_should_publish_the_same_derived_column_names_in_both_arms(self, frame):
        base = dc.baseline(frame, SEMESTERS, band_width=0.5)
        prop = dc.proposed(frame, SEMESTERS, band_width=0.5)
        assert base.derived_columns == prop.derived_columns

    def test_should_differ_in_the_derived_values(self, frame):
        base = dc.baseline(frame, SEMESTERS, band_width=0.5)
        prop = dc.proposed(frame, SEMESTERS, band_width=0.5)
        assert not base.frame["gpa_mean"].equals(prop.frame["gpa_mean"])


class TestBaselineArm:
    def test_should_derive_from_the_original_values(self, frame):
        release = dc.baseline(frame, SEMESTERS, band_width=0.5)
        expected = di.derive_features(frame, SEMESTERS)
        pd.testing.assert_series_equal(
            release.frame["gpa_mean"], expected["gpa_mean"], check_names=False
        )

    def test_should_publish_derived_features_at_original_precision(self, frame):
        # The give-away: the baseline's minimum is an exact order statistic of
        # the unprotected sequence, so it appears in the original values.
        release = dc.baseline(frame, SEMESTERS, band_width=0.5)
        originals = set(np.round(frame[SEMESTERS].values.ravel(), 9))
        published = set(np.round(release.frame["gpa_min"].values, 9))
        assert published <= originals


class TestProposedArm:
    def test_should_derive_from_the_generalised_values(self, frame):
        release = dc.proposed(frame, SEMESTERS, band_width=0.5)
        banded = di.generalise(frame, SEMESTERS, 0.5)
        expected = di.derive_features(banded, SEMESTERS)
        pd.testing.assert_series_equal(
            release.frame["gpa_mean"], expected["gpa_mean"], check_names=False
        )

    def test_should_publish_a_minimum_that_lies_on_a_band_edge(self, frame):
        release = dc.proposed(frame, SEMESTERS, band_width=0.5)
        remainder = np.mod(release.frame["gpa_min"].dropna().values, 0.5)
        assert np.allclose(remainder, 0.0) or np.allclose(remainder, 0.5)

    def test_should_never_reveal_more_than_the_band_edge(self, frame):
        # Every proposed minimum is <= the corresponding baseline minimum,
        # because banding only ever floors.
        base = dc.baseline(frame, SEMESTERS, band_width=0.5)
        prop = dc.proposed(frame, SEMESTERS, band_width=0.5)
        assert (prop.frame["gpa_min"] <= base.frame["gpa_min"] + 1e-9).all()


class TestNoneMode:
    def test_should_publish_no_derived_features(self, frame):
        release = dc.build(frame, SEMESTERS, band_width=0.5, mode=dc.NONE)
        assert release.derived_columns == []

    def test_should_expose_only_the_source_columns_as_visible(self, frame):
        release = dc.build(frame, SEMESTERS, band_width=0.5, mode=dc.NONE)
        assert release.visible_columns == SEMESTERS


class TestRelease:
    def test_visible_columns_should_cover_source_and_derived(self, frame):
        release = dc.proposed(frame, SEMESTERS, band_width=0.5)
        assert release.visible_columns == SEMESTERS + di.DERIVED_COLUMNS

    def test_should_report_the_band_width_it_was_built_with(self, frame):
        release = dc.proposed(frame, SEMESTERS, band_width=0.25)
        assert release.band_width == 0.25

    def test_should_report_zero_band_width_when_none_was_applied(self, frame):
        release = dc.proposed(frame, SEMESTERS)
        assert release.band_width == 0.0

    def test_should_flag_a_release_that_suppression_emptied(self):
        # Every record unique, so k=2 suppresses all of them.
        unique = pd.DataFrame({c: np.arange(5, dtype=float) * 10 for c in SEMESTERS})
        release = dc.proposed(unique, SEMESTERS, band_width=0.5, suppress_k=2)
        assert release.fully_suppressed

    def test_should_not_flag_a_release_that_retains_records(self, frame):
        release = dc.proposed(frame, SEMESTERS, band_width=1.0)
        assert not release.fully_suppressed


class TestNoMutationOfCallerData:
    def test_should_not_mutate_the_input_frame(self, frame):
        before = frame.copy()
        dc.baseline(frame, SEMESTERS, band_width=0.5, suppress_k=2)
        dc.proposed(frame, SEMESTERS, band_width=0.5, suppress_k=2)
        pd.testing.assert_frame_equal(frame, before)


class TestTheSelectiveRuleExistsInOnePlaceEffectively:
    """The selective split is implemented twice, and the two must agree.

    `derivation_consistent.build` applies it over the source sequence to make
    the release; `risk_utility.derived_block` applies it over the predictor
    positions to make the modelled matrix. The scopes differ by design, since
    deriving over the whole sequence would leak the outcome, but the rule about
    which features come from which source must not.

    Reading the block off the release instead is target leakage, and shows up
    as an AUC-PR of 1.000.
    """

    @pytest.mark.parametrize("name", ["allied_health", "nursing", "public"])
    def test_both_implementations_split_the_features_the_same_way(self, name):
        import deidentify as di
        import derivation_consistent as dc
        import risk_utility as ru
        import strata as st

        try:
            stratum = st.load_all([name])[name]
        except Exception as exc:
            pytest.skip(f"corpus unavailable: {exc}")

        band = stratum.band_widths[1]
        release = dc.build(stratum.frame, stratum.predictors, band, None,
                           dc.SELECTIVE)
        from_build = release.frame[di.DERIVED_COLUMNS]
        from_helper = ru.derived_block(stratum.frame, release.frame,
                                       stratum.predictors, dc.SELECTIVE)
        assert from_build.equals(from_helper[from_build.columns])

    @pytest.mark.parametrize("name", ["allied_health", "nursing", "public"])
    def test_constraining_features_come_from_the_protected_values(self, name):
        import deidentify as di
        import derivation_consistent as dc
        import strata as st

        try:
            stratum = st.load_all([name])[name]
        except Exception as exc:
            pytest.skip(f"corpus unavailable: {exc}")

        band = stratum.band_widths[1]
        columns = stratum.predictors
        selective = dc.build(stratum.frame, columns, band, None, dc.SELECTIVE).frame
        proposed = dc.build(stratum.frame, columns, band, None, dc.PROPOSED).frame
        baseline = dc.build(stratum.frame, columns, band, None, dc.BASELINE).frame

        for column in di.CONSTRAINING_COLUMNS:
            assert selective[column].equals(proposed[column]), column
        for column in set(di.DERIVED_COLUMNS) - set(di.CONSTRAINING_COLUMNS):
            assert selective[column].equals(baseline[column]), column
