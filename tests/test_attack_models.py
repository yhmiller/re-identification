"""The reconstruction attack, and the guarantee it must never break.

Containment is the load-bearing property. The attack narrows an interval using
only what the custodian published, so the true value must lie inside the
narrowed interval every time. Results Section 3.8 reports containment at 100%
across all nine configurations. If containment can fail then that number is not
a guarantee, it is an average, and the whole reconstruction argument weakens.

These tests run the attack on synthetic sequences with known truth, so
containment is checked against values the test itself chose.
"""
import numpy as np
import pandas as pd
import pytest

import attack_models as am
import deidentify as di

SEMESTERS = ["s1", "s2", "s3", "s4"]


def _run_attack(frame, band_width, derive_from=None):
    """Band the frame, publish derived features, then attack."""
    banded = di.generalise(frame, SEMESTERS, band_width)
    low, high = di.band_intervals(frame, SEMESTERS, band_width)
    origin = frame if derive_from is None else derive_from
    derived = di.derive_features(origin, SEMESTERS)
    return am.reconstruct(banded, SEMESTERS, low, high, derived)


@pytest.fixture
def truth():
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        rng.uniform(0.0, 4.0, size=(60, 4)).round(2), columns=SEMESTERS
    )


class TestContainment:
    """The guarantee. Every true value stays inside its narrowed interval."""

    @pytest.mark.parametrize("band_width", [0.25, 0.5, 1.0, 2.0])
    def test_should_contain_every_true_value_at_any_band_width(self, truth, band_width):
        low, high, _ = _run_attack(truth, band_width)
        inside = (truth[SEMESTERS] >= low - am.EXACT_TOLERANCE) & (
            truth[SEMESTERS] <= high + am.EXACT_TOLERANCE
        )
        assert inside.all().all()

    def test_should_never_produce_an_inverted_interval(self, truth):
        low, high, _ = _run_attack(truth, 0.5)
        assert (high >= low - am.EXACT_TOLERANCE).all().all()


class TestNarrowing:
    def test_should_never_widen_an_interval(self, truth):
        band_width = 0.5
        low, high, _ = _run_attack(truth, band_width)
        widths = (high - low).values
        assert np.nanmax(widths) <= band_width + am.EXACT_TOLERANCE

    def test_should_pin_every_value_when_the_sequence_is_constant(self):
        # Every value equal means min == max == mean, which pins all of them.
        frame = pd.DataFrame({c: [2.75] for c in SEMESTERS})
        low, high, summary = _run_attack(frame, 1.0)
        assert summary["semesters_pinned_to_point"].iloc[0] == 4


class TestRecoveryIsCheckedAgainstTheTruth:
    """A pinned interval is not a recovered value.

    Against a protected arm the published features are computed from the banded
    grades, so the attack reasons from a false premise and collapses intervals
    onto points that exclude the truth. Those were counted as recovered, which
    reported a successful attack precisely where the protection held.
    """

    BAND_WIDTH = 0.5

    def _metrics(self, truth, from_bands):
        origin = (di.generalise(truth, SEMESTERS, self.BAND_WIDTH) if from_bands
                  else None)
        low, high, summary = _run_attack(truth, self.BAND_WIDTH, derive_from=origin)
        return am.recovery_metrics(low, high, summary, self.BAND_WIDTH,
                                   truth=truth[SEMESTERS])

    def test_every_pinned_value_is_recovered_when_features_come_from_the_source(
            self, truth):
        metrics = self._metrics(truth, from_bands=False)
        assert (metrics["values_recovered_exactly"]
                == metrics["values_pinned_to_point"])

    def test_pinned_values_outnumber_recovered_ones_when_features_come_from_bands(
            self, truth):
        metrics = self._metrics(truth, from_bands=True)
        assert (metrics["values_pinned_to_point"]
                > metrics["values_recovered_exactly"])

    def test_containment_fails_when_features_come_from_bands(self, truth):
        metrics = self._metrics(truth, from_bands=True)
        assert metrics["containment_check"] < 1.0


class TestMissingData:
    def test_should_leave_unobserved_positions_missing(self):
        frame = pd.DataFrame(
            {"s1": [2.5], "s2": [np.nan], "s3": [3.0], "s4": [np.nan]}
        )
        low, high, _ = _run_attack(frame, 0.5)
        assert np.isnan(low["s2"].iloc[0])
        assert np.isnan(low["s4"].iloc[0])

    def test_should_count_only_observed_positions(self):
        frame = pd.DataFrame(
            {"s1": [2.5], "s2": [np.nan], "s3": [3.0], "s4": [np.nan]}
        )
        _, _, summary = _run_attack(frame, 0.5)
        assert summary["semesters_observed"].iloc[0] == 2

    def test_should_return_the_input_untouched_when_nothing_is_observed(self):
        nan4 = np.array([np.nan] * 4)
        low, high = am.reconstruct_row(nan4, nan4, {}, 4)
        assert np.isnan(low).all()


class TestRecoveryMetricsAreAggregate:
    """No function in the attack path may return a record-level result."""

    def test_should_return_only_scalars(self, truth):
        low, high, summary = _run_attack(truth, 0.5)
        metrics = am.recovery_metrics(low, high, summary, 0.5, truth=truth)
        assert all(np.isscalar(v) or v is None for v in metrics.values())

    def test_should_report_containment_of_one_when_the_attack_is_sound(self, truth):
        low, high, summary = _run_attack(truth, 0.5)
        metrics = am.recovery_metrics(low, high, summary, 0.5, truth=truth)
        assert metrics["containment_check"] == pytest.approx(1.0)

    def test_should_not_leak_any_index_from_the_source_frame(self, truth):
        low, high, summary = _run_attack(truth, 0.5)
        metrics = am.recovery_metrics(low, high, summary, 0.5, truth=truth)
        for value in metrics.values():
            assert not isinstance(value, (pd.Series, pd.DataFrame, list, dict))


class TestConvergence:
    def test_should_terminate_on_a_sequence_that_pins_immediately(self):
        low, high = am.reconstruct_row(
            np.array([2.0, 2.0]), np.array([3.0, 3.0]),
            {"gpa_min": 2.5, "gpa_max": 2.5, "gpa_mean": 2.5}, 2,
        )
        assert np.allclose(high - low, 0.0, atol=am.EXACT_TOLERANCE)

    def test_should_not_move_intervals_when_no_features_are_published(self):
        low, high = am.reconstruct_row(
            np.array([2.0, 2.5]), np.array([2.5, 3.0]), {}, 2
        )
        assert np.allclose(low, [2.0, 2.5])
        assert np.allclose(high, [2.5, 3.0])


class TestWhyTheProposedArmAddsNoInformation:
    """The mechanism behind the contribution, stated as a property.

    Experiment C measures that recomputing features from the bands holds the
    protection, using uniqueness. It does not explain why. The reason is
    arithmetic: under the proposed arm every derived feature is a deterministic
    function of the columns already published, so a recipient can recompute them
    and learns nothing a band did not already tell them.

    The reconstruction attack is therefore only ever run against the baseline
    arm in the pipeline. Running it against the proposed arm would be a category
    error, because it assumes the published features are exact statistics of the
    unprotected values, which under the proposed arm they are not.
    """

    def test_proposed_features_should_be_recomputable_from_the_released_columns(
        self, truth
    ):
        released = di.generalise(truth, SEMESTERS, 0.5)
        published = di.derive_features(released, SEMESTERS)
        recipient_recomputes = di.derive_features(released[SEMESTERS], SEMESTERS)
        pd.testing.assert_frame_equal(published, recipient_recomputes)

    def test_baseline_features_should_not_be_recomputable_from_released_columns(
        self, truth
    ):
        released = di.generalise(truth, SEMESTERS, 0.5)
        published = di.derive_features(truth, SEMESTERS)
        recipient_recomputes = di.derive_features(released[SEMESTERS], SEMESTERS)
        assert not published["gpa_mean"].equals(recipient_recomputes["gpa_mean"])

    def test_baseline_should_publish_values_outside_what_the_bands_imply(self, truth):
        # This is the leak in one line: the baseline mean is not a value the
        # recipient could have derived, so it carries new information.
        released = di.generalise(truth, SEMESTERS, 0.5)
        baseline_mean = di.derive_features(truth, SEMESTERS)["gpa_mean"]
        band_mean = di.derive_features(released[SEMESTERS], SEMESTERS)["gpa_mean"]
        assert (baseline_mean >= band_mean - am.EXACT_TOLERANCE).all()
        assert (baseline_mean > band_mean + am.EXACT_TOLERANCE).any()
