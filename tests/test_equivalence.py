"""Equivalence testing on paired cross-validation fold differences.

The marking template requires, for every question phrased as "no difference",
a smallest effect that matters, a 90% interval and a verdict of equivalent,
not equivalent or inconclusive. A non-significant p value is not a verdict.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as _stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import stats_validation as sv  # noqa: E402

N_FOLDS = 25
DEGREES_OF_FREEDOM = N_FOLDS - 1
WIDE_BOUND = 0.05
NARROW_BOUND = 0.01


def _alternating(magnitude, n=N_FOLDS):
    """Differences that alternate about zero, so the mean is near zero."""
    return np.array([magnitude * (1 if i % 2 == 0 else -1) for i in range(n)])


class TestTheVerdict:
    def test_tight_differences_inside_a_wide_bound_are_equivalent(self):
        differences = _alternating(0.001)

        result = sv.equivalence_test(differences, WIDE_BOUND)

        assert result["verdict"] == "equivalent"

    def test_a_large_difference_outside_the_bound_is_not_equivalent(self):
        differences = 0.20 + _alternating(0.001)

        result = sv.equivalence_test(differences, WIDE_BOUND)

        assert result["verdict"] == "not equivalent"

    def test_noisy_differences_around_zero_are_inconclusive(self):
        differences = _alternating(0.10)

        result = sv.equivalence_test(differences, NARROW_BOUND)

        assert result["verdict"] == "inconclusive"


class TestTheInterval:
    def test_the_interval_is_ninety_percent_not_ninety_five(self):
        differences = _alternating(0.01)

        result = sv.equivalence_test(differences, WIDE_BOUND)

        half_width = _stats.t.ppf(0.95, df=DEGREES_OF_FREEDOM) * result["corrected_se"]
        assert result["ci_high"] - result["mean_difference"] == pytest.approx(half_width)

    def test_the_interval_uses_the_dependence_corrected_standard_error(self):
        differences = _alternating(0.01)

        result = sv.equivalence_test(differences, WIDE_BOUND)

        naive_se = float(np.sqrt(differences.var(ddof=1) / N_FOLDS))
        assert result["corrected_se"] / naive_se == pytest.approx(2.692582, rel=1e-5)


class TestTheBoundRequiredForEquivalence:
    def test_a_bound_just_above_the_required_one_gives_equivalence(self):
        differences = _alternating(0.01)
        required = sv.equivalence_bound_required(differences)

        result = sv.equivalence_test(differences, required * 1.001)

        assert result["verdict"] == "equivalent"

    def test_a_bound_just_below_the_required_one_does_not(self):
        differences = _alternating(0.01)
        required = sv.equivalence_bound_required(differences)

        result = sv.equivalence_test(differences, required * 0.999)

        assert result["verdict"] != "equivalent"


class TestTheTostProbability:
    def test_it_falls_below_five_percent_exactly_when_the_verdict_is_equivalent(self):
        differences = 0.02 + _alternating(0.01)
        required = sv.equivalence_bound_required(differences)

        at_each_bound = [sv.equivalence_test(differences, required * f)
                         for f in (0.9, 0.99, 1.01, 1.1)]

        assert all((r["tost_p"] < 0.05) == (r["verdict"] == "equivalent")
                   for r in at_each_bound)


class TestInputValidation:
    def test_a_negative_bound_is_rejected(self):
        with pytest.raises(ValueError):
            sv.equivalence_test(_alternating(0.01), -0.05)


import pandas as pd  # noqa: E402

RESULTS = ROOT / "results" / "disclosure"
EQUIVALENCE_FILE = RESULTS / "equivalence_tests.csv"
DISCUSSION = ROOT / "docs" / "manuscript" / "discussion.md"
FOLD_FILES = {"proposed": "confirmatory_fold_differences.csv",
              "selective": "posthoc_selective_fold_differences.csv"}


def _fold_differences(treatment, stratum, band_width):
    frame = pd.read_csv(RESULTS / FOLD_FILES[treatment])
    rows = frame[(frame.stratum == stratum) & (frame.band_width == band_width)]
    return rows.sort_values("fold")["difference"].to_numpy()


NEEDS_RESULTS = pytest.mark.skipif(
    not EQUIVALENCE_FILE.exists(),
    reason="results/ not built; run ./run.sh first",
)

NEEDS_MANUSCRIPT = pytest.mark.skipif(
    not DISCUSSION.exists(),
    reason="docs/manuscript/ is not in this repository",
)


@NEEDS_RESULTS
class TestTheEquivalenceOutputFile:
    def test_every_verdict_recomputes_from_the_fold_differences(self):
        written = pd.read_csv(EQUIVALENCE_FILE)

        recomputed = [
            sv.equivalence_test(
                _fold_differences(row.treatment, row.stratum, row.band_width),
                row.bound)["verdict"]
            for row in written.itertuples()
        ]

        assert recomputed == written["verdict"].tolist()

    def test_every_interval_recomputes_from_the_fold_differences(self):
        written = pd.read_csv(EQUIVALENCE_FILE)

        recomputed = [
            sv.equivalence_test(
                _fold_differences(row.treatment, row.stratum, row.band_width),
                row.bound)["ci_low"]
            for row in written.itertuples()
        ]

        assert recomputed == pytest.approx(written["ci_low"].tolist())

    def test_the_required_bound_recomputes_from_the_fold_differences(self):
        written = pd.read_csv(EQUIVALENCE_FILE)

        recomputed = [
            sv.equivalence_bound_required(
                _fold_differences(row.treatment, row.stratum, row.band_width))
            for row in written.itertuples()
        ]

        assert recomputed == pytest.approx(written["bound_required"].tolist())

    def test_it_covers_every_configuration_in_the_confirmatory_file(self):
        written = pd.read_csv(EQUIVALENCE_FILE)
        folds = pd.read_csv(RESULTS / FOLD_FILES["proposed"])

        covered = set(map(tuple, written[written.treatment == "proposed"]
                          [["stratum", "band_width"]].drop_duplicates().to_numpy()))

        assert covered == set(map(tuple, folds[["stratum", "band_width"]]
                                  .drop_duplicates().to_numpy()))


@NEEDS_RESULTS
@NEEDS_MANUSCRIPT
class TestTheNursingTruncationLimitation:
    """The Discussion states why nursing utility could not be resolved.

    Every count in that paragraph is read back from the pipeline, so a
    re-run that changes the leak audit fails here rather than at a
    verification.
    """

    @pytest.fixture(scope="class")
    def limitation(self):
        text = DISCUSSION.read_text()
        section = text.split("## 4.6 Limitations")[1].split("## 4.7")[0]
        paragraphs = [p for p in section.split("\n\n") if "truncated" in p]
        assert len(paragraphs) == 1, "expected one truncation paragraph"
        return " ".join(paragraphs[0].split())

    def test_it_states_how_many_records_had_the_outcome_inside_the_predictors(
            self, limitation):
        audit = pd.read_csv(RESULTS / "leak_audit_positions.csv")
        nursing = audit[audit.stratum == "nursing"].iloc[0]

        assert (f"{nursing.n_outcome_inside_predictors} of "
                f"{nursing.n_modelled} students") in limitation

    def test_it_states_how_many_records_remain(self, limitation):
        audit = pd.read_csv(RESULTS / "leak_audit_positions.csv")
        nursing = audit[audit.stratum == "nursing"].iloc[0]

        assert f"The {nursing.n_leak_free} remaining records" in limitation

    def test_it_states_the_newest_intake_contributed_the_records_it_did(
            self, limitation):
        composition = pd.read_csv(RESULTS / "leak_audit_group_composition.csv")
        newest = composition.sort_values("group").iloc[-1]

        assert f"{newest.n_modelled} records" in limitation

    def test_the_newest_intake_it_describes_really_retained_nothing(self):
        composition = pd.read_csv(RESULTS / "leak_audit_group_composition.csv")
        newest = composition.sort_values("group").iloc[-1]

        assert newest.n_leak_free == 0

    def test_it_states_the_range_of_bounds_equivalence_would_require(
            self, limitation):
        equivalence = pd.read_csv(EQUIVALENCE_FILE)
        nursing = equivalence[(equivalence.stratum == "nursing")
                              & (equivalence.treatment == "proposed")]

        low, high = nursing.bound_required.min(), nursing.bound_required.max()
        assert f"{low:.3f} to {high:.3f} AUC-PR" in limitation

    def test_every_nursing_verdict_it_relies_on_is_inconclusive(self):
        equivalence = pd.read_csv(EQUIVALENCE_FILE)
        nursing = equivalence[(equivalence.stratum == "nursing")
                              & (equivalence.treatment == "proposed")]

        assert set(nursing.verdict) == {"inconclusive"}
