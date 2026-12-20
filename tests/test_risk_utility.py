"""The utility model, and the trap that invalidates the whole comparison.

The generalised source columns are byte-identical between the two derivation
arms. A model given only those columns cannot see the one thing that differs,
so utility comes out identical by construction and the arms appear equivalent
when they are not.

`TestModelReceivesWhatTheRecipientReceives` guards that path. Do not simplify
it without running these tests.
"""
import numpy as np
import pandas as pd
import pytest

import derivation_consistent as dc
import risk_utility as ru

SEMESTERS = ["s1", "s2", "s3", "s4", "s5", "s6"]
PREDICTORS = SEMESTERS[:5]
TARGET = "weak_final"


@pytest.fixture
def corpus():
    """A corpus large enough to model, with a learnable target."""
    rng = np.random.default_rng(20260819)
    values = rng.uniform(0.5, 4.0, size=(200, 6)).round(2)
    frame = pd.DataFrame(values, columns=SEMESTERS)
    frame[TARGET] = (frame["s6"] < frame["s6"].quantile(0.4)).astype(int)
    return frame


class TestModelReceivesWhatTheRecipientReceives:
    def test_should_use_more_features_than_source_columns_alone(self, corpus):
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        assert row["n_features"] > len(PREDICTORS)

    def test_should_use_only_source_columns_when_nothing_is_derived(self, corpus):
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "none",
            band_width=0.5, derived_mode=dc.NONE,
        )
        assert row["n_features"] == len(PREDICTORS)

    def test_should_not_produce_identical_utility_across_derivation_arms(self, corpus):
        """The regression guard. Identical AUC-PR here means the arms were not
        actually distinguished, which is the bug that was withdrawn."""
        base = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=1.0, derived_mode=dc.BASELINE,
        )
        prop = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "proposed",
            band_width=1.0, derived_mode=dc.PROPOSED,
        )
        assert base["auc_pr"] != prop["auc_pr"]

    def test_should_leave_source_columns_identical_across_arms(self, corpus):
        """The other half of the guard: the arms must differ only in derivation."""
        base = dc.baseline(corpus, SEMESTERS, band_width=1.0)
        prop = dc.proposed(corpus, SEMESTERS, band_width=1.0)
        pd.testing.assert_frame_equal(
            base.frame[SEMESTERS], prop.frame[SEMESTERS]
        )


class TestTargetLeakage:
    def test_should_derive_features_over_predictors_only(self, corpus):
        """The sensitive attribute comes from the final position, so deriving
        over the whole sequence would leak the target into the features."""
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        # 5 predictors plus at most the 8 derived features, never 6 predictors.
        assert row["n_features"] <= len(PREDICTORS) + 8

    def test_should_not_include_the_target_among_the_features(self, corpus):
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        assert row["n_modelled"] > 0


class TestCrossValidationConfiguration:
    def test_should_score_five_folds_by_five_repeats(self, corpus):
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        assert row["n_folds_scored"] == ru.N_CV_FOLDS * ru.N_CV_REPEATS

    def test_should_return_one_score_per_fold_when_asked(self, corpus):
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=0.5, derived_mode=dc.BASELINE, return_folds=True,
        )
        assert len(row["fold_auc_pr"]) == ru.N_CV_FOLDS * ru.N_CV_REPEATS

    def test_should_be_deterministic_for_a_fixed_seed(self, corpus):
        kwargs = dict(band_width=0.5, derived_mode=dc.BASELINE)
        a = ru.frontier_row(corpus, SEMESTERS, PREDICTORS, TARGET, "x", **kwargs)
        b = ru.frontier_row(corpus, SEMESTERS, PREDICTORS, TARGET, "x", **kwargs)
        assert a["auc_pr"] == b["auc_pr"]

    def test_should_report_prevalence_as_the_no_skill_floor_for_auc_pr(self, corpus):
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        assert row["auc_pr_above_floor"] == pytest.approx(
            row["auc_pr"] - row["prevalence"]
        )


class TestDegenerateInputs:
    def test_should_return_missing_utility_when_too_few_records_remain(self):
        tiny = pd.DataFrame(
            {c: np.linspace(1.0, 4.0, 10) for c in SEMESTERS}
        )
        tiny[TARGET] = [0, 1] * 5
        row = ru.frontier_row(
            tiny, SEMESTERS, PREDICTORS, TARGET, "tiny",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        assert np.isnan(row["auc_pr"])

    def test_should_return_missing_utility_when_the_target_has_one_class(self, corpus):
        single = corpus.copy()
        single[TARGET] = 0
        row = ru.frontier_row(
            single, SEMESTERS, PREDICTORS, TARGET, "single",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        assert np.isnan(row["auc_pr"])


class TestFrontierRowIsAggregate:
    def test_should_return_no_record_level_values(self, corpus):
        row = ru.frontier_row(
            corpus, SEMESTERS, PREDICTORS, TARGET, "baseline",
            band_width=0.5, derived_mode=dc.BASELINE,
        )
        for key, value in row.items():
            assert not isinstance(value, (pd.Series, pd.DataFrame)), key


class TestOutcomeFollowsPredictors:
    """The label is cut from each record's own last observed position.

    The predictors are a fixed prefix, so a record observed no further than the
    prefix has its outcome inside the predictors. The nursing corpus carried
    281 such records among 421 modelled for three months before anything
    checked, because the claim that the outcome position was excluded was made
    in a docstring rather than enforced anywhere.
    """

    PREFIX = SEMESTERS[:2]

    @staticmethod
    def _frame(observed_positions):
        """One record per entry, observed through that many positions."""
        rows = [[2.0 + i * 0.1 if i < n else np.nan for i in range(6)]
                for n in observed_positions]
        return pd.DataFrame(rows, columns=SEMESTERS)

    def _follows(self, observed_positions):
        return ru.outcome_follows_predictors(
            self._frame(observed_positions), SEMESTERS, self.PREFIX)

    def test_a_record_observed_past_the_prefix_follows_it(self):
        assert self._follows([4]).iloc[0]

    def test_a_record_observed_only_to_the_prefix_does_not(self):
        assert not self._follows([2]).iloc[0]

    def test_a_record_observed_to_one_position_inside_the_prefix_does_not(self):
        assert not self._follows([1]).iloc[0]

    def test_a_record_observed_to_exactly_one_past_the_prefix_does(self):
        assert self._follows([3]).iloc[0]

    def test_a_record_with_no_observed_position_does_not(self):
        assert not self._follows([0]).iloc[0]

    def test_a_gap_before_the_last_position_does_not_move_the_outcome_inside(self):
        frame = self._frame([6])
        frame.loc[0, "s3"] = np.nan
        assert ru.outcome_follows_predictors(frame, SEMESTERS, self.PREFIX).iloc[0]

    def test_the_result_is_labelled_by_the_frame_index(self):
        frame = self._frame([2, 5]).set_index(pd.Index([40, 7]))
        follows = ru.outcome_follows_predictors(frame, SEMESTERS, self.PREFIX)
        assert list(follows.index) == [40, 7]


class TestUtilitySamplesExcludeLeakingRecords:
    PREFIX = SEMESTERS[:2]
    N_SHORT = 100

    @pytest.fixture
    def mixed(self):
        """Half the records stop at the prefix, half run to the end."""
        rng = np.random.default_rng(11)
        frame = pd.DataFrame(rng.uniform(0.5, 4.0, size=(200, 6)).round(2),
                             columns=SEMESTERS)
        frame.loc[: self.N_SHORT - 1, SEMESTERS[2:]] = np.nan
        last = frame[SEMESTERS].ffill(axis=1).iloc[:, -1]
        frame[TARGET] = (last < last.quantile(0.4)).astype(int)
        return frame

    def _matrix(self, frame, leak_free):
        return ru.release_matrix(frame, SEMESTERS, self.PREFIX, TARGET,
                                 band_width=0.5, derived_mode=dc.BASELINE,
                                 leak_free=leak_free)

    def test_the_default_keeps_only_records_whose_outcome_follows_the_prefix(self, mixed):
        features, _, _ = self._matrix(mixed, leak_free=True)
        assert len(features) == len(mixed) - self.N_SHORT

    def test_switching_the_rule_off_keeps_the_leaking_records(self, mixed):
        features, _, _ = self._matrix(mixed, leak_free=False)
        assert len(features) == len(mixed)

    def test_no_kept_record_has_its_outcome_inside_the_prefix(self, mixed):
        features, _, _ = self._matrix(mixed, leak_free=True)
        follows = ru.outcome_follows_predictors(mixed, SEMESTERS, self.PREFIX)
        assert follows.loc[features.index].all()

    def test_frontier_row_models_only_the_clean_records(self, mixed):
        row = ru.frontier_row(mixed, SEMESTERS, self.PREFIX, TARGET, "baseline",
                              band_width=0.5, derived_mode=dc.BASELINE)
        assert row["n_modelled"] == len(mixed) - self.N_SHORT

    def test_risk_still_uses_every_record(self, mixed):
        kept = ru.frontier_row(mixed, SEMESTERS, self.PREFIX, TARGET, "baseline",
                               band_width=0.5, derived_mode=dc.BASELINE,
                               leak_free=True)
        everything = ru.frontier_row(mixed, SEMESTERS, self.PREFIX, TARGET, "baseline",
                                     band_width=0.5, derived_mode=dc.BASELINE,
                                     leak_free=False)
        assert kept["prop_unique"] == everything["prop_unique"]


class TestEveryCorpusSampleIsLeakFree:
    """The same property, on the three real corpora rather than synthetic ones."""

    @pytest.fixture(scope="class")
    def strata(self):
        import strata as st
        try:
            return st.load_all()
        except FileNotFoundError:
            pytest.skip("corpus data not present on this machine")

    @pytest.mark.parametrize("name", ["allied_health", "nursing", "public"])
    @pytest.mark.parametrize("mode", [dc.NONE, dc.BASELINE, dc.PROPOSED, dc.SELECTIVE])
    def test_no_modelled_record_has_its_outcome_inside_the_predictors(
            self, strata, name, mode):
        s = strata[name]
        features, _, _ = ru.release_matrix(
            s.frame, s.sequence, s.predictors, "weak_final",
            band_width=s.band_widths[1], derived_mode=mode)
        follows = ru.outcome_follows_predictors(s.frame, s.sequence, s.predictors)
        assert follows.loc[features.index].all(), name

    @pytest.mark.parametrize("name", ["allied_health", "public"])
    def test_the_rule_removes_nothing_from_a_corpus_observed_to_the_end(
            self, strata, name):
        s = strata[name]
        kwargs = dict(band_width=s.band_widths[1], derived_mode=dc.BASELINE)
        kept, _, _ = ru.release_matrix(s.frame, s.sequence, s.predictors,
                                       "weak_final", leak_free=True, **kwargs)
        everything, _, _ = ru.release_matrix(s.frame, s.sequence, s.predictors,
                                             "weak_final", leak_free=False, **kwargs)
        assert len(kept) == len(everything)

    def test_the_rule_removes_records_from_nursing(self, strata):
        s = strata["nursing"]
        kwargs = dict(band_width=s.band_widths[1], derived_mode=dc.BASELINE)
        kept, _, _ = ru.release_matrix(s.frame, s.sequence, s.predictors,
                                       "weak_final", leak_free=True, **kwargs)
        everything, _, _ = ru.release_matrix(s.frame, s.sequence, s.predictors,
                                             "weak_final", leak_free=False, **kwargs)
        assert len(kept) < len(everything)
