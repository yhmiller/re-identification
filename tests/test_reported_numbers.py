"""The sections the first verification pass did not cover.

`test_manuscript_matches_results.py` checks Results 3.3, 3.4, 3.5, 3.7, 3.8 and
the Discussion. This module closes the gap: Results 3.1, 3.2, 3.6 and 3.9, and
every number in the Methods section.

That gap mattered. Checking it found four more errors on top of the seven the
first pass found, three of them in Section 3.9.

Tests that need the real corpora are separated into `TestFiguresNeedingTheData`
and skip when `data/` is absent, so the rest of the module still runs for anyone
who clones the repository without it.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results" / "disclosure"
METHODS = REPO_ROOT / "docs" / "manuscript" / "methods.md"
RESULTS_MD = REPO_ROOT / "docs" / "manuscript" / "results.md"

pytestmark = pytest.mark.skipif(
    not (RESULTS / "baseline_risk_profiles.csv").exists(),
    reason="results/ not built; run ./run.sh first",
)


@pytest.fixture(scope="module")
def methods_text():
    return METHODS.read_text()


@pytest.fixture(scope="module")
def results_text():
    return RESULTS_MD.read_text()


@pytest.fixture(scope="module")
def profiles():
    return pd.read_csv(RESULTS / "baseline_risk_profiles.csv")


@pytest.fixture(scope="module")
def frontier():
    return pd.read_csv(RESULTS / "risk_utility_frontier.csv")


def _profile(profiles, stratum, label):
    row = profiles[(profiles.stratum == stratum) & (profiles.label == label)]
    assert len(row) == 1, f"expected one profile for {stratum} / {label}"
    return row.iloc[0]


class TestSectionThreeTwoRiskProfile:
    """Every figure in Results 3.2, against baseline_risk_profiles.csv."""

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 9), ("nursing", 5), ("public", 226)]
    )
    def test_structural_minimum_class_size(self, profiles, stratum, expected):
        assert _profile(profiles, stratum, "structural only").min_class_size == expected

    @pytest.mark.parametrize("stratum", ["allied_health", "nursing", "public"])
    def test_structural_attributes_identify_nobody(self, profiles, stratum):
        assert _profile(profiles, stratum, "structural only").prop_unique == 0.0

    def test_allied_cgpa_alone_identifies_96_4_percent(self, profiles):
        row = _profile(profiles, "allied_health", "cgpa alone")
        assert round(row.prop_unique * 100, 1) == 96.4
        assert row.n_equivalence_classes == 108

    def test_nursing_cgpa_alone_identifies_36_2_percent(self, profiles):
        row = _profile(profiles, "nursing", "cgpa alone")
        assert round(row.prop_unique * 100, 1) == 36.2
        assert row.n_equivalence_classes == 310

    def test_public_full_set_identifies_85_7_percent(self, profiles):
        row = _profile(profiles, "public", "full candidate QI set")
        assert round(row.prop_unique * 100, 1) == 85.7

    def test_public_school_plus_demographics_identifies_1_8_percent(self, profiles):
        row = _profile(profiles, "public", "demographics only")
        assert round(row.prop_unique * 100, 1) == 1.8

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 0.111), ("nursing", 0.200),
                             ("public", 0.004)]
    )
    def test_structural_prosecutor_risk(self, profiles, stratum, expected):
        row = _profile(profiles, stratum, "structural only")
        assert round(row.prosecutor_risk, 3) == expected

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 0.055), ("nursing", 0.009),
                             ("public", 0.003)]
    )
    def test_structural_marketer_risk(self, profiles, stratum, expected):
        row = _profile(profiles, stratum, "structural only")
        assert round(row.marketer_risk, 3) == expected

    @pytest.mark.parametrize(
        "stratum,classes,median", [("allied_health", 6, 22.0), ("nursing", 5, 146.0),
                                   ("public", 2, 423.0)]
    )
    def test_structural_class_structure(self, profiles, stratum, classes, median):
        row = _profile(profiles, stratum, "structural only")
        assert row.n_equivalence_classes == classes
        assert row.median_class_size == median

    @pytest.mark.parametrize(
        "stratum,classes", [("allied_health", 110), ("nursing", 566), ("public", 598)]
    )
    def test_full_set_class_count(self, profiles, stratum, classes):
        assert _profile(profiles, stratum,
                        "full candidate QI set").n_equivalence_classes == classes

    def test_no_record_below_k_five_under_structural_attributes(self, profiles):
        for stratum in ("allied_health", "nursing", "public"):
            share = _profile(profiles, stratum, "structural only").share_below_k
            assert "k<5:0.000" in share, stratum

    def test_allied_cgpa_share_below_k_thresholds(self, profiles):
        share = _profile(profiles, "allied_health", "cgpa alone").share_below_k
        assert "k<2:0.964" in share
        assert "k<3:1.000" in share

    def test_nursing_cgpa_share_below_k_thresholds(self, profiles):
        share = _profile(profiles, "nursing", "cgpa alone").share_below_k
        assert "k<2:0.362" in share
        assert "k<3:0.557" in share
        assert "k<5:0.728" in share

    def test_l_diversity_is_two_only_for_structural_allied_and_public(self, profiles):
        two = profiles[profiles.min_l_diversity == 2]
        assert set(zip(two.stratum, two.label)) == {
            ("allied_health", "structural only"), ("public", "structural only")
        }

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 0.591), ("nursing", 0.597),
                             ("public", 0.536)]
    )
    def test_max_t_closeness_under_full_set(self, profiles, stratum, expected):
        row = _profile(profiles, stratum, "full candidate QI set")
        assert round(row.max_t_closeness, 3) == expected

    def test_allied_precision_sweep_falls_only_at_zero_decimals(self):
        sweep = pd.read_csv(RESULTS / "precision_sweep.csv")
        allied = sweep[sweep.stratum == "allied_health"].set_index("precision")
        assert (allied.loc[[3, 2, 1], "prop_unique"] == 1.0).all()
        assert round(allied.loc[0, "prop_unique"] * 100, 1) == 66.4

    def test_public_precision_sweep_is_flat(self):
        sweep = pd.read_csv(RESULTS / "precision_sweep.csv")
        public = sweep[sweep.stratum == "public"]
        assert public.prop_unique.nunique() == 1


class TestSectionThreeSixFoldStability:
    """Results 3.6, against confirmatory_fold_differences.csv."""

    @pytest.fixture(scope="class")
    def folds(self):
        return pd.read_csv(RESULTS / "confirmatory_fold_differences.csv")

    def test_should_hold_225_paired_differences(self, folds):
        assert len(folds) == 225

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 43), ("nursing", 62), ("public", 75)]
    )
    def test_folds_below_zero(self, folds, stratum, expected):
        assert int((folds[folds.stratum == stratum].difference < 0).sum()) == expected

    @pytest.mark.parametrize(
        "stratum,low,high", [("allied_health", -0.191, 0.102),
                             ("nursing", -0.242, 0.130),
                             ("public", -0.184, -0.001)]
    )
    def test_fold_ranges(self, folds, stratum, low, high):
        subset = folds[folds.stratum == stratum].difference
        assert round(subset.min(), 3) == low
        assert round(subset.max(), 3) == high

    def test_per_configuration_means_match_the_prose(self, folds, results_text):
        """Caught the nursing mean printed as -0.080 where the file says -0.079."""
        means = folds.groupby(["stratum", "band_width"]).difference.mean()
        for (stratum, band), value in means.items():
            printed = f"{value:+.3f}" if value > 0 else f"{value:.3f}"
            assert printed in results_text, f"{stratum} {band} -> {printed}"


class TestSectionThreeNineFrontier:
    """Results 3.9, against risk_utility_frontier.csv.

    Three errors were found here: the nursing retention figures at bands 0.50
    and 1.00, and the lower bound of the baseline-derivation retention range,
    which had been taken from a generalised-arm row.
    """

    def _row(self, frontier, stratum, config):
        row = frontier[
            (frontier.stratum == stratum) & (frontier.config == config)
        ]
        assert len(row) == 1, f"no unique row for {stratum} / {config}"
        return row.iloc[0]

    @pytest.mark.parametrize(
        "band,reduction,retained",
        [("band 0.25", 60.4, 107.2), ("band 0.5", 85.3, 102.0), ("band 1", 94.7, 99.4)],
    )
    def test_nursing_generalised_arms(self, frontier, band, reduction, retained):
        row = self._row(frontier, "nursing", band)
        assert round(row.risk_reduction * 100, 1) == reduction
        assert round(row.auc_pr_retained * 100, 1) == retained

    @pytest.mark.parametrize(
        "band,reduction,retained",
        [("band 1.25", 29.5, 98.7), ("band 2.5", 84.1, 93.1), ("band 5", 93.2, 85.8)],
    )
    def test_public_generalised_arms(self, frontier, band, reduction, retained):
        row = self._row(frontier, "public", band)
        assert round(row.risk_reduction * 100, 1) == reduction
        assert round(row.auc_pr_retained * 100, 1) == retained

    def test_nursing_suppression_at_k_below_five(self, frontier):
        row = self._row(frontier, "nursing", "band 0.5 + suppress k<5")
        assert round(row.risk_reduction * 100, 1) == 100.0
        assert round(row.auc_pr_retained * 100, 1) == 108.2
        assert row.n_modelled == 63

    def test_allied_suppression_empties_the_release(self, frontier):
        for k in (3, 5):
            row = self._row(frontier, "allied_health", f"band 0.5 + suppress k<{k}")
            assert row.n_modelled == 0

    def test_allied_largest_non_empty_risk_reduction(self, frontier):
        allied = frontier[
            (frontier.stratum == "allied_health") & (frontier.n_modelled > 0)
        ]
        assert round(allied.risk_reduction.max() * 100, 1) == 54.5

    def test_baseline_derivation_ranges(self, frontier):
        baseline = frontier[frontier.derived_mode == "baseline"]
        assert round(baseline.risk_reduction.min() * 100, 1) == 0.0
        assert round(baseline.risk_reduction.max() * 100, 1) == 17.0
        assert round(baseline.auc_pr_retained.min() * 100, 1) == 99.3
        assert round(baseline.auc_pr_retained.max() * 100, 1) == 110.3


def _provenance_table(methods_text):
    """The rows of the M3 provenance table, and nothing else.

    Scoped deliberately: asserting a count against the whole document would
    pass on any stray occurrence of the same number.
    """
    body = methods_text.split("## M3.", 1)[1].split("## M4.", 1)[0]
    rows = [ln for ln in body.split("\n") if ln.strip().startswith("|")]
    assert rows, "M3 has no provenance table"
    return "\n".join(rows)


class TestMethodsConfiguration:
    """Methods numbers that can be checked without loading the corpora."""

    def test_hyperparameters_in_table_two_match_the_code(self, methods_text):
        sys.path.insert(0, str(REPO_ROOT))
        import risk_utility as ru
        for key, value in ru.XGB_PARAMS.items():
            if key == "verbosity":
                continue
            assert f"`{key}`" in methods_text, key
            assert str(value) in methods_text, f"{key}={value}"

    def test_fold_design_matches_the_code(self, methods_text):
        sys.path.insert(0, str(REPO_ROOT))
        import risk_utility as ru
        assert ru.N_CV_FOLDS == 5
        assert ru.N_CV_REPEATS == 5
        assert "25 paired observations" in methods_text

    def test_seeds_match_the_code(self, methods_text):
        sys.path.insert(0, str(REPO_ROOT))
        import risk_utility as ru
        import stats_validation as sv
        assert f"seed {ru.BASE_SEED}" in methods_text
        assert str(sv.BOOTSTRAP_SEED) in methods_text

    def test_resampling_configuration_matches_the_code(self, methods_text):
        sys.path.insert(0, str(REPO_ROOT))
        import stats_validation as sv
        assert sv.BOOTSTRAP_RESAMPLES == 2000
        assert "2000 resamples" in methods_text
        assert "80%" in methods_text

    def test_band_fractions_match_the_code(self, methods_text):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        assert strata.BAND_FRACTIONS == (0.0625, 0.125, 0.25)
        for fraction in strata.BAND_FRACTIONS:
            assert str(fraction) in methods_text
        for width in (0.25, 0.5, 1.0):
            assert str(width) in methods_text
        for width in (1.25, 2.5, 5.0):
            assert str(width) in methods_text

    def test_sensitive_attribute_quantile_matches_the_code(self, methods_text):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        assert strata.WEAK_QUANTILE == 0.40
        assert "bottom 40%" in methods_text

    def test_library_versions_match_the_environment(self, methods_text):
        import matplotlib, numpy, pandas, scipy, sklearn, xgboost
        for module in (numpy, pandas, sklearn, xgboost, scipy, matplotlib):
            assert module.__version__ in methods_text, module.__name__

    def test_python_version_matches_the_interpreter(self, methods_text):
        assert ".".join(map(str, sys.version_info[:3])) in methods_text

    def test_pseudonymisation_claims_match_the_script(self, methods_text):
        script = (REPO_ROOT / "scripts" / "consolidate_nursing_data.py").read_text()
        assert "hashlib.sha256" in script and "hmac.new" in script
        assert "HMAC-SHA256" in methods_text
        # 32 bytes is 256 bits; 12 hex characters is 48 bits.
        assert "secrets.token_bytes(32)" in script
        assert "256-bit salt" in methods_text
        assert "digest[:12]" in script
        assert "48 bits" in methods_text

    def test_listwise_deletion_counts_match_the_frontier(self, methods_text, frontier):
        """Matched against whitespace-collapsed text, so re-wrapping a paragraph
        cannot break a phrase in half and fail a fact that is still present."""
        flat = " ".join(methods_text.split())
        unprotected = frontier[frontier.config == "original, no protection"]
        counts = dict(zip(unprotected.stratum, unprotected.n_modelled))
        assert f"{counts['allied_health']} of 110" in flat
        assert f"{counts['nursing']} of 566" in flat
        assert f"{counts['public']} of 649" in flat

    @pytest.mark.parametrize(
        "stratum,rows", [("allied_health", 110), ("nursing", 566)]
    )
    def test_candidate_quasi_identifier_counts_match(
        self, methods_text, profiles, stratum, rows
    ):
        """The M3 provenance table must carry the measured QI count.

        Asserted against the table cell rather than a sentence, so a rewrite of
        the surrounding prose cannot make this pass while the fact is gone.
        """
        row = _profile(profiles, stratum, "full candidate QI set")
        cell = f"| {rows} \u00d7 {row.n_quasi_identifiers} |"
        assert cell in _provenance_table(methods_text)


class TestFiguresNeedingTheData:
    """Corpus-level figures. These require `data/`, which is gitignored."""

    @pytest.fixture(scope="class")
    def corpora(self):
        sys.path.insert(0, str(REPO_ROOT))
        try:
            import strata
            return {name: load() for name, load in strata.LOADERS.items()}
        except Exception as exc:
            pytest.skip(f"corpora unavailable: {exc}")

    @pytest.mark.parametrize(
        "name,n", [("allied_health", 110), ("nursing", 566), ("public", 649)]
    )
    def test_corpus_sizes(self, corpora, name, n):
        assert len(corpora[name].frame) == n

    @pytest.mark.parametrize(
        "name,expected", [("allied_health", 40.9), ("nursing", 40.3),
                          ("public", 46.4)]
    )
    def test_sensitive_attribute_prevalence(self, corpora, name, expected):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        frame = corpora[name].frame
        assert round(frame[strata.SENSITIVE].mean() * 100, 1) == expected

    @pytest.mark.parametrize(
        "name,expected", [("allied_health", 1.444), ("nursing", 1.482),
                          ("public", 1.156)]
    )
    def test_negative_to_positive_class_ratio(self, corpora, name, expected):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        prevalence = corpora[name].frame[strata.SENSITIVE].mean()
        assert round((1 - prevalence) / prevalence, 3) == expected

    @pytest.mark.parametrize(
        "name,expected", [("allied_health", 0.9), ("nursing", 53.8), ("public", 0.0)]
    )
    def test_sequence_cell_missingness(self, corpora, name, expected):
        stratum = corpora[name]
        missing = stratum.frame[stratum.sequence].isna().to_numpy().mean()
        assert round(missing * 100, 1) == expected

    @pytest.mark.parametrize(
        "name,expected", [("allied_health", 6), ("nursing", 2), ("public", 3)]
    )
    def test_median_observed_sequence_positions(self, corpora, name, expected):
        stratum = corpora[name]
        observed = stratum.frame[stratum.sequence].notna().sum(axis=1)
        assert observed.median() == expected

    def test_public_corpus_shape_matches_the_methods_description(
        self, corpora, methods_text
    ):
        frame = corpora["public"].frame
        assert len(frame) == 649
        assert f"| {len(frame)} \u00d7 33," in _provenance_table(methods_text)


class TestMethodsClaimsAddedForTheNewTemplate:
    """M6 and M8 gained claims the new template requires. None of them was
    covered until this class: the numeric audit of 20 August found the class
    counts and the duplicate-detection result asserted in prose and nowhere
    else."""

    @pytest.fixture(scope="class")
    def corpora(self):
        sys.path.insert(0, str(REPO_ROOT))
        try:
            import strata
            return {name: load() for name, load in strata.LOADERS.items()}
        except Exception as exc:
            pytest.skip(f"corpora unavailable: {exc}")

    @pytest.mark.parametrize("name", ["allied_health", "nursing", "public"])
    def test_duplicate_detection_returns_what_m6_reports(self, corpora, name):
        """M6 states zero duplicated rows in all three corpora."""
        assert int(corpora[name].frame.duplicated().sum()) == 0

    @pytest.mark.parametrize(
        "name,positive,negative",
        [("allied_health", 45, 65), ("nursing", 228, 338), ("public", 301, 348)],
    )
    def test_class_counts_match_m8(self, corpora, methods_text, name,
                                   positive, negative):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        labels = corpora[name].frame[strata.SENSITIVE]
        assert int(labels.sum()) == positive
        assert int((~labels.astype(bool)).sum()) == negative
        flat = " ".join(methods_text.split())
        assert f"{positive}" in flat and f"{negative}" in flat

    def test_class_proportions_match_m8(self, corpora, methods_text):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        flat = " ".join(methods_text.split())
        for name in ("allied_health", "nursing", "public"):
            labels = corpora[name].frame[strata.SENSITIVE]
            share = labels.mean() * 100
            assert f"{share:.1f}%" in flat, (name, share)
            assert f"{100 - share:.1f}%" in flat, (name, 100 - share)

    def test_no_fitted_transformation_exists_in_the_pipeline(self):
        """M6 claims no scaler, encoder or imputer is fitted anywhere.

        Asserted against the source rather than the sentence: a fitted
        transformer would have to be constructed somewhere to be used.
        """
        offenders = []
        for path in sorted(REPO_ROOT.glob("*.py")):
            source = path.read_text()
            for name in ("StandardScaler", "MinMaxScaler", "RobustScaler",
                         "SimpleImputer", "KNNImputer", "OneHotEncoder",
                         "LabelEncoder", "SMOTE", "RandomOverSampler"):
                if name in source:
                    offenders.append(f"{path.name}: {name}")
        assert not offenders, offenders


class TestPublicCorpusColumnAccounting:
    """M3 says 8 of the public corpus's 33 attributes were used and M4 breaks
    that into three period grades plus five quasi-identifiers. Neither figure
    was checked against the loader until the 20 August audit."""

    @pytest.fixture(scope="class")
    def public(self):
        sys.path.insert(0, str(REPO_ROOT))
        try:
            import strata
            return strata.load_public()
        except Exception as exc:
            pytest.skip(f"public corpus unavailable: {exc}")

    def test_the_file_has_thirty_three_attributes(self, public):
        # `group` and the sensitive attribute are added by the loader.
        assert len(public.frame.columns) - 2 == 33

    def test_eight_columns_are_used(self, public):
        used = set(public.sequence) | set(public.structural) | set(public.demographics)
        assert len(used) == 8

    def test_the_split_is_three_grades_and_five_quasi_identifiers(self, public):
        assert len(public.sequence) == 3
        assert len(set(public.structural) | set(public.demographics)) == 5

    def test_methods_states_both_figures(self, methods_text, public):
        used = set(public.sequence) | set(public.structural) | set(public.demographics)
        flat = " ".join(methods_text.split())
        assert f"of which {len(used)} were used" in flat
        assert f"of the 33 attributes {len(used)} were retained" in flat


class TestPipelineDescriptionMatchesThePipeline:
    """M19 and M21 describe the pipeline in prose, which drifts silently
    whenever a stage is added. Both are pinned to `run_all.py` here."""

    @pytest.fixture(scope="class")
    def stages(self):
        source = (REPO_ROOT / "run_all.py").read_text()
        return re.findall(r'\("(\d+)_[a-z_0-9]+\.py"', source)

    def test_m19_states_the_right_number_of_stages(self, methods_text, stages):
        words = {9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
                 13: "thirteen", 14: "fourteen"}
        expected = words.get(len(stages), str(len(stages)))
        flat = " ".join(methods_text.split())
        assert f"{expected} analysis stages" in flat, (
            f"run_all.py has {len(stages)} stages; M19 does not say "
            f"'{expected} analysis stages'")

    def test_m21_names_the_right_notebook_range(self, methods_text, stages):
        flat = " ".join(methods_text.split())
        assert f"notebooks {stages[0]} to {stages[-1]}" in flat, (
            f"run_all.py runs {stages[0]} to {stages[-1]}")


class TestTheRemovedNursingRecordsCannotBeRecovered:
    """`not-fixed.md` argues these records cannot be recovered. That argument is
    a claim like any other, so it is checked rather than trusted.

    The reason is not that they lack a predictor: 15 of the 145 have one. It is
    that a single position cannot produce a complete derived block, so admitting
    them would need an imputed feature, which M6 declines.
    """

    @pytest.fixture(scope="class")
    def nursing(self):
        sys.path.insert(0, str(REPO_ROOT))
        try:
            import strata
            return strata.load_all(["nursing"])["nursing"]
        except Exception as exc:
            pytest.skip(f"corpus unavailable: {exc}")

    def test_some_removed_records_do_have_one_predictor(self, nursing):
        frame, predictors = nursing.frame, nursing.predictors
        removed = frame[~frame[predictors].notna().all(axis=1)]
        present = removed[predictors].notna().sum(axis=1)
        assert (present == 1).sum() == 15
        assert (present == 0).sum() == 130

    def test_none_of_them_yields_a_complete_derived_block(self, nursing):
        import deidentify as di
        frame, predictors = nursing.frame, nursing.predictors
        partial = frame[frame[predictors].notna().any(axis=1)
                        & ~frame[predictors].notna().all(axis=1)]
        derived = di.derive_features(partial, predictors)
        assert derived.notna().all(axis=1).sum() == 0
        assert derived["gpa_trend"].isna().all()
