"""Every number printed in the manuscript must match the file it came from.

This project has been caught three times by checks that confirmed a command
succeeded rather than confirming it produced the right artefact. The most
expensive instance passed an audit of figure placement by testing that the
string "Figure 1" appeared, while both manuscripts contained no embedded images
at all.

This module tests the artefact. It parses the confirmatory table out of the
Results section and compares every cell against `results/disclosure/*.csv`,
which `run.sh` regenerates deterministically. A number that drifts because the
analysis was re-run after the prose was written fails here rather than at viva.

The suite skips when `results/` is absent, since that directory is gitignored.
Run `./run.sh` first to enable it.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results" / "disclosure"
MANUSCRIPT = REPO_ROOT / "docs" / "manuscript" / "results.md"

pytestmark = pytest.mark.skipif(
    not (RESULTS / "confirmatory_risk.csv").exists(),
    reason="results/ not built; run ./run.sh first",
)

CORPUS_LABELS = {"Allied health": "allied_health", "Nursing": "nursing",
                 "Public": "public"}

# Table 6 reports to three decimals, so agreement is asserted at that precision
# with half a unit in the last place as the tolerance.
ROUNDING_TOLERANCE = 0.0005


def _parse_confirmatory_table():
    """Pull Table 12 out of the manuscript as (comparison, corpus, band, cells).

    The comparison and the corpus each appear once and are blank on
    continuation rows, so both are carried down.
    """
    text = MANUSCRIPT.read_text()
    section = text.split("## R4. Statistical comparison")[1].split("*Table 12")[0]

    rows, comparison, corpus, header = [], None, None, None
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0].startswith("---"):
            continue
        # Keyed by column name, not position: adding a column to the table used
        # to break three tests that counted cells from the left.
        if cells[0] == "Comparison":
            header = cells
            continue
        if cells[0]:
            comparison = cells[0]
        if cells[1]:
            corpus = CORPUS_LABELS[cells[1].split(",")[0]]
        rows.append((comparison, corpus, float(cells[2]), dict(zip(header, cells))))
    return rows


def _interval(text):
    """Parse a '[-0.087, +0.033]' cell into a pair of floats."""
    low, high = re.findall(r"[-+]?\d*\.?\d+", text)
    return float(low), float(high)


@pytest.fixture(scope="module")
def confirmatory_rows():
    """The pre-specified block alone.

    The table carries the post-hoc selective comparison underneath it, computed
    from its own files. Checking those rows against the confirmatory files
    would compare one arm's numbers with another's.
    """
    return [(corpus, band, cells)
            for comparison, corpus, band, cells in _parse_confirmatory_table()
            if comparison.startswith("Proposed")]


@pytest.fixture(scope="module")
def posthoc_rows():
    return [(corpus, band, cells)
            for comparison, corpus, band, cells in _parse_confirmatory_table()
            if comparison.startswith("Selective")]


@pytest.fixture(scope="module")
def risk():
    return pd.read_csv(RESULTS / "confirmatory_risk.csv")


@pytest.fixture(scope="module")
def utility():
    return pd.read_csv(RESULTS / "confirmatory_utility.csv")


def _lookup(frame, corpus, band):
    match = frame[(frame.stratum == corpus) & (frame.band_width == band)]
    assert len(match) == 1, f"expected one row for {corpus} at band {band}"
    return match.iloc[0]


class TestTableSixStructure:
    def test_should_report_nine_configurations(self, confirmatory_rows):
        assert len(confirmatory_rows) == 9

    def test_should_cover_every_row_of_the_risk_results(self, confirmatory_rows, risk):
        assert len(confirmatory_rows) == len(risk)


class TestRiskColumnMatchesTheResultsFile:
    def test_should_match_the_risk_difference_for_every_configuration(
        self, confirmatory_rows, risk
    ):
        mismatches = []
        for corpus, band, cells in confirmatory_rows:
            printed = float(cells["Risk difference"])
            actual = _lookup(risk, corpus, band).difference_full_corpus
            if abs(printed - actual) > ROUNDING_TOLERANCE:
                mismatches.append((corpus, band, printed, actual))
        assert not mismatches, f"risk difference drifted: {mismatches}"

    def test_should_match_the_risk_interval_for_every_configuration(
        self, confirmatory_rows, risk
    ):
        mismatches = []
        for corpus, band, cells in confirmatory_rows:
            lo, hi = _interval(cells["95% CI"])
            row = _lookup(risk, corpus, band)
            if (abs(lo - row.ci_low) > ROUNDING_TOLERANCE
                    or abs(hi - row.ci_high) > ROUNDING_TOLERANCE):
                mismatches.append(
                    (corpus, band, (lo, hi), (row.ci_low, row.ci_high))
                )
        assert not mismatches, f"risk interval drifted: {mismatches}"


class TestThePostHocBlockMatchesItsOwnFiles:
    """Table 12's second block is the selective arm, not the proposed one.

    The two blocks share a table and a shape, so a row read from the wrong
    file would still parse and still look plausible. Each block is therefore
    checked against the files its own stage wrote.
    """

    @pytest.fixture(scope="class")
    def risk(self):
        return pd.read_csv(RESULTS / "posthoc_selective_risk.csv")

    @pytest.fixture(scope="class")
    def utility(self):
        return pd.read_csv(RESULTS / "posthoc_selective_utility.csv")

    def test_the_block_covers_every_configuration(self, posthoc_rows):
        assert len(posthoc_rows) == 9, len(posthoc_rows)

    def test_the_risk_difference_matches_the_post_hoc_file(self, posthoc_rows, risk):
        mismatches = []
        for corpus, band, cells in posthoc_rows:
            printed = float(cells["Risk difference"])
            actual = _lookup(risk, corpus, band).difference_full_corpus
            if abs(printed - actual) > ROUNDING_TOLERANCE:
                mismatches.append((corpus, band, printed, actual))
        assert not mismatches, mismatches

    def test_the_utility_difference_matches_the_post_hoc_file(self, posthoc_rows, utility):
        mismatches = []
        for corpus, band, cells in posthoc_rows:
            printed = float(cells["Utility difference"])
            actual = _lookup(utility, corpus, band).mean_difference
            if abs(printed - actual) > ROUNDING_TOLERANCE:
                mismatches.append((corpus, band, printed, actual))
        assert not mismatches, mismatches

    def test_the_post_hoc_file_compares_the_selective_arm(self, utility):
        assert set(utility.treatment) == {"selective"}, set(utility.treatment)


class TestUtilityColumnMatchesTheResultsFile:
    def test_should_match_the_utility_difference_for_every_configuration(
        self, confirmatory_rows, utility
    ):
        mismatches = []
        for corpus, band, cells in confirmatory_rows:
            printed = float(cells["Utility difference"])
            actual = _lookup(utility, corpus, band).mean_difference
            if abs(printed - actual) > ROUNDING_TOLERANCE:
                mismatches.append((corpus, band, printed, actual))
        assert not mismatches, f"utility difference drifted: {mismatches}"

    def test_should_match_the_corrected_interval_for_every_configuration(
        self, confirmatory_rows, utility
    ):
        mismatches = []
        for corpus, band, cells in confirmatory_rows:
            lo, hi = _interval(cells["95% CI, corrected"])
            row = _lookup(utility, corpus, band)
            if (abs(lo - row.corrected_ci_low) > ROUNDING_TOLERANCE
                    or abs(hi - row.corrected_ci_high) > ROUNDING_TOLERANCE):
                mismatches.append(
                    (corpus, band, (lo, hi),
                     (row.corrected_ci_low, row.corrected_ci_high))
                )
        assert not mismatches, f"corrected interval drifted: {mismatches}"


class TestNarrativeClaimsMatchTheResultsFile:
    """The prose states counts. Those are claims too, and they can drift."""

    def test_risk_should_exclude_zero_in_eight_of_nine_configurations(self, risk):
        assert int(risk.excludes_zero.sum()) == 8

    def test_utility_should_exclude_zero_in_three_of_nine_configurations(self, utility):
        assert int((utility.corrected_p < 0.05).sum()) == 3

    def test_the_three_are_the_public_configurations(self, utility):
        significant = utility[utility.corrected_p < 0.05]
        assert set(significant.stratum) == {"public"}

    def test_no_nursing_configuration_should_exclude_zero_on_utility(self, utility):
        nursing = utility[utility.stratum == "nursing"]
        assert (nursing.corrected_p >= 0.05).all()

    def test_no_allied_health_configuration_should_exclude_zero_on_utility(
        self, utility
    ):
        allied = utility[utility.stratum == "allied_health"]
        assert (allied.corrected_p >= 0.05).all()

    def test_dependence_correction_should_inflate_every_standard_error_by_2_69(
        self, utility
    ):
        assert (utility.se_inflation.round(2) == 2.69).all()

    def test_containment_should_hold_in_every_reconstruction_configuration(self):
        recon = pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")
        assert (recon.containment_check == 1.0).all()


class TestFiguresAreEmbeddedNotJustMentioned:
    """The failure that three audits missed. Test the file, not the string."""

    @pytest.mark.parametrize("manuscript", ["methods.md", "results.md"])
    def test_every_embedded_figure_should_resolve_to_a_file_on_disk(self, manuscript):
        path = REPO_ROOT / "docs" / "manuscript" / manuscript
        embeds = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", path.read_text())
        missing = [e for e in embeds if not (path.parent / e).resolve().exists()]
        assert not missing, f"{manuscript} embeds files that do not exist: {missing}"

    @pytest.mark.parametrize(
        "manuscript,expected", [("methods.md", 3), ("results.md", 8)]
    )
    def test_should_embed_the_expected_number_of_figures(self, manuscript, expected):
        path = REPO_ROOT / "docs" / "manuscript" / manuscript
        embeds = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", path.read_text())
        assert len(embeds) == expected


class TestToleranceClaimsInTheProse:
    """Section 3.4 states how close each release lands. Those bounds are claims.

    Two of them were overstated in the first draft: the baseline was described as
    within 0.005 of the unprotected release when allied health is 0.0057, and the
    proposed arm as within 0.005 of the generalised release when nursing is
    0.0091. Both are pinned here at the values the pipeline actually produces.
    """

    BANDS = {"allied_health": "0.5", "nursing": "0.5", "public": "2.5"}

    @pytest.fixture(scope="class")
    def frontier(self):
        return pd.read_csv(RESULTS / "risk_utility_frontier.csv")

    def _auc(self, frontier, stratum, config):
        match = frontier[
            (frontier.stratum == stratum) & (frontier.config == config)
        ]
        assert len(match) == 1, f"no unique row for {stratum} / {config}"
        return match.auc_pr.iloc[0]

    def test_baseline_should_sit_within_0_006_of_unprotected_outside_nursing(
        self, frontier
    ):
        for stratum in ("allied_health", "public"):
            band = self.BANDS[stratum]
            gap = abs(
                self._auc(frontier, stratum, f"band {band} + baseline derivation")
                - self._auc(frontier, stratum, "original, no protection")
            )
            assert gap <= 0.006, f"{stratum} baseline gap is {gap:.4f}"

    def test_baseline_should_exceed_unprotected_by_0_075_in_nursing(self, frontier):
        gap = (
            self._auc(frontier, "nursing", "band 0.5 + baseline derivation")
            - self._auc(frontier, "nursing", "original, no protection")
        )
        assert gap == pytest.approx(0.075, abs=0.0005)

    def test_proposed_should_sit_within_0_011_of_generalised_in_every_corpus(
        self, frontier
    ):
        for stratum, band in self.BANDS.items():
            gap = abs(
                self._auc(frontier, stratum, f"band {band} + proposed derivation")
                - self._auc(frontier, stratum, f"band {band}")
            )
            assert gap <= 0.011, f"{stratum} proposed gap is {gap:.4f}"

    def test_proposed_uniqueness_should_equal_the_generalised_release_exactly(
        self, frontier
    ):
        for stratum, band in self.BANDS.items():
            rows = frontier[frontier.stratum == stratum]
            generalised = rows[rows.config == f"band {band}"].prop_unique.iloc[0]
            proposed = rows[
                rows.config == f"band {band} + proposed derivation"
            ].prop_unique.iloc[0]
            assert proposed == generalised, stratum


class TestAblationTableMatchesTheResultsFile:
    """Table 12 restates the reconstruction result as percentages."""

    COLUMN_MAP = {
        2: "prop_unique_original",
        3: "prop_unique_after_generalisation",
        4: "prop_unique_baseline",
        5: "prop_unique_after_attack",
        6: "protection_reversed",
        7: "prop_values_recovered_exactly",
    }

    @pytest.fixture(scope="class")
    def reconstruction(self):
        """Table 12 now prints the published baseline uniqueness beside the
        post-attack figure, so the two files must be joined to check it."""
        recon = pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")
        risk = pd.read_csv(RESULTS / "confirmatory_risk.csv")
        return recon.merge(risk[["stratum", "band_width", "prop_unique_baseline"]],
                           on=["stratum", "band_width"], how="left")

    @pytest.fixture(scope="class")
    def ablation_rows(self):
        text = MANUSCRIPT.read_text()
        section = text.split("## R5. Contribution isolation")[1].split("*Table 14")[0]
        rows, corpus = [], None
        for line in section.splitlines():
            line = line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells[0].startswith("---") or cells[0] == "Corpus":
                continue
            if cells[0]:
                corpus = CORPUS_LABELS[cells[0].split(",")[0]]
            rows.append((corpus, float(cells[1]), cells))
        return rows

    def test_should_report_nine_configurations(self, ablation_rows):
        assert len(ablation_rows) == 9

    def test_every_percentage_should_match_the_result_file(
        self, ablation_rows, reconstruction
    ):
        mismatches = []
        for corpus, band, cells in ablation_rows:
            row = reconstruction[
                (reconstruction.stratum == corpus)
                & (reconstruction.band_width == band)
            ].iloc[0]
            for position, column in self.COLUMN_MAP.items():
                printed = float(cells[position].rstrip("%"))
                actual = row[column] * 100
                if abs(printed - actual) > 0.05:
                    mismatches.append((corpus, band, column, printed, actual))
        assert not mismatches, f"ablation table drifted: {mismatches}"


class TestAdversarialEvaluationClaims:
    """Section 3.8 quotes fourteen figures from linkage_attack.csv.

    One was wrong on first check: the public corpus maximum was printed as 1.9%
    where the file says 1.849%, which is 1.8%. It appeared twice.
    """

    @pytest.fixture(scope="class")
    def linkage(self):
        return pd.read_csv(RESULTS / "linkage_attack.csv")

    def test_should_run_seventy_two_linkage_scenarios(self, linkage):
        assert len(linkage) == 72

    def test_target_should_be_retained_in_every_run(self, linkage):
        assert (linkage.prop_target_in_candidate_set == 1.0).all()

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 40.0), ("nursing", 1.4),
                             ("public", 1.8)]
    )
    def test_should_match_the_maximum_isolation_rate(self, linkage, stratum,
                                                     expected):
        actual = linkage[
            linkage.stratum == stratum
        ].prop_correctly_isolated.max() * 100
        assert round(actual, 1) == expected

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 20.8), ("nursing", 173.8),
                             ("public", 354.4)]
    )
    def test_should_match_the_group_only_candidate_set(self, linkage, stratum,
                                                       expected):
        rows = linkage[
            (linkage.stratum == stratum) & (linkage.attack == "group only")
        ]
        assert round(rows.mean_candidate_set.iloc[0], 1) == expected

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 4.5), ("nursing", 0.2),
                             ("public", 0.5)]
    )
    def test_should_match_the_gpa_trend_isolation_rate(self, linkage, stratum,
                                                       expected):
        rows = linkage[
            (linkage.stratum == stratum)
            & (linkage.attack == "group + gpa_trend recalled")
        ]
        assert round(rows.prop_correctly_isolated.max() * 100, 1) == expected

    @pytest.mark.parametrize(
        "stratum,expected", [("allied_health", 0.9), ("nursing", 0.9),
                             ("public", 0.0)]
    )
    def test_should_match_the_missingness_isolation_rate(self, linkage, stratum,
                                                         expected):
        rows = linkage[
            (linkage.stratum == stratum)
            & (linkage.attack == "missingness pattern alone")
        ]
        assert round(rows.prop_correctly_isolated.max() * 100, 1) == expected


class TestGroupSizeCorrelationClaims:
    """Section 3.3 quotes two Spearman correlations. Both are recomputed here."""

    @pytest.fixture(scope="class")
    def groups(self):
        return pd.read_csv(RESULTS / "group_size_effect.csv")

    def test_should_report_thirteen_groups_overall(self, groups):
        assert len(groups) == 13

    def test_correlation_across_all_groups_should_be_minus_0_880(self, groups):
        from scipy.stats import spearmanr
        rho = spearmanr(groups.group_size,
                        groups.prop_unique_within_group).statistic
        assert round(rho, 3) == -0.880

    def test_correlation_across_the_study_population_should_be_minus_0_893(
        self, groups
    ):
        from scipy.stats import spearmanr
        study = groups[groups.stratum != "public"]
        assert len(study) == 11
        rho = spearmanr(study.group_size,
                        study.prop_unique_within_group).statistic
        assert round(rho, 3) == -0.893


class TestSecondaryStatisticsAddedForTheRubric:
    """Wilcoxon and Cohen's d_z, required by examiner questions 8 and 10.

    They are secondary: both treat the folds as independent, which under
    repeated cross-validation they are not. Their value is that they agree with
    the naive test and disagree with the corrected one in exactly one place,
    which is what makes the dependence correction visible rather than a
    formality.
    """

    @pytest.fixture(scope="class")
    def utility(self):
        return pd.read_csv(RESULTS / "confirmatory_utility.csv")

    def test_every_configuration_should_report_a_wilcoxon_p(self, utility):
        assert utility.wilcoxon_p.notna().all()

    def test_every_configuration_should_report_an_effect_size(self, utility):
        assert utility.cohens_d.notna().all()

    def test_effect_size_should_share_the_sign_of_the_difference(self, utility):
        signs_agree = (
            np.sign(utility.cohens_d) == np.sign(utility.mean_difference)
        )
        assert signs_agree.all()

    def test_every_significant_configuration_should_have_a_large_effect(
        self, utility
    ):
        """Rubric Q8 asks for a non-trivial effect beside a significant p."""
        significant = utility[utility.corrected_p < 0.05]
        assert len(significant) == 3
        assert (significant.cohens_d.abs() > 0.8).all()

    def test_naive_and_wilcoxon_should_agree_on_seven_of_nine(self, utility):
        assert int((utility.naive_p < 0.05).sum()) == 7
        assert int((utility.wilcoxon_p < 0.05).sum()) == 7

    def test_the_correction_should_change_exactly_four_verdicts(self, utility):
        naive = utility.naive_p < 0.05
        corrected = utility.corrected_p < 0.05
        assert int((naive != corrected).sum()) == 4

    def test_the_changed_verdicts_should_be_the_ghanaian_configurations_that_were_naively_significant(
        self, utility
    ):
        naive = utility.naive_p < 0.05
        corrected = utility.corrected_p < 0.05
        changed = utility[naive != corrected]
        found = {(r.stratum, r.band_width) for r in changed.itertuples()}
        assert found == {("allied_health", 0.5), ("nursing", 0.25),
                         ("nursing", 0.5), ("nursing", 1.0)}


class TestRestorationFiguresQuotedInTheSupportingDocuments:
    """Risk restoration and utility restoration are different quantities and do
    not agree. A figure triple of 99.4% to 109.8% for utility reproduces from
    the outputs under no definition at any band width, so both are pinned here.

    Risk restoration is (unique after attack - unique after generalisation) over
    (unique original - unique after generalisation), reported directly by
    Experiment B. Utility restoration is its exact mirror on the AUC-PR axis.
    """

    @pytest.fixture(scope="class")
    def frontier(self):
        return pd.read_csv(RESULTS / "risk_utility_frontier.csv")

    @pytest.fixture(scope="class")
    def reconstruction(self):
        return pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")

    @pytest.fixture(scope="class")
    def utility_restored(self, frontier):
        out = {}
        for stratum, bands in [("allied_health", [0.5, 1.0]),
                               ("nursing", [0.5, 1.0]),
                               ("public", [2.5, 5.0])]:
            rows = frontier[frontier.stratum == stratum]
            unprotected = rows[
                rows.config == "original, no protection"
            ].auc_pr.iloc[0]
            values = []
            for band in bands:
                label = f"band {band:g}"
                generalised = rows[rows.config == label].auc_pr.iloc[0]
                baseline = rows[
                    rows.config == f"{label} + baseline derivation"
                ].auc_pr.iloc[0]
                values.append(
                    (baseline - generalised) / (unprotected - generalised) * 100
                )
            out[stratum] = values
        return out

    def test_risk_restoration_should_span_67_to_100_percent(self, reconstruction):
        values = reconstruction.protection_reversed * 100
        assert round(values.min(), 1) == 67.1
        assert round(values.max(), 1) == 100.0

    def test_risk_restoration_on_the_study_population_should_start_at_98_7(
        self, reconstruction
    ):
        study = reconstruction[reconstruction.stratum != "public"]
        assert round((study.protection_reversed * 100).min(), 1) == 98.7

    def test_utility_restoration_should_span_79_to_97_percent_where_defined(
        self, utility_restored
    ):
        """Nursing is excluded because its ratio is undefined, as the test
        below establishes."""
        defined = [v for stratum, vals in utility_restored.items()
                   if stratum != "nursing" for v in vals]
        assert round(min(defined), 1) == 79.2
        assert round(max(defined), 1) == 96.5

    def test_nursing_utility_restoration_is_undefined_because_generalising_costs_no_utility(
        self, frontier
    ):
        """The ratio divides by the utility generalisation removed. On the 140
        nursing records that can be scored fairly, generalisation removes none:
        the generalised release scores above the unprotected one, so the
        denominator is negative and the ratio is not a restoration of anything."""
        rows = frontier[frontier.stratum == "nursing"]
        unprotected = rows[rows.config == "original, no protection"].auc_pr.iloc[0]
        generalised = rows[rows.config == "band 0.5"].auc_pr.iloc[0]
        assert generalised > unprotected

    def test_the_two_restoration_figures_should_not_be_claimed_equal(
        self, utility_restored, reconstruction
    ):
        """Allied health restores all of the risk against roughly four fifths of
        the utility, so the two figures cannot be claimed equal."""
        allied_risk = reconstruction[
            reconstruction.stratum == "allied_health"
        ].protection_reversed.min() * 100
        allied_utility = max(utility_restored["allied_health"])
        assert allied_risk - allied_utility > 15.0


DISCUSSION = REPO_ROOT / "docs" / "manuscript" / "discussion.md"


class TestDiscussionClaimsMatchTheResultsFiles:
    """The Discussion interprets; it must not introduce numbers of its own.

    Every figure quoted in Section 4 is checked against the file that produced
    it, on the same principle as the Results checks above.
    """

    @pytest.fixture(scope="class")
    def text(self):
        return DISCUSSION.read_text()

    def test_should_embed_figure_seven(self, text):
        embeds = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
        assert len(embeds) == 1
        assert (DISCUSSION.parent / embeds[0]).resolve().exists()

    def test_risk_restoration_range_should_match_the_result_file(self, text):
        recon = pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")
        low = round(recon.protection_reversed.min() * 100, 1)
        high = round(recon.protection_reversed.max() * 100, 1)
        assert f"{low}% and {high}%" in text

    def test_study_population_risk_floor_should_match(self, text):
        recon = pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")
        study = recon[recon.stratum != "public"]
        floor = round(study.protection_reversed.min() * 100, 1)
        assert f"{floor}% and 100.0%" in text

    def test_narrowing_and_pinning_ranges_should_match(self, text):
        recon = pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")
        ratio = recon.mean_interval_width_after / recon.band_width
        assert f"{ratio.min() * 100:.1f}% and {ratio.max() * 100:.1f}%" in text
        pinned = recon.prop_values_recovered_exactly
        assert f"{pinned.min() * 100:.1f}% and {pinned.max() * 100:.1f}%" in text

    def test_allied_health_p_values_should_match(self, text):
        utility = pd.read_csv(RESULTS / "confirmatory_utility.csv")
        allied = utility[utility.stratum == "allied_health"].sort_values("band_width")
        printed = ", ".join(f"{p:.3f}" for p in allied.corrected_p)
        assert printed.replace(", ", ", ") in text.replace(" and ", ", ")

    def test_the_three_tests_for_the_disputed_cell_should_match(self, text):
        utility = pd.read_csv(RESULTS / "confirmatory_utility.csv")
        row = utility[
            (utility.stratum == "allied_health") & (utility.band_width == 0.5)
        ].iloc[0]
        assert f"{row.naive_p:.3f}" in text
        assert f"{row.wilcoxon_p:.3f}" in text
        assert f"{row.corrected_p:.3f}" in text
        assert f"{row.cohens_d:.2f}" in text

    def test_linkage_isolation_rates_should_match(self, text):
        linkage = pd.read_csv(RESULTS / "linkage_attack.csv")
        for stratum in ("allied_health", "nursing", "public"):
            top = linkage[
                linkage.stratum == stratum
            ].prop_correctly_isolated.max() * 100
            assert f"{top:.1f}%" in text

    def test_group_size_correlation_should_match(self, text):
        from scipy.stats import spearmanr
        groups = pd.read_csv(RESULTS / "group_size_effect.csv")
        study = groups[groups.stratum != "public"]
        rho = spearmanr(study.group_size, study.prop_unique_within_group).statistic
        assert f"{rho:.3f}" in text

    def test_should_not_reinstate_the_withdrawn_symmetry_wording(self, text):
        for banned in ("same information seen from two sides",
                       "99.4", "109.8", "dominated choice"):
            assert banned not in text, f"withdrawn wording present: {banned}"

    def test_should_carry_no_unfilled_placeholder(self, text):
        for marker in ("XXX", "TODO", "TBD", "[REF]"):
            assert marker not in text


def _table_block(text, header_prefix, caption):
    """The markdown table rows between a header row and its caption.

    Anchored on the full header prefix rather than the first cell: every table
    here begins "| Corpus |", so a first-cell anchor finds the wrong table.
    """
    start = text.index(header_prefix)
    end = text.index(caption, start)
    rows = [line.strip() for line in text[start:end].splitlines()
            if line.strip().startswith("|")]
    return "\n".join(rows)


class TestGeneratedTablesAreEmbeddedUnaltered:
    """Tables 5 and 6 are generated from the result files by `figures.py`.

    Comparing the embedded block against the generated file catches both a hand
    edit to the manuscript and an analysis re-run that was not carried into it.
    A table typed by hand has neither guard.
    """

    @pytest.fixture(scope="class")
    def text(self):
        return MANUSCRIPT.read_text()

    @pytest.mark.parametrize(
        "generated,header_prefix,caption",
        [("table_10_main_comparison.md", "| Corpus | Release | Unique |", "*Table 10."),
         ("table_11_column_survival.md", "| Corpus | Band | Source columns |", "*Table 11."),
         ("table_12_statistical.md", "| Comparison | Corpus | Band |", "*Table 12."),
         ("table_13_threshold_check.md", "| Corpus | Band | Difference, corpus-wide", "*Table 13."),
         ("table_14_reconstruction.md", "| Corpus | Band | Unprotected |", "*Table 14."),
         ("table_15_arm_sweep.md", "| Corpus | Release | Unique | Min k |", "*Table 15."),
         ("table_16_suppression.md", "| Corpus | k | Records suppressed |", "*Table 16."),
         ("table_17_error_exchange.md", "| Corpus | False negatives", "*Table 17."),
         ("table_19_importance_columns.md", "| Corpus | Arm | Rank |", "*Table 19."),
         ("table_20_containment_by_arm.md", "| Corpus | Band | Arm |", "*Table 20."),
         ("table_21_leak_sensitivity.md", "| Band | Sample | Records |", "*Table 21.")],
    )
    def test_embedded_table_matches_the_generated_file(
        self, text, generated, header_prefix, caption
    ):
        path = RESULTS / generated
        if not path.exists():
            pytest.skip(f"{generated} not built")
        assert _table_block(text, header_prefix, caption) == path.read_text().strip()


class TestInterpretabilityNumbersMatch:
    """R6 against `interpretability_summary.csv`."""

    @pytest.fixture(scope="class")
    def text(self):
        return MANUSCRIPT.read_text()

    @pytest.fixture(scope="class")
    def summary(self):
        path = RESULTS / "interpretability_summary.csv"
        if not path.exists():
            pytest.skip("interpretability not built")
        return pd.read_csv(path)

    # The report asked for allied health shares to whole percentage points,
    # because a 28-record partition cannot support a first decimal place.
    WHOLE_POINTS = {"allied_health"}

    def _share(self, summary, stratum, mode):
        row = summary[(summary.stratum == stratum) & (summary.derived_mode == mode)]
        return row.iloc[0].derived_share_of_importance * 100

    def _quoted(self, stratum, value):
        return f"{value:.0f}%" if stratum in self.WHOLE_POINTS else f"{value:.1f}%"

    @pytest.mark.parametrize("mode", ["baseline", "proposed"])
    def test_derived_block_shares_are_reported(self, text, summary, mode):
        flat = " ".join(text.split())
        for stratum in ("allied_health", "nursing", "public"):
            share = self._share(summary, stratum, mode)
            assert self._quoted(stratum, share) in flat, (stratum, mode, share)

    @pytest.mark.parametrize("mode", ["baseline", "proposed"])
    def test_allied_health_shares_carry_no_decimal_place(self, text, summary, mode):
        flat = " ".join(text.split())
        share = self._share(summary, "allied_health", mode)
        assert f"{share:.1f}%" not in flat, share

    def test_the_shift_between_arms_is_arithmetic(self, text, summary):
        """Each quoted shift must equal proposed minus baseline, not be typed."""
        flat = " ".join(text.split())
        for stratum in ("allied_health", "nursing", "public"):
            shift = abs(self._share(summary, stratum, "proposed")
                        - self._share(summary, stratum, "baseline"))
            quoted = (f"{shift:.0f} points computed before rounding"
                      if stratum in self.WHOLE_POINTS else f"{shift:.1f}")
            assert quoted in flat, (stratum, shift)

    def test_the_held_out_partition_sizes_are_reported(self, text, summary):
        flat = " ".join(text.split())
        for n in sorted(set(summary.n_explained)):
            assert str(int(n)) in flat, n


class TestErrorProfileNumbersMatch:
    """R7 against `error_profile.csv`."""

    @pytest.fixture(scope="class")
    def text(self):
        return MANUSCRIPT.read_text()

    @pytest.fixture(scope="class")
    def errors(self):
        path = RESULTS / "error_profile.csv"
        if not path.exists():
            pytest.skip("error profile not built")
        return pd.read_csv(path)

    def test_threshold_matches_the_analysis(self, text, errors):
        assert set(errors.threshold) == {0.5}
        assert "0.5 threshold" in text

    @pytest.mark.parametrize(
        "column", ["precision_positive", "recall_positive", "f1_positive"]
    )
    def test_minority_class_scores_are_reported(self, text, errors, column):
        flat = " ".join(text.split())
        for row in errors.itertuples():
            assert f"{getattr(row, column):.3f}" in flat, (row.stratum,
                                                           row.derived_mode,
                                                           column)

    def test_false_negative_and_false_positive_counts_are_reported(
        self, text, errors
    ):
        flat = " ".join(text.split())
        for row in errors.itertuples():
            pair = f"{row.false_negative} and {row.false_positive}"
            assert pair in flat, (row.stratum, row.derived_mode, pair)

    def test_the_proposed_arm_returns_fewer_false_negatives_everywhere(
        self, text, errors
    ):
        """The claim R7 makes in words, checked against the counts."""
        for stratum in set(errors.stratum):
            sub = errors[errors.stratum == stratum].set_index("derived_mode")
            assert (sub.loc["proposed"].false_negative
                    < sub.loc["baseline"].false_negative), stratum
        assert "fewer false negatives in all three corpora" in " ".join(text.split())


class TestFoldDistributionNumbersMatch:
    """R3 against `fold_summary.csv`."""

    @pytest.fixture(scope="class")
    def text(self):
        return MANUSCRIPT.read_text()

    @pytest.fixture(scope="class")
    def summary(self):
        path = RESULTS / "fold_summary.csv"
        if not path.exists():
            pytest.skip("fold summary not built")
        return pd.read_csv(path)

    def test_standard_deviations_are_reported(self, text, summary):
        flat = " ".join(text.split())
        for row in summary.itertuples():
            assert f"{row.auc_pr_sd:.3f}" in flat, (row.stratum, row.derived_mode)

    def test_the_widest_and_narrowest_proposed_folds_are_reported(
        self, text, summary
    ):
        flat = " ".join(text.split())
        for row in summary[summary.derived_mode == "proposed"].itertuples():
            assert f"{row.auc_pr_max:.3f}" in flat, (row.stratum, "max")
            assert f"{row.auc_pr_min:.3f}" in flat, (row.stratum, "min")

    def test_fold_scores_reproduce_the_confirmatory_means(self, summary):
        """Stage 10 and stage 08 must describe the same fitted models."""
        confirmatory = pd.read_csv(RESULTS / "confirmatory_utility.csv")
        for row in summary.itertuples():
            match = confirmatory[
                (confirmatory.stratum == row.stratum)
                & np.isclose(confirmatory.band_width, row.band_width)
            ]
            expected = match.iloc[0][f"auc_pr_{row.derived_mode}"]
            assert abs(expected - row.auc_pr_mean) < 1e-9, row.stratum


class TestCurveSeparationNumbersMatch:
    """R2's description of the curves, against `curve_separation.csv`.

    Crossing points read off a rendered image have no source. These figures are
    computed in stage 10 so the sentence can be checked.
    """

    @pytest.fixture(scope="class")
    def text(self):
        return MANUSCRIPT.read_text()

    @pytest.fixture(scope="class")
    def separation(self):
        path = RESULTS / "curve_separation.csv"
        if not path.exists():
            pytest.skip("curve separation not built")
        return pd.read_csv(path)

    @pytest.mark.parametrize(
        "column,fmt",
        [("mean_abs_precision_gap", "{:.3f}"),
         ("max_abs_precision_gap", "{:.3f}"),
         ("share_grid_baseline_above", "{:.1%}")],
    )
    def test_reported_separation_matches(self, text, separation, column, fmt):
        flat = " ".join(text.split())
        for row in separation.itertuples():
            printed = fmt.format(getattr(row, column))
            assert printed in flat, (row.stratum, column, printed)

    def test_the_eyeballed_crossing_points_do_not_return(self, text):
        for withdrawn in ("from recall 0.05 upward", "coincide to recall 0.63",
                          "overlap across the recall range"):
            assert withdrawn not in text, withdrawn


class TestErrorVolumeClaimIsTrue:
    """R7 once said the arms differ in composition "rather than in error volume".

    They differ in both: total misclassifications rise from 53 to 74 in nursing
    and from 42 to 95 in the public corpus. The claim was written from the
    direction of the two counts without summing them.
    """

    @pytest.fixture(scope="class")
    def text(self):
        return MANUSCRIPT.read_text()

    @pytest.fixture(scope="class")
    def errors(self):
        path = RESULTS / "error_profile.csv"
        if not path.exists():
            pytest.skip("error profile not built")
        return pd.read_csv(path)

    def test_total_misclassifications_are_reported(self, text, errors):
        flat = " ".join(text.split())
        for stratum in set(errors.stratum):
            sub = errors[errors.stratum == stratum].set_index("derived_mode")
            totals = {
                mode: int(sub.loc[mode].false_negative + sub.loc[mode].false_positive)
                for mode in ("baseline", "proposed")
            }
            if totals["baseline"] == totals["proposed"]:
                expected = f"stayed at {totals['baseline']}"
            else:
                expected = f"{totals['baseline']} to {totals['proposed']}"
            assert expected in flat, (stratum, totals)

    def test_the_withdrawn_volume_claim_does_not_return(self, text):
        assert "rather than in error volume" not in text


class TestFullQuasiIdentifierClaimMatches:
    """R2's opening once quoted 13.6% for the public corpus under the full
    quasi-identifier set. 13.6% is the sequence-only figure from Table 5; the
    full set gives 85.7%. Two different configurations, one sentence."""

    @pytest.fixture(scope="class")
    def text(self):
        return MANUSCRIPT.read_text()

    def test_full_set_uniqueness_matches_the_profile(self, text):
        profiles = pd.read_csv(RESULTS / "baseline_risk_profiles.csv")
        full = profiles[profiles.label == "full candidate QI set"]
        flat = " ".join(text.split())
        public = full[full.stratum == "public"].prop_unique.iloc[0]
        assert f"{public * 100:.1f}%" in flat
        for stratum in ("allied_health", "nursing"):
            assert full[full.stratum == stratum].prop_unique.iloc[0] == 1.0

    def test_quasi_identifier_counts_match(self, text):
        profiles = pd.read_csv(RESULTS / "baseline_risk_profiles.csv")
        full = profiles[profiles.label == "full candidate QI set"]
        counts = [int(full[full.stratum == s].n_quasi_identifiers.iloc[0])
                  for s in ("allied_health", "nursing", "public")]
        assert ", ".join(str(c) for c in counts[:2]) + f" and {counts[2]}" in (
            " ".join(text.split())
        )


class TestComputationalCostClaimsHold:
    """R9's claims about cost, checked against what the stage measured.

    Wall-clock timing of a sub-second operation is the least stable thing this
    project measures, so the rule here is narrow: assert only properties that
    survive the machine being busy. Anything finer belongs in
    `compute_cost.csv`, which M19 exempts from the reproducibility claim.
    """

    @pytest.fixture(scope="class")
    def cost(self):
        path = RESULTS / "compute_cost.csv"
        if not path.exists():
            pytest.skip("compute cost not built")
        return pd.read_csv(path)

    def test_the_arms_cost_the_same_order_of_magnitude(self, cost):
        """The only cost property that survives a rerun.

        R9 draws no comparison between arms. Both wall-clock and CPU means have
        moved between runs by more than the gap between the arms, so anything
        finer than an order of magnitude would be measuring the machine.
        """
        for stratum in set(cost.stratum):
            sub = cost[cost.stratum == stratum].set_index("derived_mode")
            ratio = (sub.loc["baseline"].fit_cpu_mean
                     / sub.loc["proposed"].fit_cpu_mean)
            assert 0.5 < ratio < 2.0, (stratum, ratio)

    def test_r9_draws_no_comparison_between_the_arms(self):
        """A claim the measurement cannot support must not reappear."""
        flat = " ".join(MANUSCRIPT.read_text().split())
        section = flat[flat.index("R9. Computational cost"):flat.index("R10.")]
        for banned in ("smaller than the fold-to-fold", "faster", "cheaper"):
            assert banned not in section, banned

    def test_peak_memory_stays_under_the_stated_bound(self, cost):
        """R9 states a bound rather than a value, since the figure is a process
        high-water mark that moves with what else the run touched."""
        flat = " ".join(MANUSCRIPT.read_text().split())
        bound = int(re.search(r"resident memory for the stage is under (\d+) MB",
                              flat).group(1))
        assert cost.process_peak_rss_mb.max() < bound


class TestTheDominanceClaimMatchesTheSweep:
    """R5 and R10 described an undominated region the sweep does not support.

    The prose said the arm was dominated at every narrow band width, which one
    nursing configuration contradicts, and called the region systematic without
    reporting that five of its seven members are ties rather than wins. The
    claim is now derived from `dominance.csv` and `arm_sweep.csv` on every run.
    """

    TIE = 1e-9

    @pytest.fixture(scope="class")
    def sweep(self):
        return pd.read_csv(RESULTS / "arm_sweep.csv")

    @pytest.fixture(scope="class")
    def undominated(self):
        verdicts = pd.read_csv(RESULTS / "dominance.csv")
        proposed = verdicts[verdicts.derived_mode == "proposed"]
        return proposed[~proposed.dominated]

    def margins(self, sweep, undominated):
        out = []
        for row in undominated.itertuples():
            cell = sweep[(sweep.stratum == row.stratum)
                         & (sweep.band_width == row.band_width)
                         & (sweep.suppress_k == row.suppress_k)]
            withhold = cell[cell.derived_mode == "none"].iloc[0]
            proposed = cell[cell.derived_mode == "proposed"].iloc[0]
            out.append(proposed.auc_pr - withhold.auc_pr)
        return out

    @pytest.fixture(scope="class")
    def text(self):
        return " ".join(MANUSCRIPT.read_text().split())

    def test_the_evaluable_count_matches_the_sweep(self, sweep, text):
        evaluable = sweep[(sweep.derived_mode == "proposed") & sweep.auc_pr.notna()]
        assert f"{len(evaluable)} evaluable" in text, len(evaluable)

    def test_the_undominated_count_matches_the_verdicts(self, undominated, text):
        assert f"not dominated in {len(undominated)} of them" in text, len(undominated)

    def test_the_largest_quoted_margin_matches_the_widest_gap(
        self, sweep, undominated, text
    ):
        widest = max(self.margins(sweep, undominated))
        assert f"largest margin in the set is **{widest:.3f}" in text, widest

    def test_the_number_of_exact_ties_matches_the_data(
        self, sweep, undominated, text
    ):
        ties = sum(1 for m in self.margins(sweep, undominated) if abs(m) < self.TIE)
        words = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}
        assert f"{words[ties]} are exact ties" in text, ties

    def test_no_undominated_cell_is_more_identifying_than_withholding(
        self, sweep, undominated
    ):
        """The prose says uniqueness is identical in all of them."""
        for row in undominated.itertuples():
            cell = sweep[(sweep.stratum == row.stratum)
                         & (sweep.band_width == row.band_width)
                         & (sweep.suppress_k == row.suppress_k)]
            withhold = cell[cell.derived_mode == "none"].iloc[0]
            proposed = cell[cell.derived_mode == "proposed"].iloc[0]
            assert proposed.prop_unique <= withhold.prop_unique + self.TIE


class TestTheQuasiIdentifierSensitivityIsReported:
    """Methods M18 claims it as substitute rigour, so Results must carry it.

    It was declared in M18 and reported nowhere, which is the same defect the
    gate report raised against the suppression axis.
    """

    @pytest.fixture(scope="class")
    def reduced(self):
        frame = pd.read_csv(RESULTS / "qi_sensitivity.csv")
        return frame[frame.qi_set == "sequence only"]

    @pytest.mark.parametrize("stratum,band", [("nursing", 0.5), ("public", 2.5)])
    def test_the_quoted_reduced_uniqueness_matches_the_file(
        self, reduced, stratum, band
    ):
        row = reduced[(reduced.stratum == stratum)
                      & (reduced.band_width == band)
                      & (reduced.derived_mode == "baseline")].iloc[0]
        text = " ".join(MANUSCRIPT.read_text().split())
        assert f"to {row.prop_unique * 100:.1f}%" in text, row.prop_unique


class TestTableElevenCoversEveryConfiguration:
    """GATE-2 asked for survival per arm, per corpus and per band width.

    The generator read the frontier, which carries the derivation arms at two
    of three band widths, so the table showed six of nine configurations and
    its caption promised the rest later. The embedded-block test could not see
    that, because the embedded block matched a generated file that was itself
    short.
    """

    def test_one_row_per_configuration_in_the_sweep(self):
        sweep = pd.read_csv(RESULTS / "arm_sweep.csv")
        expected = len(sweep[(sweep.suppress_k == 0)
                             & (sweep.derived_mode == "baseline")])
        rows = [line for line in (RESULTS / "table_11_column_survival.md")
                .read_text().splitlines()[2:] if line.startswith("|")]
        assert len(rows) == expected, (len(rows), expected)

    def test_the_caption_defers_nothing(self):
        caption = MANUSCRIPT.read_text().split("*Table 11.")[1].split("*")[0]
        assert "next revision" not in caption


class TestTheRetentionSentenceNamesItsRelease:
    """The report divided the proposed arm's AUC-PR and got 87.4% where the
    manuscript said 88.4%. The sentence meant the generalised release and never
    said so, so the same recomputation would have produced the same discrepancy.
    """

    def test_the_nursing_retention_sentence_names_the_release(self):
        flat = " ".join(MANUSCRIPT.read_text().split())
        sentence = next(s for s in flat.split(". ") if "of unprotected AUC-PR" in s)
        assert "derived block withheld" in sentence, sentence


class TestClaimsToEvidenceTableResolves:
    """Q7 asks for every interpretive sentence to name its evidence.

    A claims table is only worth its column if the artefacts it names exist.
    Every pipeline file cited must be on disk and every table or figure cited
    must be one the manuscript carries.
    """

    @pytest.fixture(scope="class")
    def rows(self):
        text = MANUSCRIPT.read_text()
        assert "*Table 18." in text, "claims-to-evidence table is missing"
        body = text.split("| # | Claim | In |")[1].split("*Table 18.")[0]
        return [line for line in body.splitlines() if line.startswith("| ")][1:]

    def test_every_cited_pipeline_file_exists(self, rows):
        cited = {f for row in rows for f in re.findall(r"`([a-z0-9_]+\.csv)`", row)}
        missing = sorted(f for f in cited if not (RESULTS / f).exists())
        assert not missing, f"claims table cites files that do not exist: {missing}"

    def test_every_cited_table_is_one_the_manuscript_carries(self, rows):
        text = MANUSCRIPT.read_text() + (MANUSCRIPT.parent / "methods.md").read_text()
        captioned = {int(n) for n in re.findall(r"^\*Table (\d+)\.", text, re.M)}
        cited = {int(n) for row in rows for n in re.findall(r"Table (\d+)", row)}
        assert cited <= captioned, f"cites tables with no caption: {sorted(cited - captioned)}"

    def test_every_cited_figure_is_one_the_manuscript_carries(self, rows):
        text = MANUSCRIPT.read_text() + (MANUSCRIPT.parent / "methods.md").read_text()
        captioned = {int(n) for n in re.findall(r"^\*Figure (\d+)\.", text, re.M)}
        cited = {int(n) for row in rows for n in re.findall(r"Figure (\d+)", row)}
        assert cited <= captioned, f"cites figures with no caption: {sorted(cited - captioned)}"

    def test_every_row_declares_its_support_type(self, rows):
        allowed = ("Direct", "Inferred", "Direct, file only", "Direct, run output")
        bad = [r for r in rows if not any(r.rstrip().rstrip("|").strip().endswith(a)
                                          for a in allowed)]
        assert not bad, f"rows with no support verdict: {len(bad)}"


class TestRiskIntervalsContainTheirOwnEstimate:
    """A point estimate must lie inside the interval printed beside it.

    Table 12 paired the full-corpus risk difference with an interval computed
    from 80% subsamples. Uniqueness is sample-size dependent, so the two are not
    the same quantity, and at public band 5.00 the printed estimate fell outside
    its own bounds. The table now prints both, and this pins the one the
    interval belongs to.
    """

    @pytest.fixture(scope="class")
    def risk(self):
        return pd.read_csv(RESULTS / "confirmatory_risk.csv")

    def test_every_subsample_estimate_is_inside_its_interval(self, risk):
        outside = risk[(risk.difference_at_fraction < risk.ci_low)
                       | (risk.difference_at_fraction > risk.ci_high)]
        assert outside.empty, outside[["stratum", "band_width"]].to_dict("records")

    def test_the_printed_subsample_estimate_matches_the_file(self, risk, confirmatory_rows):
        mismatches = []
        for corpus, band, cells in confirmatory_rows:
            printed = float(cells["Risk difference, 80% subsample"])
            actual = _lookup(risk, corpus, band).difference_at_fraction
            if abs(printed - actual) > ROUNDING_TOLERANCE:
                mismatches.append((corpus, band, printed, actual))
        assert not mismatches, mismatches

    def test_the_table_prints_both_risk_estimates(self):
        header = next(line for line in MANUSCRIPT.read_text().splitlines()
                      if line.startswith("| Comparison | Corpus | Band |"))
        assert "Risk difference, 80% subsample" in header


class TestPerColumnImportanceIsReported:
    """Figure 9 plots the block share, not per-column values.

    The verification found its caption promising per-column SHAP values that
    appeared in no figure or table, so every value R6 quotes is checked against
    the generated table instead.
    """

    @pytest.fixture(scope="class")
    def shap(self):
        return pd.read_csv(RESULTS / "interpretability_shap.csv")

    @pytest.fixture(scope="class")
    def text(self):
        return " ".join(MANUSCRIPT.read_text().split())

    @pytest.mark.parametrize("stratum", ["allied_health", "nursing", "public"])
    @pytest.mark.parametrize("mode", ["baseline", "proposed"])
    def test_the_top_ranked_column_appears_in_table_19(self, shap, text, stratum, mode):
        rows = shap[(shap.stratum == stratum) & (shap.derived_mode == mode)]
        top = rows.loc[rows.mean_abs_shap.idxmax()]
        block = text.split("*Table 19.")[0].split("| Corpus | Arm | Rank |")[1]
        assert f"`{top.column}` | {top.mean_abs_shap:.3f}" in block, (stratum, mode)

    def test_the_figure_9_caption_does_not_promise_per_column_values(self, text):
        caption = text.split("*Figure 9.")[1].split("*")[0]
        assert "per released column" not in caption
        assert "Table 19" in caption


class TestHolmCorrectionIsAppliedNotJustDeclared:
    """Methods M16 and the Table 12 caption declared a Holm correction that no
    code applied. The column is now computed by stage 08, so these tests pin
    both that it exists and what it does to the verdicts."""

    @pytest.fixture(scope="class")
    def utility(self):
        return pd.read_csv(RESULTS / "confirmatory_utility.csv")

    def test_the_results_file_carries_a_holm_column(self, utility):
        assert "holm_p" in utility.columns

    def test_no_adjusted_p_is_below_the_corrected_p(self, utility):
        assert (utility.holm_p >= utility.corrected_p - 1e-12).all()

    def test_the_adjustment_changes_no_verdict(self, utility):
        assert ((utility.corrected_p < 0.05) == (utility.holm_p < 0.05)).all()

    def test_each_family_is_one_corpus(self, utility):
        from stats_validation import holm_adjust
        for _, group in utility.groupby("stratum"):
            assert list(group.holm_p) == pytest.approx(list(holm_adjust(group.corrected_p)))

    def test_the_post_hoc_file_carries_one_too(self):
        posthoc = pd.read_csv(RESULTS / "posthoc_selective_utility.csv")
        assert "holm_p" in posthoc.columns

    def test_the_caption_no_longer_claims_a_correction_that_is_not_there(self):
        caption = MANUSCRIPT.read_text().split("*Table 12.")[1].split("*")[0]
        assert "applied within corpus and outcome" not in caption


class TestSupplementaryFiguresAreCitedInTheBody:
    @pytest.mark.parametrize("label", ["S1", "S2"])
    def test_the_body_cites_the_supplementary_figure(self, label):
        body = MANUSCRIPT.read_text().split("## Supplementary material")[0]
        assert f"Supplementary Figure {label} " in " ".join(body.split())


class TestTheSpreadAcrossCorporaIsDiagnosed:
    """R10 attributes the spread to record count, sequence length and class
    balance. Each figure and each ordering it asserts is recomputed here."""

    MIDDLE = {"allied_health": 0.5, "nursing": 0.5, "public": 2.5}

    @pytest.fixture(scope="class")
    def paragraph(self):
        text = MANUSCRIPT.read_text()
        assert "**The spread across corpora.**" in text
        after = text.split("**The spread across corpora.**")[1]
        return " ".join(after.split("\n\n")[0].split())

    @pytest.fixture(scope="class")
    def utility(self):
        return pd.read_csv(RESULTS / "confirmatory_utility.csv")

    def middle(self, utility, stratum):
        return utility[(utility.stratum == stratum)
                       & (utility.band_width == self.MIDDLE[stratum])].iloc[0]

    @pytest.mark.parametrize("stratum", ["allied_health", "nursing", "public"])
    def test_it_quotes_the_middle_band_gap(self, paragraph, utility, stratum):
        gap = abs(self.middle(utility, stratum).mean_difference)
        assert f"\u2212{gap:.3f}" in paragraph

    @pytest.mark.parametrize("stratum", ["nursing", "public"])
    def test_it_quotes_the_fold_difference_spread(self, paragraph, utility, stratum):
        spread = self.middle(utility, stratum).sd_of_differences
        assert f"{spread:.3f}" in paragraph

    def test_allied_health_has_the_smallest_gap_at_every_band(self, utility):
        ordered = utility.sort_values("band_width")
        gaps = {name: group.mean_difference.abs().to_numpy()
                for name, group in ordered.groupby("stratum")}
        assert (gaps["allied_health"] < gaps["nursing"]).all()
        assert (gaps["allied_health"] < gaps["public"]).all()

    def test_nursing_minima_exceed_allied_health_minima(self):
        minima = pd.read_csv(RESULTS / "minimum_detectable_difference.csv")
        by_corpus = {name: group.sort_values("band_width")
                     .minimum_detectable_difference.to_numpy()
                     for name, group in minima.groupby("stratum")}
        assert (by_corpus["nursing"] > by_corpus["allied_health"]).all()

    def test_it_quotes_the_modelled_prevalences(self, paragraph):
        sweep = pd.read_csv(RESULTS / "arm_sweep.csv")
        for value in sweep[sweep.suppress_k == 0].groupby("stratum").prevalence.first():
            assert f"{value:.1%}" in paragraph

    @pytest.mark.parametrize("category", ["theory misfit", "data failure"])
    def test_it_assigns_each_departure_to_a_category(self, paragraph, category):
        assert category in paragraph
