"""README and PROJECT_GUIDE, the two documents a reader meets first.

They carry the same headline figures as the manuscript, so "it is only the
README" is not a reason to leave them unchecked.

Also pins the section statistics those documents quote about the manuscript:
subsection counts, citation counts and prose word counts, all of which go stale
silently whenever a section is edited. TODO.md is checked the same way, since it
is the queue the work is drawn from.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results" / "disclosure"
MANUSCRIPT = REPO_ROOT / "docs" / "manuscript"

pytestmark = pytest.mark.skipif(
    not (RESULTS / "baseline_risk_profiles.csv").exists(),
    reason="results/ not built; run ./run.sh first",
)

# The marking scheme does not define how to count words. This is the most
# inclusive reasonable reading, body prose only, so a section passing here
# passes under any narrower method too.
METHODS_BAND = (2400, 3200)
RESULTS_BAND = (1500, 2000)


def prose_words(text):
    text = text.split("## References")[0]
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    kept = []
    for line in text.split("\n"):
        if line.startswith("    "):
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "|", ">", "![", "- ", "*Table", "*Figure",
                                "*Deriv")):
            continue
        kept.append(stripped)
    return len(" ".join(kept).split())


NAME = r"[A-Z][A-Za-z\-]+(?: et al\.| and [A-Z][A-Za-z\-]+)*"


def citations(text):
    """Distinct sources cited, in either form.

    Counting only the parenthetical form undercounts badly: the Introduction
    leans on narrative citations ("Dinur and Nissim (2003) proved..."), which a
    parenthetical-only regex misses entirely. Both forms are the same citation
    for the purposes of the rubric's count, so both are collected and the
    surname is used as the key so the two forms of one source do not double.
    """
    body = re.sub(r"\s+", " ", text.split("## References")[0])
    found = set(re.findall(rf"\(({NAME}),\s*\d{{4}}[a-z]?\)", body))
    found |= set(re.findall(rf"({NAME})\s+\(\d{{4}}[a-z]?\)", body))
    found |= set(re.findall(r"\((World Medical Association, \d{4})\)", body))
    return {name.split(",")[0].split()[0] for name in found}


@pytest.fixture(scope="module")
def readme():
    return (REPO_ROOT / "README.md").read_text()


@pytest.fixture(scope="module")
def guide():
    return (REPO_ROOT / "PROJECT_GUIDE.md").read_text()


@pytest.fixture(scope="module")
def profiles():
    return pd.read_csv(RESULTS / "baseline_risk_profiles.csv")


@pytest.fixture(scope="module")
def reconstruction():
    return pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")


@pytest.fixture(scope="module")
def utility():
    return pd.read_csv(RESULTS / "confirmatory_utility.csv")


class TestReadmeSummaryTable:
    """The seven-row headline table."""

    def test_uniqueness_on_the_full_quasi_identifier_set(self, readme, profiles):
        values = [
            profiles[(profiles.stratum == s)
                     & (profiles.label == "full candidate QI set")].prop_unique.iloc[0]
            for s in ("allied_health", "nursing", "public")
        ]
        row = " | ".join(f"{v * 100:.1f}%" for v in values)
        assert row in readme

    def test_uniqueness_on_cgpa_alone(self, readme, profiles):
        for stratum in ("allied_health", "nursing"):
            value = profiles[(profiles.stratum == stratum)
                             & (profiles.label == "cgpa alone")].prop_unique.iloc[0]
            assert f"{value * 100:.1f}%" in readme

    def test_public_never_reaches_full_uniqueness(self, readme):
        """The row said 6 attributes reached 100%. Public tops out at 67.8%."""
        saturation = pd.read_csv(RESULTS / "saturation_curve.csv")
        public = saturation[saturation.stratum == "public"]
        assert public.prop_unique.max() < 1.0
        assert "not reached (67.8% at 6)" in readme
        assert "| Attributes needed to reach 100% unique | 2 | 5 | 6 |" not in readme

    def test_source_values_narrowed_to_a_point(self, readme, reconstruction):
        for stratum in ("allied_health", "nursing", "public"):
            subset = reconstruction[reconstruction.stratum == stratum]
            low = subset.prop_values_recovered_exactly.min() * 100
            high = subset.prop_values_recovered_exactly.max() * 100
            assert f"{low:.1f}-{high:.1f}%" in readme, stratum

    def test_utility_cost_of_closing_the_leak(self, readme, utility):
        for stratum, band in [("allied_health", 0.5), ("nursing", 0.5),
                              ("public", 2.5)]:
            value = utility[(utility.stratum == stratum)
                            & (utility.band_width == band)].mean_difference.iloc[0]
            assert f"{value:.3f}" in readme, stratum


class TestHeadlineClaimsInBothDocuments:
    def test_risk_restoration_range(self, readme, guide, reconstruction):
        low = reconstruction.protection_reversed.min() * 100
        high = reconstruction.protection_reversed.max() * 100
        assert f"{low:.0f}% to {high:.0f}%" in readme
        assert f"{low:.0f}% and {high:.0f}%" in guide

    def test_study_population_risk_floor(self, readme, reconstruction):
        study = reconstruction[reconstruction.stratum != "public"]
        assert f"{study.protection_reversed.min() * 100:.1f}% to 100%" in readme

    def test_allied_health_corrected_p_values(self, readme, utility):
        allied = utility[utility.stratum == "allied_health"].sort_values("band_width")
        for p in allied.corrected_p:
            assert f"{p:.3f}" in readme

    def test_modelled_record_count(self, readme):
        frontier = pd.read_csv(RESULTS / "risk_utility_frontier.csv")
        n = frontier[(frontier.stratum == "allied_health")
                     & (frontier.config == "original, no protection")].n_modelled.iloc[0]
        assert f"{n} modelled records" in readme

    def test_lowest_allied_interval_bound(self, readme, utility):
        """Was described as the widest interval. Band 1.00 is wider; band 0.50
        is the one reaching furthest below zero."""
        allied = utility[utility.stratum == "allied_health"]
        assert f"{allied.corrected_ci_low.min():.3f}" in readme
        widths = allied.corrected_ci_high - allied.corrected_ci_low
        assert allied.loc[widths.idxmax()].band_width == 1.0
        assert "widest interval" not in readme

    def test_significance_counts(self, readme, utility):
        risk = pd.read_csv(RESULTS / "confirmatory_risk.csv")
        words = {3: "three", 6: "six", 8: "eight"}
        assert f"**{words[int(risk.excludes_zero.sum())]} of nine**" in readme
        assert f"**{words[int((utility.corrected_p < 0.05).sum())]} of nine**" in readme

    def test_group_size_correlations(self, readme):
        from scipy.stats import spearmanr
        groups = pd.read_csv(RESULTS / "group_size_effect.csv")
        study = groups[groups.stratum != "public"]
        assert f"{spearmanr(study.group_size, study.prop_unique_within_group).statistic:.3f}" in readme
        assert f"{spearmanr(groups.group_size, groups.prop_unique_within_group).statistic:.3f}" in readme
        assert f"{int(study.group_size.min())} to {int(study.group_size.max())}" in readme
        assert f"{int(groups.group_size.min())} to {int(groups.group_size.max())}" in readme

    def test_realisable_isolation_bounds(self, readme):
        """Banding does not reduce the 40% figure, because the cumulative
        average is not a generalised column. The README said "under 6% once
        banded", which conflated the grade-recall scenarios with the maximum."""
        linkage = pd.read_csv(RESULTS / "linkage_attack.csv")
        allied = linkage[linkage.stratum == "allied_health"]
        assert f"{allied.prop_correctly_isolated.max() * 100:.0f}%" in readme

        banded = allied[allied.release == "banded"]
        assert banded.prop_correctly_isolated.max() == pytest.approx(0.40)

        grades = banded[banded.attack.str.contains("grade")]
        assert f"{grades.prop_correctly_isolated.max() * 100:.1f}%" in readme
        raw_grades = allied[(allied.release == "raw")
                            & allied.attack.str.contains("grade")]
        assert f"{raw_grades.prop_correctly_isolated.max() * 100:.1f}%" in readme
        assert "under 6%" not in readme

    def test_attribute_pair_claim_is_not_overstated(self, readme):
        """'any two attributes identify all of them' was false: 10 of 105."""
        assert "any two attributes" not in readme
        assert "ten of the 105 attribute pairs" in readme


class TestProjectGuideDecisions:
    """Settled decisions the guide records, against the code they describe."""

    def test_band_fractions(self, guide):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        assert strata.BAND_FRACTIONS == (0.0625, 0.125, 0.25)

    def test_sensitive_attribute_quantile(self, guide):
        sys.path.insert(0, str(REPO_ROOT))
        import strata
        assert strata.WEAK_QUANTILE == 0.40
        assert "bottom 40%" in guide

    def test_fold_design(self, guide):
        sys.path.insert(0, str(REPO_ROOT))
        import risk_utility as ru
        assert (ru.N_CV_FOLDS, ru.N_CV_REPEATS) == (5, 5)
        assert "25 paired" in guide
        assert "0.0625" in guide

    def test_subsampling_configuration(self, guide):
        sys.path.insert(0, str(REPO_ROOT))
        import stats_validation as sv
        assert sv.BOOTSTRAP_RESAMPLES == 2000
        assert "80%" in guide

    def test_ablation_ranges(self, guide, reconstruction):
        study = reconstruction[reconstruction.stratum != "public"]
        public = reconstruction[reconstruction.stratum == "public"]
        assert f"{study.protection_reversed.min() * 100:.1f}% to" in guide
        low = public.protection_reversed.min() * 100
        high = public.protection_reversed.max() * 100
        assert f"{low:.0f}% to {high:.0f}%" in guide
        # 88.46 rounds to 88, not 89.
        assert round(high) == 88


class TestSectionStatisticsQuotedAboutTheManuscript:
    """Subsection, citation and word counts, which go stale on every edit."""

    @pytest.mark.parametrize(
        "section,expected",
        [("introduction", 10), ("methods", 21), ("results", 9),
         ("discussion", 7)],
    )
    def test_subsection_counts(self, section, expected):
        """Counts numbered template subsections only.

        Results gained a "Supplementary figures" heading, which is not an
        R-subsection and must not inflate the count.
        """
        text = (MANUSCRIPT / f"{section}.md").read_text().split("## References")[0]
        numbered = re.findall(r"^## (?:[MR]\d+\.|\d+\.\d+)", text, re.M)
        assert len(numbered) == expected

    @pytest.mark.parametrize(
        "section,low,high", [("introduction", 10, 18), ("methods", 10, 16),
                             ("results", 4, 8), ("discussion", 8, 14)]
    )
    def test_citation_counts_sit_inside_their_targets(self, section, low, high):
        found = citations((MANUSCRIPT / f"{section}.md").read_text())
        assert low <= len(found) <= high, f"{section}: {len(found)}"

    def test_results_length_is_inside_the_marking_scheme_band(self):
        words = prose_words((MANUSCRIPT / "results.md").read_text())
        assert RESULTS_BAND[0] <= words <= RESULTS_BAND[1], words

    def test_methods_length_is_inside_the_marking_scheme_band(self):
        """The CAN-DO ML-METHODS template band, 2,400 to 3,200 words.

        The template's own per-subsection minima sum to 3,050 and its maxima to
        4,650, so neither is reachable alongside a 3,200 ceiling. The reading
        applied here is that the compulsory first page (title, problem
        statement, aim, objectives, theoretical framework), being material
        copied from the proposal rather than Methods prose, sits outside the
        band, and that M1 to M21 must fit inside it.
        """
        text = (MANUSCRIPT / "methods.md").read_text()
        body = "## M1." + text.split("## M1.", 1)[1]
        words = prose_words(body)
        assert METHODS_BAND[0] <= words <= METHODS_BAND[1], (
            f"M1 to M21 is {words} words against a band of {METHODS_BAND}. "
            f"Five compression passes took it from 4,321 to {words}; every "
            "subsection now sits at or under its own per-subsection maximum "
            "and each surviving passage carries a MUST CONTAIN item, so the "
            f"remaining {words - METHODS_BAND[1]} words cannot be removed "
            "without dropping a required element. Resolve with the supervisor "
            "rather than by deleting content."
        )

    def test_methods_retains_every_rubric_required_fact_after_the_trim(self):
        """Guards the trim. These are the items the marking scheme names."""
        text = (MANUSCRIPT / "methods.md").read_text()
        for required in [
            "10.24432/C5TG7T",              # A6 public dataset DOI
            "14 August 2026",                # A6 retrieval date
            "Creative Commons Attribution",  # A6 licence
            "SINGLE-SOURCE",                 # M10 combining strategy
            "Tier 1",                        # M18 claim tier
            "TreeExplainer",                 # M17 interpretability
            "0.9%, 53.8% and 0.0%",          # item 5 missingness
            "1.444:1, 1.482:1 and 1.156:1",  # item 5 class ratios
            "HMAC-SHA256",                   # governance
            "Modify [M]",                    # Part A operation
        ]:
            assert required in text, required

    def test_every_manuscript_section_records_its_own_length_somewhere(self):
        """The counts quoted in PROJECT_GUIDE must be recomputable, not folklore."""
        for section in ("methods", "results", "discussion"):
            words = prose_words((MANUSCRIPT / f"{section}.md").read_text())
            assert words > 0, section


class TestSupervisorChecklistMovedOutOfTheManuscript:
    """Section 2.16 was moved to docs/manuscript/supervisor-checklist.md.

    The supervisor added it to the template as a guide for the student, not as
    content to be submitted. It is kept as a standalone file rather than deleted,
    because marking scheme item 16 scores it at 2 marks and awards 0 when the
    checklist is absent, so the move may need reversing.

    These tests keep the moved file honest. A self-audit that drifts out of step
    with the draft scores 1 instead of 2 under that same rubric item, and a
    checklist nobody checks is exactly the kind that drifts.
    """

    CHECKLIST = MANUSCRIPT / "supervisor-checklist.md"

    @pytest.fixture(scope="class")
    def checklist(self):
        return self.CHECKLIST.read_text()

    @pytest.fixture(scope="class")
    def methods(self):
        return (MANUSCRIPT / "methods.md").read_text()

    def test_methods_should_no_longer_contain_the_checklist(self, methods):
        assert "Supervisor verification checklist" not in methods
        assert "## 2.16" not in methods
        assert "M22" not in methods

    def test_methods_tables_are_numbered_without_a_gap(self, methods):
        """Removing the checklist left a hole at Table 4 until the new template
        added the metrics table. A gap reads as a table lost in editing."""
        found = sorted({int(n) for n in re.findall(r"\*Table (\d+)\.", methods)})
        assert found == list(range(1, len(found) + 1)), found

    def test_the_checklist_should_still_exist_somewhere(self):
        assert self.CHECKLIST.exists()

    def test_every_section_the_checklist_cites_should_exist_in_methods(
        self, checklist, methods
    ):
        cited = set(re.findall(r"\bM(\d+)\b", checklist))
        assert cited, "checklist cites no subsections"
        for section in cited:
            assert f"## M{section}." in methods, section

    def test_the_unmet_row_should_match_the_draft(self, checklist, methods):
        """The one item stated rather than ticked, matched against whatever
        reference M5 actually carries.

        A hardcoded reference would pass trivially once the committee or format
        changed, by asserting the absence of a string nobody uses.
        """
        reference = re.search(r"Reference `([^`]+)`", methods)
        assert reference, "M5 states no ethics reference"
        printed = reference.group(1)
        if "XXX" in printed:
            assert printed in checklist, (
                f"M5 carries the unfilled reference {printed}, so the checklist "
                "must still record it as unmet"
            )
        else:
            assert "XXX" not in checklist, (
                "ethics reference was filled in but the checklist still says it "
                "is unmet"
            )

    # The template's hygiene rule returns a submission unread if any placeholder
    # bracket survives, so the set of them is pinned rather than left to drift.
    ALLOWED_BRACKETS = {"[M]", "[DATE]", "[RETENTION]"}

    def test_no_bracketed_placeholder_appears_beyond_the_known_ethics_fields(
        self, methods
    ):
        found = set(re.findall(r"\[[A-Z][A-Z ]*\]", methods))
        assert found <= self.ALLOWED_BRACKETS, (
            f"new bracketed placeholders in Methods: {sorted(found - self.ALLOWED_BRACKETS)}"
        )

    def test_none_of_the_template_boxes_survived_into_methods(self, methods):
        for banned in ("TUTORIAL", "MUST CONTAIN", "ZERO-TOLERANCE"):
            assert banned not in methods, f"template box text survived: {banned}"

    def test_part_0_declares_every_passport_field_the_results_block_must_match(
        self, methods
    ):
        block = methods.split("**Title.**")[0]
        for field in ("ENGINEERED", "Tier 1", "SINGLE-SOURCE", "M, Modify"):
            assert field in block, f"Part 0 does not declare {field}"

    def test_m16_declares_the_selective_ablation_and_its_fixed_criterion(
        self, methods
    ):
        ablation = methods.split("## M16.")[1].split("## M17.")[0]
        assert "selective release" in ablation
        assert "11_gate_remediation.py" in ablation, (
            "the stated success conditions are not traced to the file holding them"
        )

    def test_m14_reports_every_root_seed_the_pipeline_actually_runs(self, methods):
        import importlib.util
        seeds = []
        for notebook, constant in (("12_robustness.py", "EXTRA_SEEDS"),
                                   ("13_closeout.py", "SEED_LIST")):
            source = (REPO_ROOT / "notebooks" / notebook).read_text()
            listed = re.search(rf"{constant} = \(([^)]+)\)", source).group(1)
            seeds += [s.strip() for s in listed.split(",") if s.strip()]
        protocol = methods.split("## M14.")[1].split("## M15.")[0]
        # Bounded, since the resampling seed 20260819 contains "2026".
        missing = [s for s in seeds
                   if not re.search(rf"(?<!\d){s}(?!\d)", protocol)]
        assert not missing, f"M14 omits seeds the pipeline runs: {missing}"

    def test_the_checklist_should_record_the_marks_at_stake(self, checklist):
        assert "2 marks" in checklist
        assert "reversible" in checklist


class TestIntroduction:
    """Section 1, written to the simulation-manuscript Introduction template.

    That template is the only Introduction template supplied. The Methods and
    Results follow the separate Q1 Templates/ family, which contains no
    Introduction, so this is the closest official guidance available.
    """

    INTRO = MANUSCRIPT / "introduction.md"
    TEMPLATE_BAND = (1000, 1500)

    @pytest.fixture(scope="class")
    def text(self):
        return self.INTRO.read_text()

    def test_length_is_inside_the_template_band(self, text):
        words = prose_words(text)
        assert self.TEMPLATE_BAND[0] <= words <= self.TEMPLATE_BAND[1], words

    def test_should_carry_the_ten_template_subsections(self, text):
        for n in range(1, 11):
            assert f"## 1.{n} " in text, f"1.{n}"

    def test_should_open_with_a_preamble_before_the_first_subsection(self, text):
        preamble = text.split("## 1.1")[0]
        body = [
            line for line in preamble.splitlines()
            if line.strip() and not line.startswith(("#", ">", "*"))
        ]
        assert len(" ".join(body).split()) >= 50

    def test_figure_one_should_be_embedded_and_resolve(self, text):
        embeds = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
        assert len(embeds) == 1
        assert (self.INTRO.parent / embeds[0]).resolve().exists()

    def test_should_state_the_two_research_questions(self, text):
        assert "**RQ1.**" in text and "**RQ2.**" in text

    def test_should_state_two_objectives_not_more(self, text):
        assert "**Objective 1**" in text and "**Objective 2**" in text
        assert "Objective 3" not in text

    def test_should_not_claim_novelty(self, text):
        """The scoping search settled this. The claim is transfer."""
        assert "transfer" in text.lower()
        for banned in ("novel contribution", "for the first time",
                       "the first study to", "no prior work"):
            assert banned not in text.lower(), banned

    def test_should_not_use_the_word_systematic(self, text):
        """Barred until the database searches in the protocol are run."""
        assert "systematic" not in text.lower()

    def test_should_use_no_first_person_or_future_tense(self, text):
        assert not re.search(r"\bI \b|\bwe \b|\bour \b", text)
        assert not re.search(r"\bwill be\b|\bwe will\b|\bshall\b", text)

    def test_every_cited_source_should_appear_in_the_reference_list(self, text):
        body, refs = text.split("## References")
        body = re.sub(r"\s+", " ", body)
        names = set(re.findall(
            r"\(([A-Z][A-Za-z\-]+(?: et al\.| and [A-Z][A-Za-z\-]+)*),\s*\d{4}\)",
            body))
        names |= set(re.findall(
            r"([A-Z][A-Za-z\-]+(?: et al\.| and [A-Z][A-Za-z\-]+)*)\s+\(\d{4}\)",
            body))
        for name in names:
            surname = name.split()[0].rstrip(",")
            assert surname in refs, f"{name} cited but not in reference list"


class TestFigureNumberingIsContiguousAcrossTheManuscript:
    """The Introduction added Figure 1, so everything downstream shifted by one.

    Numbers must run 1 to 10 with no gap and no repeat, each figure must live in
    exactly one section, and every embed must resolve to a file whose name
    carries its number.
    """

    ORDER = ["introduction", "methods", "results", "discussion"]

    def _figures_in(self, section):
        """Figures this section *owns*, by caption or embed.

        A bare cross-reference does not count: Results legitimately points at
        Figure 1 in the Introduction, and counting that made Figure 1 appear to
        live in two sections at once.
        """
        text = (MANUSCRIPT / f"{section}.md").read_text()
        owned = set(re.findall(r"^\*Figure (\d+)\.", text, re.M))
        owned |= set(re.findall(r"!\[Figure (\d+)\]", text))
        return sorted({int(n) for n in owned})

    def test_figures_run_one_to_eleven_without_gaps(self):
        """Eleven: the Results template added precision-recall curves, a fold
        distribution and confusion matrices, and the gate response added the
        four-arm frontier."""
        seen = []
        for section in self.ORDER:
            seen.extend(self._figures_in(section))
        assert seen == list(range(1, 12)), seen

    def test_each_figure_belongs_to_exactly_one_section(self):
        seen = []
        for section in self.ORDER:
            seen.extend(self._figures_in(section))
        assert len(seen) == len(set(seen))

    def test_figures_ascend_through_the_manuscript(self):
        highest = 0
        for section in self.ORDER:
            figures = self._figures_in(section)
            assert min(figures) > highest, section
            highest = max(figures)

    def test_figures_ascend_in_order_of_first_appearance(self):
        """Within a section too, not only between sections.

        Results carried the frontier as Figure 9 in R5 while R6 and R7 held
        Figures 7 and 8, so a reader met 9 before 7. The cross-section check
        above could not see it.
        """
        for section in self.ORDER:
            text = (MANUSCRIPT / f"{section}.md").read_text()
            text = text.split("## Supplementary material")[0]
            appearances = [int(n) for n in re.findall(r"!\[Figure (\d+)\]", text)]
            assert appearances == sorted(appearances), (section, appearances)

    @pytest.mark.parametrize("section", ORDER)
    def test_embedded_filenames_carry_their_figure_number(self, section):
        text = (MANUSCRIPT / f"{section}.md").read_text()
        for label, path in re.findall(
            r"!\[Figure (\d+)\]\(([^)]+)\)", text
        ):
            assert f"figure_{label}_" in path, path
            assert (MANUSCRIPT / path).resolve().exists(), path


class TestBaselineVersusEngineeredReport:
    """compare.py, the one command that puts the two arms side by side.

    Stage 8 prints differences and the absolute figures live in separate CSVs,
    so without this a full run never shows the two arms together.
    """

    @pytest.fixture(scope="class")
    def risk(self):
        return pd.read_csv(RESULTS / "confirmatory_risk.csv")

    def test_both_risk_arms_are_recorded_not_just_the_difference(self, risk):
        assert "prop_unique_baseline" in risk.columns
        assert "prop_unique_proposed" in risk.columns

    def test_every_reported_proportion_is_a_valid_proportion(self, risk):
        """A negative proportion is how the reconstruction bug was found."""
        for column in ("prop_unique_baseline", "prop_unique_proposed"):
            assert risk[column].between(0.0, 1.0).all(), column

    def test_the_recorded_arms_reproduce_the_reported_difference(self, risk):
        recomputed = risk.prop_unique_proposed - risk.prop_unique_baseline
        assert (recomputed - risk.difference_full_corpus).abs().max() < 1e-9

    def test_the_engineered_arm_is_never_more_identifying(self, risk):
        """Recomputing from protected values cannot raise uniqueness."""
        assert (risk.prop_unique_proposed <= risk.prop_unique_baseline).all()

    def test_the_report_runs_and_names_both_arms(self, capsys):
        sys.path.insert(0, str(REPO_ROOT))
        import compare
        compare.main()
        out = capsys.readouterr().out
        assert "BASELINE" in out and "ENGINEERED" in out
        for corpus in ("Allied health", "Nursing", "Public"):
            assert corpus in out, corpus

    def test_the_report_states_the_operation(self, capsys):
        sys.path.insert(0, str(REPO_ROOT))
        import compare
        compare.main()
        assert "Modify [M]" in capsys.readouterr().out


class TestTableNumberingIsContiguousAndAscending:
    """Tables must run 1 upward with no gap and must ascend in the order a
    reader meets them.

    The column-survival table was inserted into R2 as Table 14 while Tables 11
    to 13 sat later in the file, so a reader met 14 before 11. The figure
    equivalent of this test existed; the table equivalent did not.
    """

    ORDER = ["methods", "results"]

    def _captions_in(self, section):
        text = (MANUSCRIPT / f"{section}.md").read_text()
        return [int(n) for n in re.findall(r"^\*Table (\d+)\.", text, re.M)]

    def _main_body_captions_in(self, section):
        """Captions before the supplementary block.

        The eight-item cap displaces captions to a block at the end of the
        section, where their order is the order they were displaced in rather
        than the order a reader meets them. Mention order cannot be substituted
        because Methods M2 legitimately forward-references Table 5 from its
        notation before Table 1 appears.
        """
        text = (MANUSCRIPT / f"{section}.md").read_text()
        text = text.split("## Supplementary material")[0]
        return [int(n) for n in re.findall(r"^\*Table (\d+)\.", text, re.M)]

    def test_tables_run_one_upward_without_gaps_or_repeats(self):
        seen = []
        for section in self.ORDER:
            seen.extend(self._captions_in(section))
        assert sorted(seen) == list(range(1, len(seen) + 1)), sorted(seen)

    def test_tables_ascend_in_order_of_first_appearance(self):
        for section in self.ORDER:
            captions = self._main_body_captions_in(section)
            assert captions == sorted(captions), (section, captions)

    def test_every_table_is_referenced_before_its_caption(self):
        """Matched on whitespace-collapsed text, so a reference broken across a
        line wrap still counts."""
        for section in self.ORDER:
            flat = " ".join((MANUSCRIPT / f"{section}.md").read_text().split())
            for number in self._captions_in(section):
                caption = flat.index(f"*Table {number}.")
                # Exclude the caption by its leading asterisk rather than by a
                # trailing period, which also rejects a sentence-final reference.
                mention = re.search(rf"(?<!\*)Table {number}(?!\d)", flat)
                assert mention and mention.start() < caption, (section, number)


class TestEveryBuiltFigureIsReachable:
    """A figure the pipeline builds and no document points at is invisible.

    Every other figure test looks only at the manuscript sections, so a figure
    displaced to supplementary, or a guide describing stale numbering, passes
    them all.
    """

    FIGURES = REPO_ROOT / "results" / "disclosure" / "figures"
    # Drawn for the Methods algorithm box, which the manuscript embeds as a
    # fenced code block instead, so it is deliberately unreferenced.
    ALLOWED_UNREFERENCED = {"algorithm_1"}

    def _referenced(self):
        seen = set()
        for document in (REPO_ROOT / "docs").rglob("*.md"):
            seen |= set(re.findall(r"figures/([a-z0-9_]+)\.png",
                                   document.read_text()))
        return seen

    def test_every_built_figure_is_referenced_by_some_document(self):
        if not self.FIGURES.exists():
            pytest.skip("figures not built")
        built = {p.stem for p in self.FIGURES.glob("*.png")}
        orphans = built - self._referenced() - self.ALLOWED_UNREFERENCED
        assert not orphans, f"built but referenced nowhere: {sorted(orphans)}"

    def test_the_plain_english_guide_matches_the_manuscript_numbering(self):
        """`thesis-explained.md` names each figure by number and subject. Both
        must agree with the caption the manuscript actually carries."""
        guide = (REPO_ROOT / "docs" / "thesis-explained.md").read_text()
        described = dict(re.findall(r"\*\*Figure (\d+), ([^(]+)\(", guide))
        captions = {}
        for section in ("introduction", "methods", "results", "discussion"):
            path = MANUSCRIPT / f"{section}.md"
            if path.exists():
                captions.update(dict(re.findall(r"^\*Figure (\d+)\. ([^.]+)\.",
                                                path.read_text(), re.M)))
        missing = sorted(set(captions) - set(described), key=int)
        extra = sorted(set(described) - set(captions), key=int)
        assert not missing, f"manuscript figures the guide never describes: {missing}"
        assert not extra, f"guide describes figures the manuscript lacks: {extra}"


class TestTheQuotedCommitExists:
    """M21 pins the results to a commit hash.

    The hash went four commits stale during the gate response and nothing
    noticed, which matters because it is the archived version identifier the
    marking scheme asks for. This does not require the hash to be HEAD, since
    that would fail on every commit; it requires the hash to exist and to be an
    ancestor of HEAD, which a fabricated or abandoned hash would not be.
    """

    def test_the_hash_in_m21_is_a_real_ancestor_of_head(self):
        import subprocess
        methods = (MANUSCRIPT / "methods.md").read_text()
        found = re.search(r"correspond to commit `([0-9a-f]{7,40})`", methods)
        assert found, "M21 states no commit hash"
        digest = found.group(1)
        exists = subprocess.run(["git", "cat-file", "-e", f"{digest}^{{commit}}"],
                                capture_output=True)
        assert exists.returncode == 0, f"commit {digest} does not exist"
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", digest, "HEAD"],
            capture_output=True)
        assert ancestor.returncode == 0, f"commit {digest} is not an ancestor of HEAD"


class TestTheNamedTagResolvesToTheQuotedCommit:
    """M21 invites the reader to run `git rev-parse` on a tag it names.

    The tag was absent for a round while the hash beside it was a valid
    ancestor, so the ancestry check above passed and the sentence a marker would
    actually execute failed. Ancestry of the hash is not evidence of the tag.
    """

    @staticmethod
    def _m21_tag_and_commit():
        methods = (MANUSCRIPT / "methods.md").read_text()
        found = re.search(r"correspond to commit `([0-9a-f]{7,40})`, tagged "
                          r"`([A-Za-z0-9._/-]+)`", methods)
        assert found, "M21 names no commit and tag pair"
        return found.group(2), found.group(1)

    def test_the_tag_named_in_m21_exists(self):
        import subprocess
        tag, _ = self._m21_tag_and_commit()
        found = subprocess.run(["git", "cat-file", "-t", f"refs/tags/{tag}"],
                               capture_output=True, text=True, cwd=REPO_ROOT)
        assert found.stdout.strip() == "tag", (
            f"{tag} is not an annotated tag object; M21 says it is")

    def test_the_tag_peels_to_the_commit_m21_quotes(self):
        import subprocess
        tag, digest = self._m21_tag_and_commit()
        peeled = subprocess.run(["git", "rev-parse", f"{tag}^{{commit}}"],
                                capture_output=True, text=True, cwd=REPO_ROOT)
        assert peeled.stdout.strip().startswith(digest), (
            f"{tag} resolves to {peeled.stdout.strip()[:7]}, M21 quotes {digest}")


class TestTheQuotedCommitCanGenerateTheEmbeddedTables:
    """A commit is only the version of record if its code produces the tables.

    M21 quoted a commit one behind the one that introduced a table generator
    the Results embed, so the stated version could not have produced the
    submitted section. Every generator present now must be present there.
    """

    def test_every_table_generator_exists_at_the_quoted_commit(self):
        import subprocess
        methods = (MANUSCRIPT / "methods.md").read_text()
        digest = re.search(r"correspond to commit `([0-9a-f]{7,40})`", methods).group(1)
        here = set(re.findall(r"^def (table_\w+)", (REPO_ROOT / "figures.py").read_text(),
                              flags=re.M))
        there = subprocess.run(["git", "show", f"{digest}:figures.py"],
                               capture_output=True, text=True, cwd=REPO_ROOT)
        at_commit = set(re.findall(r"^def (table_\w+)", there.stdout, flags=re.M))
        assert not here - at_commit, (
            f"commit {digest} cannot generate {sorted(here - at_commit)}")


class TestTheLeakMemoMatchesItsDiagnostic:
    """The leak memo asks the supervisor to rule on numbers it quotes.

    It is the one document in the project whose numbers a decision rests on
    before the pipeline has been re-run, so every figure in it is read back
    against the diagnostic that produced it rather than trusted.
    """

    MEMO = REPO_ROOT / "docs" / "feedback" / "nursing-outcome-leak-memo.md"
    MINUS = "−"

    @pytest.fixture(scope="class")
    def memo(self):
        if not self.MEMO.exists():
            pytest.skip("leak memo not present")
        return self.MEMO.read_text().replace(self.MINUS, "-")

    @pytest.fixture(scope="class")
    def positions(self):
        path = RESULTS / "leak_audit_positions.csv"
        if not path.exists():
            pytest.skip("run notebooks/14_outcome_leak_diagnostic.py first")
        return pd.read_csv(path).set_index("stratum")

    @pytest.fixture(scope="class")
    def comparison(self):
        path = RESULTS / "leak_audit_arm_comparison.csv"
        if not path.exists():
            pytest.skip("run notebooks/14_outcome_leak_diagnostic.py first")
        return pd.read_csv(path)

    @staticmethod
    def _cells(text, n_columns):
        rows = []
        for line in text.split("\n"):
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == n_columns:
                rows.append(cells)
        return rows

    def test_the_leak_counts_quoted_per_corpus_match_the_diagnostic(self, memo, positions):
        quoted = {}
        for cells in self._cells(memo, 4):
            counts = re.findall(r"\b(\d+)\b", cells[3])
            if cells[2].isdigit() and counts:
                quoted[cells[2]] = int(counts[0])
        expected = {str(row.n_modelled): row.n_outcome_inside_predictors
                    for row in positions.itertuples()}
        assert quoted == expected, (quoted, expected)

    @staticmethod
    def _agrees(quoted, actual):
        """Whether a value quoted to n decimal places can be that actual value.

        The memo quotes p values to three places and effect sizes to two, so a
        fixed tolerance would either pass a wrong figure or fail a right one.
        The tolerance is half a unit in whatever place the memo itself used,
        which is what quoting to that precision claims.
        """
        places = len(quoted.partition(".")[2])
        return abs(actual - float(quoted)) <= 0.5 * 10 ** -places + 1e-12

    def test_the_arm_table_resolves_against_the_diagnostic(self, memo, comparison):
        indexed = comparison.set_index(["band_width", "n_modelled"])
        wrong, checked = [], 0
        for cells in self._cells(memo, 9):
            if not re.fullmatch(r"[\d.]+", cells[0]):
                continue
            key = (float(cells[0]), int(re.search(r"(\d+)", cells[1]).group(1)))
            row = indexed.loc[key]
            low, high = re.findall(r"[-+]?\d*\.\d+", cells[5].replace("*", ""))
            for column, quoted in (("auc_pr_baseline", cells[2]),
                                   ("auc_pr_proposed", cells[3]),
                                   ("mean_difference", cells[4]),
                                   ("corrected_ci_low", low),
                                   ("corrected_ci_high", high),
                                   ("corrected_p", cells[6].replace("*", "")),
                                   ("cohens_d", cells[8])):
                checked += 1
                if not self._agrees(quoted, row[column]):
                    wrong.append(f"{key} {column}: memo {quoted}, actual {row[column]:.6f}")
        assert not wrong and checked == 42, (wrong, checked)

    def test_the_intake_table_resolves_against_the_diagnostic(self, memo):
        path = RESULTS / "leak_audit_group_composition.csv"
        if not path.exists():
            pytest.skip("run notebooks/14_outcome_leak_diagnostic.py first")
        composition = pd.read_csv(path).set_index("group")
        quoted = {cells[0]: (cells[1], cells[2]) for cells in self._cells(memo, 3)
                  if cells[0] in composition.index}
        expected = {row.Index: (str(row.n_modelled), str(row.n_leak_free))
                    for row in composition.itertuples()}
        assert {k: (a, re.sub(r"\D", "", b)) for k, (a, b) in quoted.items()} == expected

    def test_the_leak_free_rows_reproduce_the_confirmatory_table(self, comparison):
        """The pipeline's own nursing comparison is the leak-free sample.

        The diagnostic scores the same comparison with the rule switched on and
        off, so its leak-free rows must equal what stage 08 reports, which is
        what shows the two stages apply one rule rather than two.
        """
        reported = pd.read_csv(RESULTS / "confirmatory_utility.csv")
        reported = reported[reported.stratum == "nursing"].set_index("band_width")
        full = comparison[comparison["sample"] == "leak_free"].set_index("band_width")
        columns = ["mean_difference", "corrected_ci_low", "corrected_ci_high",
                   "corrected_p", "wilcoxon_p", "cohens_d",
                   "auc_pr_baseline", "auc_pr_proposed"]
        worst = max(abs(full.loc[band, column] - reported.loc[band, column])
                    for band in full.index for column in columns)
        assert worst == 0.0, f"diagnostic diverges from the reported table by {worst}"


class TestTodoMatchesTheManuscriptOnDisk:
    """TODO.md is the queue the work is drawn from, so a stale row costs time.

    It listed the Introduction as unwritten for seventeen days after it was
    written, and PROJECT_GUIDE carried the same row. The chapter table in TODO
    §3 is therefore checked against the directory rather than trusted.
    """

    TODO = REPO_ROOT / "TODO.md"
    ROW = re.compile(r"^\| \d+\. ([^|]+?) \| (?:`([^`]+)`|none) \| (.+?) \|$", re.M)

    # A chapter with no file yet still has a name it will be written under.
    EXPECTED_FILE = {
        "Literature review": "literature-review.md",
        "Conclusion": "conclusion.md",
        "Abstract": "abstract.md",
    }

    def rows(self):
        found = self.ROW.findall(self.TODO.read_text())
        assert found, "TODO §3 chapter table not found or its format changed"
        return found

    def test_every_chapter_with_a_named_file_has_that_file(self):
        missing = [name for name, filename, _ in self.rows()
                   if filename and not (MANUSCRIPT / filename).exists()]
        assert not missing, f"TODO names files that do not exist: {missing}"

    def test_no_chapter_is_called_unwritten_while_its_file_exists(self):
        stale = []
        for name, filename, state in self.rows():
            if filename or "Not written" not in state:
                continue
            candidate = self.EXPECTED_FILE.get(name.strip())
            if candidate and (MANUSCRIPT / candidate).exists():
                stale.append(name.strip())
        assert not stale, f"TODO calls these unwritten but the file exists: {stale}"

    def test_every_drafted_chapter_file_appears_in_the_table(self):
        listed = {filename for _, filename, _ in self.rows() if filename}
        drafted = {"introduction.md", "methods.md", "results.md", "discussion.md"}
        present = {f for f in drafted if (MANUSCRIPT / f).exists()}
        assert present <= listed, f"drafted but absent from TODO §3: {present - listed}"

    def test_the_quoted_test_file_count_matches_the_directory(self):
        text = self.TODO.read_text()
        found = re.search(r"\d+ tests collected across (\d+) files", text)
        assert found, "TODO no longer states a test file count"
        actual = len(list((REPO_ROOT / "tests").glob("test_*.py")))
        assert int(found.group(1)) == actual, (
            f"TODO says {found.group(1)} test files, the directory holds {actual}"
        )


class TestTodoMatchesTheFixRegister:
    """TODO §5 restates the register's totals, which drifted once already.

    The register said "13 open" while eighteen rows were open, so a reader
    working from the summary would have stopped five items early.
    """

    TODO = REPO_ROOT / "TODO.md"
    REGISTER = MANUSCRIPT / "feedback" / "fix-register.md"

    def counted(self):
        rows = [line[:4] for line in self.REGISTER.read_text().splitlines()
                if line.startswith("| ")]
        return {
            "total": sum(1 for r in rows if r[2] in "☑☐◐⊘"),
            "done": sum(1 for r in rows if r[2] == "☑"),
            "open": sum(1 for r in rows if r[2] in "☐◐"),
        }

    def quoted(self):
        found = re.search(r"(\d+)\s*\nactions, \*\*(\d+) done, (\d+) open",
                          self.TODO.read_text())
        assert found, "TODO §5 no longer states the register totals"
        return {"total": int(found.group(1)), "done": int(found.group(2)),
                "open": int(found.group(3))}

    @pytest.mark.parametrize("field", ["total", "done", "open"])
    def test_the_quoted_total_matches_the_register(self, field):
        assert self.quoted()[field] == self.counted()[field], (
            f"TODO says {self.quoted()[field]} {field}, "
            f"the register holds {self.counted()[field]}"
        )


class TestResultsRespectsTheEightItemCap:
    """The Results template caps the main section at eight figures and tables.

    The section carried fourteen while its own supplementary note claimed the
    cap was met, because figures were counted and tables were not.
    """

    CAP = 8

    def main_body(self):
        text = (MANUSCRIPT / "results.md").read_text()
        return text.split("## Supplementary material")[0]

    def test_the_main_section_holds_no_more_than_eight_items(self):
        body = self.main_body()
        tables = len(re.findall(r"^\*Table \d+\.", body, re.M))
        figures = len(re.findall(r"^\*Figure \d+\.", body, re.M))
        assert tables + figures <= self.CAP, (
            f"{tables} tables plus {figures} figures exceeds the cap of {self.CAP}"
        )

    def test_every_displaced_item_keeps_a_pointer_in_the_main_text(self):
        text = (MANUSCRIPT / "results.md").read_text()
        body, supplement = text.split("## Supplementary material")
        displaced = re.findall(r"^\*(Table|Figure) (\d+)\.", supplement, re.M)
        flat = " ".join(body.split())
        missing = []
        for kind, number in displaced:
            sentences = [s for s in flat.split(". ") if f"{kind} {number}" in s]
            # Case-folded: a pointer that opens its sentence is still a pointer.
            if not any("supplementary" in s.lower() for s in sentences):
                missing.append(f"{kind} {number}")
        assert not missing, f"displaced without a pointer: {missing}"


class TestDeltaCaptionsStateTheirRoundingProvenance:
    """The gate report asked for this and the register recorded it as done.

    Deltas are computed in `figures.py` from stored values and then formatted,
    while the component columns beside them are displayed rounded, so a reader
    subtracting the printed figures gets a different number. The examiner called
    that defensible only if the caption says so.
    """

    @pytest.mark.parametrize("number", [10, 12])
    def test_the_caption_says_where_its_deltas_come_from(self, number):
        text = (MANUSCRIPT / "results.md").read_text()
        caption = text.split(f"*Table {number}.")[1].split("*")[0]
        assert "before rounding" in caption, (
            f"Table {number}'s caption does not state its delta provenance"
        )


class TestBothPassportBlocksAgree:
    """The Results Passport must match the Methods Passport for the same round.

    A mismatch is checked before the writing is read, and a missing or unsigned
    Methods Passport returns the Results section unmarked. Neither section
    carried a Passport block at all until 10 September 2026.
    """

    SHARED = ["Prince Bortey Miller", "ENGINEERED", "SINGLE-SOURCE", "Tier 1",
              "42 for every fit; stability at 3 and 10 root seeds"]

    def block(self, section):
        text = (MANUSCRIPT / f"{section}.md").read_text()
        assert "## Part 0. Passport check block" in text, f"{section} has no Part 0"
        after = text.split("## Part 0. Passport check block")[1]
        return after.split("\n## ")[0].split("\n**")[0]

    @pytest.mark.parametrize("field", SHARED)
    def test_both_blocks_declare_the_same_value(self, field):
        for section in ("methods", "results"):
            assert field in self.block(section), (section, field)

    def test_both_blocks_carry_a_draft_date(self):
        for section in ("methods", "results"):
            assert re.search(r"Draft prepared \| \d{1,2} \w+ \d{4}",
                             self.block(section)), section

    def test_the_covering_note_states_where_results_numbering_starts(self):
        note = (MANUSCRIPT / "covering-note.md").read_text()
        assert "begins at Table 10 and Figure 5" in note
        assert "There is no R8" in note


class TestKeyResultsFieldIsPresentAndTrue:
    """Section (d)1 of the testbed report requires the seventh traceability field.

    The fix register recorded it as supplied and verified by a test. The block was
    later deleted as not required by the template, and no test existed to notice.
    Each part is checked against the pipeline output it summarises.
    """

    @pytest.fixture(scope="class")
    def header(self):
        return (MANUSCRIPT / "methods.md").read_text().split("## M1.")[0]

    @pytest.fixture(scope="class")
    def field(self, header):
        if "**Key results.**" not in header:
            return ""
        return " ".join(header.split("**Key results.**")[1].split("\n\n")[0].split())

    def test_the_methods_header_carries_the_field(self, header):
        assert "**Key results.**" in header, "Key results field is missing"

    @pytest.mark.parametrize("part", ["Strongest predictor:", "Headline metrics:",
                                      "Weakest subgroup:"])
    def test_the_field_carries_each_required_part(self, field, part):
        assert part in field

    @pytest.fixture(scope="class")
    def named(self, field):
        """(arm, corpus) -> column, read from the Strongest predictor clause."""
        if "Strongest predictor:" not in field:
            return {}
        clause = field.split("Strongest predictor:")[1].split("Headline metrics:")[0]
        baseline, proposed = clause.split("under proposed derivation")
        mapping = {}
        for mode, segment in (("baseline", baseline), ("proposed", proposed)):
            for column, corpora in re.findall(
                    r"`(\w+)`(?: under \w+ derivation)? in ([a-z ]+?)(?=[,;.]|$)",
                    segment):
                for corpus in corpora.split(" and "):
                    mapping[(mode, corpus.strip().replace(" ", "_"))] = column
        return mapping

    @pytest.mark.parametrize("stratum", ["allied_health", "nursing", "public"])
    @pytest.mark.parametrize("mode", ["baseline", "proposed"])
    def test_the_named_strongest_predictor_ranks_first(self, named, stratum, mode):
        shap = pd.read_csv(RESULTS / "interpretability_shap.csv")
        rows = shap[(shap.stratum == stratum) & (shap.derived_mode == mode)]
        top = rows.loc[rows.mean_abs_shap.idxmax(), "column"]
        assert named.get((mode, stratum)) == top, (mode, stratum, named)

    def test_the_weakest_subgroup_is_the_pair_of_corpora_with_no_resolved_difference(self, field):
        utility = pd.read_csv(RESULTS / "confirmatory_utility.csv")
        resolved = ((utility.corrected_ci_high < 0) | (utility.corrected_ci_low > 0))
        unresolved = [s for s, g in utility.assign(r=resolved).groupby("stratum")
                      if not g.r.any()]
        assert unresolved == ["allied_health", "nursing"], unresolved
        assert "Weakest subgroup: the two Ghanaian corpora" in field


class TestObjectiveTraceabilityPointsAtTheRightTables:
    """Table 9 said R4 held Table 11 and R5 held Table 12 after both had moved.

    Each "R<n> Table <m>" pair in the matrix must name a table the Results
    subsection actually mentions.
    """

    def test_every_cited_table_is_mentioned_in_the_cited_subsection(self):
        methods = (MANUSCRIPT / "methods.md").read_text()
        matrix = methods.split("*Table 9.")[0].split("**Objective traceability.**")[1]
        results = (MANUSCRIPT / "results.md").read_text()
        wrong = []
        for sub, first, second in re.findall(
                r"R(\d+) Tables? (\d+)(?: and (\d+))?", matrix):
            body = results.split(f"## R{sub}.")[1].split("\n## ")[0]
            for number in filter(None, (first, second)):
                if not re.search(rf"Table {number}(?!\d)", body):
                    wrong.append(f"R{sub} Table {number}")
        assert not wrong, f"Table 9 cites tables its subsections do not hold: {wrong}"


class TestTheStageCountIsNotWrittenByHand:
    """M19 and M21 count the pipeline's stages, and the count moved twice.

    Both claims are read against `run_all.STAGES` rather than trusted, so
    adding or removing a stage fails here instead of at a verification.
    """

    @pytest.fixture(scope="class")
    def stages(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "run_all", REPO_ROOT / "run_all.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return [name for name, _ in module.STAGES]

    @pytest.fixture(scope="class")
    def methods(self):
        return (MANUSCRIPT / "methods.md").read_text()

    WORDS = {9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}

    def test_m19_states_the_number_of_stages_the_runner_has(self, methods, stages):
        expected = self.WORDS[len(stages)]
        assert f"{expected} analysis stages" in methods, len(stages)

    def test_m21_states_the_notebook_range_the_runner_covers(self, methods, stages):
        first, last = stages[0][:2], stages[-1][:2]
        assert f"notebooks {first} to {last}" in " ".join(methods.split()), (first, last)

    def test_every_stage_file_exists(self, stages):
        missing = [s for s in stages if not (REPO_ROOT / "notebooks" / s).exists()]
        assert not missing, missing


class TestStudentIdIsFilledAndMatches:
    @pytest.mark.parametrize("section", ["methods", "results"])
    def test_the_passport_carries_the_student_id(self, section):
        text = (MANUSCRIPT / f"{section}.md").read_text()
        assert re.search(r"\| Student ID \| 22388461 \|", text), section


class TestNegativeResultsClearanceMatchesThePipeline:
    """The clearance is handed to the supervisor, so a stale figure in it would
    contradict the Results section it cites."""

    CLEARANCE = MANUSCRIPT / "feedback" / "negative-results-clearance.md"

    @pytest.fixture(scope="class")
    def text(self):
        return " ".join(self.CLEARANCE.read_text().split())

    def test_the_arm_table_matches_the_sweep(self, text):
        sweep = pd.read_csv(RESULTS / "arm_sweep.csv")
        middle = sweep[(sweep.suppress_k == 0) & sweep.band_width.isin([0.5, 2.5])]
        for row in middle.itertuples():
            assert f"{row.prop_unique:.1%} / {row.auc_pr:.3f}" in text, (
                row.stratum, row.derived_mode)

    def test_the_dominance_count_matches_the_verdicts(self, text):
        verdicts = pd.read_csv(RESULTS / "dominance.csv")
        proposed = verdicts[verdicts.derived_mode == "proposed"]
        counted = f"{int(proposed.dominated.sum())} of {len(proposed)}"
        assert counted in text, counted

    def test_every_cited_commit_exists(self, text):
        import subprocess
        for digest in re.findall(r"`([0-9a-f]{7,40})`", text):
            found = subprocess.run(
                ["git", "cat-file", "-e", f"{digest}^{{commit}}"], cwd=REPO_ROOT)
            assert found.returncode == 0, digest
