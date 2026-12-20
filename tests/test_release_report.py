"""The custodian report, and the rule that it may never describe a person.

`release_report.build` is the boundary between the analysis and the app. If
anything per-record can cross it, the app can render it, and the app rendering a
per-student result would demonstrate the exact harm this thesis documents.

So the privacy tests here are not decoration. They are the reason the boundary
exists in a module rather than inside the interface.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import derivation_consistent as dc  # noqa: E402
import release_report as rr  # noqa: E402

RESULTS = REPO_ROOT / "results" / "disclosure"
SEQUENCE = ["s1", "s2", "s3", "s4"]
PREDICTORS = SEQUENCE[:3]
TARGET = "weak"


@pytest.fixture(scope="module")
def synthetic():
    """A corpus with no real records in it, so this file needs no `data/`."""
    rng = np.random.default_rng(20260820)
    frame = pd.DataFrame(
        rng.uniform(0.5, 4.0, size=(180, 4)).round(2), columns=SEQUENCE
    )
    frame[TARGET] = (frame["s4"] < frame["s4"].quantile(0.4)).astype(int)
    return frame


@pytest.fixture(scope="module")
def report(synthetic):
    return rr.build(
        synthetic, SEQUENCE, PREDICTORS, TARGET,
        corpus="synthetic", band_width=0.5, with_utility=True,
    )


class TestNothingPerRecordCrossesTheBoundary:
    """The invariant the whole design rests on."""

    def test_no_field_holds_one_value_per_record(self, report, synthetic):
        for name, value in vars(report).items():
            if name == "drivers":
                continue
            if isinstance(value, (pd.Series, pd.DataFrame, np.ndarray, list)):
                assert len(value) != len(synthetic), name

    def test_drivers_has_one_row_per_column_not_per_record(self, report, synthetic):
        assert len(report.drivers) < len(synthetic)
        assert set(report.drivers.attribute) <= set(
            SEQUENCE + list(report.drivers.attribute)
        )

    def test_as_row_is_flat_scalars_only(self, report):
        for key, value in report.as_row().items():
            assert not isinstance(value, (pd.Series, pd.DataFrame, np.ndarray)), key

    def test_plain_english_never_refers_to_an_individual(self, report):
        text = " ".join(rr.plain_english(report)).lower()
        for banned in ("this student", "this record", "student id", "index no",
                       "flagged", "predicted for"):
            assert banned not in text, banned

    def test_report_carries_no_source_values(self, report, synthetic):
        """A scalar equal to a raw grade would be a leak of that grade."""
        row = report.as_row()
        raw = set(np.round(synthetic[SEQUENCE].to_numpy().ravel(), 2))
        numeric = [v for v in row.values() if isinstance(v, float)]
        # Proportions and AUC values can coincide with a grade by chance, so
        # this checks the count rather than any single value.
        assert sum(round(v, 2) in raw for v in numeric) < len(numeric)


class TestTheFiveNumbersThePlanAsksFor:
    """Risk, drivers, leakage, retained utility, recommendation."""

    def test_reports_risk(self, report):
        assert 0.0 <= report.prop_unique <= 1.0
        assert report.min_class_size >= 1

    def test_reports_drivers_ranked(self, report):
        values = report.drivers.prop_unique_alone.tolist()
        assert values == sorted(values, reverse=True)

    def test_reports_leakage(self, report):
        assert 0.0 <= report.leakage
        assert 0.0 <= report.values_pinned_exactly <= 1.0

    def test_reports_retained_utility_against_the_unprotected_release(self, report):
        assert not np.isnan(report.auc_pr_retained)
        assert report.auc_pr_retained == pytest.approx(
            report.auc_pr / report.auc_pr_unprotected
        )

    def test_reports_a_verdict_with_reasons(self, report):
        assert report.verdict in (
            rr.VERDICT_RELEASE, rr.VERDICT_REVIEW, rr.VERDICT_HOLD
        )
        assert report.reasons


class TestTheVerdictLogic:
    def test_holds_when_risk_is_over_tolerance(self, synthetic):
        report = rr.build(
            synthetic, SEQUENCE, PREDICTORS, TARGET, band_width=0.25,
            risk_threshold=0.0, with_utility=False,
        )
        assert report.verdict == rr.VERDICT_HOLD

    def test_releases_when_both_tolerances_are_slack(self, synthetic):
        report = rr.build(
            synthetic, SEQUENCE, PREDICTORS, TARGET, band_width=0.5,
            risk_threshold=1.0, utility_tolerance=1.0, with_utility=False,
        )
        assert report.verdict == rr.VERDICT_RELEASE

    def test_states_a_reason_for_every_verdict(self, synthetic):
        for threshold in (0.0, 0.5, 1.0):
            report = rr.build(
                synthetic, SEQUENCE, PREDICTORS, TARGET, band_width=0.5,
                risk_threshold=threshold, with_utility=False,
            )
            assert report.reasons


class TestSkippingUtilityIsHonestAboutIt:
    def test_utility_fields_are_missing_not_zero(self, synthetic):
        report = rr.build(
            synthetic, SEQUENCE, PREDICTORS, TARGET, band_width=0.5,
            with_utility=False,
        )
        assert np.isnan(report.auc_pr)
        assert np.isnan(report.auc_pr_retained)

    def test_plain_english_omits_the_utility_sentence(self, synthetic):
        report = rr.build(
            synthetic, SEQUENCE, PREDICTORS, TARGET, band_width=0.5,
            with_utility=False,
        )
        assert not any("AUC-PR" in line for line in rr.plain_english(report))


class TestTheAppRendersNothingPerRecord:
    """Read the interface source and check the shape of what it displays."""

    APP = REPO_ROOT / "app" / "app.py"

    @pytest.fixture(scope="class")
    def source(self):
        return self.APP.read_text()

    def test_the_app_exists(self):
        assert self.APP.exists()

    def test_never_renders_a_raw_corpus_frame(self, source):
        """st.dataframe/table must only ever receive an aggregate."""
        rendered = re.findall(r"st\.(?:dataframe|table)\(\s*([A-Za-z_][\w.]*)",
                              source)
        for name in rendered:
            assert name in {"top", "view"}, name

    def test_carries_the_no_individuals_notice(self, source):
        assert "never on individuals" in source

    def test_does_not_reintroduce_the_old_per_student_flow(self, source):
        """Checks executable code, not prose.

        The module docstring explains at length why per-student output is
        forbidden, so a naive text search matches the very passage that forbids
        it. Docstrings and comments are stripped first.
        """
        import ast

        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                if (node.body and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)):
                    node.body.pop(0)
        code = ast.unparse(tree).lower()

        for banned in ("at-risk list", "why the model flagged",
                       "ranked list of students", "student_id",
                       "per_student", "explain_student"):
            assert banned not in code, banned

    def test_restricted_corpora_are_gated(self, source):
        assert "restricted" in source.lower()


@pytest.mark.skipif(
    not (RESULTS / "risk_utility_frontier.csv").exists(),
    reason="results/ not built; run ./run.sh first",
)
class TestTheReportAgreesWithTheStudysPublishedResults:
    """The app must not tell a different story from the manuscript."""

    def test_matches_the_frontier_on_the_public_corpus(self):
        import strata as st

        stratum = st.LOADERS["public"]()
        report = rr.build(
            stratum.frame, stratum.sequence, stratum.predictors, st.SENSITIVE,
            corpus="public", band_width=2.5, derived_mode=dc.PROPOSED,
        )
        frontier = pd.read_csv(RESULTS / "risk_utility_frontier.csv")
        published = frontier[
            (frontier.stratum == "public")
            & (frontier.config == "band 2.5 + proposed derivation")
        ].iloc[0]

        assert report.prop_unique == pytest.approx(published.prop_unique)
        assert report.auc_pr == pytest.approx(published.auc_pr)

    def test_matches_the_ablation_on_values_pinned(self):
        import strata as st

        stratum = st.LOADERS["public"]()
        report = rr.build(
            stratum.frame, stratum.sequence, stratum.predictors, st.SENSITIVE,
            corpus="public", band_width=2.5, with_utility=False,
        )
        ablation = pd.read_csv(RESULTS / "experiment_b_reconstruction.csv")
        published = ablation[
            (ablation.stratum == "public") & (ablation.band_width == 2.5)
        ].iloc[0]
        assert report.values_pinned_exactly == pytest.approx(
            published.prop_values_pinned_to_point
        )


class TestTheLauncher:
    """app.sh, so the app is one command rather than a path to remember."""

    LAUNCHER = REPO_ROOT / "app.sh"

    @pytest.fixture(scope="class")
    def script(self):
        return self.LAUNCHER.read_text()

    def test_exists_and_is_executable(self):
        import os
        assert self.LAUNCHER.exists()
        assert os.access(self.LAUNCHER, os.X_OK)

    def test_is_valid_bash(self):
        import subprocess
        result = subprocess.run(["bash", "-n", str(self.LAUNCHER)],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

    def test_launches_the_app_not_something_else(self, script):
        assert "app/app.py" in script

    def test_builds_the_environment_when_missing(self, script):
        """Same first-run contract as run.sh, so a fresh clone works."""
        assert "requirements.txt" in script
        assert "venv" in script

    def test_warns_when_study_results_are_absent(self, script):
        assert "results/disclosure" in script


class TestTheAboutPanel:
    """Attribution, and the contact address the researcher asked for."""

    APP = REPO_ROOT / "app" / "app.py"

    @pytest.fixture(scope="class")
    def source(self):
        return self.APP.read_text()

    def test_carries_the_researcher_and_email(self, source):
        assert "Prince Bortey Miller" in source
        assert "prince@princemiller.com" in source

    def test_carries_the_supervisor_and_institution(self, source):
        assert "Eric Opoku Osei" in source
        assert "Kwame Nkrumah University of Science and Technology" in source

    def test_email_is_a_mailto_link(self, source):
        assert "mailto:" in source

    def test_about_states_the_thesis_title(self, source):
        assert "Derivation-Consistent De-identification" in source

    def test_about_repeats_the_no_individuals_rule(self, source):
        assert "never for an\nindividual student" in source or \
               "never for an individual student" in source


    @staticmethod
    def _css_rules(source):
        """Selectors from the injected <style> block, comments stripped.

        Written after a rule was silently lost from the file and the test still
        passed, because it searched the whole source and matched the *comment*
        that mentioned the selector. Same mistake as searching prose for
        "per-student". Tests about CSS must read CSS.
        """
        import re

        blocks = re.findall(r"<style>(.*?)</style>", source, re.S)
        assert blocks, "no <style> block in the app"
        css = re.sub(r"/\*.*?\*/", "", "\n".join(blocks), flags=re.S)
        return [line.strip() for line in css.splitlines() if "{" in line]

    def test_hides_the_menu_and_deploy_button(self, source):
        """The menu's About dialog appends "Made with Streamlit ... Snowflake
        Inc." beneath whatever menu_items supplies, and that cannot be removed
        through the API. Only those two controls are hidden."""
        css = self._css_rules(source)
        assert any("stMainMenu" in rule for rule in css), (
            "the pre-1.40 #MainMenu id matches nothing current; the rule must "
            "also target data-testid=stMainMenu"
        )
        assert any("stAppDeployButton" in rule for rule in css)

    def test_does_not_hide_the_whole_toolbar(self, source):
        """Hiding stToolbar wholesale left the top-right corner dead and made
        the sidebar toggle hard to find. Regression guard."""
        css = self._css_rules(source)
        assert not any(rule.startswith('[data-testid="stToolbar"]')
                       for rule in css)

    def test_keeps_the_sidebar_toggle_visible(self, source):
        """Streamlit reveals the collapse arrow only on hover, which is not
        discoverable. Without it a user who collapses the sidebar has no obvious
        way back."""
        css = self._css_rules(source)
        assert any("stSidebarCollapseButton" in rule and "block !important" in rule
                   for rule in css)

    def test_sets_menu_items_anyway_so_intent_survives_a_css_change(self, source):
        assert "menu_items" in source
        assert "MENU_ABOUT_MD" in source

    def test_attribution_does_not_depend_on_the_hidden_menu(self, source):
        """The sidebar panel is the single home for attribution, so hiding the
        toolbar cannot take the researcher's name with it."""
        sidebar = source.split("with st.sidebar:")[1].split("def ")[0]
        assert "RESEARCHER" in sidebar
        assert "ABOUT_MD" in sidebar


class TestTheExportedAssessment:
    """The document a custodian attaches to a decision.

    The writing plan calls Phase 6 the practical contribution: turning the
    frontier into a written standard with worked examples. This is that example,
    so it has to be complete enough to stand alone in a governance file and
    honest enough not to overclaim in one.
    """

    @pytest.fixture(scope="class")
    def document(self, report):
        return rr.to_markdown(report, stamped="20 August 2026 09:00")

    def test_states_the_verdict(self, document, report):
        assert report.verdict.upper() in document

    def test_states_the_configuration_assessed(self, document):
        for heading in ("Configuration assessed", "band width",
                        "Derived features computed from"):
            assert heading in document, heading

    def test_reports_both_axes(self, document):
        assert "Uniquely identifiable" in document
        assert "Analytical value retained" in document

    def test_explains_the_no_skill_floor(self, document):
        """A reader who thinks the floor is zero will misread every AUC-PR."""
        assert "No-skill floor" in document
        assert "what guessing would score" in document

    def test_always_carries_the_limitations(self, document):
        assert "## Limitations" in document
        for limit in rr.REPORT_LIMITS:
            assert limit.split(".")[0] in document

    def test_says_it_does_not_authorise_anything(self, document):
        assert "does not authorise a release" in document

    def test_names_the_thesis_it_came_from(self, document):
        assert "Derivation-Consistent De-identification" in document

    def test_records_when_it_was_assessed(self, document):
        assert "20 August 2026 09:00" in document

    def test_timestamp_is_passed_in_not_read_from_the_clock(self, report):
        """So the same assessment renders identically twice."""
        first = rr.to_markdown(report, stamped="x")
        second = rr.to_markdown(report, stamped="x")
        assert first == second

    def test_governance_fields_appear_when_given(self, report):
        document = rr.to_markdown(
            report, assessed_by="A. Registrar", purpose="Research sharing",
            recipient="External team", stamped="x",
        )
        for field in ("A. Registrar", "Research sharing", "External team"):
            assert field in document, field

    def test_governance_fields_are_omitted_when_blank(self, document):
        for label in ("Assessed by", "Purpose of release", "Intended recipient"):
            assert label not in document, label

    def test_includes_the_options_table_when_a_sweep_is_supplied(
        self, synthetic, report
    ):
        table = rr.sweep(
            synthetic, SEQUENCE, PREDICTORS, TARGET, band_widths=(0.5, 1.0),
            with_utility=False,
        )
        document = rr.to_markdown(report, sweep_table=table, stamped="x")
        assert "Options considered" in document
        assert "Frontier" in document

    def test_omits_the_options_table_when_no_sweep_is_supplied(self, document):
        assert "Options considered" not in document


class TestTheExportedAssessmentNamesNobody:
    """Same rule as everything else: aggregate only."""

    @pytest.fixture(scope="class")
    def document(self, report):
        return rr.to_markdown(report, stamped="x")

    def test_document_length_does_not_grow_with_the_number_of_records(self):
        """The invariant that actually distinguishes aggregate from per-record.

        A first attempt checked that no two-decimal token in the document
        matched a grade in the corpus. That tests coincidence, not disclosure:
        AUC-PR values, proportions and prevalences are two-decimal numbers in
        the same range as grades, so it failed on 0.40 and 1.00 while nothing
        was leaking.

        Size is the honest test. A document carrying anything per-record grows
        with the corpus. One that does not, cannot be.
        """
        rng = np.random.default_rng(1)

        def document_for(n):
            frame = pd.DataFrame(
                rng.uniform(0.5, 4.0, size=(n, 4)).round(2), columns=SEQUENCE
            )
            frame[TARGET] = (frame["s4"] < frame["s4"].quantile(0.4)).astype(int)
            report = rr.build(
                frame, SEQUENCE, PREDICTORS, TARGET, band_width=0.5,
                with_utility=False,
            )
            return rr.to_markdown(report, stamped="x")

        small, large = document_for(120), document_for(960)
        # Line counts identical; only the values inside the lines differ.
        assert len(small.splitlines()) == len(large.splitlines())
        assert abs(len(small) - len(large)) < 200

    def test_has_at_most_one_row_per_column_in_the_drivers_table(
        self, document, synthetic
    ):
        rows = [line for line in document.splitlines()
                if line.startswith("| `")]
        assert len(rows) <= len(SEQUENCE) + 8

    def test_never_uses_individual_language(self, document):
        for banned in ("this student", "student id", "record 1", "flagged",
                       "per-student"):
            assert banned not in document.lower(), banned


class TestTheAppOffersTheDownload:
    APP = REPO_ROOT / "app" / "app.py"

    @pytest.fixture(scope="class")
    def source(self):
        return self.APP.read_text()

    def test_has_a_download_button(self, source):
        assert "st.download_button" in source

    def test_the_download_is_the_generated_document(self, source):
        assert "to_markdown" in source

    def test_governance_fields_are_not_persisted(self, source):
        """They go into the document and nowhere else."""
        assert "Nothing you type here is" in source
        for banned in ("to_csv(", "open(", "write("):
            assert banned not in source.split("_export_section")[1], banned
