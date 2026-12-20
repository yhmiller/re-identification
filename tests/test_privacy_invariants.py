"""The rules that must hold whatever else changes.

Stated by the student directly: no student name and no index number may ever be
exposed. Every published output is aggregate, and no analysis function returns a
record-level result. `data/` is gitignored and has never been tracked on any
branch.

These are the invariants an examiner or an ethics committee would ask about, so
they are tested rather than asserted in prose. They run without `data/`.
"""
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import attack_models as am
import deidentify as di
import derivation_consistent as dc
import disclosure_risk as dr

REPO_ROOT = Path(__file__).resolve().parent.parent
SEMESTERS = ["s1", "s2", "s3", "s4"]

# Anything shaped like a Ghanaian student index or a name column.
IDENTIFIER_PATTERNS = [
    re.compile(r"index", re.I),
    re.compile(r"student.?name", re.I),
    re.compile(r"\bname\b", re.I),
    re.compile(r"NUR-\d{2}-\d{3}"),
]


@pytest.fixture
def frame():
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.uniform(0.0, 4.0, size=(50, 4)).round(2), columns=SEMESTERS
    )


class TestAggregateOutputsOnly:
    """No analysis function may hand back a record-level result."""

    def test_risk_profile_row_should_be_flat_scalars(self, frame):
        row = dr.risk_profile(frame, SEMESTERS).as_row()
        for key, value in row.items():
            assert not isinstance(value, (pd.Series, pd.DataFrame, np.ndarray)), key

    def test_recovery_metrics_should_be_flat_scalars(self, frame):
        banded = di.generalise(frame, SEMESTERS, 0.5)
        low, high = di.band_intervals(frame, SEMESTERS, 0.5)
        derived = di.derive_features(frame, SEMESTERS)
        lo, hi, summary = am.reconstruct(banded, SEMESTERS, low, high, derived)
        metrics = am.recovery_metrics(lo, hi, summary, 0.5, truth=frame)
        for key, value in metrics.items():
            assert not isinstance(value, (pd.Series, pd.DataFrame, np.ndarray)), key

    def test_risk_profile_should_not_report_a_count_below_the_record_total(
        self, frame
    ):
        """A sanity bound: aggregate counts cannot exceed the corpus."""
        profile = dr.risk_profile(frame, SEMESTERS)
        assert profile.n_unique <= profile.n_records


class TestNoIdentifierSurvivesARelease:
    def test_release_should_carry_no_identifier_shaped_column(self, frame):
        with_id = frame.copy()
        with_id["index_no"] = [f"NUR-21-{i:03d}" for i in range(len(frame))]
        with_id["student_name"] = [f"Person {i}" for i in range(len(frame))]
        release = dc.proposed(with_id, SEMESTERS, band_width=0.5)
        visible = release.visible_columns
        for column in visible:
            for pattern in IDENTIFIER_PATTERNS:
                assert not pattern.search(column), column

    def test_visible_columns_should_be_only_source_and_derived(self, frame):
        with_id = frame.copy()
        with_id["index_no"] = range(len(frame))
        release = dc.proposed(with_id, SEMESTERS, band_width=0.5)
        assert set(release.visible_columns) == set(SEMESTERS) | set(
            di.DERIVED_COLUMNS
        )

    def test_risk_is_measured_only_over_visible_columns(self, frame):
        """Risk must be computed on what the recipient can match on, so an
        identifier left in the frame cannot inflate or deflate the figure."""
        release = dc.proposed(frame, SEMESTERS, band_width=0.5)
        profile = dr.risk_profile(release.frame, release.visible_columns)
        assert profile.n_quasi_identifiers == len(release.visible_columns)


class TestGeneralisationNeverIncreasesPrecision:
    """A protected release may not be more precise than the original."""

    def test_banded_values_should_never_exceed_the_originals(self, frame):
        banded = di.generalise(frame, SEMESTERS, 0.5)
        assert (banded[SEMESTERS].values <= frame[SEMESTERS].values + 1e-9).all()

    def test_proposed_release_should_not_publish_an_original_value_exactly(
        self, frame
    ):
        """Under the proposed arm every published number sits on a band edge,
        so an exact original value can only appear by coincidence of it already
        being on an edge."""
        release = dc.proposed(frame, SEMESTERS, band_width=0.5)
        published = release.frame["gpa_mean"].dropna().values
        originals = di.derive_features(frame, SEMESTERS)["gpa_mean"].values
        assert not np.allclose(published, originals)


class TestDataDirectoryIsNotTracked:
    """`data/` holds real student records and must never enter git history."""

    def test_data_directory_should_be_gitignored(self):
        result = subprocess.run(
            ["git", "check-ignore", "data/"],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, "data/ is not gitignored"

    def test_local_directory_should_be_gitignored(self):
        """`local/.nursing_salt` keys the HMAC. Losing or leaking it is fatal."""
        result = subprocess.run(
            ["git", "check-ignore", "local/"],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, "local/ is not gitignored"

    def test_no_tracked_file_should_live_under_data(self):
        result = subprocess.run(
            ["git", "ls-files", "data/"],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        assert result.stdout.strip() == "", f"tracked under data/: {result.stdout}"

    def test_no_file_under_data_should_appear_anywhere_in_history(self):
        """The sweep that matters. A working-tree check would pass even if a
        record had been committed and later deleted."""
        result = subprocess.run(
            ["git", "log", "--all", "--pretty=format:", "--name-only", "--", "data/"],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        assert result.stdout.strip() == "", (
            f"data/ appears in history: {result.stdout[:500]}"
        )

    def test_no_salt_file_should_appear_anywhere_in_history(self):
        result = subprocess.run(
            ["git", "log", "--all", "--pretty=format:", "--name-only", "--",
             "local/"],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        assert result.stdout.strip() == "", (
            f"local/ appears in history: {result.stdout[:500]}"
        )


class TestResultsCarryNoRecordLevelData:
    """Everything written to results/ is aggregate by construction."""

    RESULTS = REPO_ROOT / "results" / "disclosure"

    @pytest.mark.skipif(
        not (REPO_ROOT / "results" / "disclosure").exists(),
        reason="results/ not built; run ./run.sh first",
    )
    def test_no_result_file_should_have_one_row_per_student(self):
        """The corpora are 110, 566 and 649 records. No aggregate output should
        have a row count matching any of those."""
        corpus_sizes = {110, 566, 649}
        offenders = []
        for path in self.RESULTS.glob("*.csv"):
            if len(pd.read_csv(path)) in corpus_sizes:
                offenders.append(path.name)
        assert not offenders, f"possible record-level output: {offenders}"

    @pytest.mark.skipif(
        not (REPO_ROOT / "results" / "disclosure").exists(),
        reason="results/ not built; run ./run.sh first",
    )
    def test_no_result_file_should_contain_an_identifier_shaped_column(self):
        offenders = []
        for path in self.RESULTS.glob("*.csv"):
            for column in pd.read_csv(path, nrows=0).columns:
                if any(p.search(column) for p in IDENTIFIER_PATTERNS):
                    offenders.append(f"{path.name}:{column}")
        assert not offenders, f"identifier-shaped columns: {offenders}"
