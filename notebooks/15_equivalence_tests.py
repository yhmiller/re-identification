"""Stage 15. Equivalence tests on the paired utility differences.

Six of the nine configurations returned a dependence-corrected 95% interval
that includes zero, which is all six Ghanaian ones. Stage 8 reports that as a non-significant
difference, which is not a finding: it is consistent both with arms that
perform the same and with a difference this design could not detect. The
marking template requires the two to be separated, and requires a verdict in
words rather than a p value.

Separating them needs a bound that states how large a difference in AUC-PR
would still count as practically the same. No such bound has been declared
for this study, and one cannot be read off the data, so this stage does not
assert one. It reports two things instead.

    bound_required  The smallest bound at which each configuration would
                    read as equivalent. It needs no judgement and it lets a
                    reader who sets their own bound read off the verdict.

    CANDIDATE_BOUNDS
                    A transparent grid, so the table can be read now. These
                    are round values on the AUC-PR scale, not a smallest
                    effect the study claims. The supervisor chooses the
                    bound that goes in the manuscript.

Reads the fold differences stage 8 wrote rather than refitting, so the
numbers here cannot drift from the confirmatory ones.

Run:
    ml_env/bin/python notebooks/15_equivalence_tests.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import stats_validation as sv  # noqa: E402

RESULTS = ROOT / "results" / "disclosure"

CANDIDATE_BOUNDS = (0.02, 0.05, 0.10)

FOLD_FILES = {"proposed": "confirmatory_fold_differences.csv",
              "selective": "posthoc_selective_fold_differences.csv"}

COLUMNS = ["treatment", "stratum", "band_width", "n_folds", "mean_difference",
           "bound", "corrected_se", "ci_low", "ci_high", "p_lower", "p_upper",
           "tost_p", "verdict", "bound_required"]


def rows_for(treatment, frame):
    """One row per configuration and candidate bound."""
    for (stratum, band_width), group in frame.groupby(["stratum", "band_width"]):
        differences = group.sort_values("fold")["difference"].to_numpy()
        required = sv.equivalence_bound_required(differences)
        for bound in CANDIDATE_BOUNDS:
            result = sv.equivalence_test(differences, bound)
            result.update(treatment=treatment, stratum=stratum,
                          band_width=band_width, bound_required=required)
            yield {key: result[key] for key in COLUMNS}


def markdown_table(frame):
    """The manuscript table: one line per configuration, verdicts across bounds."""
    lines = [
        "**Table 22.** Equivalence tests on the paired utility differences.",
        "",
        "| Arm | Corpus | Band | Difference | 90% interval | "
        + " | ".join(f"Verdict at {b:.2f}" for b in CANDIDATE_BOUNDS)
        + " | Bound required |",
        "|---|---|---|---|---|" + "---|" * (len(CANDIDATE_BOUNDS) + 1),
    ]
    keys = ["treatment", "stratum", "band_width"]
    for (treatment, stratum, band_width), group in frame.groupby(keys, sort=False):
        first = group.iloc[0]
        verdicts = [group[group.bound == b]["verdict"].iloc[0] for b in CANDIDATE_BOUNDS]
        lines.append(
            f"| {treatment} | {stratum.replace('_', ' ')} | {band_width:.2f} "
            f"| {first.mean_difference:+.3f} "
            f"| [{first.ci_low:+.3f}, {first.ci_high:+.3f}] | "
            + " | ".join(verdicts)
            + f" | {first.bound_required:.3f} |"
        )
    lines += [
        "",
        "*Note.* Differences are the treatment arm minus the baseline arm in AUC-PR,",
        "averaged over 25 folds, and use the dependence-corrected standard error of",
        "Methods M16. The interval is 90%, because that is the interval matching two",
        "one-sided tests at 5%. It is narrower than the 95% intervals Results",
        "reports, so an interval here that excludes zero is not a new claim of",
        "significance. The candidate bounds are a grid for reading the table, not a",
        "smallest effect this study declares. The bound required is the smallest",
        "value at which each configuration would read as equivalent.",
    ]
    return "\n".join(lines) + "\n"


def main():
    frames = []
    for treatment, filename in FOLD_FILES.items():
        folds = pd.read_csv(RESULTS / filename)
        frames.append(pd.DataFrame(rows_for(treatment, folds), columns=COLUMNS))
    frame = pd.concat(frames, ignore_index=True)

    frame.to_csv(RESULTS / "equivalence_tests.csv", index=False)
    (RESULTS / "table_22_equivalence.md").write_text(markdown_table(frame))

    counts = frame.groupby(["bound", "verdict"]).size()
    print(f"equivalence_tests.csv: {len(frame)} rows\n")
    print(counts.to_string())


if __name__ == "__main__":
    main()
