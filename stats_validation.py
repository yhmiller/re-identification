"""Effect sizes and the two confirmatory comparisons.

Risk and utility are compared differently because their units of independence
differ, which `subsample_difference` and `paired_fold_difference` document.
"""

import numpy as np
from scipy import stats as _stats


def holm_adjust(p_values):
    """Holm step-down adjusted p values (Holm, 1979), in the input order.

    The smallest p is multiplied by the family size, the next by one fewer, and
    so on, with each adjusted value held at or above the one before it and
    capped at one. Controls the family-wise error rate without assuming the
    tests are independent, which matters because the three band widths of one
    corpus are scored on the same records.
    """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def cohens_d_label(d):
    """Conventional magnitude bands for Cohen's d (Cohen, 1988)."""
    ad = abs(d)
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    return "large"


def cohens_d_paired(a_vals, b_vals):
    """
    Cohen's d for paired samples (d_z = mean difference / SD of the
    differences). Returns 0.0 when the differences have zero variance
    (identical paired samples).
    """
    diff = np.asarray(b_vals) - np.asarray(a_vals)
    sd_diff = diff.std(ddof=1)
    return float(diff.mean() / sd_diff) if sd_diff > 0 else 0.0


# The two confirmatory comparisons differ in construction because their units of
# independence differ: risk is a property of a set, so records are resampled;
# utility comes from cross-validation, so folds are paired and their dependence
# is corrected rather than resampled away.
#
# Neither effect size is standardised. Dividing by a variance that repeated
# cross-validation renders ambiguous would import the dependence problem into
# the effect size, so the raw difference in each metric's own units is used.


BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260819


def subsample_difference(measure_a, measure_b, n_records, fraction=0.8,
                         n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Difference between two release measures, with a percentile interval.

    Subsampling without replacement, not the ordinary bootstrap.

    The ordinary bootstrap is wrong for uniqueness. Resampling with replacement
    duplicates records, and a duplicated record is no longer unique, so measured
    uniqueness falls. The fall is not symmetric between arms: an arm at 87%
    uniqueness has far more to lose than one at 13%, so the difference between
    them shrinks toward zero and the interval excludes the observed value. That
    was checked empirically before this function was written, and the observed
    difference of -0.7456 fell outside a bootstrap interval of [-0.31, -0.24].

    Subsampling without replacement creates no duplicates. Both arms are
    evaluated on the same subsample, so the comparison stays paired at record
    level.

    The cost is that uniqueness depends on set size, so the interval describes
    variability of the difference at `fraction` of the corpus rather than at
    full size. That is stated wherever the interval is reported. The observed
    difference is computed at the same fraction, averaged over the subsamples,
    so the point estimate and the interval describe the same quantity.
    """
    rng = np.random.default_rng(seed)
    m = max(2, int(round(fraction * n_records)))

    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.choice(n_records, size=m, replace=False)
        diffs[i] = measure_a(idx) - measure_b(idx)

    low, high = np.percentile(diffs, [2.5, 97.5])
    full = measure_a(np.arange(n_records)) - measure_b(np.arange(n_records))
    return {
        "difference_full_corpus": float(full),
        "difference_at_fraction": float(diffs.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "sd": float(diffs.std(ddof=1)),
        "subsample_fraction": fraction,
        "n_subsampled": m,
        "n_resamples": n_resamples,
        "excludes_zero": bool(low > 0 or high < 0),
    }


def paired_fold_difference(scores_a, scores_b, n_splits=5):
    """Paired difference across cross-validation folds, reported two ways.

    Both arms are scored on identical splits, so the folds pair naturally.

    The naive interval treats the fold scores as independent. They are not:
    training sets overlap heavily under repeated k-fold, so the naive variance
    understates uncertainty and the test is anti-conservative.

    The corrected interval inflates the variance by (1/J + n_test/n_train),
    following the standard treatment of resampling-induced dependence. For five
    folds repeated five times this multiplies the standard error by roughly 2.7.

    Both are returned. If the conclusion survives the correction, reporting the
    pair is stronger evidence than reporting either alone. The correction's fit
    to this design should be confirmed with a statistical adviser rather than
    assumed.

    Two secondary statistics are also returned, because the examiner rubric asks
    for them by name and omitting them invites an avoidable comment.

    `wilcoxon_p` is the two-sided Wilcoxon signed-rank test, the rubric's default
    for paired cross-validation folds. It makes no normality assumption but it
    also makes no allowance for the dependence between folds, so it sits
    alongside the corrected t rather than replacing it. At 25 folds its smallest
    attainable two-sided p is far below 0.05, which is why five folds alone would
    not have supported the comparison.

    `cohens_d` is d_z, the mean difference over the standard deviation of the
    differences. It is reported because the rubric asks for an effect size beside
    every p value. It is not the primary effect size here: it divides by a
    variance that repeated cross-validation makes ambiguous, which is the same
    dependence the correction above exists to handle, so it inherits the problem
    rather than solving it. The raw difference in AUC-PR remains primary because
    the metric is bounded and its units mean something.
    """
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired comparison needs the same number of folds in each arm")

    d = a - b
    J = len(d)
    mean_d = float(d.mean())
    var_d = float(d.var(ddof=1))

    test_fraction = 1.0 / n_splits
    correction = 1.0 / J + test_fraction / (1.0 - test_fraction)

    out = {
        "n_folds": J,
        "mean_difference": mean_d,
        "sd_of_differences": float(np.sqrt(var_d)),
    }

    for label, factor in (("naive", 1.0 / J), ("corrected", correction)):
        se = float(np.sqrt(factor * var_d))
        t = mean_d / se if se > 0 else np.nan
        p = float(2 * _stats.t.sf(abs(t), df=J - 1)) if se > 0 else np.nan
        half = _stats.t.ppf(0.975, df=J - 1) * se
        out[f"{label}_se"] = se
        out[f"{label}_t"] = float(t)
        out[f"{label}_p"] = p
        out[f"{label}_ci_low"] = mean_d - half
        out[f"{label}_ci_high"] = mean_d + half

    out["se_inflation"] = (
        out["corrected_se"] / out["naive_se"] if out["naive_se"] else np.nan
    )

    # Secondary statistics, reported because the rubric names them. Wilcoxon
    # is undefined when every paired difference is zero, which cannot happen
    # here but is guarded so the pipeline cannot fail on a degenerate corpus.
    if np.allclose(d, 0.0):
        out["wilcoxon_statistic"] = np.nan
        out["wilcoxon_p"] = np.nan
    else:
        statistic, p_value = _stats.wilcoxon(a, b, zero_method="wilcox",
                                             alternative="two-sided")
        out["wilcoxon_statistic"] = float(statistic)
        out["wilcoxon_p"] = float(p_value)

    out["cohens_d"] = cohens_d_paired(b, a)
    out["cohens_d_magnitude"] = cohens_d_label(out["cohens_d"])
    return out


EQUIVALENCE_ALPHA = 0.05


def equivalence_test(differences, bound, n_splits=5):
    """Two one-sided tests for equivalence on paired cross-validation folds.

    A non-significant difference is not evidence of no difference. It is
    consistent with no difference and with a difference the design could not
    detect. Separating the two needs a bound, `bound`, that says how large a
    difference would still count as practically the same. The bound is a
    judgement about the application and never a property of the data.

    The interval is 90%, which is the interval that matches two one-sided
    tests at 5% each. It is built on the dependence-corrected standard error
    of `paired_fold_difference`, because the same overlapping training sets
    understate the variance here for the same reason.

    The verdict reads off that interval.

        equivalent      The whole interval lies inside the bound. Any
                        difference compatible with the data is too small
                        to matter.
        not equivalent  The whole interval lies outside the bound on one
                        side. A difference that matters is established.
        inconclusive    The interval crosses a bound. The design cannot
                        separate the two, which is a statement about power,
                        not about the arms.

    `tost_p` is the larger of the two one-sided p values, so it is below 5%
    exactly when the verdict is equivalent.
    """
    if bound <= 0:
        raise ValueError("an equivalence bound must be positive")

    d = np.asarray(differences, dtype=float)
    J = len(d)
    if J < 2:
        raise ValueError("equivalence testing needs at least two folds")

    mean_d = float(d.mean())
    test_fraction = 1.0 / n_splits
    correction = 1.0 / J + test_fraction / (1.0 - test_fraction)
    se = float(np.sqrt(correction * d.var(ddof=1)))
    df = J - 1

    half = _stats.t.ppf(1 - EQUIVALENCE_ALPHA, df=df) * se
    ci_low, ci_high = mean_d - half, mean_d + half

    p_lower = float(_stats.t.sf((mean_d + bound) / se, df=df))
    p_upper = float(_stats.t.cdf((mean_d - bound) / se, df=df))

    if ci_low > -bound and ci_high < bound:
        verdict = "equivalent"
    elif ci_low > bound or ci_high < -bound:
        verdict = "not equivalent"
    else:
        verdict = "inconclusive"

    return {
        "n_folds": J,
        "mean_difference": mean_d,
        "bound": float(bound),
        "corrected_se": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "tost_p": max(p_lower, p_upper),
        "verdict": verdict,
    }


def equivalence_bound_required(differences, n_splits=5):
    """The smallest bound at which these differences would read as equivalent.

    Reported beside every verdict so that a reader who rejects the chosen
    bound can still use the result. It is a rearrangement of the interval,
    not a second analysis, and it is never a bound the study proposes.
    """
    d = np.asarray(differences, dtype=float)
    J = len(d)
    test_fraction = 1.0 / n_splits
    correction = 1.0 / J + test_fraction / (1.0 - test_fraction)
    se = float(np.sqrt(correction * d.var(ddof=1)))
    half = _stats.t.ppf(1 - EQUIVALENCE_ALPHA, df=J - 1) * se
    return abs(float(d.mean())) + half
