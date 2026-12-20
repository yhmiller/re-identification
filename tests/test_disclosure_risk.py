"""Disclosure risk metrics, on frames whose answers are countable by hand.

Every headline number in the thesis comes out of `risk_profile`, so these
tests use frames small enough that the expected uniqueness, class sizes and
adversary risks can be verified by counting rather than by rerunning the code
under test.
"""
import numpy as np
import pandas as pd
import pytest

import disclosure_risk as dr


@pytest.fixture
def two_classes():
    """Six records in two classes of three. Nothing unique."""
    return pd.DataFrame({"a": [1, 1, 1, 2, 2, 2], "b": [9, 9, 9, 8, 8, 8]})


@pytest.fixture
def all_unique():
    """Six records, every one alone in its class."""
    return pd.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [1, 2, 3, 4, 5, 6]})


class TestEquivalenceClassSizes:
    def test_should_give_every_record_its_class_size(self, two_classes):
        sizes = dr.equivalence_class_sizes(two_classes, ["a", "b"])
        assert list(sizes) == [3, 3, 3, 3, 3, 3]

    def test_should_give_size_one_when_every_record_is_unique(self, all_unique):
        sizes = dr.equivalence_class_sizes(all_unique, ["a", "b"])
        assert set(sizes) == {1}

    def test_should_treat_missing_values_as_a_class_of_their_own(self):
        frame = pd.DataFrame({"a": [1.0, np.nan, np.nan]})
        sizes = dr.equivalence_class_sizes(frame, ["a"])
        assert sorted(sizes) == [1, 2, 2]


class TestRiskProfile:
    def test_should_report_zero_unique_when_every_class_has_three_members(
        self, two_classes
    ):
        profile = dr.risk_profile(two_classes, ["a", "b"])
        assert profile.prop_unique == 0.0

    def test_should_report_all_unique_when_no_record_shares_a_class(self, all_unique):
        profile = dr.risk_profile(all_unique, ["a", "b"])
        assert profile.prop_unique == 1.0

    def test_should_count_equivalence_classes(self, two_classes):
        profile = dr.risk_profile(two_classes, ["a", "b"])
        assert profile.n_equivalence_classes == 2

    def test_prosecutor_risk_should_be_the_reciprocal_of_the_smallest_class(
        self, two_classes
    ):
        profile = dr.risk_profile(two_classes, ["a", "b"])
        assert profile.prosecutor_risk == pytest.approx(1 / 3)

    def test_marketer_risk_should_be_the_mean_reciprocal_class_size(self):
        # One class of 2 and one class of 1: mean of (0.5, 0.5, 1.0).
        frame = pd.DataFrame({"a": [1, 1, 2]})
        profile = dr.risk_profile(frame, ["a"])
        assert profile.marketer_risk == pytest.approx((0.5 + 0.5 + 1.0) / 3)

    def test_journalist_risk_should_equal_prosecutor_risk_at_full_sampling(
        self, two_classes
    ):
        """Sampling fraction is 1 for every corpus here, so the two coincide.
        This is stated in Methods 2.11 and is worth pinning down."""
        profile = dr.risk_profile(two_classes, ["a", "b"], sampling_fraction=1.0)
        assert profile.journalist_risk == pytest.approx(profile.prosecutor_risk)

    def test_should_report_the_smallest_class_size(self):
        frame = pd.DataFrame({"a": [1, 1, 1, 2]})
        profile = dr.risk_profile(frame, ["a"])
        assert profile.min_class_size == 1

    def test_should_not_exceed_one_for_any_proportion(self, all_unique):
        profile = dr.risk_profile(all_unique, ["a", "b"])
        assert 0.0 <= profile.prop_unique <= 1.0
        assert 0.0 <= profile.marketer_risk <= 1.0


class TestMoreAttributesNeverReduceRisk:
    """Uniqueness is monotone in the quasi-identifier set. A release cannot
    become safer by publishing an extra column."""

    def test_should_not_decrease_uniqueness_when_an_attribute_is_added(self):
        rng = np.random.default_rng(3)
        frame = pd.DataFrame(rng.integers(0, 4, size=(80, 5)),
                             columns=list("abcde"))
        smaller = dr.risk_profile(frame, ["a", "b"]).prop_unique
        larger = dr.risk_profile(frame, ["a", "b", "c"]).prop_unique
        assert larger >= smaller


class TestLDiversity:
    def test_should_report_one_when_a_class_is_homogeneous(self):
        frame = pd.DataFrame({"q": [1, 1], "s": ["x", "x"]})
        assert dr.l_diversity(frame, ["q"], "s") == 1

    def test_should_report_two_when_every_class_holds_both_values(self):
        frame = pd.DataFrame({"q": [1, 1], "s": ["x", "y"]})
        assert dr.l_diversity(frame, ["q"], "s") == 2

    def test_should_report_the_worst_class_not_the_average(self):
        frame = pd.DataFrame(
            {"q": [1, 1, 2, 2], "s": ["x", "y", "z", "z"]}
        )
        assert dr.l_diversity(frame, ["q"], "s") == 1


class TestTCloseness:
    def test_should_be_zero_when_every_class_matches_the_population(self):
        frame = pd.DataFrame({"q": [1, 1, 2, 2], "s": ["x", "y", "x", "y"]})
        assert dr.t_closeness(frame, ["q"], "s") == pytest.approx(0.0)

    def test_should_be_positive_when_a_class_distribution_differs(self):
        frame = pd.DataFrame({"q": [1, 1, 2, 2], "s": ["x", "x", "y", "y"]})
        assert dr.t_closeness(frame, ["q"], "s") > 0.0


class TestSoloIdentifyingPower:
    def test_should_rank_a_fully_distinguishing_attribute_highest(self):
        frame = pd.DataFrame({"unique": [1, 2, 3, 4], "flat": [1, 1, 1, 1]})
        out = dr.solo_identifying_power(frame, ["unique", "flat"])
        top = out.sort_values("prop_unique_alone", ascending=False).iloc[0]
        assert top["attribute"] == "unique"

    def test_should_give_zero_uniqueness_to_a_constant_attribute(self):
        frame = pd.DataFrame({"flat": [1, 1, 1, 1]})
        out = dr.solo_identifying_power(frame, ["flat"])
        assert out["prop_unique_alone"].iloc[0] == 0.0

    def test_should_return_one_row_per_candidate(self):
        frame = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        out = dr.solo_identifying_power(frame, ["a", "b", "c"])
        assert len(out) == 3


class TestSaturationCurve:
    def test_should_not_decrease_as_the_attribute_set_grows(self):
        rng = np.random.default_rng(11)
        frame = pd.DataFrame(rng.integers(0, 3, size=(60, 4)),
                             columns=list("abcd"))
        out = dr.saturation_curve(frame, list("abcd"), max_size=4)
        values = out.sort_values("n_attributes")["prop_unique"].tolist()
        assert values == sorted(values)

    def test_should_stop_at_the_requested_size(self):
        frame = pd.DataFrame({c: [1, 2, 3] for c in "abcd"})
        out = dr.saturation_curve(frame, list("abcd"), max_size=2)
        assert out["n_attributes"].max() <= 2


class TestGroupSizeEffect:
    def test_should_report_one_row_per_group(self):
        frame = pd.DataFrame(
            {"q": [1, 2, 3, 4, 5, 6], "g": ["a", "a", "a", "b", "b", "b"]}
        )
        out = dr.group_size_effect(frame, ["q"], ["g"])
        assert len(out) == 2

    def test_should_report_higher_uniqueness_in_the_smaller_group(self):
        frame = pd.DataFrame(
            {"q": [1, 2, 3, 4, 4, 4, 4], "g": ["a", "a", "a", "b", "b", "b", "b"]}
        )
        out = dr.group_size_effect(frame, ["q"], ["g"]).set_index("g")
        assert (out.loc["a", "prop_unique_within_group"]
                > out.loc["b", "prop_unique_within_group"])

    def test_should_exclude_groups_too_small_to_measure(self):
        """Groups of one are dropped: uniqueness there is 100% by definition and
        says nothing about the size-risk relationship. Undocumented in the
        function itself, so pinned here."""
        frame = pd.DataFrame({"q": [1, 2, 3, 9], "g": ["b", "b", "b", "a"]})
        out = dr.group_size_effect(frame, ["q"], ["g"])
        assert "a" not in out["g"].tolist()


class TestRiskProfileIsAggregate:
    def test_as_row_should_contain_no_record_level_structures(self, two_classes):
        row = dr.risk_profile(two_classes, ["a", "b"]).as_row(label="test")
        for key, value in row.items():
            assert not isinstance(value, (pd.Series, pd.DataFrame)), key

    def test_should_not_expose_any_row_index_from_the_source(self, all_unique):
        row = dr.risk_profile(all_unique, ["a", "b"]).as_row()
        assert "index" not in row
