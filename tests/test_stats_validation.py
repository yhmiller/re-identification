"""The multiplicity correction that Methods M16 declares.

M16 and the Table 12 caption said Holm correction was applied within each corpus
and outcome. No code applied it, which no test noticed because nothing in the
suite asked for it. These tests pin the procedure itself, and the manuscript
tests pin that the reported column comes from it.
"""
import numpy as np
import pytest

import stats_validation as sv


class TestHolmAdjust:
    def test_the_smallest_p_is_multiplied_by_the_family_size(self):
        assert sv.holm_adjust([0.01, 0.04, 0.03])[0] == pytest.approx(0.03)

    def test_a_later_p_is_held_at_or_above_an_earlier_adjusted_one(self):
        adjusted = sv.holm_adjust([0.01, 0.04, 0.03])
        assert adjusted[2] == pytest.approx(0.06)

    def test_the_largest_p_is_multiplied_by_one_and_then_held_monotone(self):
        adjusted = sv.holm_adjust([0.01, 0.04, 0.03])
        assert adjusted[1] == pytest.approx(0.06)

    def test_the_result_follows_the_input_order(self):
        assert list(sv.holm_adjust([0.04, 0.01])) == pytest.approx([0.04, 0.02])

    def test_a_single_test_is_unchanged(self):
        assert sv.holm_adjust([0.037])[0] == pytest.approx(0.037)

    def test_an_adjusted_p_is_capped_at_one(self):
        assert sv.holm_adjust([0.6, 0.7]).max() == 1.0

    def test_no_adjusted_p_falls_below_its_raw_value(self):
        raw = np.array([0.2, 0.001, 0.045, 0.5, 0.03])
        assert (sv.holm_adjust(raw) >= raw).all()

    def test_equal_p_values_receive_equal_adjusted_values(self):
        adjusted = sv.holm_adjust([0.02, 0.02, 0.9])
        assert adjusted[0] == adjusted[1]
