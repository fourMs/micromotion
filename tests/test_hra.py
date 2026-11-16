"""Heart-rate asymmetry: the Guzik and Porta indices on series whose answer is known."""

import numpy as np
import pytest

import micromotion as mm


def test_reversal_mirrors_both_indices():
    rr = 800 + np.cumsum(np.random.default_rng(1).standard_normal(500))
    assert mm.guzik_index(rr) + mm.guzik_index(rr[::-1]) == pytest.approx(100)
    assert mm.porta_index(rr) + mm.porta_index(rr[::-1]) == pytest.approx(100)


def test_symmetric_series_gives_fifty():
    rr = np.r_[np.tile([800.0, 820.0], 100), 800.0]     # 200 differences, half each way
    assert mm.guzik_index(rr) == pytest.approx(50)
    assert mm.porta_index(rr) == pytest.approx(50)


def test_slow_lengthening_fast_shortening():
    # the interval grows by 5 ms for nine beats, then drops 45 ms in one: many small
    # lengthenings, few large shortenings
    rr = np.tile(800 + 5 * np.arange(10.0), 30)
    # 270 lengthenings of 5 ms and 29 shortenings of 45 ms
    assert mm.porta_index(rr) == pytest.approx(100 * 29 / 299)
    assert mm.guzik_index(rr) == pytest.approx(100 * 270 * 25 / (270 * 25 + 29 * 45 ** 2))


def test_known_value():
    rr = [800.0, 810.0, 790.0, 800.0]          # +10, -20, +10
    assert mm.guzik_index(rr) == pytest.approx(100 * 200 / 600)
    assert mm.porta_index(rr) == pytest.approx(100 / 3)


def test_constant_series_is_nan():
    assert np.isnan(mm.guzik_index([800.0] * 10))
    assert np.isnan(mm.porta_index([800.0] * 10))


@pytest.mark.parametrize("bad", [[800.0, 810.0], [800.0, np.nan, 810.0, 790.0]])
def test_refuses_short_or_gapped_series(bad):
    with pytest.raises(ValueError):
        mm.guzik_index(bad)
