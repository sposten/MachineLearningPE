"""python -m pytest code/tests"""
import pathlib, sys
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pumps"), str(ROOT / "listings")]
from pumpdata import make_pumps
from pumplib import CREW, NUM, P_STAR, cost, top_per_month


def test_data_is_reproducible_and_shaped():
    a, p = make_pumps()
    b, _ = make_pumps()
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 240 * 48 == len(p)
    assert ((p > 0) & (p < 1)).all()
    assert abs(a.fails_next_30d.mean() - p.mean()) < 0.01


def test_trailing_hours_never_see_the_future():
    long, _ = make_pumps(months=48)
    short, _ = make_pumps(months=30)          # same seed, history cut off earlier
    n = len(short)
    for col in ("service_hours_trailing90", "service_hours_qtr_live"):
        assert np.allclose(long[col][:n], short[col])
    short, _ = make_pumps(months=28)          # cut off in the first month of a quarter
    assert not np.allclose(long["service_hours_qtr"][:len(short)], short["service_hours_qtr"])


def test_leaky_column_is_not_a_model_feature():
    assert "service_hours_qtr" not in NUM


def test_cost_by_hand():
    y = [1, 1, 0, 0]
    assert cost(y, [0, 0, 0, 0]) == 28000
    assert np.isclose(cost(y, [1, 0, 1, 0]), 2 * 900 + 0.8 * 3000 + 0.2 * 14000 + 14000)


def test_threshold_is_the_break_even_point():
    visit = 900 + P_STAR * (0.8 * 3000 + 0.2 * 14000)
    assert np.isclose(visit, P_STAR * 14000)


def test_top_per_month():
    df, p = make_pumps(months=3)
    pick = top_per_month(df.month, p)
    assert pick.groupby(df.month).sum().eq(CREW).all() if hasattr(pick, "groupby") else pick.sum() == 3 * CREW
    m = (df.month == df.month.min()).to_numpy()
    assert p[m & pick].min() >= p[m & ~pick].max()
