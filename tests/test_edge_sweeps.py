"""Family S (liquidity sweeps / ICT): exact entries, stops and targets on hand-built days; no rule peeks
at later bars or later days; every rule trades on ordinary data."""
import copy
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from edge_synth import make_bars                                             # noqa: E402
from test_edge import _cols, _rewrite_after                                  # noqa: E402

from bot.edge.grid import build_grid                                          # noqa: E402
from bot.edge.rules_etf import Ctx                                            # noqa: E402
from bot.edge.rules_sweep import S_RULES, s_fvg, s_or_fail, s_pdhl_sweep     # noqa: E402
from bot.edge.sim import LIMIT_THROUGH, STOP_SLIP                            # noqa: E402


@pytest.fixture(scope="module")
def year_grid():
    return build_grid("SPY", make_bars(seed=5, start=date(2019, 1, 2), end=date(2020, 3, 31), steps_per_min=6), 5)


def _set_day(g, d, path, spread=0.0002):
    """Day d becomes a flat-ish path: bar j opens at path[j-1] (path[0] for j=0) and closes at path[j]."""
    g = copy.deepcopy(g)
    for j in range(g.S):
        c = path[min(j, len(path) - 1)]
        o = path[max(0, min(j - 1, len(path) - 1))] if j else path[0]
        g.o[d, j], g.c[d, j] = o, c
        g.h[d, j], g.l[d, j] = max(o, c) * (1 + spread), min(o, c) * (1 - spread)
    g.__post_init__()
    return g


def _day(g):
    okd = np.where(g.ok)[0]
    return okd[okd > 30][0]


def test_s1_sweep_of_yesterdays_high_reverses(year_grid):
    g = year_grid
    d = _day(g)
    x0 = Ctx(g)
    H, L = x0.pdh[d], x0.pdl[d]
    mid = (H + L) / 2
    path = [mid] * 6 + [mid + (H - mid) * 0.9] * 2
    g2 = _set_day(g, d, path)
    g2.h[d, 8], g2.c[d, 8], g2.o[d, 8] = H * 1.002, H * 0.999, path[-1]     # pokes above, closes back in
    g2.l[d, 8] = min(g2.o[d, 8], g2.c[d, 8]) * 0.9999
    for j in range(9, g2.S):                                                # then slides down
        g2.o[d, j] = g2.c[d, j - 1]
        g2.c[d, j] = g2.o[d, j] * 0.999
        g2.h[d, j], g2.l[d, j] = g2.o[d, j] * 1.0001, g2.c[d, j] * 0.9999
    g2.__post_init__()
    x = Ctx(g2)
    b = s_pdhl_sweep(g2, x, 2.0)
    i = b.d.index(d)
    assert b.side[i] == -1 and b.t[i] == 9 and b.entry[i] == g2.o[d, 9]
    risk = H * 1.002 - g2.o[d, 9]
    assert b.exit[i] == pytest.approx(g2.o[d, 9] - 2 * risk)               # hit the 2R target
    b04 = s_pdhl_sweep(g2, x, 0.4)
    assert b04.exit[b04.d.index(d)] == pytest.approx(g2.o[d, 9] - 0.4 * risk)


def test_s3_failed_opening_range_break(year_grid):
    g = year_grid
    d = _day(g)
    path = [100.0, 100.2, 99.9] + [100.0] * 3
    g2 = _set_day(g, d, path, spread=0.0)
    hi = g2.h[d, :3].max()
    g2.o[d, 6], g2.h[d, 6], g2.l[d, 6], g2.c[d, 6] = 100.0, hi + 0.3, 100.0, hi + 0.2   # break up
    g2.o[d, 7], g2.h[d, 7], g2.l[d, 7], g2.c[d, 7] = hi + 0.2, hi + 0.25, hi - 0.3, hi - 0.25  # back inside
    for j in range(8, g2.S):
        g2.o[d, j] = g2.c[d, j - 1]
        g2.c[d, j] = g2.o[d, j] - 0.05
        g2.h[d, j], g2.l[d, j] = g2.o[d, j], g2.c[d, j]
    g2.__post_init__()
    b = s_or_fail(g2, Ctx(g2))
    i = b.d.index(d)
    lo = g2.l[d, :3].min()
    assert b.side[i] == -1 and b.t[i] == 8 and b.entry[i] == g2.o[d, 8]
    assert b.exit[i] == pytest.approx(lo)                                   # target: the range's other side


def test_s5_fair_value_gap_limit_fill_and_stop(year_grid):
    g = year_grid
    d = _day(g)
    g2 = _set_day(g, d, [100.0] * 7, spread=0.0)
    s = 8                                                                   # gap formed at bar 8 (after 10:00)
    for j, (o, h, l, c) in {6: (100, 100.05, 99.95, 100), 7: (100, 100.6, 100, 100.55),
                            8: (100.55, 100.8, 100.3, 100.75), 9: (100.75, 100.8, 100.6, 100.62),
                            10: (100.62, 100.64, 100.2, 100.25)}.items():
        g2.o[d, j], g2.h[d, j], g2.l[d, j], g2.c[d, j] = o, h, l, c
    for j in range(11, g2.S):
        g2.o[d, j] = g2.h[d, j] = g2.l[d, j] = g2.c[d, j] = 100.25
    g2.__post_init__()
    b = s_fvg(g2, Ctx(g2))
    i = b.d.index(d)
    top, bot = 100.3, 100.05                                                # low[8], high[6]
    assert b.side[i] == 1 and b.t[i] == 10 and b.entry[i] == pytest.approx(top)
    assert b.exit[i] == pytest.approx(100.25)                               # no stop/target: out at the close
    g4 = copy.deepcopy(g2)
    g4.l[d, 10] = 100.0                                                     # fill bar also runs through the stop
    g4.__post_init__()
    b4 = s_fvg(g4, Ctx(g4))
    assert b4.exit[b4.d.index(d)] == pytest.approx(bot * (1 - STOP_SLIP))
    # a touch that doesn't trade through the limit isn't a fill
    g3 = copy.deepcopy(g2)
    g3.l[d, 9] = 100.6
    g3.l[d, 10] = top * (1 - LIMIT_THROUGH / 2)
    g3.__post_init__()
    b3 = s_fvg(g3, Ctx(g3))
    assert d not in b3.d or b3.t[b3.d.index(d)] != 10


@pytest.mark.parametrize("rule", S_RULES, ids=lambda r: r.id)
def test_every_rule_trades_and_records_entry_bar(rule, year_grid):
    b = rule.fn(year_grid, Ctx(year_grid))
    assert len(b) > 20 and all(t >= 1 for t in b.t)
    assert rule.sides == "levels"


@pytest.mark.parametrize("rule", S_RULES, ids=lambda r: r.id)
def test_no_sweep_rule_uses_future_days(rule, year_grid):
    g1 = year_grid
    df_a = make_bars(seed=5, start=date(2019, 1, 2), end=date(2020, 3, 31), steps_per_min=6)
    df_b = make_bars(seed=99, start=date(2019, 1, 2), end=date(2020, 3, 31), steps_per_min=6)
    cut = pd.Timestamp("2020-01-15", tz="UTC")
    g2 = build_grid("SPY", pd.concat([df_a[df_a.index < cut], df_b[df_b.index >= cut] * 1.07]), 5)
    t1 = [r for r in zip(*_cols(rule.fn(g1, Ctx(g1)))) if g1.days[r[0]] <= 20200114]
    t2 = [r for r in zip(*_cols(rule.fn(g2, Ctx(g2)))) if g2.days[r[0]] <= 20200114]
    assert t1 == t2


@pytest.mark.parametrize("rule", S_RULES, ids=lambda r: r.id)
def test_no_sweep_rule_uses_later_bars(rule, year_grid):
    g1 = year_grid
    T = g1.end("11:00")
    okd = np.where(g1.ok)[0]
    b1 = rule.fn(g1, Ctx(g1))
    for n, d in enumerate(okd[260:300:4]):
        g2 = _rewrite_after(g1, d, T, seed=n)
        b2 = rule.fn(g2, Ctx(g2))
        early = lambda b: sorted((s, round(e, 9), t) for dd, s, e, t in zip(b.d, b.side, b.entry, b.t)
                                 if dd == d and 0 <= t <= T)
        assert early(b1) == early(b2), (rule.id, d)
