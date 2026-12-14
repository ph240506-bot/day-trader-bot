"""Round 2: news flags, event trades, sector pairs, overnight, SVXY rules, planted edges, full fake run."""
import os
import sys
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from edge_synth import make_bars                                                    # noqa: E402
from test_edge import _xs_world                                                    # noqa: E402

import bot.edge.fetch as F                                                         # noqa: E402
from bot.edge.grid import build_grid                                               # noqa: E402
from bot.edge.rules_etf import Ctx                                                 # noqa: E402
from bot.edge.rules_events import (EVENT_RULES, EData, _events, filings_to_events,  # noqa: E402
                                   i_overnight, make_vol_rules, new_high_flags, sector_pairs)
from bot.edge.rules_xs import XData                                                # noqa: E402
from bot.edge.run import decide, etf_cost, xs_hyps                                 # noqa: E402


def _xdata(grids, members):
    x = XData(grids["S00"].days, members)
    for s, g in grids.items():
        x.add(s, g)
    return x.finish()


@pytest.fixture(scope="module")
def small():
    grids, members = _xs_world(n=36, seed=7)
    return grids, members, _xdata(grids, members)


def test_news_flags_and_classification(small):
    _, _, x = small
    d, s = int(x.days[50]), x.syms[3]
    news = {(d, s): ["Apple Q3 EPS beats estimates", "Morgan Stanley Upgrades Apple to Overweight"]}
    e = EData(x, news, checked={(d, s), (d, x.syms[4])})
    i, k = 3, 50
    assert e.news[i, k] and e.earn[i, k] and e.up[i, k] and not e.down[i, k]
    assert e.queried[4, k] and not e.news[4, k]                 # asked, nothing found = genuinely no news
    assert not e.queried[5, k]                                   # never asked: can't count as "no news"


def test_filings_become_overnight_events(small):
    _, _, x = small
    days = [int(d) for d in x.days]
    k = next(i for i in range(5, len(days)) if days[i] - days[i - 1] == 1)     # two consecutive weekdays
    d0, d1 = days[k - 1], days[k]
    ds = lambda d: f"{d // 10000}-{d // 100 % 100:02d}-{d % 100:02d}"
    sym = x.syms[0]
    filings = {sym: [(f"{ds(d0)}T16:10:00.000Z", "2.02,9.01"),        # after the close -> next session
                     (f"{ds(d1)}T07:30:00.000Z", "8.01"),             # pre-market -> same session
                     (f"{ds(d1)}T11:00:00.000Z", "5.02")],            # during the session -> not overnight
               x.syms[1]: [(f"{ds(days[k + 3])}T16:30:00.000Z", "2.02")] * 3}
    ev, checked, note = filings_to_events(filings, x)
    assert "New York" in note                                         # earnings at 16:xx reads as NY time
    assert sorted(ev[(d1, sym)]) == ["8-K items 2.02,9.01", "8-K items 8.01"]
    assert (d0, sym) not in ev and (days[k + 1], sym) not in ev
    assert (d1, sym) in checked and not any(s == x.syms[2] for _, s in checked)
    e = EData(x, ev, checked=checked)
    assert e.earn[0, k] and e.news[0, k]


def test_events_weights_and_hedge(small):
    _, _, x = small
    e = EData(x, {})
    mask = np.zeros_like(e.member)
    d = 60
    m = x.members[d][:2]
    mask[m, d] = True
    b, hedge = _events(e, mask, 1, long_only=True)
    assert len(b) == 2 and all(w == pytest.approx(0.2) for w in b.w)          # 1/max(2, 5)
    univ = np.nanmean(x.close[x.members[d], d] / x.o10[x.members[d], d] - 1)
    assert hedge[d] == pytest.approx(0.4 * univ)


def test_new_high_flag_uses_yesterday(small):
    _, _, x = small
    days = [int(d) for d in x.days]
    rows = []
    for k, d in enumerate(days):
        rows.append((x.syms[0], d, 100.0 + (50 if k == 300 else 0)))          # spike on day 300 only
    daily = pd.DataFrame(rows, columns=["symbol", "day", "close"])
    nh = new_high_flags(daily, x)
    assert nh[0, 301] and not nh[0, 300] and not nh[0, 302]


def test_sector_pairs_finds_planted_snapback():
    spy_df = make_bars(seed=11, start=date(2016, 1, 4), end=date(2026, 6, 30), steps_per_min=2)
    grids = {"SPY": build_grid("SPY", spy_df, 5)}
    rng = np.random.default_rng(2)
    for n, s in enumerate(["XLK", "XLF"]):
        g = build_grid(s, make_bars(seed=20 + n, start=date(2016, 1, 4), end=date(2026, 6, 30), steps_per_min=2), 5)
        # plant: from 15:00 the sector gives back 40% of its gap to SPY since the open
        spy = grids["SPY"]
        T = g.end("15:00")
        for k in range(len(g.days)):
            if not g.ok[k]:
                continue
            res = (g.c[k, T] / g.o[k, 0]) - (spy.c[k, T] / spy.o[k, 0])
            adj = 1 - 0.4 * res
            g.c[k, -1] *= adj
            g.h[k, -1] = max(g.h[k, -1], g.c[k, -1]); g.l[k, -1] = min(g.l[k, -1], g.c[k, -1])
        g.__post_init__()
        grids[s] = g
    cal = grids["SPY"].days
    daily, trades, tdays = sector_pairs(grids, ["XLK", "XLF"], cal, cost=etf_cost)
    assert len(trades) > 50 and trades.mean() > 0
    flipped, _, _ = sector_pairs(grids, ["XLK", "XLF"], cal, flip=True, cost=etf_cost)
    assert flipped.sum() < 0


def test_overnight_and_vol_rules():
    g = build_grid("SPY", make_bars(seed=3, start=date(2020, 1, 2), end=date(2021, 6, 30), steps_per_min=2), 5)
    x = Ctx(g)
    b = i_overnight(g, x)
    d = b.d[5]
    assert b.entry[5] == g.prev_close[d] and b.exit[5] == g.o[d, 0]
    sv = build_grid("SVXY", make_bars(seed=4, start=date(2020, 1, 2), end=date(2021, 6, 30), steps_per_min=2), 5)
    for r in make_vol_rules(g, x):
        bk = r.fn(sv, Ctx(sv))
        assert len(bk) > 0 and all(t >= 0 for t in bk.t)


def test_planted_news_momentum_found_and_noise_not():
    grids, members = _xs_world(n=40, seed=9)
    x = _xdata(grids, members)
    gap = x.o0 / x.pc - 1
    rng = np.random.default_rng(1)
    news = {}
    # plant: half of the 2%+ gappers "have news" and drift 60 bp further in the gap direction after 10:00
    for d, m in enumerate(x.members):
        for i in m:
            if np.isfinite(gap[i, d]) and abs(gap[i, d]) >= 0.02 and rng.random() < 0.5:
                news[(int(x.days[d]), x.syms[i])] = ["Company announces deal"]
                x.close[i, d] *= 1 + 0.006 * np.sign(gap[i, d])
    checked = {(int(x.days[d]), x.syms[i]) for d, m in enumerate(x.members) for i in m}
    e = EData(x, news, checked=checked)
    hyps = xs_hyps(e, [r for r in EVENT_RULES if r.id in ("H1", "H5", "H11")], log=lambda s: None)
    decide(hyps)
    h1 = next(h for h in hyps if h.id == "H1")
    assert h1.edge and h1.hold["mean_bp"] > 0, (h1.dev, h1.hold)
    assert not any(h.edge for h in hyps if h.id != "H1")           # no earnings were planted


# ------------------------------------------------------------------ the whole round-2 run, faked
def test_round2_full_run(monkeypatch, tmp_path):
    from test_edge_e2e import STOCKS, FakeAlpaca
    import bot.edge.round2 as R2
    api = FakeAlpaca()
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    monkeypatch.setattr(F.Fetcher, "_stock", lambda self, *a: api.stock(*a))
    monkeypatch.setattr(F.Fetcher, "check_sip", lambda self: None)
    monkeypatch.setattr(F.Fetcher, "stock_list", lambda self: STOCKS)
    monkeypatch.setattr(F, "SECTORS", ["XLK", "XLF"])
    calls = {"n": 0}

    def fake_sec(self, syms, ua):
        calls["n"] += 1
        assert "@" in ua
        rng = np.random.default_rng(0)
        out = {}
        for s in list(syms)[:-3]:                                         # a few with no SEC match
            rows = []
            for y in range(2016, 2027):
                for m in (2, 5, 8, 11):
                    rows.append((f"{y}-{m:02d}-{rng.integers(1, 28):02d}T16:05:00.000Z", "2.02,9.01"))
            out[s] = rows
        return out

    monkeypatch.setattr(F.Fetcher, "sec_8k", fake_sec)
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "me@example.com")
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setenv("EDGE_XS_TOP", "32")
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    R2.main()
    rep = (tmp_path / "edge2_report.txt").read_text()
    assert "ROUND 2" in rep and "STILL RUNNING" not in rep
    for rid in ("H1", "H7", "H11", "I1", "I3", "I4", "J1", "K1"):
        assert f"  {rid}" in rep, rid
    assert "earnings (item 2.02)" in rep and "New York time" in rep and calls["n"] == 1
    h11 = next(ln for ln in rep.splitlines() if ln.startswith("  H11"))
    assert "n/a" not in h11                                      # earnings events exist in 2016-2021 now
    R2.main()
    assert (tmp_path / "edge2_report.txt").read_text().splitlines()[1:] == rep.splitlines()[1:]


def test_xs_cache_hit_when_window_starts_before_history(monkeypatch, tmp_path):
    """Stocks in the top 150 from Jan 2016 ask for data from Dec 2015, which Alpaca doesn't have. That
    must still count as cached (the bug that made the first runs take 2-3 hours)."""
    from datetime import date as _d
    bars = make_bars(seed=1, start=_d(2016, 1, 4), end=_d(2016, 6, 30), minutes=30, steps_per_min=1)
    calls = {"n": 0}

    def fake(self, sym, tf, s, e, adj):
        calls["n"] += 1
        df = bars[(bars.index >= pd.Timestamp(s)) & (bars.index < pd.Timestamp(e))]
        return df.assign(symbol=sym).set_index("symbol", append=True).swaplevel(0, 1)

    monkeypatch.setattr(F.Fetcher, "_stock", fake)
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    fx = F.Fetcher("k", "s", str(tmp_path), log=lambda s: None)
    fx.xs_bars("AAA", _d(2015, 12, 5), _d(2016, 6, 28))
    fx.xs_bars("AAA", _d(2015, 12, 5), _d(2016, 6, 28))
    assert calls["n"] == 1
