"""Reality check for shorting new listings: trade maths, sizing, venue filter, full fake run."""
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import bot.edge.shortcheck as SC                                                # noqa: E402
from bot.edge.rules_niche import H, Listings, day_calendar                      # noqa: E402


def _ev(o, h, c, t_in=0.0):
    o, h, c = map(np.asarray, (o, h, c))
    return SC.Event("N4R", "XUSDT", t_in, t_in + len(o) * H, o, h, c)


def test_short_return_profit_costs_and_funding():
    ev = _ev([100, 95], [101, 96], [95, 90])
    r, stopped = SC.short_return(ev, funding=0.004)
    assert not stopped and r == pytest.approx(0.10 - 2 * SC.COST + 0.004)
    r2, _ = SC.short_return(ev, funding=-0.01)                                  # negative funding: shorts pay
    assert r2 == pytest.approx(0.10 - 2 * SC.COST - 0.01)


def test_stop_loss_caps_a_squeeze():
    ev = _ev([100, 110, 300], [105, 130, 400], [110, 120, 350])
    r, stopped = SC.short_return(ev, funding=0.0)
    assert stopped and r == pytest.approx((100 - 125 * 1.005) / 100 - 2 * SC.COST)
    gap = _ev([100, 200], [101, 210], [100, 205])                               # gaps straight through the stop
    rg, _ = SC.short_return(gap, 0.0)
    assert rg == pytest.approx((100 - 200 * 1.005) / 100 - 2 * SC.COST)


def test_portfolio_caps_open_positions_and_sizes_10pct():
    evs = [_ev([100] * 48, [100] * 48, [90] * 48, t_in=k * H) for k in range(15)]   # 15 overlapping shorts
    res = SC.run_portfolio("x", evs, [(0.1, False)] * 15)
    assert len(res.trades) == 10 and res.skipped_full == 5


def test_verdict_and_drawdown():
    good = SC.Result("g", [(SC.HOLD_START + k * 86400e3, 0.03 + 0.02 * np.sin(k), False) for k in range(60)])
    assert good.verdict()[0]
    bad = SC.Result("b", [(SC.HOLD_START + k * 86400e3, (-0.9 if k == 30 else 0.02), False) for k in range(60)])
    s = bad.stats()
    assert s["dd"] == pytest.approx(9.0, abs=0.5)                                # one -90% short at 10% size
    assert SC.Result("few", [(SC.HOLD_START, 0.1, False)] * 3).verdict() == (False, "too few tradeable shorts to judge")


def _listings(n=40, seed=0):
    rng = np.random.default_rng(seed)
    start = datetime(2022, 2, 1, tzinfo=timezone.utc).timestamp() * 1000
    raw = {}
    for k in range(n):
        t0 = int(start + k * 20 * 86400e3) // H * H
        r = rng.normal(0, 0.01, 300)
        r[:24] += 0.45 / 24 if k % 2 == 0 else 0                              # half pump ~55% on day 1
        r[24:168] -= 0.15 / 144                                               # then drift down
        c = 10 * np.exp(np.cumsum(r))
        o = np.r_[10, c[:-1]]
        raw[f"C{k}USDT"] = {"t": t0 + np.arange(300) * H, "o": o, "h": np.maximum(o, c) * 1.002,
                            "l": np.minimum(o, c) * 0.998, "c": c}
    return Listings(raw, cal=day_calendar(20170801, 20261201))


def test_events_pick_the_right_windows():
    L = _listings()
    evs = SC.events(L)
    n4 = [e for e in evs if e.rule == "N4R"]
    n6 = [e for e in evs if e.rule == "N6R"]
    assert len(n6) == 40 and len(n4) == 20                                      # only the day-1 pumps
    assert len(n4[0].o) == 24 and len(n6[0].o) == 144
    it = L.items[0]
    assert n6[0].o[0] == it.o[24] if n6[0].sym == it.sym else True


class FakeVenues:
    """Binance perp for even-numbered coins (listed a week before), Hyperliquid for every 4th."""
    def __init__(self):
        self.failures = []

    def hl_universe(self):
        return {f"C{k}" for k in range(0, 40, 4)}

    def binance_listed(self, sym):
        k = int(sym.replace("1000", "").replace("USDT", "").lstrip("C") or -1) if sym.startswith("C") else -1
        return 0.0 if k % 2 == 0 else None

    def hl_listed(self, coin):
        return 0.0

    def binance_funding(self, sym, t0, t1):
        return 0.001

    def hl_funding(self, coin, t0, t1):
        return -0.002


def test_venue_filter_and_funding_choice():
    evs = sorted(SC.events(_listings()), key=lambda e: e.t_in)
    n6 = [e for e in evs if e.rule == "N6R"]
    out, cov = SC.evaluate(n6, FakeVenues(), log=lambda s: None)
    assert sum(r is not None for r in out["binance"]) == 20 and cov["binance"] == 20
    assert sum(r is not None for r in out["hyperliquid"]) == 10
    assert sum(r is not None for r in out["no filter (unrealistic)"]) == 40
    # coin C0 is on both: "either" uses Hyperliquid's funding (the venue reachable from Australia)
    i = next(j for j, e in enumerate(n6) if e.sym == "C0USDT")
    assert out["either"][i][0] == pytest.approx(out["hyperliquid"][i][0])


def test_full_run_writes_report(monkeypatch, tmp_path):
    L = _listings()
    raw = {it.sym: {"t": it.t, "o": it.o, "h": it.h, "l": it.l, "c": it.c} for it in L.items}
    monkeypatch.setattr(SC.Binance, "symbols", lambda self: sorted(raw))
    monkeypatch.setattr(SC.Binance, "first_hours", lambda self, s: raw[s])
    fv = FakeVenues()
    monkeypatch.setattr(SC, "Venues", lambda cache, log: fv)
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    SC.main()
    rep = (tmp_path / "shortcheck_report.txt").read_text()
    assert "N4R" in rep and "N6R" in rep and "hyperliquid" in rep and "Coverage" in rep


def test_hyperliquid_funding_pages(monkeypatch, tmp_path):
    v = SC.Venues(str(tmp_path), log=lambda s: None)
    t0, t1 = 1_700_000_000_000, 1_700_000_000_000 + 600 * H
    calls = []

    def post(body):
        calls.append(body)
        start = body["startTime"]
        grid = [t0 + k * H for k in range(1, 601) if start <= t0 + k * H <= t1]
        return [{"time": g, "fundingRate": "0.0001"} for g in grid[:500]]

    monkeypatch.setattr(v, "_post", post)
    assert v.hl_funding("ABC", t0, t1) == pytest.approx(0.0001 * 600)
    assert len(calls) == 2
    v.hl_funding("ABC", t0, t1)
    assert len(calls) == 2                                                      # cached
