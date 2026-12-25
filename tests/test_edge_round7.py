"""Round 7: Harville maths, file parsing (both football layouts), win/place join, and planted edges found
(fair markets not)."""
import numpy as np
import pandas as pd
import pytest

from bot.edge import betfair as BF
from bot.edge import r4_rules as R
from bot.edge import round7 as S
from bot.edge.run import decide


def test_harville_matches_simulation():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(9) * 0.8)
    for k in (1, 2, 3):
        q = S.harville_place(p, k)
        assert q.sum() == pytest.approx(k)
        hits = np.zeros(9)
        for _ in range(40000):
            left, order = p.copy(), []
            for _ in range(k):
                i = rng.choice(9, p=left / left.sum())
                order.append(i)
                left[i] = 0
            hits[order] += 1
        assert np.allclose(q, hits / 40000, atol=0.012)


FD_NEW = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A,PSH,PSD,PSA,MaxH,MaxD,MaxA
E0,16/08/2024,20:00,Man United,Fulham,1,0,H,1.60,4.20,5.25,1.62,4.38,5.48,1.66,4.50,5.75
E0,17/08/2024,12:30,Ipswich,Liverpool,0,2,A,6.50,4.75,1.45,6.42,4.97,1.51,7.00,5.20,1.53
"""
FD_OLD = """\ufeffDiv,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A,PSH,PSD,PSA,BbMxH,BbMxD,BbMxA
E0,08/08/15,Bournemouth,Aston Villa,0,1,A,2.00,3.60,4.00,2.04,3.59,4.15,2.10,3.70,4.33
E0,,,,,,,,,,,,,,,
"""


def test_parse_football_both_layouts():
    a = S.parse_fd(FD_NEW)
    assert a[0][:2] == (20240816, "H") and a[0][2] == [1.62, 4.38, 5.48] and a[1][4] == [7.0, 5.2, 1.53]
    b = S.parse_fd(FD_OLD)
    assert len(b) == 1 and b[0][0] == 20150808 and b[0][4] == [2.1, 3.7, 4.33]
    fb = S.football_bets(a + b)
    assert len(fb["day"]) == 9 and fb["won"].sum() == 3
    assert fb["p"][:3].sum() == pytest.approx(1)


def _races(seed, place_bias, steam_bias, days=3650):
    """Fake win + place markets. place_bias: place prices too long for favourites. steam_bias: steamers
    win more often than their final price says."""
    rng = np.random.default_rng(seed)
    cal = [int(x) for x in pd.date_range("2020-06-01", periods=days).strftime("%Y%m%d")]
    W = {k: [] for k in ("day", "ev", "sel", "bsp", "won", "mwap", "mvol", "dt")}
    P = {k: [] for k in W}
    ev = sel = 0
    for d in cal:
        for r in range(5):
            ev += 1
            n = 8
            p = rng.dirichlet(np.ones(n) * 1.2)
            mwap = (1 / p) * rng.choice([1.0, 1.6, 0.6], n, p=[0.8, 0.1, 0.1])
            true = p.copy()
            if steam_bias:
                true = np.where(mwap > 1.5 / p, true * 1.8, true)
                true /= true.sum()
            order = rng.choice(n, n, replace=False, p=true)
            winner, placed = order[0], set(order[:3])
            q = S.harville_place(p, 3)
            pb = 1 / q * (1.12 if place_bias else 1.0) * rng.uniform(0.98, 1.02, n)
            dt = d * 10000 + 1200 + r
            for i in range(n):
                sel += 1
                for D, odds, w, e in ((W, 1 / p[i], int(i == winner), ev), (P, max(pb[i], 1.02), int(i in placed), ev + 10**8)):
                    D["day"].append(d), D["ev"].append(e), D["sel"].append(sel), D["bsp"].append(odds)
                    D["won"].append(w), D["mwap"].append(mwap[i]), D["mvol"].append(100.0), D["dt"].append(dt)
    to = lambda D: {k: np.array(v) for k, v in D.items()}                     # noqa: E731
    return to(W), to(P), np.array(cal)


def test_place_join_and_planted_edges():
    win, place, cal = _races(1, True, True, days=2300)
    t = S.place_table(win, place)
    assert len(t) == len(win["day"]) and set(t["k"]) == {3}
    hyps = S.racing_hyps(win, place, cal)
    decide(hyps)
    got = {h.id: h.edge for h in hyps}
    assert got["B5"] and got["B7"], [(h.id, h.dev, h.hold) for h in hyps]
    win2, place2, cal2 = _races(2, False, False, days=2300)
    hyps2 = S.racing_hyps(win2, place2, cal2)
    decide(hyps2)
    assert not any(h.edge for h in hyps2)


def test_football_planted_value_found():
    rng = np.random.default_rng(3)
    rows = []
    for d in pd.date_range("2013-08-01", "2026-05-31").strftime("%Y%m%d"):
        for _ in range(4):
            p = rng.dirichlet([4, 2.5, 3])
            pin = list(1 / p / 1.03)
            soft = list(1 / p / 1.06)
            j = rng.integers(3)
            soft[j] = 1 / p[j] * 1.08                                          # one stale soft price
            res = "HDA"[rng.choice(3, p=p)]
            rows.append((int(d), res, pin, soft, soft))
    fb = S.football_bets(rows)
    cal = np.array(sorted(set(fb["day"].tolist())))
    hyps = S.football_hyps(fb, cal)
    decide(hyps)
    got = {h.id: h.edge for h in hyps}
    assert got["F1"] and got["F2"] and not got["F3"] and not got["F4"]


def test_full_run_offline(tmp_path, monkeypatch):
    win, place, _ = _races(4, True, False, days=400)
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setattr(BF, "load_all", lambda bf, kind, regions=None: win if kind == "win" else place)
    monkeypatch.setattr(S.FootballData, "all", lambda self: S.parse_fd(FD_NEW) * 50)
    S.main()
    text = (tmp_path / "edge7_report.txt").read_text()
    for hid in ("B5", "B6", "B7", "B8", "F1", "F2", "F3", "F4"):
        assert hid in text
