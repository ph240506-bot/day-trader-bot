"""Betfair racing test: parses the real file format, bet maths at BSP, favourites, and finds a planted
longshot bias (and not a fair market)."""
import numpy as np
import pandas as pd
import pytest

from bot.edge import betfair as B
from bot.edge.run import decide

SAMPLE = """event_id,menu_hint,event_name,event_dt,selection_id,selection_name,win_lose,bsp,ppwap,morningwap,ppmax,ppmin,ipmax,ipmin,morningtradedvol,pptradedvol,iptradedvol
267154975,Pau (FRA) 22nd Dec,To Be Placed,22-12-2026 14:22,71110668,Temiri,0,5.07910415,1.0000,1.0000,1.00,1001.00,1.00,1001.00,0.00,0.00,0.00
267154969,Pau (FRA) 22nd Dec,To Be Placed,22-12-2026 12:27,102703567,Ulzara,1,5.40000000,1.0000,1.0000,1.00,1001.00,1.00,1001.00,0.00,0.00,0.00
267154969,Pau (FRA) 22nd Dec,To Be Placed,22-12-2026 12:27,999,Nonrunner,0,0,1,1,1,1,1,1,0,0,0
"""


def test_parse_real_format():
    rows = B.parse_csv(SAMPLE)
    assert rows == [(20261222, 267154975, 5.07910415, 0), (20261222, 267154969, 5.4, 1)]   # BSP 0 dropped


def test_bet_maths_and_favourites():
    bsp, won = np.array([3.0, 3.0, 40.0, 40.0]), np.array([1, 0, 1, 0])
    assert list(B.bet_returns(bsp, won, 1, 0.05)) == pytest.approx([1.9, -1, 37.05, -1])
    assert list(B.bet_returns(bsp, won, -1, 0.05)) == pytest.approx([-2, 0.95, -39, 0.95])
    ev = np.array([1, 1, 1, 2, 2])
    assert list(B.favourites(ev, np.array([4.0, 2.0, 9.0, 1.5, 3.0]))) == [False, True, False, True, False]


def _market(seed, bias):
    """Races of 8 runners. With bias, longshots win less often than their price says (and favourites more)."""
    rng = np.random.default_rng(seed)
    days = [int(x) for x in pd.date_range("2016-01-01", "2025-12-31").strftime("%Y%m%d")]
    D, E, P, W = [], [], [], []
    ev = 0
    for d in days:
        for _ in range(6):
            ev += 1
            odds = np.sort(rng.uniform(1.5, 120, 8))
            imp = 1 / odds
            true = imp ** (1.25 if bias else 1.0)
            true = true / true.sum()
            winner = rng.choice(8, p=true)
            bsp = odds * imp.sum()                                              # a fair book: implied sums to 1
            for i in range(8):
                D.append(d), E.append(ev), P.append(bsp[i]), W.append(int(i == winner))
    return {"day": np.array(D), "ev": np.array(E), "bsp": np.array(P), "won": np.array(W, np.int8)}


def test_planted_longshot_bias_found_fair_market_not():
    from bot.edge import r4_rules as R
    data = _market(1, True)
    cal = np.array(sorted(set(data["day"].tolist())))
    lay_long = R.series_hyp("B4", "x", "s", cal, B.rule_series(data, data["bsp"] > 50, -1, cal), kind="levels", ann=365)
    decide([lay_long])
    assert lay_long.edge, (lay_long.dev, lay_long.hold)
    fair = _market(2, False)
    lay2 = R.series_hyp("B4", "x", "s", cal, B.rule_series(fair, fair["bsp"] > 50, -1, cal), kind="levels", ann=365)
    decide([lay2])
    assert not lay2.edge
    cal_rows = B.calibration(data)
    top = cal_rows[-1]
    assert top[3] < top[2]                                                      # longshots win less than implied


def test_year_download_and_cache(tmp_path, monkeypatch):
    bf = B.BetfairData(str(tmp_path), log=lambda s: None, sleep=lambda s: None)
    asked = []

    def get(url):
        asked.append(url)
        return SAMPLE if "uk" in url and "0105" in url else None
    monkeypatch.setattr(bf, "_get", get)
    a = bf.year("uk", "win", 2020)
    assert len(a["day"]) == 2 and "dwbfpricesukwin01052020.csv" in " ".join(asked)
    n = len(asked)
    bf.year("uk", "win", 2020)
    assert len(asked) == n                                                       # cached
    au = bf.year("aus", "win", 2020)
    assert len(au["day"]) == 0 and len(asked) - n == 31                         # gives up after January
