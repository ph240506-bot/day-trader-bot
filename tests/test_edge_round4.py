"""Round 4: parsers, each family's logic (planted edges found, noise not), TimesFM plumbing, full fake run."""
import io
import os
import sys
import zipfile
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from edge_synth import make_bars                                                    # noqa: E402

from bot.edge import r4_rules as R                                                 # noqa: E402
from bot.edge import r4_timesfm as T                                               # noqa: E402
from bot.edge.grid import build_grid                                               # noqa: E402
from bot.edge.r4_data import R4Data, parse_delist_title                            # noqa: E402
from bot.edge.rules_niche import day_calendar                                      # noqa: E402
from bot.edge.run import decide                                                    # noqa: E402

H, DAY = R.H, R.DAY
CAL = day_calendar(20180101, 20261130)


def ms(y, m, d, h=0):
    return int(datetime(y, m, d, h, tzinfo=timezone.utc).timestamp() * 1000)


# ------------------------------------------------------------------ parsers
def test_delist_titles():
    assert parse_delist_title("Binance Will Delist ABC, DEF and GHI on 2024-05-10") == ["ABC", "DEF", "GHI"]
    assert parse_delist_title("Binance Will Delist XYZ on 2023-01-01") == ["XYZ"]
    assert parse_delist_title("Notice of Removal of Spot Trading Pairs") == []


def test_insider_zip_parsing(monkeypatch, tmp_path):
    d = R4Data(str(tmp_path), log=lambda s: None, sec_agent="me x@y.com")
    sub = "ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERTRADINGSYMBOL\n" \
          "A1\t05-MAR-2019\t4\tabc\nA2\t06-MAR-2019\t4\tXYZ\nA3\t07-MAR-2019\t3\tABC\n"
    own = "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_TITLE\nA1\t111\tChief Executive Officer\nA2\t222\tDirector\n"
    tr = "ACCESSION_NUMBER\tTRANS_CODE\tTRANS_ACQUIRED_DISP_CD\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n" \
         "A1\tP\tA\t1000\t150\nA2\tS\tD\t10\t5\nA3\tP\tA\t1\t1\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", sub); z.writestr("REPORTINGOWNER.tsv", own); z.writestr("NONDERIV_TRANS.tsv", tr)
    monkeypatch.setattr(d, "_sec", lambda url, binary=False: buf.getvalue())
    rows = d._insider_quarter(2019, 1)
    assert rows == [[20190305, "ABC", "111", 150000.0, True]]           # sale and Form 3 ignored


def test_13d_index_parsing(monkeypatch, tmp_path):
    d = R4Data(str(tmp_path), log=lambda s: None, sec_agent="me x@y.com")
    idx = ("Form Type   Company Name      CIK         Date Filed  File Name\n" + "-" * 60 + "\n"
           "SC 13D           ACME CORP                                     12345       2019-03-05  edgar/data/1.txt\n"
           "SC 13D/A         ACME CORP                                     12345       2019-03-06  edgar/data/2.txt\n"
           "SCHEDULE 13D     BETA INC                                      777         2025-01-07  edgar/data/3.txt\n"
           "10-K             GAMMA                                         9           2019-03-05  edgar/data/4.txt\n")
    monkeypatch.setattr(d, "_sec", lambda url, binary=False: idx)
    assert d._index_13d(2019, 1) == [[20190305, 12345], [20250107, 777]]


# ------------------------------------------------------------------ event maths
def test_event_hyp_funding_flip_bench():
    cal = np.array([20200102, 20200103])
    ev = [{"day": 20200102, "side": -1, "entry": 100, "exit": 90, "fund": 0.01},
          {"day": 20200102, "side": 1, "entry": 100, "exit": 110, "fund": 0.01, "bench": 0.04}]
    h = R.event_hyp("Z1", "t", "s", cal, ev, 0.001, kind="long")
    r = h.v["base"].trades
    assert r[0] == pytest.approx(0.10 - 0.002 + 0.01)                   # short earns the funding
    assert r[1] == pytest.approx(0.10 - 0.002 - 0.01)                   # long pays it
    assert h.v["base"].daily[0] == pytest.approx(r.mean())
    f = h.v["flip"].trades
    assert f[0] == pytest.approx(-0.10 - 0.002 - 0.01)
    hx = R.event_hyp("Z2", "t", "s", cal, ev[1:], 0.0, kind="xs-long")
    assert hx.v["base"].trades[0] == pytest.approx(0.10 - 0.01 - 0.04)


def test_perp_launch_windows_and_data_start():
    start = ms(2020, 1, 1)
    t = ms(2021, 3, 1) + np.arange(300) * H
    a = {"t": t, "o": np.linspace(10, 7, 300), "c": np.linspace(10, 7, 300) * 0.999}
    old = {"t": start + np.arange(300) * H, "o": np.ones(300), "c": np.ones(300)}
    fund = {"t": t[::8], "r": np.full(len(t[::8]), 0.0001)}
    ev = R.perp_launch_events({"NEWUSDT": a, "OLDUSDT": old}, {"NEWUSDT": fund}, start)
    assert len(ev) == 1 and ev[0]["entry"] == a["o"][24] and ev[0]["exit"] == a["c"][167]
    assert ev[0]["fund"] == pytest.approx(0.0001 * np.sum((t[::8] > t[24]) & (t[::8] <= t[167] + H)))


def test_hl_launch_skips_launch_batch():
    base = ms(2023, 3, 1)
    mk = lambda t0: {"t": t0 + np.arange(20) * DAY, "o": np.ones(20), "h": np.ones(20), "c": np.ones(20)}
    ev = R.hl_launch_events({"BTC": mk(base), "NEW": mk(base + 90 * DAY)}, lambda c, a, b: 0.002)
    assert [e["sym"] for e in ev] == ["NEW"] and ev[0]["fund"] == 0.002


def test_delisting_events():
    t_ann = ms(2022, 6, 10, 3) + 17 * 60_000
    hours = {"t": ms(2022, 6, 1) + np.arange(600) * H, "o": np.linspace(1, 0.5, 600), "c": np.linspace(1, 0.5, 600)}
    fn = lambda sym, ym: hours if ym == "2022-06" else {"t": np.zeros(0), "o": np.zeros(0), "c": np.zeros(0)}
    ev = R.delisting_events([(t_ann, ["ABC"])], fn)
    k0 = int(np.searchsorted(hours["t"], t_ann + H))
    assert ev[0]["entry"] == hours["o"][k0] and ev[0]["exit"] == hours["c"][k0 + 71]


# ------------------------------------------------------------------ planted edges
def _perps(seed, plant):
    rng = np.random.default_rng(seed)
    t = np.array([ms(int(str(d)[:4]), int(str(d)[4:6]), int(str(d)[6:])) for d in CAL])
    perps, funds = {}, {}
    for i in range(20):
        f = rng.normal(0.0001, 0.0003, len(t))
        r = rng.normal(0, 0.03, len(t))
        if plant:
            hi = pd.Series(f).shift(1).rolling(365, min_periods=200).quantile(0.95).to_numpy()
            r[1:] -= np.where(f[:-1] >= hi[1:], 0.02, 0)                 # crowded longs get punished next day
        c = 100 * np.exp(np.cumsum(r))
        perps[f"C{i}USDT"] = {"t": t, "o": c / np.exp(r), "c": c}
        funds[f"C{i}USDT"] = {"t": t + DAY, "r": f}                       # paid at the end of each day
    return perps, funds


def test_funding_extremes_planted_found_noise_not():
    p, f = _perps(0, True)
    h = R.event_hyp("F1", "x", "s", CAL, R.funding_extreme_events(p, f, CAL), 0.0008, "both", ann=365, min_div=5)
    decide([h])
    assert h.edge, (h.dev, h.hold)
    p2, f2 = _perps(1, False)
    h2 = R.event_hyp("F1", "x", "s", CAL, R.funding_extreme_events(p2, f2, CAL), 0.0008, "both", ann=365, min_div=5)
    decide([h2])
    assert not h2.edge


def test_carry_collects_funding():
    _, f = _perps(2, False)
    make = R.carry_series({"BTCUSDT": f["C0USDT"], "ETHUSDT": f["C1USDT"]}, CAL)
    daily, trades, idx = make(False, 1.0)
    assert daily.mean() == pytest.approx(0.0001, abs=3e-5)


def test_btc_lead_planted():
    rng = np.random.default_rng(3)
    n = 24 * 365 * 6
    t = ms(2019, 1, 1) + np.arange(n) * H
    rb = rng.normal(0, 0.006, n)
    hours = {"BTCUSDT": {"t": t, "o": np.ones(n), "c": np.exp(rb)}}
    sd = pd.Series(rb).rolling(720, min_periods=500).std().shift(1).to_numpy()
    sig = np.where(np.abs(rb) > 1.5 * sd, np.sign(rb), 0)
    for i in range(19):
        ra = rng.normal(0, 0.008, n)
        ra[1:] += 0.008 * sig[:-1]                                         # alts follow BTC's big hours
        hours[f"A{i}USDT"] = {"t": t, "o": np.ones(n), "c": np.exp(ra)}
    h = R.event_hyp("L1", "x", "s", CAL, R.btc_lead_events(hours, CAL), 0.0012, "both", ann=365, min_div=19)
    decide([h])
    assert h.edge


# ------------------------------------------------------------------ stock events
def test_insider_signals_and_hold_events():
    purchases = [(20190301, "ABC", "o1", 5e4, False), (20190305, "ABC", "o2", 5e4, False),
                 (20190308, "ABC", "o3", 5e4, False), (20190401, "XYZ", "o9", 2e5, True),
                 (20190301, "QQQ", "o1", 5e4, False), (20190320, "QQQ", "o2", 5e4, False), (20190330, "QQQ", "o3", 1, 0)]
    clusters, bosses = R.insider_signals(purchases)
    assert clusters == [(20190308, "ABC", 1)] and bosses == [(20190401, "XYZ", 1)]
    cal = [int(x) for x in pd.bdate_range("2019-01-01", "2019-12-31").strftime("%Y%m%d")]
    px = {d: 10.0 + k * 0.1 for k, d in enumerate(cal)}
    ohlc = {"ABC": (px, px), "SPY": ({d: 100.0 for d in cal}, {d: 101.0 for d in cal})}
    ev = R.hold_events(clusters + [(20190311, "ABC", 1)], ohlc, ohlc["SPY"], cal)
    k = cal.index(20190311)
    assert len(ev) == 1 and ev[0]["day"] == 20190311 and ev[0]["exit"] == px[cal[k + 19]]   # next session; dedupe
    assert ev[0]["bench"] == pytest.approx(0.01)


def test_earnings_gap_signals():
    cal = [20200102, 20200103, 20200106]
    ohlc = {"AAA": ({20200103: 105.0}, {20200102: 100.0}), "BBB": ({20200103: 97.0}, {20200102: 100.0})}
    ev = {(20200103, "AAA"): ["8-K items 2.02"], (20200103, "BBB"): ["8-K items 2.02,9.01"],
          (20200103, "CCC"): ["8-K items 5.02"]}
    ups, downs = R.earnings_gap_signals(ev, ohlc, cal)
    assert ups == [(20200103, "AAA", 1)] and downs == [(20200103, "BBB", 1)]


# ------------------------------------------------------------------ the reel
def _reel_grids(plant):
    sp = make_bars(seed=31, start=date(2016, 1, 4), end=date(2025, 12, 31), steps_per_min=1)
    ief = make_bars(seed=32, start=date(2016, 1, 4), end=date(2025, 12, 31), steps_per_min=1, daily_vol=0.004)
    q = make_bars(seed=33, start=date(2016, 1, 4), end=date(2025, 12, 31), steps_per_min=1, daily_vol=0.006)
    q = q.copy()
    lr = np.log(sp["close"].to_numpy())
    noise = np.log(q["close"].to_numpy())
    noise = noise - noise[0]
    resid = np.zeros(len(noise))
    eps = np.diff(noise, prepend=noise[0])
    for i in range(1, len(eps)):                                            # residual decays fast when planted
        resid[i] = (0.2 if plant else 1.0) * resid[i - 1] + eps[i]
    qc = np.exp(1.2 * (lr - lr[0]) + resid) * 100
    q["close"] = qc
    q["open"] = np.r_[qc[0], qc[:-1]]
    q["high"], q["low"] = np.maximum(q["open"], qc), np.minimum(q["open"], qc)
    return {"SPY": build_grid("SPY", sp, 5), "QQQ": build_grid("QQQ", q, 5), "IEF": build_grid("IEF", ief, 5)}


def test_reel_pairs_planted_vs_noise():
    g = _reel_grids(True)
    cal = g["SPY"].days
    h = R.series_hyp("R1", "x", "s", cal, R.reel_pairs(g, cal, 1, costs=(0, 0)))
    decide([h])
    assert h.dev["mean_bp"] > 0 and h.dev["t"] > 3
    g2 = _reel_grids(False)
    h2 = R.series_hyp("R1", "x", "s", cal, R.reel_pairs(g2, cal, 1, costs=(0.5e-4, 0.5e-4)))
    decide([h2])
    assert not h2.edge


# ------------------------------------------------------------------ TimesFM plumbing
def test_timesfm_forecast_cache_positions_pnl(tmp_path):
    rng = np.random.default_rng(5)
    lp = np.cumsum(rng.normal(0, 0.01, 900))
    calls = {"n": 0}

    def fake_fc(batch):
        calls["n"] += 1
        last = np.array([b[-1] for b in batch])
        return last + 0.001, last - 0.002, last + 0.004
    path = str(tmp_path / "f.npz")
    f = T.forecasts(lp, fake_fc, path, start=0, batch=100, log=lambda s: None)
    assert np.isnan(f["p"][: T.CONTEXT]).all() and np.isfinite(f["p"][T.CONTEXT:]).all()
    n = calls["n"]
    T.forecasts(lp, fake_fc, path, start=0, batch=100, log=lambda s: None)
    assert calls["n"] == n                                                   # cached
    pos = T.positions(lp, f)
    assert (pos[T.CONTEXT:] == 1).all() and (pos[: T.CONTEXT] == 0).all()
    assert (T.positions(lp, f, confident=True)[T.CONTEXT:] == 0).all()       # band straddles the last price
    p = T.pnl(lp, pos, 0.001)
    assert p[T.CONTEXT] == pytest.approx(np.exp(lp[T.CONTEXT] - lp[T.CONTEXT - 1]) - 1 - 0.001)


def test_timesfm_unpack_shapes():
    p, lo, hi = T._unpack(np.ones((3, 1)), np.arange(3 * 1 * 10, dtype=float).reshape(3, 1, 10))
    assert lo[0] == 1 and hi[0] == 9


# ------------------------------------------------------------------ the whole round, faked
def test_round4_full_run(monkeypatch, tmp_path):
    from test_edge_e2e import FakeAlpaca
    import bot.edge.fetch as F
    import bot.edge.r4_data as D
    import bot.edge.round4 as R4
    api = FakeAlpaca()
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    monkeypatch.setattr(F.Fetcher, "_stock", lambda self, *a: api.stock(*a))
    monkeypatch.setattr(F.Fetcher, "check_sip", lambda self: None)
    monkeypatch.setattr(F.Fetcher, "stock_list", lambda self: [f"S{chr(65 + i)}" for i in range(12)])
    monkeypatch.setattr(F.Fetcher, "sec_8k", lambda self, syms, ua: {s: [("2021-02-03T21:05:00.000Z", "2.02")]
                                                                     for s in syms})
    perps, funds = _perps(4, False)
    first = {"NEWUSDT": {"t": ms(2021, 3, 1) + np.arange(400) * H, "o": np.ones(400), "h": np.ones(400),
                         "l": np.ones(400), "c": np.ones(400) * 0.99, "qv": np.ones(400)}}
    monkeypatch.setattr(D.R4Data, "perp_symbols", lambda self: ["NEWUSDT"])
    monkeypatch.setattr(D.R4Data, "perp_first_hours", lambda self, s: first[s])
    monkeypatch.setattr(D.R4Data, "funding", lambda self, s: funds.get(s.replace("BTC", "C0").replace("ETH", "C1"),
                                                                         funds["C2USDT"]))
    monkeypatch.setattr(D.R4Data, "perp_daily", lambda self, s: perps["C3USDT"])
    monkeypatch.setattr(D.R4Data, "hl_coins", lambda self: [])
    monkeypatch.setattr(D.R4Data, "delistings", lambda self: [])
    n = 24 * 400
    hrs = {"t": ms(2020, 1, 1) + np.arange(n) * H, "o": np.ones(n), "c": np.exp(np.random.default_rng(1).normal(0, .01, n))}
    monkeypatch.setattr(D.R4Data, "spot_hours", lambda self, s: hrs)
    monkeypatch.setattr(D.R4Data, "insider_purchases", lambda self: [(20210303, "SA", "a", 5e4, False),
                                                                      (20210304, "SA", "b", 5e4, False),
                                                                      (20210305, "SA", "c", 2e5, True)])
    monkeypatch.setattr(D.R4Data, "cik_tickers", lambda self: {1: "SB"})
    monkeypatch.setattr(D.R4Data, "activist_13d", lambda self: [(20210310, 1)])
    monkeypatch.setattr(R4.T, "load_model", lambda cache, log: (None, "not in tests"))
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "me@example.com")
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    R4.main()
    rep = (tmp_path / "edge4_report.txt").read_text()
    assert "ROUND 4" in rep and "STILL RUNNING" not in rep
    for rid in ("P1", "F1", "F3", "L1", "S1", "S4", "S6", "I1", "I2", "A1", "E1", "E3", "R1"):
        assert f"  {rid}" in rep, (rid, rep[:3000])
    assert "D  delistings: skipped" in rep and "T  TimesFM: skipped" in rep
