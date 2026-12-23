"""Round 6: filing-text checks, split detection, tender parsing, funding-gap logic, ASX tax-year picks, award
matching, spin-off timing, the free-data parsers, and a full faked run."""
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from bot.edge import r4_rules as R                                            # noqa: E402
from bot.edge import r6_rules as S                                            # noqa: E402
from bot.edge.r6_data import R6Data                                           # noqa: E402
from bot.edge.run import decide                                                # noqa: E402


def bdays(a="2016-01-04", b="2025-12-31"):
    return np.array([int(x) for x in pd.bdate_range(a, b).strftime("%Y%m%d")])


# ------------------------------------------------------------------ reverse splits
def test_round_up_wording():
    assert S.says_round_up("No fractional shares will be issued; instead fractional shares will be rounded up to "
                           "the nearest whole share.")
    assert S.says_round_up("each fractional share will be rounded up to the next whole share")
    assert not S.says_round_up("Fractional shares will not be rounded up to the nearest whole share; cash in lieu.")
    assert not S.says_round_up("holders will receive cash in lieu of fractional shares")


def test_find_reverse_split_and_events():
    days = list(bdays("2024-01-02", "2024-03-29"))
    bars = {}
    for i, d in enumerate(days):
        raw = 0.50 if i < 30 else 9.0                                          # 1-for-20 split on day 30
        bars[int(d)] = (raw * (1.01 if i == 30 else 1), raw, 0.50 * 20 if i < 30 else 9.0)
    sp = S.find_reverse_split(bars, days[0])
    assert sp[0] == days[30] and sp[1] == pytest.approx(20) and sp[2] == 0.50
    assert sp[3] == pytest.approx(9.09) and sp[4] == 9.0
    ev = S.round_up_events([sp], "open")
    assert ev[0]["dollars"] == pytest.approx(9.09 - 0.50 - 3.0) and ev[0]["exit"] == pytest.approx(9.09 - 3.0)
    flat = {int(d): (1.0, 1.0, 1.0) for d in days}
    assert S.find_reverse_split(flat, days[0]) is None


# ------------------------------------------------------------------ odd-lot tenders
def test_parse_tender():
    dutch = ("The Company is offering to purchase shares at a price not greater than $25.00 nor less than $22.50 per "
             "share. The offer will expire at 5:00 P.M., New York City time, on March 14, 2025, unless extended.")
    assert S.parse_tender(dutch) == (22.50, 20250314, "dutch")
    fixed = "to purchase up to 1,000,000 shares at a purchase price of $12.75 per share, net to the seller in cash"
    assert S.parse_tender(fixed) == (12.75, None, "fixed")
    assert S.parse_tender("nothing useful here") is None


def test_odd_lot_events_premium_and_payment():
    cal = bdays("2025-01-02", "2025-04-30")
    oc = {"AAA": ({}, {int(d): 20.0 for d in cal}), "BBB": ({}, {int(d): 20.0 for d in cal})}
    ev = S.odd_lot_events([(20250110, "AAA", 22.5, 20250314), (20250110, "BBB", 20.1, None)], oc, cal)
    assert len(ev) == 1 and ev[0]["sym"] == "AAA"                              # BBB's 0.5% premium isn't enough
    assert ev[0]["day"] == 20250113 and ev[0]["dollars"] == pytest.approx(99 * 2.5 - 3)
    assert ev[0]["paid"] == 20250314


# ------------------------------------------------------------------ funding gap
def _fund(start, n, rate_fn, step_h):
    t = start + np.arange(n) * step_h * 3_600_000
    return {"t": t.astype(np.int64), "r": np.array([rate_fn(k) for k in range(n)], float)}


def test_cross_funding_earns_planted_gap_not_noise():
    start = int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    cal = np.array([int(x) for x in pd.date_range("2023-01-01", "2026-06-30").strftime("%Y%m%d")])
    days = len(cal)
    rng = np.random.default_rng(1)
    bn = _fund(start, days * 3, lambda k: 0.0001, 8)
    hl = _fund(start, days * 24, lambda k: 0.0001 / 8 + 0.00002 + rng.normal(0, 0.000005), 1)  # HL pays ~0.048%/day more
    h = R.series_hyp("X1", "x", "s", cal, S.cross_funding_series({"BTC": (bn, hl)}, cal), kind="ls", ann=365,
                     split=R.HL_SPLIT)
    decide([h])
    assert h.edge, (h.dev, h.hold)
    hl2 = _fund(start, days * 24, lambda k: 0.0001 / 8 + rng.normal(0, 0.000005), 1)
    d, _, _ = S.cross_funding_series({"BTC": (bn, hl2)}, cal)(False, 1.0)
    assert abs(d.sum()) < 0.01                                                  # no gap: (almost) never trades


# ------------------------------------------------------------------ ASX tax-year
def test_asx_tax_losers_picked_and_benchmarked():
    days = [int(x) for x in pd.bdate_range("2016-06-01", "2017-08-31").strftime("%Y%m%d")]
    prices = {}
    for i in range(60):
        drop = 0.5 if i < 6 else 1.0                                           # six big losers
        p = {}
        for d in days:
            px = 1.0
            if 20160701 <= d <= 20170615:
                px = 1.0 - (1 - drop) * min(1, (d - 20160701) / 10000)
            elif d > 20170615:
                px = drop * (1.2 if d >= 20170720 and i < 6 else 1.0)
            p[d] = (px, 1_000_000)
        prices[f"C{i:02d}"] = p
    ev = S.asx_tax_events(prices, [2017])
    picked = {e["sym"] for e in ev}
    assert picked == {f"C{i:02d}" for i in range(6)}
    assert ev[0]["day"] == 20170626 and ev[0]["exit"] / ev[0]["entry"] == pytest.approx(1.2)
    assert ev[0]["bench"] == pytest.approx(6 * 0.2 / 60)


# ------------------------------------------------------------------ contracts / spin-offs
def test_award_matching_and_size_filter():
    titles = {1: ("ACME", "Acme Defense Corp."), 2: ("BIG", "Big Aerospace Inc"), 3: ("XX", "Co")}
    aw = [(20240301, "ACME DEFENSE CORPORATION", 50e6), (20240301, "Unknown LLC", 9e9),
          (20240301, "BIG AEROSPACE, INC.", 40e6)]
    m = S.match_awards(aw, titles)
    assert m == [(20240301, "ACME", 50e6), (20240301, "BIG", 40e6)]
    days = bdays("2023-11-01", "2024-02-29")
    ohlcv = {"ACME": {int(d): (10.0, 100_000) for d in days},                   # $1M/day -> 50x
             "BIG": {int(d): (100.0, 1_000_000) for d in days}}                 # $100M/day -> 0.4x
    assert S.award_signals(m, ohlcv) == [(20240308, "ACME", 1)]


def test_spinoff_signal_timing():
    cal = bdays("2024-01-02", "2024-12-31")
    sig = S.spinoff_signals([(20240105, 7), (20240106, 7), (20240110, 8)], {7: "SPIN", 8: "OLD"},
                            {"SPIN": 20240301, "OLD": 20100101}, cal=cal)
    k = list(cal).index(20240301)
    assert sig == [(int(cal[k + 20]), "SPIN", 1)]                                # OLD started trading long before


# ------------------------------------------------------------------ parsers
def test_r6data_parsers(tmp_path, monkeypatch):
    d = R6Data(str(tmp_path), log=lambda s: None, sec_agent="me x@y.com", alpaca=("k", "s"), sleep=lambda s: None)
    page = lambda n, start: json.dumps({"hits": {"hits": [{"_id": f"0001-24-{start + i:06d}:doc{i}.htm",
                                                           "_source": {"ciks": ["0000000042"], "display_names": ["ACME (ACME)"],
                                                                       "file_date": "2024-03-05", "form": "8-K"}}
                                                          for i in range(n)]}})
    calls = []

    def req(url, body=None, headers=None, tries=3, pause=0.12, binary=False):
        calls.append(url)
        if "efts.sec.gov" in url:
            if "startdt=2024" not in url:
                return page(0, 0)
            return page(100, 0) if "from=0" in url else page(5, 100)
        if "Archives/edgar/data" in url:
            return "<html><p>Fractional shares&nbsp;will be <b>rounded up</b></p></html>"
        if "full-index" in url:
            return "10-12B    SPINCO INC    123456    2024-02-01    edgar/x.txt\n10-12B/A  X  9  2024-02-02  y\n"
        if "usaspending" in url:
            pg = body["page"]
            return json.dumps({"results": [{"Recipient Name": "ACME CORP", "Start Date": "2024-03-01",
                                            "Award Amount": 3e7}], "page_metadata": {"hasNext": pg < 2}})
        if "finance.yahoo" in url:
            return json.dumps({"chart": {"result": [{"timestamp": [1704150000, 1704236400], "meta": {"gmtoffset": 36000},
                                                     "indicators": {"quote": [{"close": [1, 2], "volume": [10, 20]}],
                                                                    "adjclose": [{"adjclose": [0.9, 1.8]}]}}]}})
        if "asx" in url:
            return "Company name,ASX code,GICS\n" + "\n".join(f"Co {i},A{i:02d},X" for i in range(10)) + "\n" + \
                "\n".join(f"Co,{c}{d}{e},X" for c in "BCDEFGH" for d in "ABCDEFGHIJ" for e in "ABCDEFGHIJ")
        if "data.alpaca.markets" in url:
            adj = "raw" if "adjustment=raw" in url else "split"
            return json.dumps({"bars": {"ACME": [{"t": "2024-03-05T05:00:00Z", "o": 1.0, "c": 1.1 if adj == "raw" else 22.0}]}})
        raise AssertionError(url)
    monkeypatch.setattr(d, "_req", req)
    hits = d.fts('"rounded up"', "8-K", first_year=2024)
    assert len(hits) == 105 and hits[0]["cik"] == 42 and hits[0]["date"] == 20240305 and hits[0]["file"] == "doc0.htm"
    assert "rounded up" in d.doc_text(42, "0001-24-000001", "doc1.htm") and "<b>" not in d.doc_text(42, "0001-24-000001", "doc1.htm")
    assert d.form_filings("10-12B", first_year=2024)[0] == (20240201, 123456)
    aw = d.contract_awards(first_fy=2024)
    assert aw[0] == (20240301, "ACME CORP", 3e7) and len([a for a in aw if a[0] == 20240301]) >= 2
    y = d.yahoo_daily("BHP.AX")
    assert y == {20240102: (0.9, 10.0), 20240103: (1.8, 20.0)}
    assert len(d.asx_codes()) > 500
    assert d.daily_raw_adj("ACME", "2024-03-01", "2024-03-10") == {20240305: (1.0, 1.1, 22.0)}
    fund = d.hl_funding_series(lambda body: [{"time": 1700000000000 + i, "fundingRate": "0.0001"} for i in range(3)]
                               if body["startTime"] < 1700000000000 else [], "BTC")
    assert len(fund["t"]) == 3


# ------------------------------------------------------------------ whole round, faked
def test_round6_full_run(monkeypatch, tmp_path):
    from test_edge_e2e import FakeAlpaca
    import bot.edge.fetch as Fe
    import bot.edge.r4_data as D4
    import bot.edge.r6_data as D6
    import bot.edge.round6 as R6
    api = FakeAlpaca()
    rng = np.random.default_rng(4)
    monkeypatch.setattr(Fe.time, "sleep", lambda s: None)
    monkeypatch.setattr(Fe.Fetcher, "_stock", lambda self, *a: api.stock(*a))
    monkeypatch.setattr(Fe.Fetcher, "check_sip", lambda self: None)
    stocks = [f"S{chr(65 + i)}" for i in range(12)]
    titles = {100 + i: (s, f"{s} Holdings Inc") for i, s in enumerate(stocks)}
    monkeypatch.setattr(D6.R6Data, "company_titles", lambda self: titles)
    cal = bdays("2016-01-04", "2026-11-30")

    def fts(self, q, forms, first_year=2016):
        return [{"adsh": f"a{i}", "file": "f.htm", "cik": 100 + i % 12, "name": "", "date": int(cal[60 * i + 10]),
                 "form": forms.split(",")[0]} for i in range(40)]
    monkeypatch.setattr(D6.R6Data, "fts", fts)
    text_ru = "fractional shares will be rounded up to the nearest whole share"
    text_to = "price not greater than $30.00 nor less than $26.00 per share. The offer will expire at 5 p.m. on June 1, 2030"
    monkeypatch.setattr(D6.R6Data, "doc_text", lambda self, c, a, f: text_ru + " " + text_to)

    def raw_adj(self, sym, s, e):
        days = [int(x) for x in pd.bdate_range(s, e).strftime("%Y%m%d")]
        return {d: ((1.0, 1.0, 20.0) if i < 30 else (19.0 * (1 + rng.normal(0, .05)), 19.0, 19.0))
                for i, d in enumerate(days)}
    monkeypatch.setattr(D6.R6Data, "daily_raw_adj", raw_adj)
    monkeypatch.setattr(D6.R6Data, "form_filings", lambda self, form, first_year=2016: [(int(cal[200 * i]), 100 + i)
                                                                                         for i in range(12)])
    monkeypatch.setattr(D6.R6Data, "contract_awards", lambda self, first_fy=2016, min_amount=25e6: [
        (int(cal[30 * i + 70]), f"{stocks[i % 12]} HOLDINGS INC", 5e9) for i in range(80)])
    asx_days = [int(x) for x in pd.bdate_range("2015-06-01", "2026-08-31").strftime("%Y%m%d")]
    monkeypatch.setattr(D6.R6Data, "asx_codes", lambda self: [f"A{i:02d}" for i in range(250)])
    monkeypatch.setattr(D6.R6Data, "yahoo_daily", lambda self, sym: {d: (float(1 + 0.3 * np.sin(i / 50 + hash(sym) % 7)),
                                                                          1e6) for i, d in enumerate(asx_days)})
    t = np.arange(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000,
                  datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp() * 1000, 8 * 3_600_000).astype(np.int64)
    monkeypatch.setattr(D4.R4Data, "funding", lambda self, s: {"t": t, "r": rng.normal(0.0001, 0.0001, len(t))})
    th = np.arange(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000,
                   datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp() * 1000, 3_600_000).astype(np.int64)
    monkeypatch.setattr(D6.R6Data, "hl_funding_series", lambda self, post, coin: {"t": th, "r": rng.normal(0.0000125, 0.00002, len(th))})
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "me@example.com")
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    R6.main()
    rep = (tmp_path / "edge6_report.txt").read_text()
    assert "ROUND 6" in rep and "STILL RUNNING" not in rep
    for rid in ("R1", "R2", "O1", "X1", "N1", "G1", "A1"):
        assert f"  {rid} " in rep or f"  {rid}  " in rep, (rid, rep[:4000])
    assert "skipped" not in rep, rep[-2000:]
