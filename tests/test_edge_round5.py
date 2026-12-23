"""Round 5: each rule does what it says, uses nothing from the future, planted effects are found (and noise
isn't), the free-data parsers read the real formats, and the whole round runs end to end on fakes."""
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from bot.edge import r4_rules as R                                            # noqa: E402
from bot.edge import r4b_rules as X                                           # noqa: E402
from bot.edge import r5_rules as F                                            # noqa: E402
from bot.edge.r5_data import R5Data, auction_kind, parse_sp500               # noqa: E402
from bot.edge.run import SPLIT, decide                                         # noqa: E402

H = 3_600_000


def bdays(a="2016-01-04", b="2025-12-31"):
    return np.array([int(x) for x in pd.bdate_range(a, b).strftime("%Y%m%d")])


def ms(dt):
    return int(dt.timestamp() * 1000)


# ------------------------------------------------------------------ weather
def test_climatology_uses_prior_years_only():
    days = np.array([int(x) for x in pd.date_range("2016-01-01", "2019-12-31").strftime("%Y%m%d")])
    vals = np.where(days // 10000 == 2019, 100.0, 1.0)                     # 2019 is wildly different
    clim = F.climatology(days, vals)
    k = list(days).index(20190615)
    assert np.isnan(clim[list(days).index(20160615)])                       # no prior years yet
    assert clim[k] == pytest.approx(1.0)                                    # 2019 never sees itself


def test_weather_signal_uses_yesterdays_weather_and_season():
    wd = np.array([20240414, 20240415, 20240416, 20240501])
    score = np.array([5.0, 20.0, 5.0, 5.0])
    cal = [20240415, 20240416, 20240417, 20240502, 20240610]
    got = F.weather_signal_days(wd, score, (415, 531), lambda v: v < 10, cal)
    assert got == [20240415, 20240417, 20240502]       # each reads the day before; 0416 reads 0415's 20
    assert F.weather_signal_days(wd, score, (1101, 331), lambda v: v < 10, cal) == []   # out of season


def test_window_path_no_overlap_and_returns():
    days = np.arange(20)
    c = 100 * np.cumprod(np.r_[1, np.full(19, 1.01)])
    p, _, mkt = F.window_path(days, c, [2, 4, 9], side=1, hold=5)
    assert p.n_trades == 2                                                   # day 4 overlaps the first
    assert p.ret[3:8].sum() == pytest.approx(5 * 0.01) and p.cost[2] == 1 and p.cost[7] == 1
    s, _, _ = F.window_path(days, c, [2], side=-1, hold=5)
    assert s.ret[3:8].sum() == pytest.approx(-0.05) and s.expo[3] == -1


# ------------------------------------------------------------------ crypto
def _hours(start, n, price_fn):
    t = ms(start) + np.arange(n) * H
    c = np.array([price_fn(k) for k in range(n)], float)
    o = np.r_[c[0], c[:-1]]
    return {"t": t.astype(np.int64), "o": o, "h": np.maximum(o, c) * 1.0005, "l": np.minimum(o, c) * 0.9995, "c": c}


@pytest.mark.parametrize("month", [1, 7])                                  # CST and CDT
def test_cme_gap_fills_toward_friday(month):
    start = datetime(2024, month, 1, tzinfo=timezone.utc)
    fri = datetime(2024, month, 5 if month == 1 else 5, 16, tzinfo=F.CT)
    while fri.weekday() != 4:
        fri += timedelta(days=1)
    kf = (ms(fri) - ms(start)) // H - 1
    ks = kf + 1 + 49                                                         # Sunday 17:00 CT
    path = lambda k: 100.0 if k <= kf else (103.0 if k < ks + 10 else 99.0)   # weekend pump, then back down
    hrs = _hours(start, 24 * 40, path)
    ev = [e for e in F.cme_gap_events(hrs) if e["entry"] == pytest.approx(103.0)]
    assert len(ev) == 1 and ev[0]["side"] == -1
    assert ev[0]["exit"] == pytest.approx(100.0)                             # filled at Friday's price


def test_coinbase_premium_planted_vs_noise():
    rng = np.random.default_rng(1)
    n = 24 * 365 * 8
    start = datetime(2018, 1, 1, tzinfo=timezone.utc)
    prem = rng.normal(0, 0.001, n)
    spikes = rng.random(n) < 0.01
    prem[spikes] += 0.006
    r = rng.normal(0, 0.004, n)
    for k in np.where(spikes)[0]:
        r[k + 1:k + 25] += 0.0012                                           # US demand leads Binance
    bc = 10000 * np.exp(np.cumsum(r))
    bn = {"t": ms(start) + np.arange(n) * H, "o": np.r_[bc[0], bc[:-1]], "c": bc}
    cb = {"t": bn["t"], "c": bc * (1 + prem)}
    cal = F.ymd(start) and np.array([int(x) for x in pd.date_range(start, periods=365 * 8).strftime("%Y%m%d")])
    h = R.event_hyp("C2", "x", "s", cal, F.coinbase_premium_events(cb, bn), 0.0012, "both", ann=365,
                    split=SPLIT["crypto"])
    decide([h])
    assert h.edge, (h.dev, h.hold)
    cb2 = {"t": bn["t"], "c": bc * (1 + rng.normal(0, 0.001, n))}
    bn2 = {"t": bn["t"], "o": bn["o"], "c": bc}
    h2 = R.event_hyp("C2", "x", "s", cal, F.coinbase_premium_events(cb2, bn2), 0.0012, "both", ann=365,
                     split=SPLIT["crypto"])
    decide([h2])
    assert not h2.edge


def test_funding_hour_trades_the_hour_before_settlement():
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    hrs = _hours(start, 48, lambda k: 100 + k)
    f = {"t": np.array([ms(start) + 8 * H, ms(start) + 16 * H, ms(start) + 24 * H], np.int64) + 37,
         "r": np.array([0.001, 0.0001, -0.002])}
    ev = F.funding_hour_events({"X": hrs}, {"X": f})
    assert len(ev) == 1                                                      # only the first rate is extreme
    assert ev[0]["side"] == -1 and ev[0]["entry"] == hrs["o"][15] and ev[0]["exit"] == hrs["c"][15]


# ------------------------------------------------------------------ flows / auctions / earnings
def test_month_end_trades_against_the_months_winner():
    cal = bdays("2024-01-02", "2024-03-29")
    k_feb_end = max(i for i, d in enumerate(cal) if d // 100 == 202402)
    spy = {int(d): 100 * (1.004 ** i) for i, d in enumerate(cal)}          # stocks up ~8%/month
    tlt = {int(d): 100.0 for d in cal}
    ev = F.month_end_events(cal, spy, tlt)
    feb = [e for e in ev if e["day"] // 100 == 202402]
    assert feb and feb[0]["side"] == -1
    assert feb[0]["day"] == cal[k_feb_end - 2]                              # last 3 sessions
    assert feb[0]["exit"] == pytest.approx(1 + (1.004 ** 3 - 1))


def test_auction_windows_and_reopenings():
    cal = bdays("2024-01-02", "2024-03-29")
    c = {int(d): float(i) + 100 for i, d in enumerate(cal)}
    au = [(20240207, "10y"), (20240208, "30y"), (20240312, "10y")]
    pre = F.auction_events(cal, c, au, pre=True)
    post = F.auction_events(cal, c, au, pre=False)
    assert len(pre) == 2                                                     # the 30y two days later is merged
    k = list(cal).index(20240207)
    assert pre[0]["entry"] == c[cal[k - 6]] and pre[0]["exit"] == c[cal[k - 1]] and pre[0]["side"] == -1
    assert post[0]["entry"] == c[20240207] and post[0]["exit"] == c[cal[k + 5]]
    assert auction_kind({"security_term": "9-Year 10-Month"}) == "10y"
    assert auction_kind({"security_term": "29-Year 11-Month"}) == "30y"
    assert auction_kind({"security_term": "2-Year"}) is None


def test_expected_earnings_date():
    cal = bdays("2020-01-02", "2021-12-31")
    sig = F.expected_earnings_signals({(20200428, "AAA"): ["8-K 2.02"], (20200428, "BBB"): ["8-K 5.02"]}, cal)
    k = int(np.searchsorted(cal, 20210427))                                  # 2020-04-28 + 364 days
    assert sig == [(int(cal[k - 4]), "AAA", 1)]


# ------------------------------------------------------------------ Wikipedia parsing
PAGE = """
<table class="wikitable sortable" id="constituents"><tr><th>Symbol</th><th>Security</th></tr>
<tr><td><a href="x">MMM</a></td><td><a href="/wiki/3M" title="3M">3M</a></td></tr>
<tr><td><a href="x">BRK.B</a></td><td><a href="/wiki/Berkshire_Hathaway" title="B">Berkshire Hathaway</a></td></tr>
</table>
<table class="wikitable sortable" id="changes"><tr><th>Date</th><th>Added</th></tr>
<tr><td rowspan="2">December 22, 2025</td><td>NEWA</td><td>New A Inc</td><td>OLDA</td><td>Old A</td><td>r</td></tr>
<tr><td>NEWB</td><td>New B</td><td>OLDB</td><td>Old B</td><td>r</td></tr>
<tr><td>March 18, 2024</td><td>SMCI</td><td>Super Micro</td><td></td><td></td><td>r</td></tr>
</table>"""


@pytest.mark.parametrize("strip_ids", [False, True])
def test_parse_sp500(strip_ids):
    page = PAGE.replace(' id="constituents"', "").replace(' id="changes"', "") if strip_ids else PAGE
    cons, ch, _ = parse_sp500(page)
    assert cons == {"MMM": "3M", "BRK-B": "Berkshire_Hathaway"}
    assert ch == [(20251222, "NEWA", "OLDA"), (20251222, "NEWB", "OLDB"), (20240318, "SMCI", "")]


def test_index_change_signal_is_the_session_before():
    cal = bdays("2024-03-01", "2024-03-29")
    assert F.sp_change_signals([(20240318, "SMCI", "")], cal, "add") == [(20240315, "SMCI", 1)]
    assert F.sp_change_signals([(20240318, "SMCI", "")], cal, "remove") == []


# ------------------------------------------------------------------ pairs / short volume / attention
def test_pairs_planted_profit_and_share_classes_skipped():
    rng = np.random.default_rng(2)
    cal = bdays("2016-01-04", "2021-12-31")
    n = len(cal)
    common = np.cumsum(rng.normal(0, 0.01, n))
    sp = np.zeros(n)
    for k in range(1, n):
        sp[k] = 0.85 * sp[k - 1] + rng.normal(0, 0.01)
    closes = {"AAA": np.exp(common + sp), "BBB": np.exp(common - sp), "GOOG": np.exp(common * 0.3),
              "GOOGL": np.exp(common * 0.3 + 1e-6)}
    for i in range(12):
        closes[f"Z{i}"] = np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    cd = {s: dict(zip(map(int, cal), v * 50)) for s, v in closes.items()}
    ev = F.pairs_events(cal, cd, n_pairs=1)
    assert len(ev) >= 10 and np.mean([e["exit"] - 1 for e in ev]) > 0.005    # the mean-reverting pair pays
    assert F._same_company("GOOG", "GOOGL") and F._same_company("BRK-A", "BRK-B")
    assert not F._same_company("AMD", "AMAT")


def test_short_volume_basket():
    cal = bdays("2024-01-01", "2024-03-29")
    syms = [f"S{i}" for i in range(40)]
    sv = {int(d): {s: 0.2 + 0.01 * i for i, s in enumerate(syms)} for d in cal}
    opens = {s: {int(d): 100.0 for d in cal} for s in syms}
    closes = {s: {int(d): 100.0 * (1.02 if i < 15 else 1.0) for d in cal} for i, s in enumerate(syms)}
    ev = F.short_volume_events(cal, sv, opens, closes)
    assert ev and all(e["exit"] == pytest.approx(1.02) for e in ev)        # least-shorted beat most-shorted


def test_attention_spike_uses_prior_median():
    days = [int(x) for x in pd.date_range("2024-01-01", periods=100).strftime("%Y%m%d")]
    views = {d: 1000 for d in days}
    views[days[80]] = 5000
    views[days[81]] = 3000
    assert F.attention_signals(views, "AAA") == [(days[80], "AAA", 1)]


# ------------------------------------------------------------------ ML
def test_ridge_has_no_lookahead_and_finds_planted_autocorrelation():
    rng = np.random.default_rng(3)
    cal = bdays("2010-01-04", "2025-12-31")
    r = np.zeros(len(cal))
    for k in range(1, len(cal)):
        r[k] = -0.3 * r[k - 1] + rng.normal(0, 0.01)                         # strong daily reversal
    c = {int(d): v for d, v in zip(cal, 100 * np.exp(np.cumsum(r)))}
    make = F.ridge_series(cal, c, 0.5e-4)
    d1, _, _ = make(False, 1.0)
    i2020 = int(np.searchsorted(cal, 20200101))
    assert d1[i2020:].mean() > 0.001
    c2 = dict(c)
    for d in cal[cal >= 20210101]:
        c2[int(d)] = c[int(d)] * 1.5                                          # rewrite the future
    d2, _, _ = F.ridge_series(cal, c2, 0.5e-4)(False, 1.0)
    i2021 = int(np.searchsorted(cal, 20210101))
    assert np.allclose(d1[:i2021], d2[:i2021])


# ------------------------------------------------------------------ data parsers
def test_r5data_parsers(tmp_path, monkeypatch):
    d = R5Data(str(tmp_path), log=lambda s: None, sleep=lambda s: None)
    cb_rows = [[1704067200 + 3600 * i, 99 + i, 101 + i, 100 + i, 100.5 + i, 5] for i in range(3)]
    finra = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20240102|AAA|40|0|100|B,Q,N\n20240102|ZZZ|1|0|2|Q"
    pv = {"items": [{"timestamp": "2024010100", "views": 12}, {"timestamp": "2024010200", "views": 30}]}
    auc = {"data": [{"auction_date": "2024-02-07", "security_term": "10-Year"},
                    {"auction_date": "2024-02-08", "security_term": "29-Year 11-Month"},
                    {"auction_date": "2024-02-06", "security_term": "3-Year"}]}
    wx = {"daily": {"time": ["2024-01-01", "2024-01-02"], "temperature_2m_mean": [1.0, None],
                    "temperature_2m_max": [5.0, 6.0]},
          "hourly": {"time": [f"2024-01-01T{h:02d}:00" for h in range(24)] + ["2024-01-02T00:00"],
                     "soil_temperature_0_to_7cm": [2.0] * 24 + [9.0]}}

    def get(url, binary=False, tries=3, pause=0.1):
        if "coinbase" in url:
            return json.dumps(cb_rows if "2024-01-01T00" in url else [])
        if "finra" in url:
            return finra
        if "pageviews" in url:
            return json.dumps(pv)
        if "fiscaldata" in url:
            return json.dumps(auc)
        if "open-meteo" in url:
            return json.dumps(wx)
        raise AssertionError(url)
    monkeypatch.setattr(d, "_get", get)
    cb = d.coinbase_hours("BTC-USD", start=datetime(2024, 1, 1, tzinfo=timezone.utc))
    assert cb["t"][0] == 1704067200000 and cb["o"][0] == 100 and cb["h"][0] == 101 and cb["l"][0] == 99
    assert d.short_volume([20240102], ["AAA"]) == {20240102: {"AAA": 0.4}}
    assert d.pageviews("Apple Inc.") == {20240101: 12, 20240102: 30}
    assert d.auctions() == [(20240207, "10y"), (20240208, "30y")]
    w = d.weather("x", 1, 2)
    assert list(w["day"]) == [20240101, 20240102] and w["soil"][0] == pytest.approx(2.0)
    assert np.isnan(w["soil"][1]) and np.isnan(w["tmean"][1])                # 1 hour isn't a day


# ------------------------------------------------------------------ the whole round, faked
def test_round5_full_run(monkeypatch, tmp_path):
    from test_edge_e2e import FakeAlpaca
    import bot.edge.fetch as Fe
    import bot.edge.r4_data as D4
    import bot.edge.r5_data as D5
    import bot.edge.round5 as R5
    api = FakeAlpaca()
    rng = np.random.default_rng(9)
    monkeypatch.setattr(Fe.time, "sleep", lambda s: None)
    monkeypatch.setattr(Fe.Fetcher, "_stock", lambda self, *a: api.stock(*a))
    monkeypatch.setattr(Fe.Fetcher, "check_sip", lambda self: None)
    stocks = [f"S{chr(65 + i)}" for i in range(30)]
    monkeypatch.setattr(Fe.Fetcher, "stock_list", lambda self: stocks)
    monkeypatch.setattr(Fe.Fetcher, "sec_8k", lambda self, syms, ua: {s: [("2021-02-03T21:05:00.000Z", "2.02"),
                                                                            ("2022-02-02T21:05:00.000Z", "2.02")]
                                                                       for s in syms})
    start = datetime(2019, 9, 1, tzinfo=timezone.utc)
    n = 24 * 365 * 6
    hrs = _hours(start, n, lambda k, r=np.cumsum(rng.normal(0, 0.004, n)): 10000 * np.exp(r[k]))
    fr = {"t": hrs["t"][::8] + 8 * H, "r": rng.normal(0.0001, 0.0004, len(hrs["t"][::8]))}
    monkeypatch.setattr(D4.R4Data, "spot_hours", lambda self, s: hrs)
    monkeypatch.setattr(D4.R4Data, "funding", lambda self, s: fr)
    monkeypatch.setattr(D5.R5Data, "coinbase_hours", lambda self, p="BTC-USD": {"t": hrs["t"], "c": hrs["c"] *
                                                                               (1 + rng.normal(0, .001, n))})
    wd = np.array([int(x) for x in pd.date_range("2015-01-01", "2026-11-30").strftime("%Y%m%d")])
    doy = np.array([datetime.strptime(str(x), "%Y%m%d").timetuple().tm_yday for x in wd])
    base = 12 - 14 * np.cos(2 * np.pi * (doy - 15) / 365)
    monkeypatch.setattr(D5.R5Data, "weather", lambda self, name, lat, lon: {
        "day": wd, "tmean": base + rng.normal(0, 4, len(wd)), "tmax": base + 6 + rng.normal(0, 4, len(wd)),
        "soil": base + rng.normal(0, 3, len(wd))})
    monkeypatch.setattr(D5.R5Data, "auctions", lambda self: [(int(d), "10y") for d in bdays()[::21]])
    changes = [(int(d), stocks[i % 30], stocks[(i + 7) % 30]) for i, d in enumerate(bdays()[::60])]
    monkeypatch.setattr(D5.R5Data, "sp500", lambda self: ({s: f"Company_{s}" for s in stocks}, changes))
    pvdays = [int(x) for x in pd.date_range("2016-01-01", "2026-11-30").strftime("%Y%m%d")]
    monkeypatch.setattr(D5.R5Data, "pageviews", lambda self, a: {d: int(500 * (8 if rng.random() < 0.01 else 1))
                                                                 for d in pvdays})
    monkeypatch.setattr(D5.R5Data, "short_volume", lambda self, days, syms: {
        d: {s: float(rng.uniform(0.2, 0.6)) for s in syms} for d in days})
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "me@example.com")
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    R5.main()
    rep = (tmp_path / "edge5_report.txt").read_text()
    assert "ROUND 5" in rep and "STILL RUNNING" not in rep
    for rid in ("M1", "ML1", "T1", "T2", "W1", "W2", "W3", "W4", "C1", "C2", "C3", "E1", "S1", "S2", "P1", "A1", "V1"):
        assert f"  {rid} " in rep or f"  {rid}  " in rep, (rid, rep[:4000])
    assert "skipped" not in rep, rep[-1500:]


# The real 2026 page: absolute links, a "Date added" column and no changes table.
REAL_ROWS = """<table class="wikitable sortable mw-collapsible sticky-header" id="constituents">
<tbody id="mwIg"><tr id="mwIw">
<th id="mwJA"><a rel="mw:WikiLink" href="https://en.wikipedia.org/wiki/Ticker_symbol" title="Ticker symbol">Symbol</a></th>
<th id="mwJg">Security</th><th>GICS Sector</th><th>Sub</th><th>HQ</th><th>Date added</th><th>CIK</th><th>Founded</th></tr>
<tr id="mwLw">
<td id="mwMA"><a rel="mw:ExtLink nofollow" href="https://www.nyse.com/quote/XNYS:MMM" class="external text" data-mw='{"parts":[{"template":{"target":{"wt":"NyseSymbol"},"params":{"1":{"wt":"MMM"}},"i":0}}]}'>MMM</a></td>
<td id="mwMg"><a rel="mw:WikiLink" href="https://en.wikipedia.org/wiki/3M" title="3M" id="mwMw">3M</a></td>
<td>Industrials</td><td>Industrial Conglomerates</td>
<td><a rel="mw:WikiLink" href="https://en.wikipedia.org/wiki/Saint_Paul,_Minnesota">Saint Paul, Minnesota</a></td>
<td id="mwOA">1957-03-04</td><td>0000066740</td><td>1902</td></tr>
<tr id="mwOw">
<td><a rel="mw:ExtLink nofollow" href="https://www.nyse.com/quote/XNYS:AOS" class="external text">AOS</a></td>
<td><a rel="mw:WikiLink" href="https://en.wikipedia.org/wiki/A._O._Smith" title="A. O. Smith">A. O. Smith</a></td>
<td>Industrials</td><td>Building Products</td><td>Milwaukee, Wisconsin</td><td>2017-07-26</td><td>0000091142</td><td>1916</td></tr>
</tbody></table>
<table class="nowraplinks mw-collapsible mw-collapsed navbox-inner"><tr><td>nav</td></tr></table>"""


def test_parse_real_2026_page_and_date_added_fallback(tmp_path, monkeypatch):
    cons, changes, added = parse_sp500(REAL_ROWS)
    assert cons == {"MMM": "3M", "AOS": "A._O._Smith"} and changes == []
    assert added == {"MMM": 19570304, "AOS": 20170726}
    d = R5Data(str(tmp_path), log=lambda s: None, sleep=lambda s: None)
    monkeypatch.setattr("bot.edge.r5_data.parse_sp500", lambda page: (
        {f"T{i}": f"A{i}" for i in range(400)}, [], {"T1": 20170726, "T2": 19570304}))
    monkeypatch.setattr(d, "sp500_page", lambda: "")
    cons, ch = d.sp500()
    assert ch == [(20170726, "T1", "")] and d.notes                        # pre-2015 additions dropped
    monkeypatch.setattr("bot.edge.r5_data.parse_sp500", lambda page: ({}, [], {}))
    with pytest.raises(RuntimeError):
        d.sp500()                                                            # an empty table is an error now
