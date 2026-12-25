"""Round 8: parsers on real layouts, exact rule maths, planted edges found (and fair data not), full offline run."""
import io
import json
import zipfile
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from bot.edge import r4_rules as R
from bot.edge import r8_data as D
from bot.edge import r8_rules as K
from bot.edge.run import decide


# ---------------------------------------------------------------- parsers
def test_yahoo_divs():
    ts = [1700000000, 1700086400, 1700172800]
    raw = json.dumps({"chart": {"result": [{"meta": {"gmtoffset": 39600}, "timestamp": ts,
                     "indicators": {"quote": [{"open": [100, 98.5, 99], "close": [101, 99, None]}]},
                     "events": {"dividends": {"1700086400": {"amount": 2.0, "date": 1700086400}}}}]}})
    got = D.parse_yahoo_divs(raw)
    assert got["days"] == [20231115, 20231116] and got["divs"] == {"20231116": 2.0}


def test_asic_utf16_tab():
    lines = ["Product\tProduct Code\tReported Short Positions\tTotal Product in Issue\t% of Total Product in Issue Reported as Short Positions"]
    lines += [f"CO{i:03d} LTD ORD\tC{i:02d}\t{1000 * i}\t1000000\t{i / 10:.2f}" for i in range(60)]
    lines += ["BHP GROUP LIMITED ORD\tBHP\t12345\t5000000000\t0.25"]
    raw = ("\r\n".join(lines)).encode("utf-16")
    got = D.parse_asic(raw)
    assert got["BHP"] == 0.25 and got["C05"] == 0.5 and len(got) == 61
    assert D.parse_asic("a,b\n".encode()) is None


def test_kline_zip_and_delist_title():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", "1700000000000,1,1.001,0.998,0.999,5\n1700000060000000,1,1.0,0.9,0.95,5\n")
    t, lo, hi, c = D.parse_kline_zip(buf.getvalue())
    assert list(t) == [1700000000000, 1700000060000] and lo[1] == 0.9
    assert D.parse_delist("Binance Will Delist ABC, DEF and GHI on 2024-05-10") == (["ABC", "DEF", "GHI"], 20240510)
    assert D.parse_delist("Binance Will List XYZ") == ([], 0)


def test_footy_rows():
    rows = [("Note: odds are ...", None, None), (None,),
            ("Date", "Kick-off (local)", "Home Team", "Away Team", "Venue", "Home Score", "Away Score",
             "Home Odds", "Away Odds", "Home Odds Close", "Away Odds Close"),
            (datetime(2024, 3, 7), "19:30", "Sydney", "Melbourne", "SCG", 86, 64, 1.5, 2.6, 1.45, 2.8),
            (datetime(2024, 3, 8), "19:30", "A", "B", "X", 70, 70, 1.9, 1.9, None, None)]
    rows[2] = rows[2]
    got = D.parse_footy_rows([rows[0], rows[1], rows[2], rows[3], rows[4]])
    assert got == [(20240307, 1, 1.45, 2.8)]          # closing odds used; game without them skipped (None)


# ---------------------------------------------------------------- rule maths
def test_franking_event_maths():
    data = {"days": [1, 2, 3], "open": [10, 9.6, 9.7], "close": [10.0, 9.7, 9.8], "divs": {"2": 0.35}}
    e = K.franking_events(data)[0]
    assert e["day"] == 1 and e["entry"] == 10.0 and e["exit"] == pytest.approx(9.6 + 0.35 + 0.15)
    assert K.franking_events(data, credit=False)[0]["exit"] == pytest.approx(9.95)
    assert K.franking_events(data, exit_at="close")[0]["exit"] == pytest.approx(9.7 + 0.5)


def test_stable_events():
    t = np.arange(10) * 60_000
    lo = np.array([1, 1, .998, 1, 1, 1, .9969, 1, 1, 1.0])
    hi = np.array([.9998, .9998, .9998, .9999, 1.0002, .9998, .9998, .9998, .9998, .9998])
    c = np.ones(10)
    ev = K.stable_events({"t": t, "l": lo, "h": hi, "c": c}, 0.9985, 0.9998)
    assert [(e["entry"], e["exit"]) for e in ev] == [(0.9985, 0.9998), (0.9985, 1.0)]  # 2nd: no sell fill, sold at close


def test_delisting_events():
    day = 86_400_000
    t0 = int(datetime(2024, 5, 1, tzinfo=timezone.utc).timestamp() * 1000)
    d = {"t": t0 + np.arange(20) * day, "o": np.linspace(1, 0.5, 20), "c": np.linspace(0.98, 0.48, 20)}
    ev = K.delisting_events([(t0 + 3600_000, 20240510, ["ABC"])], lambda s: d)
    assert len(ev) == 1 and ev[0]["day"] == 20240502 and ev[0]["side"] == -1
    assert ev[0]["exit"] == pytest.approx(d["c"][8])                    # close of May 9


def _etf_day(day, prev, at330, close):
    ny = [pd.Timestamp(f"{day} 09:30", tz="America/New_York") + pd.Timedelta(minutes=5 * k) for k in range(78)]
    px = np.full(78, prev)
    px[71:] = at330                                    # 15:25 bar closes at 3:30
    px[-1] = close
    return pd.DataFrame({"close": px}, index=pd.DatetimeIndex(ny).tz_convert("UTC"))


def test_close_push_and_month_end():
    bars = pd.concat([_etf_day("2024-03-04", 100, 100, 100), _etf_day("2024-03-05", 100, 101.5, 102),
                      _etf_day("2024-03-06", 102, 100.5, 100)])
    ev = K.close_push_events(bars, 0.01)
    assert [(e["day"], e["side"], e["exit"]) for e in ev] == [(20240305, 1, 102.0), (20240306, -1, 100.0)]
    days = pd.bdate_range("2020-01-01", "2022-12-31")
    df = pd.DataFrame({"day": days.year * 10000 + days.month * 100 + days.day, "close": np.linspace(100, 120, len(days))})
    me = K.month_end_events(df)
    assert me and all(str(e["day"])[:6] == str(e["day"])[:6] for e in me) and "bench" in me[0]


# ---------------------------------------------------------------- planted edges
def test_planted_franking_and_short_interest():
    rng = np.random.default_rng(1)
    cal = [int(x) for x in pd.bdate_range("2016-01-01", "2025-12-31").strftime("%Y%m%d")]

    def payer(frac):          # price drops by frac x the cash dividend on ex-day
        n = len(cal)
        close = 20 * np.cumprod(1 + rng.normal(0, 0.01, n))
        opens = close.copy()
        divs = {}
        for i in range(60, n, 63):
            amt = close[i - 1] * 0.025
            opens[i] = close[i - 1] - frac * amt + rng.normal(0, 0.05)
            close[i:] -= frac * amt
            divs[str(cal[i])] = amt
        return {"days": cal, "open": list(opens), "close": list(close), "divs": divs}
    good = [e for _ in range(15) for e in K.franking_events(payer(0.75))]
    h = R.event_hyp("K1", "x", "s", cal, good, 0.0015, "long", min_div=3)
    decide([h])
    assert h.edge
    fair = [e for _ in range(15) for e in K.franking_events(payer(1.43), credit=True)]
    h2 = R.event_hyp("K1", "x", "s", cal, fair, 0.0015, "long", min_div=3)
    decide([h2])
    assert not h2.edge

    # short interest: the most-shorted fall 2% a month more than the rest
    codes = [f"C{i:02d}" for i in range(80)]
    months = pd.date_range("2016-01-31", "2025-12-31", freq="ME")
    monthly, prices = [], {c: {} for c in codes}
    level = {c: 10.0 for c in codes}
    shorted = {c: rng.uniform(0, 10) for c in codes}
    for m in months:
        d0 = (m - pd.Timedelta(days=8)).date()
        monthly.append((d0, dict(shorted)))
        top = set(sorted(codes, key=lambda c: -shorted[c])[:8])
        days = [x for x in cal if int(m.strftime("%Y%m%d")) <= x < int((m + pd.offsets.MonthEnd(1)).strftime("%Y%m%d"))]
        for c in codes:
            daily = rng.normal(0, 0.01, len(days)) - (0.001 if c in top else 0.0)
            for x, r in zip(days, daily):
                level[c] *= 1 + r
                prices[c][x] = level[c]
        shorted = {c: max(0, v + rng.normal(0, 1)) for c, v in shorted.items()}
    ev = K.short_interest_events(monthly, prices, cal)
    hs = R.event_hyp("S1", "x", "s", cal, ev, 0.003, "xs-long", lags=21, min_div=10)
    decide([hs])
    assert hs.edge, (hs.dev, hs.hold)


def test_full_run_offline(tmp_path, monkeypatch):
    from bot.edge import round8 as RD
    from bot.edge import fetch as F
    from bot.edge import r6_data as R6
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    cal = [int(x) for x in pd.bdate_range("2016-01-01", "2025-06-30").strftime("%Y%m%d")]
    data = {"days": cal, "open": [10.0] * len(cal), "close": [10.0] * len(cal), "divs": {str(cal[100]): 0.3}}
    monkeypatch.setattr(D.R8Data, "asx_divs", lambda self, c: data)
    monkeypatch.setattr(D.R8Data, "asic_monthly", lambda self: [])
    monkeypatch.setattr(D.R8Data, "stable_minutes", lambda self, s: {"t": np.array([], np.int64), "l": np.array([]),
                                                                    "h": np.array([]), "c": np.array([])})
    monkeypatch.setattr(D.R8Data, "delistings", lambda self: [])
    monkeypatch.setattr(D.R8Data, "footy", lambda self, s: [(20220301, 1, 3.0, 1.4)] * 5)

    class FakeFetcher:
        def __init__(self, *a, **k):
            pass

        def etf_bars(self, s, m):
            return pd.concat([_etf_day("2024-03-04", 100, 100, 100), _etf_day("2024-03-05", 100, 101.5, 102)])

        def daily_ohlc(self, syms):
            days = pd.bdate_range("2016-01-01", "2022-12-31")
            d = days.year * 10000 + days.month * 100 + days.day
            return pd.concat([pd.DataFrame({"symbol": s, "day": d, "open": 1.0, "close": np.linspace(90, 100, len(d))})
                              for s in syms])
    monkeypatch.setattr(F, "Fetcher", FakeFetcher)
    RD.main()
    text = (tmp_path / "edge8_report.txt").read_text()
    for hid in ("K1", "K2", "K3", "W1", "L1", "M1", "M2", "A1"):
        assert hid in text
    assert "ASIC short positions: skipped" in text and "Binance delistings: skipped" in text
