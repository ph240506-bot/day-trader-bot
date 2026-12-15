"""Round 3: Binance plumbing, listing / altcoin / micro-cap rules, planted edges, full fake run."""
import io
import json
import os
import sys
import time
import zipfile
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import bot.edge.crypto_data as CD                                             # noqa: E402
from bot.edge.rules_niche import (M_RULES, N_RULES, X_RULES, CryptoDaily,       # noqa: E402
                                  Listings, MicroData, day_calendar, utc_day)
from bot.edge.round3 import build_hyps, micro_select                           # noqa: E402
from bot.edge.run import decide                                                # noqa: E402

H = 3_600_000
DAY = 86_400_000


# ------------------------------------------------------------------ Binance plumbing
def test_symbol_filter():
    assert CD.tradable_base("SOLUSDT") and not CD.tradable_base("USDCUSDT")
    assert not CD.tradable_base("BTCUPUSDT") and not CD.tradable_base("ETHBTC")


def test_rows_handle_microseconds_and_duplicates():
    rows = [[1735689600000000, "1", "2", "0.5", "1.5", "0", "0", "100"],      # microseconds (2025 files)
            [1735693200000, "1.5", "2", "1", "1.8", "0", "0", "50"],
            [1735693200000, "1.5", "2", "1", "1.8", "0", "0", "50"]]
    a = CD.Binance._rows_to_arrays(rows)
    assert list(a["t"]) == [1735689600000, 1735693200000] and a["qv"][0] == 100


class FakeHTTP:
    """Routes the URLs Binance() asks for."""
    def __init__(self, coins):
        self.coins, self.calls = coins, []

    def __call__(self, url, binary=False):
        self.calls.append(url)
        if url.startswith(CD.S3) and "delimiter" in url:
            names = "".join(f"<CommonPrefixes><Prefix>data/spot/monthly/klines/{s}/</Prefix></CommonPrefixes>"
                            for s in self.coins)
            return f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{names}' \
                   f'<IsTruncated>false</IsTruncated></ListBucketResult>'
        if url.startswith(CD.S3):                                          # file keys of a delisted coin
            sym = url.split("klines/")[1].split("/")[0]
            return '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Contents>' \
                   f'<Key>data/spot/monthly/klines/{sym}/1h/{sym}-1h-2019-03.zip</Key></Contents></ListBucketResult>'
        if url.startswith(CD.VISION):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                t0 = int(datetime(2019, 3, 5, tzinfo=timezone.utc).timestamp() * 1000)
                z.writestr("x.csv", "\n".join(f"{t0 + k * H},1,1.1,0.9,1.0,0,0,10" for k in range(200)))
            return buf.getvalue()
        if "exchangeInfo" in url:
            return json.dumps({"symbols": [{"symbol": s} for s in self.coins if s != "DEADUSDT"]})
        if "klines" in url:
            sym = url.split("symbol=")[1].split("&")[0]
            if sym == "DEADUSDT":
                raise CD.urllib.error.HTTPError(url, 400, "Invalid symbol", None, None)
            iv = url.split("interval=")[1].split("&")[0]
            start = int(url.split("startTime=")[1].split("&")[0])
            step = H if iv == "1h" else DAY
            t0 = max(start, int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000))
            now = int(time.time() * 1000)
            n = min(1000, max(0, (now - t0) // step + 1))
            return json.dumps([[t0 + k * step, "1", "1.1", "0.9", "1.0", "0", 0, "1000"] for k in range(n)])
        raise AssertionError(url)


def test_binance_symbols_listings_and_delisted_fallback(monkeypatch, tmp_path):
    fake = FakeHTTP(["SOLUSDT", "DEADUSDT", "USDCUSDT"])
    bn = CD.Binance(str(tmp_path), log=lambda s: None, gap=0)
    monkeypatch.setattr(bn, "_http", fake)
    assert bn.symbols() == ["DEADUSDT", "SOLUSDT"]
    live, dead = bn.first_hours("SOLUSDT"), bn.first_hours("DEADUSDT")
    assert len(live["t"]) == 1000 and len(dead["t"]) == 200                # dead coin from the zip files
    n = len(fake.calls)
    bn.first_hours("DEADUSDT")
    assert len(fake.calls) == n                                            # cached


def test_daily_drops_unfinished_candle(monkeypatch, tmp_path):
    fake = FakeHTTP(["SOLUSDT"])
    bn = CD.Binance(str(tmp_path), log=lambda s: None, gap=0)
    monkeypatch.setattr(bn, "_http", fake)
    d = bn.daily("SOLUSDT")
    assert d["t"][-1] + DAY <= time.time() * 1000
    assert len(d["t"]) > 1000                                              # paged past 1000 candles


# ------------------------------------------------------------------ listings
def _listing(t0, rng, pump=0.0, n=400):
    r = rng.normal(0, 0.02, n)
    r[1:24] += pump / 23                                                   # planted: drift through day 1
    c = 10 * np.exp(np.cumsum(r))
    o = np.r_[10, c[:-1]]
    return {"t": t0 + np.arange(n) * H, "o": o, "h": np.maximum(o, c) * 1.01, "l": np.minimum(o, c) * 0.99, "c": c}


def _listings(pump, seed=0, n=500):
    rng = np.random.default_rng(seed)
    start = datetime(2018, 1, 1, tzinfo=timezone.utc).timestamp() * 1000
    span = datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000 - start
    raw = {f"C{k}USDT": _listing(int(start + rng.random() * span) // H * H, rng, pump) for k in range(n)}
    return Listings(raw, cal=day_calendar(20170801, 20261201))


def test_listing_rules_find_planted_day1_drift_and_not_noise():
    hyps = build_hyps(_listings(0.12), N_RULES, 20e-4, ann=365)
    decide(hyps)
    n1 = next(h for h in hyps if h.id == "N1")
    assert n1.edge, (n1.dev, n1.hold)
    noise = build_hyps(_listings(0.0, seed=1), N_RULES, 20e-4, ann=365)
    decide(noise)
    assert not any(h.edge for h in noise), [(h.id, h.dev["t"], h.hold["t"]) for h in noise]


def test_listing_trade_timing():
    L = _listings(0.0, n=3)
    item = L.items[0]
    b, _ = N_RULES[0].fn(L)
    k = b.d.index(L.pos[utc_day(item.t[1])])
    assert b.entry[k] == item.o[1] and b.exit[k] == item.c[23]


# ------------------------------------------------------------------ altcoins
def _coins(plant=0.0, seed=0, n=70):
    rng = np.random.default_rng(seed)
    days = day_calendar(20170801, 20261130)
    t = np.array([int(datetime(d // 10000, d // 100 % 100, d % 100, tzinfo=timezone.utc).timestamp() * 1000)
                  for d in days])
    R = rng.normal(0, 0.05, (n, len(days)))
    if plant:
        for d in range(1, len(days)):                                      # yesterday's worst 5 bounce today
            worst = np.argsort(R[:, d - 1])[:5]
            R[worst, d] += plant
    raw = {}
    for i in range(n):
        c = 100 * np.exp(np.cumsum(R[i]))
        o = c / np.exp(R[i])
        raw[f"A{i}USDT"] = {"t": t, "o": o, "h": np.maximum(o, c), "l": np.minimum(o, c), "c": c,
                            "qv": rng.uniform(1e6, 1e8, len(days))}
    return CryptoDaily(raw, cal=days)


def test_altcoin_reversal_planted_found_noise_not():
    hyps = build_hyps(_coins(0.02), X_RULES, 12e-4, ann=365)
    decide(hyps)
    assert next(h for h in hyps if h.id == "X1").edge
    noise = build_hyps(_coins(0.0, seed=2), X_RULES, 12e-4, ann=365)
    decide(noise)
    assert not any(h.edge for h in noise)


def test_fresh_coins_wait_30_days_for_the_top_50():
    x = _coins(n=60)
    assert all(len(m) == 0 for m in x.members[:30]) and len(x.members[30]) == 50


# ------------------------------------------------------------------ micro-caps
def _micro(plant=0.0, seed=0, n=120):
    rng = np.random.default_rng(seed)
    days = [int(d) for d in pd.bdate_range("2016-01-04", "2026-11-30").strftime("%Y%m%d")]
    rows, raw = [], []
    for i in range(n):
        p = rng.uniform(2, 15)
        price = 1.0 if i == 0 else p                                       # stock 0 too cheap... until filtered
        for d in days:
            gap = rng.normal(0, 0.05)
            if rng.random() < 0.01:
                gap = -0.15
            o = price * np.exp(gap)
            intr = rng.normal(0, 0.04) + (plant if gap <= -0.10 else 0.0)
            c = o * np.exp(intr)
            vol = rng.uniform(1e5, 1e6) * (40 if i == 1 else 1)              # stock 1 too liquid
            rows.append((f"M{i}", d, o, c, vol))
            raw.append((f"M{i}", d, 0.5 if i == 0 else c, vol))            # stock 0 trades at 50 cents
            price = c
    ohlc = pd.DataFrame(rows, columns=["symbol", "day", "open", "close", "volume"])
    rawd = pd.DataFrame(raw, columns=["symbol", "day", "close", "volume"])
    return MicroData(ohlc, rawd)


def test_micro_membership_and_planted_bounce():
    m = _micro(plant=0.03)
    i0, i1 = m.syms.index("M0"), m.syms.index("M1")
    assert not m.member[i0].any() and not m.member[i1].any()               # too cheap / too liquid
    hyps = build_hyps(m, [r for r in M_RULES if r.id in ("M1", "M6")], 50e-4)
    decide(hyps)
    assert next(h for h in hyps if h.id == "M1").edge
    assert not next(h for h in hyps if h.id == "M6").edge


def test_micro_select():
    yr = pd.DataFrame({"symbol": ["A"] * 3 + ["B"] * 3 + ["C"] * 3, "close": [5, 5, 5, 50, 50, 50, 0.5, 0.5, 0.5],
                       "volume": [2e5] * 3 + [2e5] * 3 + [2e7] * 3})
    assert micro_select(yr) == ["A"]


# ------------------------------------------------------------------ whole round 3, faked
def test_round3_full_run(monkeypatch, tmp_path):
    from test_edge_e2e import FakeAlpaca
    import bot.edge.fetch as F
    import bot.edge.round3 as R3
    api = FakeAlpaca()
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    monkeypatch.setattr(F.Fetcher, "_stock", lambda self, *a: api.stock(*a))
    monkeypatch.setattr(F.Fetcher, "check_sip", lambda self: None)
    monkeypatch.setattr(F.Fetcher, "stock_list", lambda self: [f"MC{i}" for i in range(40)])
    lst = _listings(0.0, n=60)
    coins = _coins(n=60)
    monkeypatch.setattr(CD.Binance, "symbols", lambda self: sorted(f"C{k}USDT" for k in range(60)))
    by = {it.sym: it for it in lst.items}
    monkeypatch.setattr(CD.Binance, "first_hours", lambda self, s: {
        "t": by[s].t, "o": by[s].o, "h": by[s].h, "l": by[s].l, "c": by[s].c} if s in by else
        {k: np.zeros(0) for k in "tohlc"})
    names = coins.syms
    days_t = np.array([int(datetime(d // 10000, d // 100 % 100, d % 100, tzinfo=timezone.utc).timestamp() * 1000)
                       for d in coins.days])

    def fake_daily(self, s):
        i = int(s[1:-4]) % len(names)
        ok = np.isfinite(coins.c[i])
        return {"t": days_t[ok], "o": coins.o[i][ok], "h": coins.c[i][ok], "l": coins.c[i][ok], "c": coins.c[i][ok],
                "qv": np.nan_to_num(coins.qv[i][ok], nan=1e6)}

    monkeypatch.setattr(CD.Binance, "daily", fake_daily)
    monkeypatch.setattr(R3, "micro_select", lambda yr: list(yr["symbol"].astype(str).unique()))
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    R3.main()
    rep = (tmp_path / "edge3_report.txt").read_text()
    assert "ROUND 3" in rep and "STILL RUNNING" not in rep and "skipped" not in rep, rep[:1500]
    for rid in ("N1", "N6", "X1", "X3", "M1", "M6"):
        assert f"  {rid}" in rep, rid
