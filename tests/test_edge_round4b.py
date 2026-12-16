"""Round 4b: the @italian_founder rules do exactly what the cards say, use nothing from the future, are scored
against holding the ETF; Dukascopy decoding; the fixed funding/perp downloads; a full faked run."""
import copy
import io
import json
import lzma
import os
import struct
import sys
import zipfile
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from edge_synth import make_bars                                             # noqa: E402

from bot.edge import r4b_rules as X                                          # noqa: E402
from bot.edge.fx_data import FX, decode, sniff                               # noqa: E402
from bot.edge.grid import build_grid                                          # noqa: E402


@pytest.fixture(scope="module")
def grid():
    return build_grid("SPY", make_bars(seed=7, start=date(2019, 1, 2), end=date(2020, 6, 30), steps_per_min=6), 5)


def _ibs(g, d):
    hi, lo = g.h[d, :77].max(), g.l[d, :77].min()
    return (g.c[d, 76] - lo) / (hi - lo)


# ------------------------------------------------------------------ X1/X2 IBS
def test_ibs_entries_and_exits_follow_the_card(grid):
    p, days, mkt = X.ibs_path(grid)
    ok = X._ok_days(grid)
    assert p.n_trades > 20
    for tid in range(p.n_trades):
        idx = np.where(p.trade == tid)[0]
        k0, k1 = idx[0], idx[-1]
        assert _ibs(grid, ok[k0]) < 0.20                                   # bought on a low close
        assert all(_ibs(grid, ok[k]) <= 0.50 for k in idx[1:-1])           # held while not above 0.5
        if k1 + 1 < len(ok) and p.cost[k1] == 1 and k1 != k0:
            assert _ibs(grid, ok[k1]) > 0.50                               # sold on the first check above 0.5
        px = grid.o[ok, 77]
        assert p.ret[idx].sum() == pytest.approx(sum(px[k] / px[k - 1] - 1 for k in idx[1:]))


def test_ibs_ignores_the_last_five_minutes(grid):
    """The 15:55 decision may only use bars before 15:55: rewriting the last bar changes no entry."""
    g2 = copy.deepcopy(grid)
    g2.h[:, 77] *= 1.05
    g2.l[:, 77] *= 0.95
    g2.c[:, 77] *= 1.01
    g2.__post_init__()
    a, _, _ = X.ibs_path(grid)
    b, _, _ = X.ibs_path(g2)
    first = lambda p: [int(np.where(p.trade == t)[0][0]) for t in range(p.n_trades)]
    assert first(a) == first(b)


def test_excess_is_zero_for_buy_and_hold_with_a_constant_drift():
    p = X.Path(300)
    mkt = np.full(300, 0.001)
    p.ret[:], p.expo[:] = mkt, 1.0
    ex = X._excess(p, mkt, 1.0, 0.0)
    assert np.allclose(ex[25:], 0.0)                                       # holding = benchmark


# ------------------------------------------------------------------ X3 Turnaround Tuesday
def test_tuesday_trades_mondays_below_the_average(grid):
    p, days, mkt = X.tuesday_path(grid)
    ok = X._ok_days(grid)
    dc = grid.day_close[ok]
    sma = pd.Series(dc).rolling(25).mean().shift(1).to_numpy()
    assert p.n_trades > 5
    for tid in range(p.n_trades):
        k0, k1 = np.where(p.trade == tid)[0]
        d0 = datetime.strptime(str(int(days[k0])), "%Y%m%d")
        d1 = datetime.strptime(str(int(days[k1])), "%Y%m%d")
        assert d0.weekday() == 0 and d1.weekday() == 1 and k1 == k0 + 1
        assert grid.c[ok[k0], :77].min() < sma[k0]
        assert p.ret[k1] == pytest.approx(dc[k1] / dc[k0] - 1)


# ------------------------------------------------------------------ X4 momentum
def _trend_grid(drift):
    df = make_bars(seed=3, start=date(2016, 1, 4), end=date(2019, 12, 31), steps_per_min=1)
    n = np.arange(len(df))
    f = np.exp(drift * n / len(df))
    for c in ("open", "high", "low", "close"):
        df[c] = df[c] * f
    return build_grid("QQQ", df, 5)


def test_momentum_holds_in_uptrends_and_not_in_downtrends():
    up, _, _ = X.momentum_path(_trend_grid(3.0))
    dn, _, _ = X.momentum_path(_trend_grid(-3.0))
    assert up.expo.mean() > 0.6 and dn.expo.mean() < 0.1
    assert up.expo[:250].sum() == 0                                        # needs 12 months of history first


# ------------------------------------------------------------------ X5 USD/JPY
def test_server_time_tracks_new_york_dst():
    jan = datetime(2024, 1, 15, 12, tzinfo=timezone.utc).timestamp() * 1000
    jul = datetime(2024, 7, 15, 12, tzinfo=timezone.utc).timestamp() * 1000
    assert X.server_offset_h(jan) == 2 and X.server_offset_h(jul) == 3


def _fx_day(day, path_fn):
    """Minute candles for one UTC day plus the evening before, price from path_fn(minutes since server 00:00)."""
    midnight = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    off = X.server_offset_h(midnight + 12 * 3_600_000)
    srv0 = midnight - off * 3_600_000
    t = srv0 + np.arange(0, 22 * 60) * 60_000
    c = np.array([path_fn(k) for k in range(len(t))])
    o = np.r_[c[0], c[:-1]]
    return {"t": t.astype(np.int64), "o": o, "h": np.maximum(o, c) + 0.002, "l": np.minimum(o, c) - 0.002, "c": c}


def test_fx_breakout_goes_with_the_first_break_and_exits_at_21():
    day = date(2024, 3, 6)
    path = lambda k: 150.0 + (0.05 * np.sin(k / 30) if k < 360 else 0.2 + (k - 360) * 0.0005)
    m = _fx_day(day, path)
    ev = X.fx_breakout_events(m)
    assert len(ev) == 1 and ev[0]["side"] == 1 and ev[0]["day"] == 20240306
    assert ev[0]["exit"] == pytest.approx(path(21 * 60 - 1))               # held to 21:00 server time
    hi = m["h"][:360].max()
    assert ev[0]["entry"] == pytest.approx(max(m["o"][360], hi) * (1 + X.STOP_SLIP))


def test_fx_stop_on_the_other_side():
    day = date(2024, 3, 6)
    path = lambda k: 150.0 + (0.05 * np.sin(k / 30) if k < 360 else (0.1 if k < 400 else -0.3))
    ev = X.fx_breakout_events(_fx_day(day, path))
    lo = 150.0 - 0.05 - 0.002
    assert ev[0]["side"] == 1 and ev[0]["exit"] <= lo + 0.01               # stopped at the range low


def _bi5(rows, scale=1000):
    raw = b"".join(struct.pack(">iiiiif", t, int(o * scale), int(c * scale), int(l * scale), int(h * scale), 1.0)
                   for t, o, h, l, c in rows)
    return lzma.compress(raw, format=lzma.FORMAT_ALONE)


def test_dukascopy_decode_and_sniff():
    rows = [(60 * k, 150 + k * 0.01, 150.05 + k * 0.01, 149.95 + k * 0.01, 150.01 + k * 0.01) for k in range(200)]
    raw = _bi5(rows)
    fmt = sniff(raw, 0)
    assert fmt == (1000.0, "ochl")
    t, o, h, l, c = decode(raw, 1_000_000, *fmt)
    assert t[1] == 1_000_000 + 60_000 and o[0] == pytest.approx(150.0) and h[0] == pytest.approx(150.05)
    assert l[3] == pytest.approx(149.98) and c[199] == pytest.approx(152.0)


def test_fx_month_downloads_weekdays_and_caches(tmp_path, monkeypatch):
    f = FX(str(tmp_path), log=lambda s: None)
    asked = []
    rows = [(60 * k, 150, 150.05, 149.95, 150.01) for k in range(100)]

    def get(url):
        asked.append(url)
        return _bi5(rows)
    monkeypatch.setattr(f, "_get", get)
    m = f.month(2024, 3)
    assert "/2024/02/01/" in asked[0]                                       # Dukascopy months are 0-based
    assert len(asked) == 31 - 5                                             # March 2024 has 5 Saturdays
    n = len(asked)
    f.month(2024, 3)
    assert len(asked) == n and len(m["t"]) == 100 * n


# ------------------------------------------------------------------ fixed crypto downloads
def _zip(lines):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", "header,a,b\n" + "\n".join(lines))
    return b.getvalue()


def test_funding_uses_archives_then_rest_from_after_them(tmp_path, monkeypatch):
    from bot.edge.r4_data import R4Data
    d = R4Data(str(tmp_path), log=lambda s: None, sec_agent="")
    z1 = _zip(["1577836800000,8,0.0001", "1577865600000,8,0.0002"])         # 2020-01-01
    monkeypatch.setattr(d.bn, "_s3_keys", lambda prefix: ["data/futures/um/monthly/fundingRate/X/X-2020-01.zip",
                                                          "data/futures/um/monthly/fundingRate/X/X-2020-01.zip.CHECKSUM"])
    seen = []

    def get(url, binary=False, tries=3, headers=None):
        if url.endswith(".zip"):
            return z1
        seen.append(url)
        start = int(url.split("startTime=")[1].split("&")[0])
        return json.dumps([{"fundingTime": start + 1000, "fundingRate": "0.0003"}])
    monkeypatch.setattr(d, "_get", get)
    a = d.funding("XUSDT")
    assert "startTime=1577865600001" in seen[0]                              # never "from time 0"
    assert list(a["r"]) == [0.0001, 0.0002, 0.0003]


def test_s3_listing_follows_pages(monkeypatch, tmp_path):
    from bot.edge.crypto_data import Binance
    b = Binance(str(tmp_path), log=lambda s: None)
    page = lambda keys, trunc: ("<ListBucketResult><IsTruncated>" + trunc + "</IsTruncated>" +
                                "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys) + "</ListBucketResult>")
    pages = iter([page(["a/1", "a/2"], "true"), page(["a/3"], "false")])
    urls = []

    def tr(url, binary=False, tries=3):
        urls.append(url)
        return next(pages)
    monkeypatch.setattr(b, "_try", tr)
    assert b._s3_keys("a/") == ["a/1", "a/2", "a/3"] and "marker=a%2F2" in urls[1]


# ------------------------------------------------------------------ the whole round, faked
def test_round4b_full_run(monkeypatch, tmp_path):
    from test_edge_e2e import FakeAlpaca
    import bot.edge.fetch as F
    import bot.edge.fx_data as FXD
    import bot.edge.r4_data as D
    import bot.edge.round4b as R4B
    api = FakeAlpaca()
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    monkeypatch.setattr(F.Fetcher, "_stock", lambda self, *a: api.stock(*a))
    monkeypatch.setattr(F.Fetcher, "check_sip", lambda self: None)
    days = [date(2016, 1, 4) + pd.Timedelta(days=k) for k in range(0, 3000, 1)]
    mins = {"t": [], "o": [], "h": [], "l": [], "c": []}
    rng = np.random.default_rng(0)
    for dday in days[::3]:
        if dday.weekday() < 5:
            m = _fx_day(dday, lambda k, s=rng.normal(0, 0.1): 150 + s + 0.03 * np.sin(k / 40) + 0.0002 * k)
            for k in mins:
                mins[k].append(m[k])
    mins = {k: np.concatenate(v) for k, v in mins.items()}
    monkeypatch.setattr(FXD.FX, "minutes", lambda self, start_year=2016: mins)
    t = np.arange(datetime(2019, 9, 10, tzinfo=timezone.utc).timestamp() * 1000,
                  datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp() * 1000, 86_400_000).astype(np.int64)
    px = {"t": t, "o": 100 * np.exp(np.cumsum(rng.normal(0, .02, len(t)))), "c": None}
    px["c"] = px["o"] * np.exp(rng.normal(0, .02, len(t)))
    fr = {"t": t + 86_400_000, "r": rng.normal(0.0001, 0.0002, len(t))}
    monkeypatch.setattr(D.R4Data, "perp_daily", lambda self, s: px)
    monkeypatch.setattr(D.R4Data, "funding", lambda self, s: fr)
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    R4B.main()
    rep = (tmp_path / "edge4b_report.txt").read_text()
    assert "ROUND 4b" in rep and "STILL RUNNING" not in rep
    for rid in ("X1", "X2", "X3", "X4", "X5", "F1", "F2", "F3", "F4"):
        assert f"  {rid}" in rep, (rid, rep[:3000])
    assert "Funding coverage: BTCUSDT 2019-09" in rep
