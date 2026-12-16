"""Round 4: everything left that free data can test. Settings fixed before any result was seen.

P  perp launches: short a new Binance USDT-M perp, or a new Hyperliquid perp, for days 2-7 (incl. funding)
D  Binance delisting announcements: short from 1h after the announcement for 72h (spot prices)
F  funding: extreme funding on 20 major perps -> bet against the crowd for a day; cross-section long the
   3 lowest / short the 3 highest; cash-and-carry yield (long coin + short perp, funding only)
L  Bitcoin leading altcoins: BTC hourly move beyond 1.5 sigma -> 19 major alts the next hour
I  insider buying: 3+ insiders buying within 10 days; CEO/CFO buying $100k+ (SEC Form 4) -> 20 trading days
A  activist 13D stakes -> 20 trading days
E  post-earnings drift: large caps gapping 2%+ on an earnings 8-K -> 20 trading days
R  the Instagram reel: QQQ vs SPY + IEF 5-minute residual beyond its 90th percentile -> snap-back
(T  TimesFM forecasts live in r4_timesfm.py)

Stock ideas held for weeks are scored against SPY over the same days and use 20-day overlap allowances.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .run import SPLIT, Hyp, Series

H = 3_600_000
DAY = 86_400_000
HL_SPLIT = (0, 20241231, 20250101)            # Hyperliquid data starts in 2023: choose to 2024, judge 2025-now


def utc_day(ms) -> int:
    d = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return d.year * 10000 + d.month * 100 + d.day


# ------------------------------------------------------------------ generic event -> hypothesis
def event_hyp(hid, title, source, cal, events, cost, kind="long", ann=252, lags=5, split=None, min_div=1):
    """events: dicts with day (yyyymmdd entry day), side (+1/-1), entry, exit, and optional fund (funding
    rate sum over the hold; a short receives it), bench (benchmark return over the same window, for
    kind='xs-long'). Equal weight across a day's events, each 1/max(n, min_div)."""
    cal = np.asarray(cal)
    pos = {int(d): k for k, d in enumerate(cal)}
    evs = [e for e in events if int(e["day"]) in pos and e["entry"] > 0 and e["exit"] > 0]
    per_day = {}
    for e in evs:
        per_day[e["day"]] = per_day.get(e["day"], 0) + 1
    h = Hyp(hid, hid[0], title, source, None, kind, cal, split or SPLIT["stocks"], ann=ann, lags=lags)
    variants = [("base", False, 1.0), ("x2", False, 2.0)]
    if kind in ("long", "both"):
        variants += [("flip", True, 1.0), ("flip_x2", True, 2.0)]
    for name, flip, mult in variants:
        daily = np.zeros(len(cal))
        trades, tdays = [], []
        for e in evs:
            side = -e["side"] if flip else e["side"]
            r = side * (e["exit"] / e["entry"] - 1) - 2 * cost * mult - side * e.get("fund", 0.0)
            if kind == "xs-long":
                r -= side * e.get("bench", 0.0)
            w = 1.0 / max(per_day[e["day"]], min_div)
            k = pos[int(e["day"])]
            daily[k] += w * r
            trades.append(r)
            tdays.append(k)
        h.v[name] = Series(daily, np.array(trades), np.array(tdays, int))
    return h


def series_hyp(hid, title, source, cal, make, kind="both", ann=252, lags=5, split=None):
    """make(flip, mult) -> (daily P&L on cal, trade returns, trade day indices)."""
    h = Hyp(hid, hid[0], title, source, None, kind, np.asarray(cal), split or SPLIT["stocks"], ann=ann, lags=lags)
    variants = [("base", False, 1.0), ("x2", False, 2.0)]
    if kind in ("long", "both"):
        variants += [("flip", True, 1.0), ("flip_x2", True, 2.0)]
    for name, flip, mult in variants:
        d, t, td = make(flip, mult)
        h.v[name] = Series(np.asarray(d, float), np.asarray(t, float), np.asarray(td, int))
    return h


def _fund_sum(fund, t0, t1):
    if fund is None or not len(fund["t"]):
        return 0.0
    m = (fund["t"] > t0) & (fund["t"] <= t1)
    return float(fund["r"][m].sum())


# ------------------------------------------------------------------ P: perp launches
def perp_launch_events(first_hours: dict, funding: dict, data_start_ms: float):
    """Binance perps: short from hour 24 to the close of hour 167 after the perp's first candle. Perps whose
    first candle sits within 10 days of the data's start are older than the data, not launches."""
    out = []
    for sym, a in first_hours.items():
        t = a["t"]
        if len(t) < 168 or t[0] < data_start_ms + 10 * DAY:
            continue
        idx = {int(x): k for k, x in enumerate(t)}
        k0, k1 = idx.get(int(t[0] + 24 * H)), idx.get(int(t[0] + 167 * H))
        if k0 is None or k1 is None:
            continue
        t_in, t_out = float(t[k0]), float(t[k1] + H)
        out.append({"day": utc_day(t_in), "side": -1, "entry": float(a["o"][k0]), "exit": float(a["c"][k1]),
                    "fund": _fund_sum(funding.get(sym), t_in, t_out), "sym": sym})
    return out


def hl_launch_events(daily: dict, fund_fn):
    """Hyperliquid perps: short day 2 open to day 7 close. Coins live in the first 30 days of the data
    (the launch batch) aren't launches."""
    firsts = [a["t"][0] for a in daily.values() if len(a["t"])]
    if not firsts:
        return []
    batch_end = min(firsts) + 30 * DAY
    out = []
    for coin, a in daily.items():
        if len(a["t"]) < 7 or a["t"][0] <= batch_end:
            continue
        t_in, t_out = float(a["t"][1]), float(a["t"][6] + DAY)
        f = fund_fn(coin, t_in, t_out)
        out.append({"day": utc_day(t_in), "side": -1, "entry": float(a["o"][1]), "exit": float(a["c"][6]),
                    "fund": f or 0.0, "sym": coin})
    return out


# ------------------------------------------------------------------ D: delistings
def delisting_events(announcements, month_hours_fn, hold_h=72):
    out = []
    for t_ann, bases in announcements:
        for b in bases:
            sym = f"{b}USDT"
            ym = datetime.fromtimestamp(t_ann / 1000, tz=timezone.utc).strftime("%Y-%m")
            a = month_hours_fn(sym, ym)
            if not len(a["t"]):
                continue
            nxt = datetime.fromtimestamp((t_ann + 40 * DAY) / 1000, tz=timezone.utc).strftime("%Y-%m")
            b2 = month_hours_fn(sym, nxt) if nxt != ym else None
            if b2 is not None and len(b2["t"]):
                a = {k: np.r_[a[k], b2[k]] for k in ("t", "o", "c")}
            k0 = int(np.searchsorted(a["t"], t_ann + H))
            if k0 >= len(a["t"]) or a["t"][k0] - t_ann > 3 * H:
                continue
            k1 = min(k0 + hold_h - 1, len(a["t"]) - 1)
            if k1 - k0 < 23:
                continue
            out.append({"day": utc_day(a["t"][k0]), "side": -1, "entry": float(a["o"][k0]),
                        "exit": float(a["c"][k1]), "sym": sym})
    return out


# ------------------------------------------------------------------ F: funding
def _daily_funding(fund, cal):
    s = pd.Series(fund["r"], index=[utc_day(t - 1) for t in fund["t"]])      # 00:00 print belongs to the day before
    return s.groupby(level=0).sum().reindex(cal).to_numpy()


def _daily_px(a, cal):
    pos = {int(d): k for k, d in enumerate(cal)}
    o, c = np.full(len(cal), np.nan), np.full(len(cal), np.nan)
    for t, oo, cc in zip(a["t"], a["o"], a["c"]):
        k = pos.get(utc_day(t))
        if k is not None:
            o[k], c[k] = oo, cc
    return o, c


def funding_extreme_events(perps: dict, funds: dict, cal, pct=0.95, lookback=365):
    """Yesterday's funding in the top 5% of the coin's past year -> short today (and bottom 5% -> long);
    today's funding is earned/paid. Open-to-close of the UTC day."""
    out = []
    for sym, a in perps.items():
        if sym not in funds or not len(funds[sym]["t"]):
            continue
        o, c = _daily_px(a, cal)
        f = _daily_funding(funds[sym], cal)
        fs = pd.Series(f)
        hi = fs.shift(2).rolling(lookback, min_periods=200).quantile(pct).to_numpy()
        lo = fs.shift(2).rolling(lookback, min_periods=200).quantile(1 - pct).to_numpy()
        y = fs.shift(1).to_numpy()
        for d in range(len(cal)):
            if not (np.isfinite(o[d]) and np.isfinite(c[d]) and np.isfinite(y[d]) and np.isfinite(hi[d])):
                continue
            side = -1 if y[d] >= hi[d] else (1 if y[d] <= lo[d] else 0)
            if side:
                out.append({"day": int(cal[d]), "side": side, "entry": o[d], "exit": c[d],
                            "fund": float(np.nan_to_num(f[d]))})
    return out


def funding_xs_events(perps: dict, funds: dict, cal, k=3):
    """Each day: long the 3 majors with the lowest funding yesterday, short the 3 highest (market-neutral)."""
    syms = [s for s in perps if s in funds and len(funds[s]["t"])]
    px = {s: _daily_px(perps[s], cal) for s in syms}
    fd = {s: _daily_funding(funds[s], cal) for s in syms}
    out = []
    for d in range(1, len(cal)):
        avail = [s for s in syms if np.isfinite(fd[s][d - 1]) and np.isfinite(px[s][0][d]) and np.isfinite(px[s][1][d])]
        if len(avail) < 4 * k:
            continue
        avail.sort(key=lambda s: fd[s][d - 1])
        for s, side in [(s, 1) for s in avail[:k]] + [(s, -1) for s in avail[-k:]]:
            out.append({"day": int(cal[d]), "side": side, "entry": px[s][0][d], "exit": px[s][1][d],
                        "fund": float(np.nan_to_num(fd[s][d]))})
    return out


def carry_series(funds: dict, cal, syms=("BTCUSDT", "ETHUSDT"), conditional=False):
    """Long coin + short perp: earns the funding (price moves cancel). Conditional: only while the prior
    7 days' funding averaged positive."""
    def make(flip, mult):
        cols = [_daily_funding(funds[s], cal) for s in syms if s in funds and len(funds[s]["t"])]
        if not cols:
            return np.zeros(len(cal)), [], []
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                f = np.nanmean(np.vstack(cols), axis=0)       # days before any perp existed are all-NaN
        f = np.nan_to_num(f)
        if conditional:
            on = pd.Series(f).shift(1).rolling(7, min_periods=7).mean().to_numpy() > 0
            f = np.where(on, f, 0.0)
        f = -f if flip else f
        nz = np.where(f != 0)[0]
        return f, f[nz], nz
    return make


# ------------------------------------------------------------------ L: BTC leads alts
def btc_lead_events(hours: dict, cal, k_sigma=1.5):
    btc = hours.get("BTCUSDT")
    if btc is None or not len(btc["t"]):
        return []
    r = btc["c"] / btc["o"] - 1
    sd = pd.Series(r).rolling(720, min_periods=500).std().shift(1).to_numpy()
    sig = np.where(np.abs(r) > k_sigma * sd, np.sign(r), 0)
    when = {int(t + H): int(s) for t, s in zip(btc["t"], sig) if s}       # trade the NEXT hour
    out = []
    for sym, a in hours.items():
        if sym == "BTCUSDT":
            continue
        for t, o, c in zip(a["t"], a["o"], a["c"]):
            s = when.get(int(t))
            if s:
                out.append({"day": utc_day(t), "side": s, "entry": o, "exit": c})
    return out


# ------------------------------------------------------------------ I / A / E: multi-day stock events
def hold_events(signals, ohlc: dict, spy, cal, hold=20, min_px=3.0):
    """signals: [(signal yyyymmdd, ticker, side)]. Enter at the next session's open, out at the close
    `hold` sessions later; bench = SPY over the same window. One signal per ticker per 30 sessions."""
    cal = [int(d) for d in cal]
    cpos = {d: k for k, d in enumerate(cal)}
    last = {}
    out = []
    for day, tick, side in sorted(signals):
        k = int(np.searchsorted(cal, day, side="right"))           # first session AFTER the signal day
        if k + hold - 1 >= len(cal) or tick not in ohlc:
            continue
        if tick in last and k - last[tick] < 30:
            continue
        o, c = ohlc[tick]
        e, x = o.get(cal[k]), c.get(cal[k + hold - 1])
        so, sc = spy[0].get(cal[k]), spy[1].get(cal[k + hold - 1])
        if not (e and x and so and sc) or e < min_px:
            continue
        last[tick] = k
        out.append({"day": cal[k], "side": side, "entry": e, "exit": x, "bench": sc / so - 1, "sym": tick})
    return out


def insider_signals(purchases, cluster_n=3, window_days=10):
    """Cluster: the filing day on which a 3rd different insider's purchase lands within 10 calendar days.
    Big boss: CEO/CFO buying $100k+."""
    by = {}
    for fd, tick, owner, value, boss in purchases:
        by.setdefault(tick, []).append((fd, owner, value, boss))
    clusters, bosses = [], []
    for tick, rows in by.items():
        rows.sort()
        for i, (fd, owner, value, boss) in enumerate(rows):
            d0 = pd.Timestamp(str(fd)) - pd.Timedelta(days=window_days)
            lo = int(d0.strftime("%Y%m%d"))
            owners = {o for f, o, _, _ in rows[: i + 1] if f >= lo}
            if len(owners) >= cluster_n:
                clusters.append((fd, tick, 1))
            if boss and value >= 1e5:
                bosses.append((fd, tick, 1))
    return clusters, bosses


def earnings_gap_signals(filings_events: dict, ohlc: dict, cal, thr=0.02):
    """From overnight earnings 8-K events {(day, ticker): [text]}: the gap that morning (open vs prior
    close). Returns (ups, downs) as signals dated the event day (trades start the next session)."""
    cal = [int(d) for d in cal]
    ups, downs = [], []
    for (day, tick), texts in filings_events.items():
        if not any("2.02" in t for t in texts) or tick not in ohlc or day not in cal:
            continue
        k = cal.index(day)
        if k == 0:
            continue
        o, c = ohlc[tick]
        op, pc = o.get(day), c.get(cal[k - 1])
        if not (op and pc):
            continue
        g = op / pc - 1
        if g >= thr:
            ups.append((day, tick, 1))
        elif g <= -thr:
            downs.append((day, tick, 1))
    return ups, downs


# ------------------------------------------------------------------ R: the reel's pairs trade
def reel_pairs(grids: dict, cal, hold=1, window=663, pct=0.90, costs=(0.5e-4, 0.5e-4)):
    """5-minute log returns (bp). Without an intercept, regress QQQ on SPY and IEF over the prior 663 bars;
    gap = QQQ - (b1 SPY + b2 IEF). If |gap| is beyond the 90th percentile of the prior 663 gaps: long QQQ /
    short b1 SPY when QQQ lags (gap < 0), the reverse when it leads; out after `hold` bars."""
    q, s, i = grids["QQQ"], grids["SPY"], grids["IEF"]
    days = np.intersect1d(np.intersect1d(q.days, s.days), i.days)
    rows = lambda g: np.searchsorted(g.days, days)
    Q, S, I = (g.c[rows(g)] for g in (q, s, i))
    ok = q.ok[rows(q)] & s.ok[rows(s)] & i.ok[rows(i)]
    Qo, So = q.o[rows(q)], s.o[rows(s)]

    def lr(x):
        return np.diff(np.log(x), axis=1, prepend=np.nan) * 1e4
    rq, rs, ri = lr(Q).ravel(), lr(S).ravel(), lr(I).ravel()
    valid = np.isfinite(rq) & np.isfinite(rs) & np.isfinite(ri) & np.repeat(ok, Q.shape[1])
    rq, rs, ri = (np.where(valid, x, 0.0) for x in (rq, rs, ri))
    sm = lambda x: pd.Series(x).rolling(window, min_periods=window // 2).sum().shift(1).to_numpy()
    a, b, c = sm(rs * rs), sm(rs * ri), sm(ri * ri)
    u, v = sm(rs * rq), sm(ri * rq)
    det = a * c - b * b
    with np.errstate(invalid="ignore", divide="ignore"):
        b1 = (c * u - b * v) / det
        b2 = (a * v - b * u) / det
    gap = rq - (b1 * rs + b2 * ri)
    p90 = pd.Series(np.abs(gap)).rolling(window, min_periods=window // 2).quantile(pct).shift(1).to_numpy()
    D, Sn = Q.shape
    gap, p90, b1 = gap.reshape(D, Sn), p90.reshape(D, Sn), b1.reshape(D, Sn)
    cpos = {int(d): k for k, d in enumerate(cal)}
    first, last = 6, Sn - 1 - hold                                   # from 10:00; flat by the close

    def make(flip, mult):
        daily = np.zeros(len(cal))
        trades, tdays = [], []
        for d in range(D):
            if not ok[d] or int(days[d]) not in cpos:
                continue
            s_ = first
            while s_ <= last:
                g, lim, beta = gap[d, s_], p90[d, s_], b1[d, s_]
                if not (np.isfinite(g) and np.isfinite(lim) and np.isfinite(beta)) or abs(g) <= lim:
                    s_ += 1
                    continue
                side = 1 if g < 0 else -1
                if flip:
                    side = -side
                e = s_ + 1
                x = e + hold - 1
                rq_ = Q[d, x] / Qo[d, e] - 1
                rs_ = S[d, x] / So[d, e] - 1
                pnl = side * (rq_ - beta * rs_) - 2 * mult * (costs[0] + abs(beta) * costs[1])
                pnl /= (1 + abs(beta))                                # per dollar across both legs
                daily[cpos[int(days[d])]] += pnl
                trades.append(pnl)
                tdays.append(cpos[int(days[d])])
                s_ = x + 1
        return daily, trades, tdays
    return make
