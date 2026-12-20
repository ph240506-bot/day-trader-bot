"""Round 5 rules: every remaining likely edge we can test with free data. Settings fixed here, before data.

  W  weather -> commodities (your soil-temperature idea): cold Iowa soil in planting season -> corn;
     cold/warm snaps in the US north-east -> natural gas; Corn Belt heat in July -> corn
  C  crypto: CME weekend gap fill, Coinbase premium, the hour before funding settles
  M  month-end pension rebalancing (stocks vs bonds)
  T  Treasury auction cycle (bonds sag before auctions, recover after)
  E  earnings-announcement premium (buy into the expected report date)
  S  S&P 500 additions / deletions after the change
  P  classic pairs trading (Gatev, Goetzmann & Rouwenhorst)
  V  FINRA short-sale volume
  A  Wikipedia attention spikes
  ML a machine-learning model on SPY's own price history (walk-forward ridge regression)
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .r4b_rules import Path
from .sim import walk

CT = ZoneInfo("America/Chicago")
H = 3_600_000


def ymd(dt):
    return int(dt.strftime("%Y%m%d"))


def to_date(d):
    return datetime.strptime(str(int(d)), "%Y%m%d")


# ------------------------------------------------------------------ W: weather
def rolling7(days, vals):
    """7-day trailing mean ending each day (needs >= 5 valid days)."""
    return pd.Series(vals).rolling(7, min_periods=5).mean().to_numpy()


def climatology(days, vals):
    """For each day, the mean of the same 7-day window (same day of year +-3) in PRIOR years only."""
    doy = np.array([to_date(d).timetuple().tm_yday for d in days])
    yr = days // 10000
    out = np.full(len(days), np.nan)
    by = {}
    for i in range(len(days)):
        by.setdefault(int(yr[i]), {})[int(doy[i])] = vals[i]
    for i in range(len(days)):
        past = [v for y, m in by.items() if y < yr[i] for dd in range(doy[i] - 3, doy[i] + 4)
                if (v := m.get(dd)) is not None and np.isfinite(v)]
        if len(past) >= 14:                                   # at least two prior years
            out[i] = float(np.mean(past))
    return out


def weather_signal_days(wx_days, score, months_days, cond, cal):
    """Trading days d whose signal, computed from weather through the PREVIOUS calendar day, meets cond.
    months_days: (start_mmdd, end_mmdd) season, inclusive."""
    idx = {int(d): i for i, d in enumerate(wx_days)}
    out = []
    for d in cal:
        mmdd = int(d) % 10000
        lo, hi = months_days
        in_season = (lo <= mmdd <= hi) if lo <= hi else (mmdd >= lo or mmdd <= hi)
        if not in_season:
            continue
        prev = ymd(to_date(d) - timedelta(days=1))
        i = idx.get(prev)
        if i is not None and np.isfinite(score[i]) and cond(score[i]):
            out.append(int(d))
    return out


def window_path(days, closes, signal_days, side=1, hold=5):
    """Buy (or short) at the close of each signal day, out at the close `hold` sessions later; no overlap.
    Returns (Path, days, market daily returns) for r4b_rules._make (scored vs holding the same ETF)."""
    days = np.asarray(days)
    c = np.asarray(closes, float)
    p = Path(len(days))
    mkt = np.r_[0.0, c[1:] / c[:-1] - 1]
    pos = {int(d): k for k, d in enumerate(days)}
    busy_until = -1
    for d in signal_days:
        k0 = pos.get(int(d))
        if k0 is None or k0 <= busy_until or k0 + hold >= len(days):
            continue
        tid = p.n_trades
        p.n_trades += 1
        p.cost[k0] += 1
        p.trade[k0] = tid
        for k in range(k0 + 1, k0 + hold + 1):
            p.ret[k] += side * (c[k] / c[k - 1] - 1)
            p.expo[k] += side
            p.trade[k] = tid
        p.cost[k0 + hold] += 1
        busy_until = k0 + hold
    return p, days, mkt


def hdd(tmean_c):
    return np.maximum(0.0, 18.3 - np.asarray(tmean_c, float))


# ------------------------------------------------------------------ C: crypto
def cme_gap_events(hours, min_gap=0.01, max_hold=120):
    """CME bitcoin futures close Friday 16:00 Chicago and reopen Sunday 17:00 Chicago. Binance trades all
    weekend, so a 'gap' opens between the two. Folklore says it fills. If |gap| >= 1%, trade toward the
    Friday price from the Sunday reopen; out when it's reached (limit), else after 5 days."""
    t, o, h, l, c = hours["t"], hours["o"], hours["h"], hours["l"], hours["c"]
    if not len(t):
        return []
    pos = {int(x): i for i, x in enumerate(t)}
    out = []
    first = datetime.fromtimestamp(t[0] / 1000, tz=timezone.utc).date()
    last = datetime.fromtimestamp(t[-1] / 1000, tz=timezone.utc).date()
    d = first + timedelta(days=(4 - first.weekday()) % 7)              # first Friday
    while d <= last:
        fri = datetime(d.year, d.month, d.day, 16, tzinfo=CT)
        sun = datetime(d.year, d.month, d.day, 17, tzinfo=CT) + timedelta(days=2)
        kf = pos.get(int(fri.timestamp() * 1000) - H)                    # the hour ending at the CME close
        ks = pos.get(int(sun.timestamp() * 1000))                        # the hour starting at the reopen
        if kf is not None and ks is not None and ks + max_hold < len(t):
            fc, so = c[kf], o[ks]
            gap = so / fc - 1
            if abs(gap) >= min_gap:
                side = -1 if gap > 0 else 1
                ex = walk(o, h, l, c, side, ks, target=fc, end=ks + max_hold - 1)
                out.append({"day": ymd(datetime.fromtimestamp(t[ks] / 1000, tz=timezone.utc)), "side": side,
                            "entry": float(so), "exit": float(ex)})
        d += timedelta(days=7)
    return out


def coinbase_premium_events(cb, bn, z_in=2.0, win=720, hold=24):
    """Coinbase (US buyers) price vs Binance. When the premium is 2+ standard deviations above its 30-day
    norm, US demand is unusually strong: go long BTC for 24 hours (short when 2+ below). No overlap."""
    common, ia, ib = np.intersect1d(cb["t"], bn["t"], return_indices=True)
    if len(common) < win + hold + 10:
        return []
    prem = cb["c"][ia] / bn["c"][ib] - 1
    s = pd.Series(prem)
    mu = s.rolling(win, min_periods=win // 2).mean().shift(1)
    sd = s.rolling(win, min_periods=win // 2).std().shift(1)
    z = ((s - mu) / sd).to_numpy()
    o, c, t = bn["o"][ib], bn["c"][ib], common
    contiguous = np.r_[np.diff(t) == H, False]
    out, k = [], 0
    while k < len(t) - hold - 1:
        if np.isfinite(z[k]) and abs(z[k]) >= z_in and contiguous[k:k + hold].all():
            side = 1 if z[k] > 0 else -1
            out.append({"day": ymd(datetime.fromtimestamp(t[k + 1] / 1000, tz=timezone.utc)), "side": side,
                        "entry": float(o[k + 1]), "exit": float(c[k + hold])})
            k += hold + 1
        else:
            k += 1
    return out


def funding_hour_events(hours_by_sym, funding_by_sym, thr=0.0003):
    """If the last funding rate was strongly positive (longs paying a lot), longs tend to close just before
    the next payment: short the hour before settlement (long if strongly negative)."""
    out = []
    for sym, f in funding_by_sym.items():
        hrs = hours_by_sym.get(sym)
        if hrs is None or not len(hrs["t"]) or not len(f["t"]):
            continue
        pos = {int(x): i for i, x in enumerate(hrs["t"])}
        ft = (f["t"] // H) * H                                           # settlement, rounded to the hour
        for i in range(1, len(ft)):
            sig = f["r"][i - 1]
            if abs(sig) < thr:
                continue
            k = pos.get(int(ft[i]) - H)
            if k is None:
                continue
            out.append({"day": ymd(datetime.fromtimestamp(hrs["t"][k] / 1000, tz=timezone.utc)), "sym": sym,
                        "side": -1 if sig > 0 else 1, "entry": float(hrs["o"][k]), "exit": float(hrs["c"][k])})
    return out


# ------------------------------------------------------------------ helpers for daily stock/ETF closes
def closes_on(cal, close_dict):
    return np.array([close_dict.get(int(d), np.nan) for d in cal], float)


def spread(day, side, r_a, r_b, **kw):
    return {"day": int(day), "side": side, "entry": 1.0, "exit": 1.0 + r_a - r_b, **kw}


# ------------------------------------------------------------------ M: month-end rebalancing
def month_end_events(cal, spy_c, tlt_c, thr=0.03, last_n=3):
    """Pension funds rebalance at month end: if stocks beat bonds by 3%+ month-to-date, they sell stocks
    and buy bonds over the last days. Trade stocks-minus-bonds the other way from the close 4 sessions
    before month end to the month-end close."""
    cal = np.asarray(cal)
    a, b = closes_on(cal, spy_c), closes_on(cal, tlt_c)
    ym = cal // 100
    ends = np.where(np.r_[ym[1:] != ym[:-1], True])[0]
    out = []
    for i in range(1, len(ends)):
        e0, e1 = ends[i - 1], ends[i]
        k = e1 - last_n
        if k <= e0 + 3:
            continue
        mtd = (a[k] / a[e0] - 1) - (b[k] / b[e0] - 1)
        if not np.isfinite(mtd) or abs(mtd) < thr:
            continue
        side = -1 if mtd > 0 else 1
        out.append(spread(cal[k + 1], side, a[e1] / a[k] - 1, b[e1] / b[k] - 1))
    return out


# ------------------------------------------------------------------ T: Treasury auctions
def auction_events(cal, tlt_c, auctions, pre=True, n=5):
    """Lou, Yan & Zhang (2013): Treasuries cheapen in the days before an auction (dealers make room) and
    recover after. pre=True: short TLT from the close 6 sessions before to the close the day before.
    pre=False: long TLT from the auction-day close to 5 sessions later. One per auction week."""
    cal = np.asarray(cal)
    c = closes_on(cal, tlt_c)
    out, last_k = [], -99
    for d, _kind in sorted(auctions):
        k = int(np.searchsorted(cal, d))
        if k >= len(cal) or cal[k] != d or k - last_k < 5:
            continue
        last_k = k
        a, b, side = (k - n - 1, k - 1, -1) if pre else (k, k + n, 1)
        if a < 0 or b >= len(cal) or not (np.isfinite(c[a]) and np.isfinite(c[b])):
            continue
        out.append({"day": int(cal[a + 1]), "side": side, "entry": float(c[a]), "exit": float(c[b])})
    return out


# ------------------------------------------------------------------ E: earnings-announcement premium
def expected_earnings_signals(ev8k, cal, lead=4):
    """Companies report about a year after the same quarter last year. From each earnings 8-K, predict the
    next one 364 days later; signal `lead` sessions before it (hold_events then enters the next session and
    holds 5, i.e. from 3 sessions before to 1 after the expected date)."""
    cal = np.asarray(cal)
    out = []
    for (day, tick), texts in ev8k.items():
        if not any("2.02" in t for t in texts):
            continue
        exp = ymd(to_date(day) + timedelta(days=364))
        k = int(np.searchsorted(cal, exp))
        if lead <= k < len(cal):
            out.append((int(cal[k - lead]), tick, 1))
    return out


def to_spread_events(hold_evs, side):
    """hold_events output (stock entry/exit + SPY bench) -> stock-minus-SPY spread trades with `side`."""
    return [spread(e["day"], side, e["exit"] / e["entry"] - 1, e["bench"], sym=e.get("sym")) for e in hold_evs]


def sp_change_signals(changes, cal, which):
    """Wikipedia's dates are the day the change takes effect. Signal = the session before, so hold_events
    enters at the open of the effective day. which: 'add' or 'remove'."""
    cal = np.asarray(cal)
    out = []
    for d, add, rem in changes:
        tick = add if which == "add" else rem
        k = int(np.searchsorted(cal, d))
        if tick and 1 <= k < len(cal):
            out.append((int(cal[k - 1]), tick, 1))
    return out


# ------------------------------------------------------------------ P: pairs trading
def _same_company(a, b):
    a2, b2 = a.replace("-", ""), b.replace("-", "")
    return a2.startswith(b2[:3]) and b2.startswith(a2[:3]) and (a2 in b2 or b2 in a2 or a2[:-1] == b2[:-1])


def pairs_events(cal, closes: dict, form=252, trade=126, n_pairs=20, z=2.0):
    """Every 6 months: the 20 stock pairs whose normalised prices tracked each other most closely over the
    past year; over the next 6 months, when a pair drifts 2 formation-standard-deviations apart, buy the
    laggard and short the leader at the next close; close when they meet again (next close) or at the end."""
    cal = np.asarray(cal)
    syms = sorted(closes)
    m = np.array([closes_on(cal, closes[s]) for s in syms]).T              # days x stocks
    out = []
    starts = [k for k in range(form, len(cal) - 5) if int(cal[k]) % 10000 in range(101, 108) or
              int(cal[k]) % 10000 in range(701, 708)]
    starts = [k for i, k in enumerate(starts) if i == 0 or k - starts[i - 1] > 100]
    for k0 in starts:
        f = m[k0 - form:k0]
        tr = m[k0:min(len(cal), k0 + trade)]
        ok = np.isfinite(f).all(axis=0) & np.isfinite(tr).all(axis=0) & (f[0] > 0)
        idx = np.where(ok)[0]
        if len(idx) < 10:
            continue
        x = f[:, idx] / f[0, idx]
        sq = (x * x).sum(axis=0)
        ssd = sq[:, None] + sq[None, :] - 2 * x.T @ x
        iu = np.triu_indices(len(idx), 1)
        order = np.argsort(ssd[iu])
        chosen = []
        for o_ in order:
            i, j = idx[iu[0][o_]], idx[iu[1][o_]]
            if _same_company(syms[i], syms[j]):
                continue
            chosen.append((i, j))
            if len(chosen) >= n_pairs:
                break
        for i, j in chosen:
            fs = f[:, i] / f[0, i] - f[:, j] / f[0, j]
            sd = fs.std()
            if not sd > 0:
                continue
            pi, pj = tr[:, i] / tr[0, i], tr[:, j] / tr[0, j]
            sprd = pi - pj
            k, n = 0, len(sprd)
            while k < n - 2:
                if abs(sprd[k]) > z * sd:
                    a = k + 1                                              # enter at the next close
                    lead = 1 if sprd[k] > 0 else -1                        # +1: i is the leader
                    b = a + 1
                    while b < n - 1 and np.sign(sprd[b]) == lead:
                        b += 1
                    b = min(b + 1, n - 1)                                  # close at the next close
                    ri, rj = tr[b, i] / tr[a, i] - 1, tr[b, j] / tr[a, j] - 1
                    r_long, r_short = (rj, ri) if lead > 0 else (ri, rj)
                    out.append(spread(cal[k0 + a], 1, r_long, r_short))
                    k = b + 1
                else:
                    k += 1
    return out


# ------------------------------------------------------------------ V: short volume
def short_volume_events(cal, shortvol: dict, opens: dict, closes: dict, n=15, hold=5):
    """Each Friday: average short-sale share of volume over the week per stock. Buy the 15 least shorted,
    short the 15 most shorted, next open to the close 5 sessions later."""
    cal = np.asarray(cal)
    out = []
    wk = np.array([to_date(d).isocalendar()[1] for d in cal])
    fridays = [k for k in range(5, len(cal) - hold - 1) if wk[k + 1] != wk[k]]
    for k in fridays:
        days = [int(d) for d in cal[k - 4:k + 1]]
        if not all(d in shortvol for d in days):
            continue
        avg = {}
        for s in set().union(*[shortvol[d].keys() for d in days]):
            v = [shortvol[d][s] for d in days if s in shortvol[d]]
            if len(v) >= 4 and s in opens:
                avg[s] = float(np.mean(v))
        if len(avg) < 2 * n + 10:
            continue
        ranked = sorted(avg, key=avg.get)
        e, x = int(cal[k + 1]), int(cal[k + hold])

        def basket(ss):
            r = [closes[s].get(x) / opens[s].get(e) - 1 for s in ss if opens[s].get(e) and closes[s].get(x)]
            return float(np.mean(r)) if len(r) >= n // 2 else None
        lo, hi = basket(ranked[:n]), basket(ranked[-n:])
        if lo is not None and hi is not None:
            out.append(spread(e, 1, lo, hi))
    return out


# ------------------------------------------------------------------ A: attention
def attention_signals(views: dict, ticker, mult=4.0, look=60, min_median=200):
    """Days a company's Wikipedia page got 4x its usual (60-day median) views."""
    days = sorted(views)
    v = np.array([views[d] for d in days], float)
    med = pd.Series(v).rolling(look, min_periods=look // 2).median().shift(1).to_numpy()
    return [(int(days[i]), ticker, 1) for i in range(len(days))
            if np.isfinite(med[i]) and med[i] >= min_median and v[i] > mult * med[i]]


# ------------------------------------------------------------------ ML: walk-forward ridge on SPY
def ml_features(c):
    r = np.r_[np.nan, c[1:] / c[:-1] - 1]
    s = pd.Series(r)
    feats = [s, s.rolling(2).sum(), s.rolling(5).sum(), s.rolling(10).sum(), s.rolling(20).sum(),
             s.rolling(20).std(), pd.Series(c) / pd.Series(c).rolling(50).mean() - 1]
    return np.column_stack([f.to_numpy() for f in feats]), r


def ridge_series(cal, closes, cost, alpha=10.0, first_year=2017):
    """Predict tomorrow's SPY return from 7 price features with ridge regression, retrained every January
    on all prior data only. Long/short when the forecast is bigger than the training set's median size."""
    cal = np.asarray(cal)
    c = closes_on(cal, closes)
    X, r = ml_features(c)
    y = np.r_[r[1:], np.nan]                                              # target: next day's return
    pos = np.zeros(len(cal))
    years = cal // 10000
    for yr in range(first_year, int(years.max()) + 1):
        test = np.where(years == yr)[0]
        train = np.where((years < yr) & np.isfinite(X).all(axis=1) & np.isfinite(y))[0]
        if len(train) < 250 or not len(test):
            continue
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-12
        A = (X[train] - mu) / sd
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y[train] - y[train].mean()))
        b0 = y[train].mean()
        thr = np.median(np.abs(A @ w + b0))
        for k in test:
            if np.isfinite(X[k]).all():
                p = ((X[k] - mu) / sd) @ w + b0
                pos[k] = np.sign(p) if abs(p) > thr else 0.0          # position for the NEXT day's move

    def make(flip, mult):
        held = -pos if flip else pos
        nxt = np.r_[r[1:], 0.0]
        pnl_next = np.nan_to_num(held * nxt)
        turn = np.abs(np.diff(np.r_[0.0, held]))
        daily = np.r_[0.0, pnl_next[:-1]] - turn * cost * mult            # P&L lands on the next day
        idx = np.where(held != 0)[0]
        return daily, pnl_next[idx], np.minimum(idx + 1, len(cal) - 1)
    return make
