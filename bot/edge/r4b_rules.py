"""Round 4b: the four strategies from Instagram @italian_founder's reel, exactly as the cards state them.

  X1  Internal Bar Strength, SPY: at 15:55 NY, IBS = (price - day low) / (day high - day low). Below 0.20 buy;
      sell at a later 15:55 check above 0.50. No stop, no target.
  X2  the same on all four index ETFs (SPY, QQQ, IWM, DIA), equal weight: does it generalise?
  X3  Turnaround Tuesday, DIA: on Monday buy the first time price is under its 25-day average; sell at
      Tuesday's close (the card's 23:10 server time is after the US close).
  X4  12-month momentum, QQQ: hold for the month only if last month closed above the close 12 months earlier.
  X5  Daily range breakout, USD/JPY: high/low of server-time 00:00-06:00 (server = New York + 7h, the usual
      broker clock); buy stop at the high, sell stop at the low, first fill cancels the other, stop on the
      other side, out at 21:00 server time.

X1-X4 are long-only, so each is scored against simply holding the same ETF over the same time in the
market: the strategy's return minus (time in market x the ETF's average daily return up to that day).
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .sim import STOP_SLIP, stop_entry, walk

NY = ZoneInfo("America/New_York")
LAST = 77                  # the 15:55-16:00 bar on a 5-minute grid


def _ok_days(g):
    return np.where(g.ok & np.isfinite(g.day_close))[0]


class Path:
    """Per-day strategy returns on a sequence of days, with exposure and trades, for one instrument."""

    def __init__(self, n):
        self.ret = np.zeros(n)          # gross strategy return attributed to each day
        self.expo = np.zeros(n)         # fraction of the day's close-to-close move held (for the benchmark)
        self.cost = np.zeros(n)         # number of sides traded that day
        self.trade = np.full(n, -1)     # trade id active that day
        self.n_trades = 0


def _excess(path, mkt, mult, cost):
    """Strategy minus benchmark (exposure x the market's average daily return over prior days only)."""
    prior_mean = pd.Series(mkt).expanding(min_periods=20).mean().shift(1).fillna(0.0).to_numpy()
    return path.ret - path.expo * prior_mean - path.cost * cost * mult


def _make(paths, cal, costs):
    """paths: list of (Path, days_yyyymmdd, mkt_daily_returns, cost). Equal weight across instruments."""
    pos = {int(d): k for k, d in enumerate(cal)}

    def make(flip, mult):
        daily = np.zeros(len(cal))
        trades, tdays = [], []
        for path, days, mkt, cost in paths:
            ex = _excess(path, mkt, mult, cost)
            for k, d in enumerate(days):
                daily[pos[int(d)]] += ex[k] / len(paths)
            for tid in range(path.n_trades):
                idx = np.where(path.trade == tid)[0]
                if len(idx):
                    trades.append(float(ex[idx].sum()))
                    tdays.append(pos[int(days[idx[0]])])
        return daily, np.array(trades), np.array(tdays, int)
    return make


# ------------------------------------------------------------------ X1/X2: IBS
def ibs_path(g, lo_th=0.20, hi_th=0.50):
    days = _ok_days(g)
    px = g.o[days, LAST]                                   # the 15:55 price (fills there)
    hi = np.array([g.h[d, :LAST].max() for d in days])
    lo = np.array([g.l[d, :LAST].min() for d in days])
    now = g.c[days, LAST - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ibs = np.where(hi > lo, (now - lo) / (hi - lo), 0.5)
    p = Path(len(days))
    mkt = np.r_[0.0, px[1:] / px[:-1] - 1]
    held, tid = False, -1
    for k in range(len(days)):
        if held:                                         # carried from yesterday's 15:55 to today's
            p.ret[k] += px[k] / px[k - 1] - 1
            p.expo[k] = 1.0
            p.trade[k] = tid
            if ibs[k] > hi_th:
                held = False
                p.cost[k] += 1
        elif ibs[k] < lo_th and k + 1 < len(days):
            held, tid = True, p.n_trades
            p.n_trades += 1
            p.cost[k] += 1
            p.trade[k] = tid
    return p, g.days[days], mkt


# ------------------------------------------------------------------ X3: Turnaround Tuesday
def tuesday_path(g, n=25):
    days = _ok_days(g)
    dc = g.day_close[days]
    sma = pd.Series(dc).rolling(n, min_periods=n).mean().shift(1).to_numpy()   # prior 25 closes only
    wd = np.array([datetime.strptime(str(int(x)), "%Y%m%d").weekday() for x in g.days[days]])
    p = Path(len(days))
    mkt = np.r_[0.0, dc[1:] / dc[:-1] - 1]
    for k in range(len(days) - 1):
        if wd[k] != 0 or wd[k + 1] != 1 or not np.isfinite(sma[k]):
            continue
        d = days[k]
        c = g.c[d]
        hit = np.where(c[:LAST] < sma[k])[0]
        if not len(hit):
            continue
        s = hit[0]
        entry = g.o[d, s + 1]
        tid = p.n_trades
        p.n_trades += 1
        p.ret[k] += dc[k] / entry - 1
        p.expo[k] += (LAST - s) / (LAST + 1)              # part of Monday held
        p.cost[k] += 1
        p.trade[k] = tid
        p.ret[k + 1] += dc[k + 1] / dc[k] - 1
        p.expo[k + 1] += 1.0
        p.cost[k + 1] += 1
        p.trade[k + 1] = tid
    return p, g.days[days], mkt


# ------------------------------------------------------------------ X4: 12-month momentum
def momentum_path(g, months=12):
    days = _ok_days(g)
    dc = g.day_close[days]
    ym = g.days[days] // 100
    month_end = np.r_[ym[1:] != ym[:-1], True]           # last trading day of each month
    ends = np.where(month_end)[0]
    p = Path(len(days))
    mkt = np.r_[0.0, dc[1:] / dc[:-1] - 1]
    held, tid = False, -1
    for i in range(len(ends) - 1):
        e0, e1 = ends[i], ends[i + 1]                    # decide at the close of month i, hold through month i+1
        want = i >= months and dc[e0] > dc[ends[i - months]]
        if want and not held:
            held, tid = True, p.n_trades
            p.n_trades += 1
            p.cost[e0] += 1
            p.trade[e0] = tid
        elif not want and held:
            held = False
            p.cost[e0] += 1
        if held:
            for k in range(e0 + 1, e1 + 1):
                p.ret[k] += dc[k] / dc[k - 1] - 1
                p.expo[k] = 1.0
                p.trade[k] = tid
    return p, g.days[days], mkt


# ------------------------------------------------------------------ X5: USD/JPY range breakout
def server_offset_h(utc_ms):
    """Broker 'server time' = New York time + 7 hours (GMT+2 in US winter, GMT+3 in US summer)."""
    ny = datetime.fromtimestamp(utc_ms / 1000, tz=timezone.utc).astimezone(NY)
    return int(ny.utcoffset().total_seconds() // 3600) + 7


def fx_breakout_events(m, range_h=(0, 6), exit_h=21):
    """m: minute candles {t (UTC ms), o, h, l, c}. One trade per server day at most."""
    t = m["t"]
    if not len(t):
        return []
    out = []
    first = datetime.fromtimestamp(t[0] / 1000, tz=timezone.utc).date()
    last = datetime.fromtimestamp(t[-1] / 1000, tz=timezone.utc).date()
    for day in pd.date_range(first, last, freq="D"):
        if day.weekday() >= 5:
            continue
        midnight_utc = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
        off = server_offset_h(midnight_utc + 12 * 3_600_000)
        srv0 = midnight_utc - off * 3_600_000            # server-time midnight, in UTC ms
        a, b = np.searchsorted(t, [srv0 + range_h[0] * 3_600_000, srv0 + range_h[1] * 3_600_000])
        z = np.searchsorted(t, srv0 + exit_h * 3_600_000)
        if b - a < 300 or z - b < 600:                     # not enough data in the range or the day
            continue
        hi, lo = m["h"][a:b].max(), m["l"][a:b].min()
        o, h, l, c = m["o"][b:z], m["h"][b:z], m["l"][b:z], m["c"][b:z]
        up, dn = h >= hi, l <= lo
        k_up = int(np.argmax(up)) if up.any() else None
        k_dn = int(np.argmax(dn)) if dn.any() else None
        if k_up is None and k_dn is None:
            continue
        if k_up is not None and k_dn is not None and k_up == k_dn:
            continue                                       # both in the same minute: can't tell which first
        if k_dn is None or (k_up is not None and k_up < k_dn):
            side, k, level, stop = 1, k_up, hi, lo
        else:
            side, k, level, stop = -1, k_dn, lo, hi
        entry = stop_entry(o[k], level, side)
        ex = walk(o, h, l, c, side, k, stop=stop, entry_at_open=False)
        out.append({"day": int(day.strftime("%Y%m%d")), "side": side, "entry": float(entry), "exit": float(ex)})
    return out
