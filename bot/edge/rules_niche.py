"""Round 3: niches too small for big funds.

N  crypto NEW LISTINGS on Binance (first hours/days of a coin). Costs 0.2%/side (fresh listings have wide
   spreads). A reversed (R) result would need a short, i.e. a perpetual-futures venue.
X  altcoins day to day: the 50 most-traded coins (prior 20 days); yesterday's losers / winners / volume
   spikes, held one UTC day. Costs 0.12%/side. Scored against the average of the 50 that day.
M  US micro-caps: $1-20 stocks trading $0.5-10M a day. Open to close (market-on-open / -close orders).
   Costs 0.5%/side. Delisted stocks are missing (worst for micro-caps), so long ideas are scored against
   the average micro-cap that day.
"""
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .rules_xs import XRule
from .sim import Book

H = 3_600_000                     # one hour in ms
LAUNCH = datetime(2017, 9, 1, tzinfo=timezone.utc).timestamp() * 1000   # coins live before this = Binance's launch batch


def utc_day(ms: float) -> int:
    d = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return d.year * 10000 + d.month * 100 + d.day


def day_calendar(start=20170801, end=None) -> np.ndarray:
    end = end or utc_day(datetime.now(timezone.utc).timestamp() * 1000)
    s = pd.Timestamp(str(start))
    e = pd.Timestamp(str(end))
    r = pd.date_range(s, e, freq="D")
    return (r.year * 10000 + r.month * 100 + r.day).to_numpy()


# ------------------------------------------------------------------ N: new listings
@dataclass
class Listing:
    sym: str
    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray

    def at(self, hour: int):
        """Index of the candle starting `hour` hours after the first one (None if missing)."""
        if not len(self.t):
            return None
        target = self.t[0] + hour * H
        k = int(np.searchsorted(self.t, target))
        return k if k < len(self.t) and self.t[k] == target else None


class Listings:
    def __init__(self, raw: dict, cal=None):
        self.items = [Listing(s, a["t"], a["o"], a["h"], a["l"], a["c"]) for s, a in raw.items()
                      if len(a["t"]) >= 30 and a["t"][0] >= LAUNCH]
        self.days = day_calendar() if cal is None else np.asarray(cal)
        self.pos = {int(d): k for k, d in enumerate(self.days)}


def _hold(L: Listing, h_in: int, h_out: int):
    a, b = L.at(h_in), L.at(h_out)
    if a is None or b is None:
        return None
    return L.o[a], L.c[b], L.t[a]


def _listing_rule(cond_entry):
    """cond_entry(L) -> (h_in, h_out) or None. One trade per coin, equal weight per entry day."""
    def fn(data: Listings):
        trades = []
        for L in data.items:
            r = cond_entry(L)
            if r is None:
                continue
            tr = _hold(L, *r)
            if tr is None:
                continue
            d = data.pos.get(utc_day(tr[2]))
            if d is not None and tr[0] > 0 and tr[1] > 0:
                trades.append((d, tr[0], tr[1]))
        b = Book()
        per_day = {}
        for d, _, _ in trades:
            per_day[d] = per_day.get(d, 0) + 1
        for d, e, x in trades:
            b.add(d, 1, e, x, 1.0 / per_day[d])
        return b, np.zeros(len(data.days))
    return fn


def _day1(L):
    a, b = L.at(0), L.at(23)
    return None if a is None or b is None else L.c[b] / L.o[a] - 1


def _breakout(L):
    b = L.at(23)
    if b is None:
        return None
    hi = L.h[: b + 1].max()
    for hr in range(24, 168):
        k = L.at(hr)
        if k is not None and L.c[k] > hi:
            return hr + 1, hr + 24
    return None


N_RULES = [
    XRule("N1", "New listing: buy after the first hour, sell at the end of day 1",
          _listing_rule(lambda L: (1, 23)), "new-listing behaviour", None, "long"),
    XRule("N2", "Same, only if the first hour closed up", _listing_rule(
        lambda L: (1, 23) if L.at(0) is not None and L.c[L.at(0)] > L.o[L.at(0)] else None),
        "first-hour momentum", None, "long"),
    XRule("N3", "Day 1 fell 20%+ -> buy day 2 (24h)", _listing_rule(
        lambda L: (24, 47) if (_day1(L) or 0) < -0.2 else None), "overreaction bounce", None, "long"),
    XRule("N4", "Day 1 rose 20%+ -> buy day 2 (24h)", _listing_rule(
        lambda L: (24, 47) if (_day1(L) or 0) > 0.2 else None), "listing momentum", None, "long"),
    XRule("N5", "First hourly close above day 1's high (days 2-7) -> buy, hold 24h",
          _listing_rule(_breakout), "breakout", None, "long"),
    XRule("N6", "Hold days 2-7 after listing (not a day trade: is there a listing dump?)",
          _listing_rule(lambda L: (24, 167)), "post-listing drift", None, "long"),
]


# ------------------------------------------------------------------ X: altcoins day to day
class CryptoDaily:
    """(coins x UTC days) daily candles; members = top-50 by prior-20-day median dollar volume, with 30+
    days of history (fresh listings belong to N)."""

    def __init__(self, raw: dict, top: int = 50, cal=None):
        self.days = day_calendar() if cal is None else np.asarray(cal)
        pos = None
        self.syms = sorted(s for s, a in raw.items() if len(a["t"]))
        N, D = len(self.syms), len(self.days)
        self.o, self.c, self.qv = (np.full((N, D), np.nan) for _ in range(3))
        del pos
        for i, s in enumerate(self.syms):
            a = raw[s]
            ts = pd.to_datetime(np.asarray(a["t"], np.int64), unit="ms", utc=True)
            dints = (ts.year * 10000 + ts.month * 100 + ts.day).to_numpy()
            cols = np.searchsorted(self.days, dints)
            cols = np.where((cols < D) & (self.days[np.minimum(cols, D - 1)] == dints), cols, -1)
            ok = cols >= 0
            self.o[i, cols[ok]], self.c[i, cols[ok]], self.qv[i, cols[ok]] = a["o"][ok], a["c"][ok], a["qv"][ok]
        qv = pd.DataFrame(self.qv.T)
        med = qv.rolling(20, min_periods=15).median().shift(1).to_numpy().T
        prior_days = np.cumsum(np.isfinite(self.c), axis=1) - np.isfinite(self.c)   # completed days before today
        med = np.where(prior_days >= 30, med, np.nan)
        self.med_qv = med
        self.prev_ret = np.full((N, D), np.nan)
        self.prev_ret[:, 1:] = (self.c / self.o - 1)[:, :-1]
        self.prev_spike = np.full((N, D), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.prev_spike[:, 1:] = (self.qv[:, :-1] / med[:, 1:])
        self.members = []
        for d in range(D):
            v = np.where(np.isfinite(med[:, d]) & np.isfinite(self.o[:, d]) & np.isfinite(self.c[:, d]), med[:, d], -1)
            idx = np.argsort(-v, kind="stable")[:top]
            self.members.append(idx[v[idx] > 0])


def _rank_long(data, signal, k, top, cond=None):
    b, hedge = Book(), np.zeros(len(data.days))
    for d, mem in enumerate(data.members):
        if len(mem) < 3 * k:
            continue
        v = signal[mem, d]
        good = np.isfinite(v) if cond is None else (np.isfinite(v) & cond[mem, d])
        cand, vv = mem[good], v[good]
        if not len(cand):
            continue
        pick = cand[np.argsort(-vv if top else vv, kind="stable")[:k]]
        for i in pick:
            b.add(d, 1, data.o[i, d], data.c[i, d], 1.0 / k)
        hedge[d] = len(pick) / k * np.nanmean(data.c[mem, d] / data.o[mem, d] - 1)
    return b, hedge


X_RULES = [
    XRule("X1", "Top-50 coins: buy yesterday's 5 biggest losers for one day",
          lambda x: _rank_long(x, x.prev_ret, 5, top=False), "crypto short-term reversal", None, "xs-long"),
    XRule("X2", "Top-50 coins: buy yesterday's 5 biggest winners for one day",
          lambda x: _rank_long(x, x.prev_ret, 5, top=True), "crypto short-term momentum", None, "xs-long"),
    XRule("X3", "Top-50 coins: buy yesterday's 5 biggest volume spikes (3x+, closed up) for one day",
          lambda x: _rank_long(x, x.prev_spike, 5, top=True, cond=(x.prev_spike >= 3) & (x.prev_ret > 0)),
          "attention / volume momentum", None, "xs-long"),
]


# ------------------------------------------------------------------ M: US micro-caps
class MicroData:
    """(stocks x trading days). Prices split-adjusted for returns; raw close and volume decide membership:
    yesterday's raw close $1-20 and prior-20-day median dollar volume $0.5-10M."""

    def __init__(self, ohlc: pd.DataFrame, raw: pd.DataFrame, lo_dv=5e5, hi_dv=1e7, lo_px=1.0, hi_px=20.0):
        days = np.unique(ohlc["day"].to_numpy())
        self.days = days
        self.syms = sorted(ohlc["symbol"].astype(str).unique())
        def piv(df, col):                          # float32: ~3,000 stocks x 2,750 days stays ~35 MB a table
            d = df[["symbol", "day", col]].assign(symbol=df["symbol"].astype(str)).drop_duplicates(["symbol", "day"],
                                                                                                   keep="last")
            return d.pivot(index="day", columns="symbol", values=col).reindex(index=days, columns=self.syms) \
                .astype("float32")
        o, c, v = piv(ohlc, "open"), piv(ohlc, "close"), piv(ohlc, "volume")
        rc = piv(raw, "close")
        rv = piv(raw, "volume")
        self.o, self.c = o.to_numpy().T, c.to_numpy().T
        self.pc = c.shift(1).to_numpy().T
        rdv = (rc * rv)
        dv20 = rdv.rolling(20, min_periods=15).median().shift(1).to_numpy().T
        prev_px = rc.shift(1).to_numpy().T
        vol = v.to_numpy().T
        vmed = v.rolling(20, min_periods=15).median().shift(2).to_numpy().T        # the 20 days before yesterday
        N, D = self.o.shape
        self.gap = self.o / self.pc - 1
        self.prev_ret = np.full((N, D), np.nan)
        self.prev_ret[:, 1:] = (self.c / self.pc - 1)[:, :-1]
        self.prev_vol_x = np.full((N, D), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.prev_vol_x[:, 1:] = vol[:, :-1] / vmed[:, 1:]
        ok = (np.isfinite(self.o) & np.isfinite(self.c) & np.isfinite(self.pc) & (prev_px >= lo_px)
              & (prev_px <= hi_px) & (dv20 >= lo_dv) & (dv20 <= hi_dv))
        self.member = ok
        self.members = [np.where(ok[:, d])[0] for d in range(D)]


def _micro_events(m, mask, side=1, long_only=True, min_div=5):
    b, hedge = Book(), np.zeros(len(m.days))
    for d in range(len(m.days)):
        idx = np.where(mask[:, d] & m.member[:, d])[0]
        if not len(idx):
            continue
        w = 1.0 / max(len(idx), min_div)
        for i in idx:
            b.add(d, side, m.o[i, d], m.c[i, d], w)
        if long_only:
            mem = m.members[d]
            hedge[d] = len(idx) * w * np.nanmean(m.c[mem, d] / m.o[mem, d] - 1)
    return b, hedge


def _nz(a):
    return np.nan_to_num(a, nan=0.0)


M_RULES = [
    XRule("M1", "Micro-cap gaps DOWN 10%+ -> buy the open, sell the close",
          lambda m: _micro_events(m, _nz(m.gap) <= -0.10), "overreaction in small stocks", None, "xs-long"),
    XRule("M2", "Micro-cap gaps UP 10%+ -> short the open, cover at the close (needs shorting)",
          lambda m: _micro_events(m, _nz(m.gap) >= 0.10, side=-1, long_only=False), "gap fade", None, "ls"),
    XRule("M3", "Micro-caps: buy yesterday's 10 biggest losers at the open, sell the close",
          lambda m: _rank_long(_MicroView(m), m.prev_ret, 10, top=False), "short-term reversal", None, "xs-long"),
    XRule("M4", "Micro-caps: buy yesterday's 10 biggest winners at the open, sell the close",
          lambda m: _rank_long(_MicroView(m), m.prev_ret, 10, top=True), "day-2 momentum", None, "xs-long"),
    XRule("M5", "Yesterday 5x volume and up 10%+ -> buy open to close",
          lambda m: _micro_events(m, (_nz(m.prev_vol_x) >= 5) & (_nz(m.prev_ret) >= 0.10)),
          "attention momentum", None, "xs-long"),
    XRule("M6", "Micro-cap gaps UP 10%+ -> buy the open, sell the close (gap and go)",
          lambda m: _micro_events(m, _nz(m.gap) >= 0.10), "gap and go", None, "xs-long"),
]


class _MicroView:
    def __init__(self, m):
        self.days, self.members, self.o, self.c = m.days, m.members, m.o, m.c
