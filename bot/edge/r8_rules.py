"""Round 8 rules: pure functions turning data into events for r4_rules.event_hyp. Settings fixed in advance."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")

# Widely known fully franked ASX dividend payers. Franking can change: check before trading.
FULLY_FRANKED = ["CBA", "WBC", "NAB", "ANZ", "BHP", "RIO", "FMG", "WES", "WOW", "COL", "TLS", "SUN", "JBH", "BEN",
                 "BOQ", "MPL", "HVN", "SUL", "WHC", "NHC"]
FRANK = 0.30 / 0.70          # credit per $1 of fully franked dividend at the 30% company tax rate
MAX_YIELD = 0.12             # skip "dividends" over 12% of the price (capital returns, data errors)


def franking_events(data, credit=True, exit_at="open"):
    """Buy at the close the day before ex-dividend, sell at the ex-day open (or close). The exit 'price' includes
    the cash dividend, plus the franking credit when credit=True."""
    days, opens, closes = data.get("days", []), data.get("open", []), data.get("close", [])
    pos = {d: i for i, d in enumerate(days)}
    out = []
    for ex, amt in (data.get("divs") or {}).items():
        i = pos.get(int(ex))
        if not i:
            continue
        cum = closes[i - 1]
        px = opens[i] if exit_at == "open" else closes[i]
        if cum <= 0 or px <= 0 or amt <= 0 or amt / cum > MAX_YIELD:
            continue
        out.append({"day": days[i - 1], "side": 1, "entry": cum, "exit": px + amt + (amt * FRANK if credit else 0.0)})
    return out


def _first_on_or_after(cal, d):
    k = int(np.searchsorted(cal, d))
    return int(cal[k]) if k < len(cal) else None


def short_interest_events(monthly, prices, cal, top=0.10, min_universe=40, change=False):
    """monthly: [(date, {code: pct})]; prices: {code: {yyyymmdd: adj close}}. Each month, short the most-shorted
    tenth (or the tenth whose short % rose most) against the average stock, entering ~month-end (8+ days after
    the position date, so the data was public) and holding to the next month-end. -> xs-long events, side -1."""
    cal = np.asarray(sorted(cal))
    out = []
    prev = None
    for k in range(len(monthly) - 1):
        d0, pct = monthly[k]
        d1 = monthly[k + 1][0]
        e0 = _first_on_or_after(cal, int((pd.Timestamp(d0) + pd.Timedelta(days=8)).strftime("%Y%m%d")))
        e1 = _first_on_or_after(cal, int((pd.Timestamp(d1) + pd.Timedelta(days=8)).strftime("%Y%m%d")))
        if not e0 or not e1 or e1 <= e0:
            prev = pct
            continue
        rets, score = {}, {}
        for code, p in pct.items():
            px = prices.get(code)
            if not px or e0 not in px or e1 not in px or px[e0] <= 0:
                continue
            if change:
                if not prev or code not in prev:
                    continue
                score[code] = p - prev[code]
            else:
                score[code] = p
            rets[code] = (px[e0], px[e1])
        prev = pct
        if len(rets) < min_universe:
            continue
        bench = float(np.mean([b / a - 1 for a, b in rets.values()]))
        n = max(1, int(len(score) * top))
        for code in sorted(score, key=lambda c: -score[c])[:n]:
            a, b = rets[code]
            out.append({"day": e0, "side": -1, "entry": a, "exit": b, "bench": bench})
    return out


def stable_events(arr, buy, sell, max_days=7):
    """Resting limit buy at `buy` (filled when a minute trades below it), resting sell at `sell` (filled when a
    minute trades above it), else sold at the close after max_days. One position at a time."""
    t, lo, hi, c = arr["t"], arr["l"], arr["h"], arr["c"]
    if not len(t):
        return []
    buys = np.flatnonzero(lo < buy - 1e-4)
    sells = np.flatnonzero(hi > sell + 1e-4)
    out, k = [], 0
    while k < len(buys):
        i = buys[k]
        j_s = np.searchsorted(sells, i + 1)
        cap = np.searchsorted(t, t[i] + max_days * 86_400_000)
        if j_s < len(sells) and sells[j_s] < cap:
            j, px = sells[j_s], sell
        else:
            j = min(cap, len(t) - 1)
            px = c[j]
        day = int(datetime.fromtimestamp(t[i] / 1000, timezone.utc).strftime("%Y%m%d"))
        out.append({"day": day, "side": 1, "entry": buy, "exit": float(px)})
        k = np.searchsorted(buys, j + 1)
    return out


def delisting_events(announcements, daily_for, max_days=14):
    """Short each delisted coin at the first daily open after the announcement; buy back at the close of the
    day before the delisting (or after 7 days if no date), at most max_days."""
    out, seen = [], set()
    for ann_ms, when, bases in announcements:
        for base in bases:
            if (base, when) in seen:
                continue
            seen.add((base, when))
            d = daily_for(base + "USDT")
            t = d.get("t") if d else None
            if t is None or not len(t):
                continue
            i = int(np.searchsorted(t, ann_ms + 1))
            if i >= len(t):
                continue
            if when:
                stop = int(datetime.strptime(str(when), "%Y%m%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
                j = int(np.searchsorted(t, stop)) - 1
            else:
                j = i + 6
            j = min(j, i + max_days - 1, len(t) - 1)
            if j < i:
                continue
            day = int(datetime.fromtimestamp(t[i] / 1000, timezone.utc).strftime("%Y%m%d"))
            out.append({"day": day, "side": -1, "entry": float(d["o"][i]), "exit": float(d["c"][j])})
    return out


def close_push_events(bars, threshold):
    """5-minute regular-hours bars of one ETF. When the price at 3:30pm is threshold+ away from yesterday's close,
    trade in that direction from 3:30pm to the close (leveraged-ETF rebalancing pressure)."""
    if bars is None or bars.empty:
        return []
    ny = pd.DatetimeIndex(bars.index).tz_convert(NY)
    df = pd.DataFrame({"close": bars["close"].to_numpy(float), "day": ny.year * 10000 + ny.month * 100 + ny.day,
                       "m": ny.hour * 60 + ny.minute})
    out, prev_close = [], None
    for day, g in df.groupby("day", sort=True):
        last = g["close"].iloc[-1]
        at = g[g["m"] == 925]                       # bar starting 3:25pm closes at 3:30pm
        if prev_close and len(at) and g["m"].iloc[-1] >= 955:
            p = float(at["close"].iloc[0])
            move = p / prev_close - 1
            if abs(move) >= threshold:
                out.append({"day": int(day), "side": 1 if move > 0 else -1, "entry": p, "exit": float(last)})
        prev_close = float(last)
    return out


def month_end_events(daily, hold=3):
    """daily: DataFrame day/close for one ETF. Buy the close `hold` trading days before month-end, sell at the
    month-end close. Benchmark: the average `hold`-day return of all earlier windows (so: vs a random 3 days)."""
    d = daily.sort_values("day")
    days, close = d["day"].to_numpy(int), d["close"].to_numpy(float)
    if len(days) < 300:
        return []
    month = days // 100
    rets = close[hold:] / close[:-hold] - 1
    out = []
    for k in np.flatnonzero(month[1:] != month[:-1]):            # k = last trading day of a month
        e = k - hold
        if e < 260:
            continue
        bench = float(np.mean(rets[:e - hold + 1]))
        out.append({"day": int(days[e]), "side": 1, "entry": close[e], "exit": close[k], "bench": bench})
    return out


def footy_bets(rows):
    """[(day, home_won, home odds, away odds)] -> arrays of single bets (one per team per game)."""
    D, O, W, FAV, HOME = [], [], [], [], []
    for day, hw, h, a in rows:
        for odds, won, home in ((h, hw == 1, True), (a, hw == 0, False)):
            D.append(day), O.append(odds), W.append(int(bool(won))), HOME.append(home)
            FAV.append(odds < (a if home else h))
    return {"day": np.array(D, np.int64), "odds": np.array(O), "won": np.array(W, np.int8),
            "fav": np.array(FAV), "home": np.array(HOME)}
