"""Round 6: edges in places big funds can't or won't go. Settings fixed here, before any data.

  R1/R2  reverse-split round-up: own 1 share through a reverse split whose fractions are rounded UP; you end
         with a whole new share. R1 sells at the first open after the split, R2 ten sessions later (the
         rounded share often arrives late). Dollar returns on 1 share, after $3 of commissions.
  O1     odd-lot tender offers: buy 99 shares the session after a company files a buyback tender that gives
         odd lots priority, if its price is 1%+ above the market; tender them at the offer (the floor of a
         Dutch-auction range); paid around expiry.
  X1     cross-exchange funding: when Hyperliquid's funding runs above Binance's (7-day average), short the
         Hyperliquid perp and long the Binance perp (and the mirror); price moves cancel, you earn the gap.
  A1     Australian tax-year: the ASX's biggest losers since 1 July, bought in late June (after tax-loss
         selling), sold in late July, vs the average ASX stock.
  G1     federal contract awards 5x+ a company's average daily trading, bought 5 business days after the
         award starts (assumed public by then), held 20 sessions vs SPY.
  N1     spin-offs: buy the new company 20 sessions after it starts trading, hold 120 sessions vs SPY.
"""
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

COMMISSION = 3.0          # $ per round trip (moomoo-style US minimums, buy + sell)

ROUND_UP = re.compile(r"round(?:ed|ing)?\s+up\s+to\s+(?:the\s+)?(?:next|nearest)?\s*(?:higher\s+)?whole\s+share", re.I)
NOT_ROUND_UP = re.compile(r"(?:not|no)\s+(?:be\s+)?(?:\w+\s+){0,3}round(?:ed|ing)?\s+up", re.I)


def ymd(dt):
    return int(dt.strftime("%Y%m%d"))


def to_date(d):
    return datetime.strptime(str(int(d)), "%Y%m%d")


def bday_add(d, n):
    dt = to_date(d)
    step = 1 if n >= 0 else -1
    while n:
        dt += timedelta(days=step)
        if dt.weekday() < 5:
            n -= step
    return ymd(dt)


# ------------------------------------------------------------------ R: reverse split round-up
def says_round_up(text):
    """The filing promises to round fractional shares UP (and doesn't say it won't)."""
    return bool(ROUND_UP.search(text)) and not NOT_ROUND_UP.search(text)


def find_reverse_split(bars, after_day, min_ratio=2.0):
    """bars: {day: (raw open, raw close, adjusted close)}. The first reverse split on/after `after_day`:
    (ex day, ratio, raw close the session before, raw open on the ex day, raw close 10 sessions later)."""
    days = sorted(d for d in bars if d >= after_day)
    for i in range(1, len(days)):
        a, b = bars[days[i - 1]], bars[days[i]]
        if a[1] <= 0 or a[2] <= 0 or b[1] <= 0 or b[2] <= 0:
            continue
        f_prev, f_now = a[2] / a[1], b[2] / b[1]                    # adjusted/raw factor
        ratio = f_prev / f_now
        if ratio >= min_ratio:
            later = bars[days[min(i + 10, len(days) - 1)]][1] if i + 10 < len(days) else None
            return days[i], ratio, a[1], b[0], later
    return None


def round_up_events(splits, horizon="open"):
    """splits: [(ex day, ratio, pre close, ex open, close+10)] -> 1-share trades as events (exit net of $3)."""
    out = []
    for ex, ratio, pre, ex_open, later in splits:
        px = ex_open if horizon == "open" else later
        if px is None or pre <= 0:
            continue
        out.append({"day": int(ex), "side": 1, "entry": float(pre), "exit": float(px) - COMMISSION,
                    "dollars": float(px) - pre - COMMISSION, "ratio": float(ratio)})
    return out


# ------------------------------------------------------------------ O: odd-lot tenders
PRICE_RANGE = re.compile(r"not\s+(?:greater|more)\s+than\s+\$\s?([\d,]+\.?\d*)\s+(?:per\s+share\s+)?nor\s+less\s+than\s+"
                         r"\$\s?([\d,]+\.?\d*)", re.I)
PRICE_FIXED = re.compile(r"(?:purchase\s+price\s+of|price\s+of|at)\s+\$\s?([\d,]+\.\d{2})\s+per\s+share", re.I)
EXPIRES = re.compile(r"expire[sd]?\s+at\s+.{0,120}?(January|February|March|April|May|June|July|August|September|"
                     r"October|November|December)\s+(\d{1,2}),\s+(\d{4})", re.I)
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


def parse_tender(text):
    """(minimum offer price, expiry yyyymmdd or None, 'dutch'|'fixed') from a tender-offer document."""
    m = PRICE_RANGE.search(text)
    if m:
        hi, lo = float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))
        price, kind = min(hi, lo), "dutch"
    else:
        f = PRICE_FIXED.search(text)
        if not f:
            return None
        price, kind = float(f.group(1).replace(",", "")), "fixed"
    e = EXPIRES.search(text)
    exp = int(f"{e.group(3)}{MONTHS[e.group(1).lower()]:02d}{int(e.group(2)):02d}") if e else None
    return price, exp, kind


def odd_lot_events(tenders, opens_closes, cal, min_premium=0.01, shares=99):
    """tenders: [(filing day, ticker, offer price, expiry or None)]. Buy 99 shares at the close of the session
    after filing if the offer is 1%+ above it; paid the offer price at expiry (or 23 sessions later)."""
    cal = np.asarray(cal)
    out = []
    for fday, tick, offer, exp in tenders:
        k = int(np.searchsorted(cal, fday)) + 1
        oc = opens_closes.get(tick)
        if oc is None or k >= len(cal):
            continue
        entry = oc[1].get(int(cal[k]))
        if not entry or offer < entry * (1 + min_premium):
            continue
        pay = exp if exp and exp > cal[k] else int(cal[min(k + 23, len(cal) - 1)])
        cost = COMMISSION / shares
        out.append({"day": int(cal[k]), "side": 1, "entry": float(entry), "exit": float(offer) - cost,
                    "dollars": shares * (offer - entry) - COMMISSION, "paid": int(pay), "sym": tick})
    return out


# ------------------------------------------------------------------ X: cross-exchange funding
def daily_sum(t_ms, r, cal):
    s = pd.Series(r, index=pd.to_datetime(np.asarray(t_ms) - 1, unit="ms").strftime("%Y%m%d").astype(int))
    return s.groupby(level=0).sum().reindex(cal).to_numpy()


def cross_funding_series(pairs, cal, enter=0.0002, leave=0.00005, cost=0.0009):
    """pairs: {coin: (binance funding {t, r}, hyperliquid funding {t, r})}. Per coin and day, with the 7-day
    average of (HL - Binance) daily funding up to yesterday: above +enter -> earn HL - Binance (short HL perp,
    long Binance perp); below -enter -> the mirror; exit inside +-leave. cost = both legs, per open or close."""
    cal = np.asarray(cal)
    cols = []
    for coin, (bn, hl) in pairs.items():
        if not len(bn["t"]) or not len(hl["t"]):
            continue
        diff = daily_sum(hl["t"], hl["r"], cal) - daily_sum(bn["t"], bn["r"], cal)
        sig = pd.Series(diff).rolling(7, min_periods=7).mean().shift(1).to_numpy()
        pos = np.zeros(len(cal))
        for k in range(len(cal)):
            prev = pos[k - 1] if k else 0.0
            s = sig[k]
            if not np.isfinite(s) or not np.isfinite(diff[k]):
                pos[k] = 0.0
            elif prev == 0:
                pos[k] = 1.0 if s > enter else (-1.0 if s < -enter else 0.0)
            else:
                pos[k] = 0.0 if abs(s) < leave or np.sign(s) != prev else prev
        cols.append((np.nan_to_num(diff), pos))

    def make(flip, mult):
        if not cols:
            return np.zeros(len(cal)), np.zeros(0), np.zeros(0, int)
        daily = np.zeros(len(cal))
        trades, idx = [], []
        for diff, pos in cols:
            held = -pos if flip else pos
            turn = np.abs(np.diff(np.r_[0.0, held]))
            pnl = held * diff - turn * cost * mult
            daily += pnl / len(cols)
            nz = np.where(held != 0)[0]
            trades += list(pnl[nz])
            idx += list(nz)
        return daily, np.array(trades), np.array(idx, int)
    return make


# ------------------------------------------------------------------ A: Australian tax-year effect
def asx_tax_events(prices, years, bottom=0.10, min_px=0.10, min_value=20_000):
    """prices: {code: {day: (adj close, volume)}}. For each year Y: return from the first session on/after
    1 July (Y-1) to the last session on/before 15 June Y. Among stocks over A$0.10 trading A$20k+/day in early
    June, buy the bottom 10% at the close of the first session on/after 24 June, sell at the close of the first
    session on/after 20 July; bench = the average eligible stock over the same window."""
    out = []
    for y in years:
        rows = []
        for code, p in prices.items():
            days = sorted(p)
            def first_on_after(d):
                i = int(np.searchsorted(days, d))
                return days[i] if i < len(days) else None

            def last_on_before(d):
                i = int(np.searchsorted(days, d, side="right")) - 1
                return days[i] if i >= 0 else None
            a, b = first_on_after((y - 1) * 10000 + 701), last_on_before(y * 10000 + 615)
            e, x = first_on_after(y * 10000 + 624), first_on_after(y * 10000 + 720)
            if not all((a, b, e, x)) or not (a < b < e < x) or x > y * 10000 + 815 or a > (y - 1) * 10000 + 720:
                continue
            june = [p[d] for d in days if y * 10000 + 601 <= d <= y * 10000 + 615]
            if not june or p[b][0] < min_px or np.mean([c * v for c, v in june]) < min_value:
                continue
            rows.append((code, p[b][0] / p[a][0] - 1, p[e][0], p[x][0], e))
        if len(rows) < 30:
            continue
        bench = float(np.mean([r[3] / r[2] - 1 for r in rows]))
        rows.sort(key=lambda r: r[1])
        for code, fy, pe, px, e in rows[:max(3, int(len(rows) * bottom))]:
            out.append({"day": int(e), "side": 1, "entry": float(pe), "exit": float(px), "bench": bench, "sym": code})
    return out


# ------------------------------------------------------------------ G: contract awards
SUFFIX = re.compile(r"\b(incorporated|inc|corporation|corp|company|co|llc|l\.l\.c|ltd|limited|plc|holdings?|group|"
                    r"the|lp|l\.p|n\.?v|s\.?a|technologies|technology)\b\.?", re.I)


def norm_name(s):
    s = SUFFIX.sub(" ", s.lower())
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def match_awards(awards, titles):
    """awards [(day, recipient, $)] + SEC {cik: (ticker, title)} -> [(day, ticker, $)] on exact normalised names."""
    by = {}
    for tick, title in titles.values():
        n = norm_name(title)
        if len(n) >= 4 and n not in by:
            by[n] = tick
    return [(d, by[norm_name(r)], amt) for d, r, amt in awards if norm_name(r) in by]


def award_signals(matched, ohlcv, mult=5.0):
    """Signal 5 business days after the award starts if the award is 5x+ the stock's average daily dollar
    volume over the 60 sessions before it."""
    out = []
    for d, tick, amt in matched:
        oc = ohlcv.get(tick)
        if oc is None:
            continue
        days = sorted(k for k in oc if k < d)[-60:]
        if len(days) < 40:
            continue
        adv = float(np.mean([oc[k][0] * oc[k][1] for k in days]))
        if adv > 0 and amt >= mult * adv:
            out.append((bday_add(d, 5), tick, 1))
    return out


# ------------------------------------------------------------------ N: spin-offs
def spinoff_signals(filings, cik_ticker, first_day, after=20, cal=None):
    """Form 10-12B registrations -> the spun-off company's first trading day (within a year of filing) ->
    signal `after` sessions later (hold_events then buys the next open)."""
    cal = np.asarray(cal)
    out, seen = [], set()
    for fday, cik in sorted(filings):
        tick = cik_ticker.get(cik)
        if not tick or tick in seen:
            continue
        fd = first_day.get(tick)
        if not fd or not (fday <= fd <= fday + 10000):
            continue
        k = int(np.searchsorted(cal, fd)) + after
        if k < len(cal):
            out.append((int(cal[k]), tick, 1))
            seen.add(tick)
    return out
