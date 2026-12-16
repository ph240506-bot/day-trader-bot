"""Family S: liquidity sweeps / stop hunts / "smart money" setups, as exact rules on 5-minute index-ETF bars.

The idea they share: stops cluster just past obvious levels (yesterday's high/low, the opening range,
recent swing points). Price pokes through, triggers them, and snaps back; you trade the snap-back with a
stop just past the poke. Settings are fixed here, before any data is seen. Every rule uses stop / target /
limit fills, so none is ever tested reversed (sides="levels").

  S1  sweep of yesterday's high/low by 11:00, close back inside -> reverse, stop past the sweep, 2R target
  S2  same, target 0.4R (the high-win-rate shape the Instagram reel's backtest showed)
  S3  opening-range (first 15 min) breakout that fails within 3 bars -> reverse to the other side
  S4  "Turtle Soup" (Connors & Raschke 1995), intraday: a new 20-bar low/high that reverses -> fade it
  S5  ICT fair value gap: 3-bar gap on 5-min, limit entry on the retrace into it, stop past it, 2R
  S6  ICT "Silver Bullet": the same, only gaps formed and filled 10:00-11:00
"""
import numpy as np

from .rules_etf import Rule
from .sim import LIMIT_THROUGH, Book, stop_entry, walk


def _rows(g, d):
    return g.o[d], g.h[d], g.l[d], g.c[d]


def s_pdhl_sweep(g, x, target_r=2.0, last="11:00"):
    """Open inside yesterday's range; a bar trades past yesterday's high (low) and a bar closes back inside
    (same bar allowed) by `last` -> enter the other way at the next open. Stop at the sweep's extreme,
    target target_r x risk, else out at the close. If both sides get swept first, no trade."""
    b, j1 = Book(), g.end(last)
    for d in x.active:
        H, L = x.pdh[d], x.pdl[d]
        o, h, l, c = _rows(g, d)
        if not (np.isfinite(H) and np.isfinite(L)) or not (L < o[0] < H):
            continue
        hi_ext, lo_ext = -np.inf, np.inf
        for s in range(0, j1 + 1):
            if h[s] > H:
                hi_ext = max(hi_ext, h[s])
            if l[s] < L:
                lo_ext = min(lo_ext, l[s])
            if np.isfinite(hi_ext) and np.isfinite(lo_ext):
                break
            side = -1 if (np.isfinite(hi_ext) and c[s] < H) else (1 if (np.isfinite(lo_ext) and c[s] > L) else 0)
            if side:
                entry, stop = o[s + 1], (hi_ext if side < 0 else lo_ext)
                risk = (entry - stop) * side
                if risk > 0:
                    b.add(d, side, entry, walk(o, h, l, c, side, s + 1, stop=stop, target=entry + side * target_r * risk),
                          t=s + 1)
                break
    return b


def s_or_fail(g, x, n_bars=3, within=3, last="12:00"):
    """Opening range = first n_bars. The first break of it that closes back inside within `within` bars
    -> enter the other way at the next open, stop at the break's extreme, target the OR's other side.
    A break that holds is a real breakout: no trade that day."""
    b, j1 = Book(), g.end(last)
    for d in x.active:
        o, h, l, c = _rows(g, d)
        hi, lo = h[:n_bars].max(), l[:n_bars].min()
        for s in range(n_bars, j1 + 1):
            up, dn = h[s] > hi, l[s] < lo
            if up and dn:
                break
            if not (up or dn):
                continue
            side, ext = (-1, h[s]) if up else (1, l[s])
            level, other = (hi, lo) if up else (lo, hi)
            for k in range(s, min(s + within, j1 + 1)):
                ext = max(ext, h[k]) if side < 0 else min(ext, l[k])
                if (side < 0 and c[k] < level) or (side > 0 and c[k] > level):
                    entry = o[k + 1]
                    risk = (entry - ext) * side
                    if risk > 0 and (other - entry) * side > 0:
                        b.add(d, side, entry, walk(o, h, l, c, side, k + 1, stop=ext, target=other), t=k + 1)
                    break
            break
    return b


def s_turtle_soup(g, x, n=20, min_age=4, target_r=2.0, first="11:10", last="15:00"):
    """Connors & Raschke: bar s makes a new n-bar low, the previous n-bar low is at least min_age bars old;
    a buy-stop at that previous low, live on the next bar only; stop under bar s's low; 2R target.
    Mirror for highs. First setup of the day only. (n=20 bars of 5 min: starts 11:10.)"""
    b, j0, j1 = Book(), g.end(first), g.end(last)
    for d in x.active:
        o, h, l, c = _rows(g, d)
        for s in range(max(j0, n), j1):
            wl, wh = l[s - n:s], h[s - n:s]
            pl, ph = wl.min(), wh.max()
            age_l = s - (s - n + int(np.argmin(wl)))
            age_h = s - (s - n + int(np.argmax(wh)))
            setup = 1 if (l[s] < pl and age_l >= min_age) else (-1 if (h[s] > ph and age_h >= min_age) else 0)
            if setup == 0:
                continue
            k = s + 1
            level = pl if setup > 0 else ph
            stop = l[s] if setup > 0 else h[s]
            if (setup > 0 and h[k] > level) or (setup < 0 and l[k] < level):
                entry = stop_entry(o[k], level, setup)
                risk = (entry - stop) * setup
                if risk > 0:
                    b.add(d, setup, entry, walk(o, h, l, c, setup, k, stop=stop, target=entry + setup * target_r * risk,
                                                entry_at_open=False), t=k)
            break
    return b


def s_fvg(g, x, min_gap=0.0005, wait=12, target_r=2.0, first="10:00", last="15:00", fill_by=None):
    """Bullish fair value gap at bar s: low[s] > high[s-2] by min_gap. Buy limit at low[s] (the gap's top),
    live for `wait` bars; stop at high[s-2] (its bottom); target 2R. Mirror for bearish gaps. A limit fills
    only if price trades through it by LIMIT_THROUGH; the fill bar's whole range counts against the stop.
    First filled gap of the day only."""
    b, j0, j1 = Book(), g.end(first), g.end(last)
    jf = g.end(fill_by) if fill_by else g.S - 2
    for d in x.active:
        o, h, l, c = _rows(g, d)
        done = False
        for s in range(max(j0, 2), j1 + 1):
            for side, top, bot in ((1, l[s], h[s - 2]), (-1, h[s], l[s - 2])):
                if (top - bot) * side < min_gap * c[s]:
                    continue
                for k in range(s + 1, min(s + 1 + wait, jf + 1)):
                    hit = l[k] <= top * (1 - LIMIT_THROUGH) if side > 0 else h[k] >= top * (1 + LIMIT_THROUGH)
                    if hit:
                        entry = min(o[k], top) if side > 0 else max(o[k], top)
                        risk = (entry - bot) * side
                        if risk > 0:
                            ex = walk(o, h, l, c, side, k, stop=bot, target=entry + side * target_r * risk,
                                      entry_at_open=False)
                            b.add(d, side, entry, ex, t=k)
                            done = True
                        break
                if done:
                    break
            if done:
                break
    return b


S_RULES = [
    Rule("S1", "Sweep of yesterday's high/low by 11:00, closes back inside -> reverse (stop past sweep, 2R)",
         lambda g, x: s_pdhl_sweep(g, x, 2.0), "liquidity-sweep / Instagram @algo.jan reel", sides="levels"),
    Rule("S2", "Same, 0.4R target (the reel's high-win-rate shape)",
         lambda g, x: s_pdhl_sweep(g, x, 0.4), "Instagram @algo.jan reel", sides="levels"),
    Rule("S3", "15-min opening-range break that fails within 15 min -> reverse to the other side",
         s_or_fail, "failed-breakout / stop-run folklore", sides="levels"),
    Rule("S4", "Turtle Soup intraday: new 20-bar extreme that reverses -> fade (stop past it, 2R)",
         s_turtle_soup, "Connors & Raschke (1995) Street Smarts", pub=19950101, sides="levels"),
    Rule("S5", "ICT fair value gap: limit entry on the retrace into a 5-min gap, stop past it, 2R",
         s_fvg, "ICT / smart-money concepts", sides="levels"),
    Rule("S6", "ICT Silver Bullet: fair value gaps formed and filled 10:00-11:00 only, 2R",
         lambda g, x: s_fvg(g, x, first="10:05", last="11:00", fill_by="11:00"), "ICT / smart-money concepts",
         sides="levels"),
]
