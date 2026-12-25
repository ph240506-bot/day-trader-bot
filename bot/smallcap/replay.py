"""Replay the small-cap bot's past month with and without the December-review rules.

Takes every stock the AI approved (journal rows: watching / bought / dry-run / skipped), replays the bot's own
entry logic (pullback watch, VWAP check, stop placement, sizing) and exits on real 5-minute prices, using the
SAME rule functions the live bot uses (bot/smallcap/rules.py). Then compares:
  old settings | + no buys before 10am | + lock in gains | + sell if not working | + daily brakes | all of them

5-minute bars are coarse (the live bot checks every 2 seconds) and fills here assume 0.5% slippage each way,
so treat the totals as a comparison between settings, not an exact P&L.

Also tests the OPPOSITE trade, research only ("short the fade"): every stock that was up 8%+ when the bot saw it,
shorted after 10am the first time a 5-minute bar closes below the day's VWAP, stop 1% above the day's high
(never more than 10% away), bought back at 3:55pm. Split by AI-approved and by whether Alpaca lets you
borrow the stock TODAY (borrow status changes daily, so that column is only a rough guide).

    Pi: botreplay        (DAYS=30 by default)   -> journal/replay.txt
"""
import math
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..review import Prices
from ..report import _ts, money, read_csv
from . import rules
from .engine import Position, Watch, pullback_step
from .broker import round_price

NY = ZoneInfo("America/New_York")
SLIP = 0.005
APPROVED = ("watching", "bought", "dry-run", "skipped")


def signals(rows):
    """First AI-approved row per stock per New York day -> [(time, symbol, price)]."""
    out, seen = [], set()
    for r in rows:
        act = r.get("action")
        if act not in APPROVED or (act == "skipped" and r.get("ai") != "strong" and r.get("rule") != "momentum"):
            continue
        t, sym = _ts(r.get("time")), r.get("symbol")
        try:
            px = float(r.get("price") or 0)
        except ValueError:
            px = 0
        if t is None or not sym or px <= 0:
            continue
        key = (sym, t.astimezone(NY).date())
        if key not in seen:
            seen.add(key)
            out.append((t, sym, px))
    return sorted(out)


def session_of(ny):
    m = ny.hour * 60 + ny.minute
    if 570 <= m < 950:
        return "regular"
    if 950 <= m < 960:
        return "closing"
    if 240 <= m < 570:
        return "premarket"
    return "closed"


def _path(b):
    return (b.open, b.low, b.high, b.close) if b.close >= b.open else (b.open, b.high, b.low, b.close)


def simulate(t0, sym, px, bars, c, equity):
    """One approved signal -> trade dict (entry/exit times, pnl $, pct) or None if the bot wouldn't have bought."""
    if bars is None or bars.empty:
        return None
    d0 = t0.astimezone(NY).replace(hour=4, minute=0, second=0, microsecond=0)
    day = bars[(bars.index >= d0) & (bars.index < d0 + timedelta(hours=16))]
    before = day[day.index < t0]
    after = day[day.index >= t0 - timedelta(minutes=t0.minute % 5, seconds=t0.second)]
    if after.empty:
        return None
    vol = before["volume"] if "volume" in before else pd.Series(0.0, index=before.index)
    pv, v = float(((before.high + before.low + before.close) / 3 * vol).sum()), float(vol.sum())
    pull = c.entry_mode == "pullback"
    w = Watch(sym, t0.timestamp(), max(px, float(before.high.max()) if len(before) else px))
    if pull:
        if px <= w.high * (1 - c.pullback_max_pct / 100):
            return None
        if px <= w.high * (1 - c.pullback_min_pct / 100):
            w.state, w.low = "pulling", px
    p = None
    for ts, b in after.iterrows():
        ny, now = ts.astimezone(NY), ts.timestamp()
        sess = session_of(ny)
        bvol = float(b.get("volume", 0) or 0)
        if p is None:
            late = sess == "regular" and (960 - (ny.hour * 60 + ny.minute)) < c.no_entry_before_close_min
            if sess not in ("regular", "premarket") or late or (sess == "premarket" and not c.trade_premarket):
                return None
            if rules.before_earliest(ny, c):
                if not pull:
                    return None                           # live bot: skipped, no second chance
                w.high, w.started = max(w.high, b.high), now
            else:
                if pull and now - w.started > c.watch_min * 60:
                    return None
                vwap = pv / v if v > 0 else None
                for price in (_path(b) if pull else (px,)):
                    if pull:
                        step = pullback_step(w, price, c)
                        if step == "abandon":
                            return None
                        if step != "buy" or (c.require_above_vwap and vwap is not None and price < vwap):
                            continue
                        stop = round_price(min(w.low * (1 - c.stop_buffer_pct / 100), price * (1 - c.min_stop_pct / 100),
                                               price - c.min_stop_cents / 100))
                        if (price - stop) / price * 100 > c.max_stop_pct:
                            return None
                    else:
                        stop = round_price(price * (1 - c.stop_pct / 100))
                    entry = price * (1 + SLIP)
                    risk = entry - stop
                    dollars = min(c.position_usd, equity * c.max_position_pct / 100)
                    qty = min(math.floor(dollars / entry), math.floor(equity * c.risk_per_trade_pct / 100 / max(risk, 1e-6)))
                    if qty < 1 or risk <= 0:
                        return None
                    p = Position(sym, qty, entry, stop, round_price(entry + c.reward_risk * risk), entry, now)
                    p.qty0, p.opened_at, p.cost = qty, ts, qty * entry
                    break
            pv += (b.high + b.low + b.close) / 3 * bvol
            v += bvol
            continue
        for price in _path(b):
            p.high = max(p.high, price)
            p.stop = rules.new_stop(p, c)
            why = rules.exit_reason(p, price, now, c, sess)
            if why == "partial":
                n = rules.partial_qty(p, c)
                p.realized += (price * (1 - SLIP) - p.entry) * n
                p.qty -= n
                p.partial_done = True
                continue
            if why:
                fill = (min(price, p.stop) if why.endswith("stop") or why == "stop-loss" else price) * (1 - SLIP)
                pnl = p.realized + (fill - p.entry) * p.qty
                return {"symbol": sym, "entry_t": p.opened_at, "exit_t": ts, "pnl": pnl,
                        "pct": pnl / p.cost * 100, "why": why}
    if p is not None:                                       # data ran out: close at the last price
        last = float(after.close.iloc[-1]) * (1 - SLIP)
        pnl = p.realized + (last - p.entry) * p.qty
        return {"symbol": sym, "entry_t": p.opened_at, "exit_t": after.index[-1], "pnl": pnl,
                "pct": pnl / p.cost * 100, "why": "data end"}
    return None


def apply_brakes(trades, c):
    """Daily limits: max trades a day, stop after N losses, max positions open at once."""
    out = []
    for day in sorted({t["entry_t"].astimezone(NY).date() for t in trades}):
        taken = []
        for t in sorted((t for t in trades if t["entry_t"].astimezone(NY).date() == day), key=lambda t: t["entry_t"]):
            losses = sum(1 for x in taken if x["exit_t"] <= t["entry_t"] and x["pnl"] < 0)
            open_now = sum(1 for x in taken if x["exit_t"] > t["entry_t"])
            if len(taken) >= c.max_trades_per_day or open_now >= c.max_positions:
                continue
            if c.max_losses_per_day > 0 and losses >= c.max_losses_per_day:
                continue
            taken.append(t)
        out += taken
    return out


# ---------------------------------------------------------------- short the fade (research only)
SHORT_FROM, SHORT_LAST, SHORT_EXIT = 600, 840, 955          # 10:00, 14:00, 15:55 New York (minutes)
SHORT_MIN_GAP, SHORT_STOP_OVER_HIGH, SHORT_MAX_STOP = 8.0, 1.0, 10.0


def fade_signals(rows):
    """First sighting per stock per New York day of a stock up SHORT_MIN_GAP%+ -> [(time, symbol, price, ai_ok)]."""
    first, ai_ok = {}, set()
    for r in rows:
        t, sym = _ts(r.get("time")), r.get("symbol")
        try:
            gap, px = float(r.get("gap_pct") or 0), float(r.get("price") or 0)
        except ValueError:
            continue
        if t is None or not sym or px <= 0:
            continue
        key = (sym, t.astimezone(NY).date())
        if r.get("ai") == "strong":
            ai_ok.add(key)
        if gap >= SHORT_MIN_GAP and key not in first:
            first[key] = (t, sym, px)
    return sorted((t, s, px, (s, t.astimezone(NY).date()) in ai_ok) for (s, _), (t, _, px) in first.items())


def short_fade(t0, sym, bars, equity, c, slip=SLIP):
    """One stock -> short trade dict, or None if it never fell below VWAP in the entry window."""
    if bars is None or bars.empty or "volume" not in bars:
        return None
    d0 = t0.astimezone(NY).replace(hour=4, minute=0, second=0, microsecond=0)
    day = bars[(bars.index >= d0) & (bars.index < d0 + timedelta(hours=16))]
    pv = v = 0.0
    high, p = 0.0, None
    for ts, b in day.iterrows():
        m = ts.astimezone(NY).hour * 60 + ts.astimezone(NY).minute
        if p is None:
            pv += (b.high + b.low + b.close) / 3 * b.volume
            v += b.volume
            high = max(high, b.high)
            if ts < t0 or m < SHORT_FROM or v <= 0:
                continue
            if m > SHORT_LAST:
                return None
            if b.close < pv / v:
                entry = b.close * (1 - slip)
                stop = min(high * (1 + SHORT_STOP_OVER_HIGH / 100), entry * (1 + SHORT_MAX_STOP / 100))
                dollars = min(c.position_usd, equity * c.max_position_pct / 100)
                qty = min(math.floor(dollars / entry), math.floor(equity * c.risk_per_trade_pct / 100 / max(stop - entry, 1e-6)))
                if qty < 1:
                    return None
                p = {"symbol": sym, "entry_t": ts, "entry": entry, "stop": stop, "qty": qty}
            continue
        if b.high >= p["stop"]:
            return _short_done(p, ts, p["stop"] * (1 + slip), "stop above the high")
        if m >= SHORT_EXIT:
            return _short_done(p, ts, b.close * (1 + slip), "bought back at 3:55pm")
    return _short_done(p, day.index[-1], day.close.iloc[-1] * (1 + slip), "data end") if p else None


def _short_done(p, ts, exit_px, why):
    pnl = (p["entry"] - exit_px) * p["qty"]
    return {"symbol": p["symbol"], "entry_t": p["entry_t"], "exit_t": ts, "pnl": pnl,
            "pct": pnl / (p["entry"] * p["qty"]) * 100, "why": why}


def borrowable(symbols, key, secret):
    """Stocks Alpaca says are shortable AND easy to borrow right now."""
    try:
        from alpaca.trading.client import TradingClient
        tc = TradingClient(key, secret, paper=True)
    except Exception:
        return set()
    ok = set()
    for s in symbols:
        try:
            a = tc.get_asset(s)
            status = str(getattr(a, "borrow_status", "") or "").lower()
            if getattr(a, "shortable", False) and "easy" in status:
                ok.add(s)
        except Exception:
            pass
    return ok


def short_section(fsigs, prices, c, equity, etb):
    trades = [(t, ai) for t0, s, px, ai in fsigs
              for t in [short_fade(t0, s, prices.get(s), equity, c)] if t]
    double = [t for t0, s, px, ai in fsigs for t in [short_fade(t0, s, prices.get(s), equity, c, SLIP * 2)] if t]
    rows = [("Every +8% stock the bot saw", [t for t, _ in trades]),
            ("  ...same, with double slippage", double),
            ("Only AI-approved ones", [t for t, ai in trades if ai]),
            ("Only ones borrowable today", [t for t, _ in trades if t["symbol"] in etb]),
            ("AI-approved AND borrowable today", [t for t, ai in trades if ai and t["symbol"] in etb])]
    out = ["", f"SHORT THE FADE (research only, not traded): {len(fsigs)} stocks seen up {SHORT_MIN_GAP:.0f}%+",
           "  Short after 10am on the first 5-min close below VWAP, stop 1% over the day's high, buy back 3:55pm."]
    out += [summary_row(n, t) for n, t in rows]
    allt = [t for t, _ in trades]
    if allt:
        why = pd.Series([t["why"] for t in allt]).value_counts()
        out.append("  How they ended: " + ", ".join(f"{k} {v}" for k, v in why.items()))
        out.append(f"  Borrowable today: {len(etb)} of {len({t['symbol'] for t in allt})} stocks that triggered")
    return out


def variants(c):
    old = replace(c, earliest_entry="", breakeven_at_pct=0.0, partial_at_pct=0.0, scratch_min=0,
                  max_trades_per_day=6, max_losses_per_day=0)
    return [("Old settings (before this update)", old),
            ("+ no buys before " + (c.earliest_entry or "10:00"), replace(old, earliest_entry=c.earliest_entry or "10:00")),
            ("+ lock in gains (breakeven / half)", replace(old, breakeven_at_pct=c.breakeven_at_pct or 2.0,
                                                          partial_at_pct=c.partial_at_pct or 3.0)),
            ("+ sell if not up after " + f"{c.scratch_min or 20}m", replace(old, scratch_min=c.scratch_min or 20)),
            ("+ daily brakes (2 trades, 2 losses)", replace(old, max_trades_per_day=2, max_losses_per_day=2)),
            ("ALL (your current settings)", c)]


def run_variant(sigs, prices, c, equity):
    raw = [t for t in (simulate(t0, s, px, prices.get(s), c, equity) for t0, s, px in sigs) if t]
    return apply_brakes(raw, c)


def summary_row(name, trades):
    if not trades:
        return f"  {name:38} {0:4} trades"
    pnl = np.array([t["pnl"] for t in trades])
    pct = np.array([t["pct"] for t in trades])
    return (f"  {name:38} {len(trades):4} trades | win {np.mean(pnl > 0) * 100:3.0f}% | total {money(pnl.sum()):>9} | "
            f"avg {pct.mean():+.2f}% | worst {pct.min():+.1f}%")


def main():
    from .config import SCConfig
    days = int(os.getenv("DAYS", "30"))
    c = SCConfig()
    equity = float(os.getenv("REPLAY_EQUITY", "600"))
    now = datetime.now(timezone.utc)
    start, end = now - timedelta(days=days + 1), now - timedelta(minutes=16)
    rows = read_csv(c.journal_path, start.isoformat(timespec="seconds"))
    sigs = signals(rows)
    print(f"Replaying {len(sigs)} AI-approved signals from the last {days} days ...", flush=True)
    px = Prices(c.alpaca_key, c.alpaca_secret, start, end)
    px.load(sorted({s for _, s, _ in sigs}))
    out = [f"SMALL-CAP REPLAY, last {days} days, {now:%Y-%m-%d %H:%M} UTC | {len(sigs)} AI-approved signals | "
           f"${equity:.0f} account, entry style: {c.entry_mode}",
           "Same signals, same prices, different rules. 5-minute bars and 0.5% slippage each way: compare the rows,",
           "don't read the totals as exact dollars.", ""]
    results = {}
    for name, v in variants(c):
        results[name] = run_variant(sigs, px, v, equity)
        out.append(summary_row(name, results[name]))
    out += ["", "  Trades under ALL (your current settings):"]
    for t in sorted(results["ALL (your current settings)"], key=lambda t: t["entry_t"]):
        out.append(f"    {t['entry_t'].astimezone(NY):%m-%d %H:%M} {t['symbol']:6} {t['pct']:+6.2f}% {money(t['pnl']):>8}  {t['why']}")
    fsigs = fade_signals(rows)
    px.load(sorted({s for _, s, _, _ in fsigs}))
    trig = {t["symbol"] for t0, s, p_, ai in fsigs for t in [short_fade(t0, s, px.get(s), equity, c)] if t}
    print(f"Short-the-fade test: {len(fsigs)} stocks, checking which {len(trig)} are borrowable ...", flush=True)
    short_lines = short_section(fsigs, px, c, equity, borrowable(sorted(trig), c.alpaca_key, c.alpaca_secret))
    old = results["Old settings (before this update)"]
    reasons = pd.Series([t["why"] for t in old]).value_counts() if old else pd.Series(dtype=int)
    if len(reasons):
        out.append("  How old-settings trades ended: " + ", ".join(f"{k} {v}" for k, v in reasons.items()))
    out += short_lines
    out += ["  Shorting needs a $2,000+ account at Alpaca, hard-to-borrow stocks often can't be shorted at all,",
            "  and a small cap can squeeze far past a stop. A good row here is a reason to paper-test, nothing more."]
    text = "\n".join(out)
    open(os.path.join(os.path.dirname(c.journal_path) or ".", "replay.txt"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
