"""The small-cap bot's trade-management rules, as plain functions.

The live engine and the replay (bot/smallcap/replay.py) both use these, so a replay tests exactly what the
bot does. Every rule switches off with a 0 / empty setting (see config.py, "December review" block).
"""
from .broker import round_price


def _mins(hhmm: str) -> int:
    h, m = hhmm.strip().split(":")
    return int(h) * 60 + int(m)


def before_earliest(now_ny, cfg) -> bool:
    """True before the earliest allowed buy time (New York). Pre-market is always before it."""
    return bool(cfg.earliest_entry) and now_ny.hour * 60 + now_ny.minute < _mins(cfg.earliest_entry)


def new_stop(p, cfg) -> float:
    """Where the stop should be, given the highest price since the buy (p.high). Only ever moves up."""
    stop = p.stop
    if cfg.trail_arm_pct > 0 and p.high >= p.entry * (1 + cfg.trail_arm_pct / 100):
        stop = max(stop, round_price(p.high * (1 - cfg.trail_pct / 100)))
    if cfg.breakeven_at_pct > 0 and p.high >= p.entry * (1 + cfg.breakeven_at_pct / 100):
        stop = max(stop, round_price(p.entry))
    return stop


def stop_name(p) -> str:
    if p.stop > p.entry * 1.0005:
        return "trailing stop"
    if p.stop >= p.entry * 0.9995:
        return "breakeven stop"
    return "stop-loss"


def exit_reason(p, price, now, cfg, sess):
    """What to do at this price: None (hold), 'partial' (sell part), or the reason for selling everything."""
    if price <= p.stop:
        return stop_name(p)
    if price >= p.target:
        return "target"
    if (cfg.partial_at_pct > 0 and not p.partial_done and p.qty >= 2
            and price >= p.entry * (1 + cfg.partial_at_pct / 100)):
        return "partial"
    held_min = (now - p.opened) / 60
    if cfg.scratch_min > 0 and held_min >= cfg.scratch_min and price <= p.entry * (1 + cfg.scratch_min_pct / 100):
        return f"not working after {cfg.scratch_min}m"
    if held_min > cfg.max_hold_min:
        return f"time limit {cfg.max_hold_min}m"
    if sess in ("closing", "closed"):
        return "end of session"
    return None


def partial_qty(p, cfg) -> float:
    return max(1, int(p.qty * cfg.partial_fraction)) if p.qty >= 2 else 0
