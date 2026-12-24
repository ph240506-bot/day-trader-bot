"""Small-cap replay: picks the right signals, replays entries/exits with the live rule functions, applies
daily brakes, and each rule changes the result in the direction it should."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from bot.smallcap import replay as RP
from bot.smallcap.config import SCConfig

NY = RP.NY


def bars_ny(day, start_hhmm, prices, vol=10000):
    h, m = map(int, start_hhmm.split(":"))
    t0 = datetime(day.year, day.month, day.day, h, m, tzinfo=NY).astimezone(timezone.utc)
    idx = pd.date_range(t0, periods=len(prices), freq="5min", tz="UTC")
    rows = []
    for a, b in zip([prices[0]] + list(prices[:-1]), prices):
        rows.append((a, max(a, b), min(a, b), b, vol))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)


def cfg(**kw):
    c = SCConfig()
    c.entry_mode, c.require_above_vwap = "pullback", False
    for k, v in kw.items():
        setattr(c, k, v)
    return c


D = datetime(2026, 12, 15)


def test_signal_selection():
    t = datetime(2026, 12, 15, 14, 40, tzinfo=timezone.utc).isoformat()
    rows = [{"time": t, "symbol": "AAA", "action": "watching", "ai": "strong", "price": "4"},
            {"time": t, "symbol": "AAA", "action": "bought", "ai": "strong", "price": "4.1"},      # same day: once
            {"time": t, "symbol": "BBB", "action": "skipped", "ai": "", "price": "3", "reason": "stale"},
            {"time": t, "symbol": "CCC", "action": "skipped", "ai": "strong", "price": "3"},
            {"time": t, "symbol": "DDD", "action": "pass", "ai": "weak", "price": "3"}]
    assert [s[1] for s in RP.signals(rows)] == ["AAA", "CCC"]


def _spike_fade():
    # 9:35 signal at 4.00; spike to 4.40, dip to 4.15, bounce (buy ~4.25), pop to 4.42 (+3.5%), fade to 3.60
    return [4.0, 4.4, 4.15, 4.25, 4.42, 4.2, 4.0, 3.9, 3.8, 3.7, 3.6] + [3.6] * 30


def test_old_rules_buy_the_bounce_and_stop_out():
    b = bars_ny(D, "09:35", _spike_fade())
    t0 = b.index[0]
    old = RP.variants(cfg())[0][1]
    tr = RP.simulate(t0, "AAA", 4.0, b, old, 600)
    assert tr and tr["pnl"] < 0 and tr["why"] == "stop-loss"


def test_lock_in_gains_turns_it_around():
    b = bars_ny(D, "09:35", _spike_fade())
    lock = RP.variants(cfg())[2][1]
    tr = RP.simulate(b.index[0], "AAA", 4.0, b, lock, 600)
    old = RP.simulate(b.index[0], "AAA", 4.0, b, RP.variants(cfg())[0][1], 600)
    assert tr["pnl"] > old["pnl"] and tr["why"] in ("breakeven stop", "trailing stop")


def test_no_buys_before_10_waits_for_a_later_dip():
    b = bars_ny(D, "09:35", _spike_fade())
    early = RP.variants(cfg())[1][1]
    tr = RP.simulate(b.index[0], "AAA", 4.0, b, early, 600)
    # before 10 it only tracks the 4.40 high; after 10 the stock keeps falling past the 15% "move failed" line
    assert tr is None


def test_scratch_rule_and_brakes():
    flat = [4.0, 4.4, 4.1, 4.2] + [4.19] * 40
    b = bars_ny(D, "10:05", flat)
    old, scratch = RP.variants(cfg())[0][1], RP.variants(cfg())[3][1]
    a = RP.simulate(b.index[0], "AAA", 4.0, b, old, 600)
    s = RP.simulate(b.index[0], "AAA", 4.0, b, scratch, 600)
    assert a["why"].startswith("time limit") and s["why"].startswith("not working")
    t = lambda m: datetime(2026, 12, 15, 15, m, tzinfo=timezone.utc)          # noqa: E731
    trades = [{"entry_t": t(0), "exit_t": t(5), "pnl": -5}, {"entry_t": t(10), "exit_t": t(15), "pnl": -5},
              {"entry_t": t(20), "exit_t": t(25), "pnl": 9}]
    assert len(RP.apply_brakes(trades, RP.variants(cfg())[4][1])) == 2
    assert len(RP.apply_brakes(trades, old)) == 3


def test_full_replay_offline(monkeypatch, tmp_path):
    now = datetime.now(timezone.utc)
    day = (now - timedelta(days=5)).astimezone(NY)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    b = bars_ny(day, "09:35", _spike_fade())
    j = tmp_path / "smallcap.csv"
    j.write_text("time,symbol,source,ai,rule,price,gap_pct,action,reason\n"
                 f"{b.index[0].isoformat()},AAA,news,strong,strong,4.0,12,watching,FDA\n")
    monkeypatch.setenv("SC_JOURNAL_PATH", str(j))
    monkeypatch.setattr(RP.Prices, "__init__", lambda self, *a: setattr(self, "cache", {}))
    monkeypatch.setattr(RP.Prices, "load", lambda self, syms: self.cache.update({"AAA": b}))
    monkeypatch.setattr(RP, "borrowable", lambda syms, k, s: set(syms))
    RP.main()
    text = (tmp_path / "replay.txt").read_text()
    assert "Old settings" in text and "ALL (your current settings)" in text and "1 AI-approved" in text
    assert "SHORT THE FADE" in text and "borrowable today" in text


def test_fade_signals_need_8pct_and_track_ai():
    t = datetime(2026, 12, 15, 14, 40, tzinfo=timezone.utc).isoformat()
    rows = [{"time": t, "symbol": "AAA", "action": "filtered", "gap_pct": "12", "price": "4"},
            {"time": t, "symbol": "AAA", "action": "watching", "ai": "strong", "gap_pct": "12", "price": "4"},
            {"time": t, "symbol": "BBB", "action": "filtered", "gap_pct": "5", "price": "3"},
            {"time": t, "symbol": "CCC", "action": "pass", "ai": "weak", "gap_pct": "20", "price": "3"}]
    got = {s: ai for _, s, _, ai in RP.fade_signals(rows)}
    assert got == {"AAA": True, "CCC": False}


def _day(path_pre, path_after):
    """Pre-market/early bars from 9:30 then bars from 10:00 on, ending after 3:55pm."""
    pre = bars_ny(D, "09:30", path_pre, vol=20000)
    rest = bars_ny(D, "10:00", path_after + [path_after[-1]] * (80 - len(path_after)), vol=20000)
    return pd.concat([pre, rest])


def test_short_fade_wins_when_it_fades_and_stops_when_it_squeezes():
    c = cfg()
    fade = _day([4.0, 4.6, 4.8, 4.7, 4.5, 4.4], [4.3, 4.1, 4.0, 3.9, 3.8, 3.7, 3.6])
    t = RP.short_fade(fade.index[0], "AAA", fade, 600, c)
    assert t and t["pnl"] > 0 and t["why"] == "bought back at 3:55pm"
    assert t["entry_t"].astimezone(NY).hour == 10                     # no short before 10am
    squeeze = _day([4.0, 4.6, 4.8, 4.7, 4.5, 4.4], [4.3, 4.2, 4.6, 5.0, 5.4])
    s = RP.short_fade(squeeze.index[0], "AAA", squeeze, 600, c)
    assert s and s["pnl"] < 0 and s["why"] == "stop above the high"
    up = _day([4.0, 4.2, 4.4, 4.6, 4.8, 5.0], [5.2, 5.4, 5.6, 5.8])   # never below VWAP: no trade
    assert RP.short_fade(up.index[0], "AAA", up, 600, c) is None
