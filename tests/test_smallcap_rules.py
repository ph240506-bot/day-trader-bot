"""December-review rules: no buys before 10am, breakeven stop, half at +3%, sell if not working, daily brakes."""
import time
from datetime import datetime

import pytest

import test_smallcap as T
from bot.smallcap import engine as eng
from bot.smallcap import rules
from bot.smallcap.config import SCConfig
from bot.smallcap.engine import Engine, Position

NY = eng.NY


def cfg(tmp_path, **kw):
    c = T.cfg(tmp_path)
    c.earliest_entry, c.breakeven_at_pct, c.partial_at_pct, c.scratch_min = "10:00", 2.0, 3.0, 20
    c.max_trades_per_day, c.max_losses_per_day = 6, 2
    for k, v in kw.items():
        setattr(c, k, v)
    return c


class Clock:
    """Pin the engine's idea of New York time."""
    def __init__(self, monkeypatch, hh, mm):
        fixed = datetime(2026, 12, 21, hh, mm, tzinfo=NY)

        class DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)
        monkeypatch.setattr(eng, "datetime", DT)


def test_defaults_are_on():
    c = SCConfig()
    assert (c.earliest_entry, c.breakeven_at_pct, c.partial_at_pct, c.scratch_min, c.max_trades_per_day,
            c.max_losses_per_day) == ("10:00", 2.0, 3.0, 20, 2, 2)


def test_no_buy_before_10(tmp_path, monkeypatch):
    Clock(monkeypatch, 9, 40)
    b, sink = T.FakeBroker(T.mover()), T.Sink()
    e = Engine(cfg(tmp_path), b, T.FakeBrain(T.STRONG), sink)
    assert T.run(e.handle(T.ev())) == "skip-early" and not b.placed
    assert "before 10:00 New York" in open(e.cfg.journal_path).read()


def test_buys_after_10_and_switch_off(tmp_path, monkeypatch):
    Clock(monkeypatch, 10, 5)
    b = T.FakeBroker(T.mover())
    e = Engine(cfg(tmp_path), b, T.FakeBrain(T.STRONG), T.Sink())
    assert T.run(e.handle(T.ev())) == "bought"
    Clock(monkeypatch, 9, 5)
    (tmp_path / "b").mkdir()
    e2 = Engine(cfg(tmp_path / "b", earliest_entry=""), T.FakeBroker(T.mover()), T.FakeBrain(T.STRONG), T.Sink())
    assert T.run(e2.handle(T.ev())) == "bought"


def test_watch_only_tracks_the_high_before_10(tmp_path, monkeypatch):
    Clock(monkeypatch, 9, 45)
    b = T.FakeBroker(T.mover(price=4.0))
    e = Engine(cfg(tmp_path, entry_mode="pullback", require_above_vwap=False), b, T.FakeBrain(T.STRONG), T.Sink())
    assert T.run(e.handle(T.ev())) == "watching"
    for px in (4.4, 4.1, 4.2):                       # a dip and bounce that WOULD be a buy
        b.q = T.mover(price=px)
        T.run(e.tick())
    w = e.watching["ABCD"]
    assert not b.placed and w.high == 4.4 and w.state == "spiking"
    Clock(monkeypatch, 10, 1)
    for px in (4.2, 4.15, 4.25):                      # after 10: 4.4 high -> 4.15 is a 5.7% dip, bounce -> buy
        b.q = T.mover(price=px)
        T.run(e.tick())
    assert b.placed and b.placed[0][2] == "buy"


def _pos(entry=4.0, stop=3.8, target=4.8, qty=10, age_min=1):
    return Position("ABCD", qty, entry, stop, target, entry, time.time() - age_min * 60, "x")


def test_rules_breakeven_partial_scratch():
    c = SCConfig()
    p = _pos()
    p.high = 4.09                                     # +2.25%: stop to entry
    assert rules.new_stop(p, c) == 4.0
    p.stop = 4.0
    assert rules.exit_reason(p, 3.99, time.time(), c, "regular") == "breakeven stop"
    assert rules.exit_reason(p, 4.13, time.time(), c, "regular") == "partial"
    p.partial_done = True
    assert rules.exit_reason(p, 4.13, time.time(), c, "regular") is None
    old = _pos(age_min=21)
    assert rules.exit_reason(old, 4.0, time.time(), c, "regular") == "not working after 20m"
    assert rules.exit_reason(old, 4.05, time.time(), c, "regular") is None
    c.breakeven_at_pct = c.partial_at_pct = c.scratch_min = 0
    p2 = _pos(age_min=21)
    p2.high = 4.2
    assert rules.new_stop(p2, c) == 3.8 and rules.exit_reason(p2, 4.13, time.time(), c, "regular") is None


def test_engine_takes_half_then_breakeven(tmp_path, monkeypatch):
    Clock(monkeypatch, 10, 30)
    b, sink = T.FakeBroker(T.mover()), T.Sink()
    e = Engine(cfg(tmp_path, reward_risk=10, exit_slippage_pct=0.1), b, T.FakeBrain(T.STRONG), sink)
    T.run(e.handle(T.ev()))
    p = e.positions["ABCD"]
    qty0, entry = p.qty, p.entry
    b.q = T.mover(price=round(entry * 1.035, 2))
    T.run(e.tick())
    p = e.positions["ABCD"]
    assert p.partial_done and p.qty == qty0 - int(qty0 * 0.5) and p.stop == pytest.approx(entry, abs=0.01)
    assert "partial-sell" in open(e.cfg.journal_path).read() and p.realized > 0
    b.q = T.mover(price=round(entry - 0.01, 2))
    T.run(e.tick())
    assert "ABCD" not in e.positions and e.losses_today == 0          # half banked: overall a win
    assert "breakeven stop" in sink.sent[-1][1]


def test_two_losses_stop_the_day(tmp_path, monkeypatch):
    Clock(monkeypatch, 10, 30)
    b, sink = T.FakeBroker(T.mover()), T.Sink()
    e = Engine(cfg(tmp_path), b, T.FakeBrain(T.STRONG), sink)
    for sym in ("AAAA", "BBBB"):
        b.q = T.mover()
        assert T.run(e.handle(T.ev(sym, f"{sym} receives FDA approval"))) == "bought"
        b.q = T.mover(price=e.positions[sym].stop - 0.05)
        T.run(e.tick())
    assert e.losses_today == 2 and not e.positions
    b.q = T.mover()
    assert T.run(e.handle(T.ev("CCCC", "CCCC receives FDA approval"))) == "skip-losses"
