"""30-day review: trade vs price-history maths, plan replay, benchmark, and a full offline run."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from bot import review as V
from bot.report import round_trips


def _bars(start, closes, spread=0.0):
    idx = pd.date_range(start, periods=len(closes), freq="5min", tz="UTC")
    c = np.array(closes, float)
    return pd.DataFrame({"open": c, "high": c + spread, "low": c - spread, "close": c}, index=idx)


T0 = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)          # 10:00 New York


def test_analyse_trade_long():
    # entry 100, runs to 110, exit at 104 after 30 min, closes the day at 95
    path = [100, 102, 106, 110, 108, 104, 104] + [100] * 40 + [95] * 20
    b = _bars(T0, path)
    t = {"symbol": "ABC", "side": "long", "pnl": 40.0, "cost": 1000.0, "qty": 10,
         "opened": T0.isoformat(), "closed": (T0 + timedelta(minutes=25)).isoformat()}
    r = V.analyse_trade(t, b)
    assert r["actual"] == pytest.approx(4.0)
    assert r["best_held"] == pytest.approx(10.0)
    assert r["to_close"] == pytest.approx(-5.0)
    lines = "\n".join(V.trade_lines([r]))
    assert "captured 40%" in lines and "+$40.00" in lines and "-$50.00" in lines


def test_analyse_trade_short_and_session_end():
    b = _bars(T0, [50, 48, 45, 47, 49] + [52] * 80)
    t = {"symbol": "XYZ", "side": "short", "pnl": 20.0, "cost": 500.0, "qty": 10,
         "opened": T0.isoformat(), "closed": (T0 + timedelta(minutes=15)).isoformat()}
    r = V.analyse_trade(t, b)
    assert r["best_held"] == pytest.approx(10.0) and r["to_close"] == pytest.approx(-4.0)
    assert V.session_end(T0, "XYZ") == datetime(2026, 12, 1, 21, 0, tzinfo=timezone.utc)
    assert V.session_end(T0, "BTCUSD") == T0 + timedelta(hours=24) and V.pair("BTCUSD") == "BTC/USD"


def test_replay_plan():
    b = _bars(T0, [100, 101, 103, 106, 99])
    assert V.replay_plan("buy", 100, 97, 105, b) == pytest.approx(5.0)
    assert V.replay_plan("buy", 100, 99.5, 105, _bars(T0, [100, 99, 110])) == pytest.approx(-0.5)
    assert V.replay_plan("sell", 100, 103, 95, b) == pytest.approx(-3.0)
    assert V.replay_plan("buy", 100, None, None, b) == pytest.approx(-1.0)


def test_round_trips_carry_qty():
    fills = [{"symbol": "A", "qty": "10", "price": "100", "side": "buy", "transaction_time": "2026-12-01T15:00:00Z"},
             {"symbol": "A", "qty": "10", "price": "104", "side": "sell", "transaction_time": "2026-12-01T15:25:00Z"}]
    t = round_trips(fills)[0]
    assert t["qty"] == 10 and t["pnl"] == 40 and t["cost"] == 1000


def test_benchmark():
    pts = [(datetime(2026, 11, 24, tzinfo=timezone.utc), 1000.0), (datetime(2026, 12, 23, tzinfo=timezone.utc), 1020.0)]
    spy = pd.Series([600.0, 630.0], index=["2026-11-24", "2026-12-23"])
    text = "\n".join(V.benchmark_lines(pts, {"SPY": spy}))
    assert "+2.00%" in text and "+5.00%" in text and "trailed it by -$30.00" in text


def test_full_review_offline(monkeypatch, tmp_path):
    import bot.report as Rp
    now = datetime.now(timezone.utc)
    t0 = (now - timedelta(days=3)).replace(hour=15, minute=0, second=0, microsecond=0)
    fills = [{"symbol": "ABC", "qty": "10", "price": "100", "side": "buy", "transaction_time": t0.isoformat()},
             {"symbol": "ABC", "qty": "10", "price": "102", "side": "sell",
              "transaction_time": (t0 + timedelta(minutes=20)).isoformat()}]

    class Acct:
        equity, last_equity = "1010", "1000"

    monkeypatch.setattr(Rp, "fetch_fills", lambda *a: (fills, Acct(), [], []))
    j = tmp_path / "trades.csv"
    j.write_text("time,symbol,side,score,price,qty,stop,target,llm_decision,llm_reason,action,reasons\n"
                 f"{t0.isoformat()},ABC,buy,4,100,10,98,104,ok,,ordered,\n"
                 f"{(t0 + timedelta(minutes=5)).isoformat()},DEF,buy,3,50,10,49,52,veto,too extended,skipped,\n")
    data = {"ABC": _bars(t0 - timedelta(hours=1), [100] * 12 + [100, 101, 103, 105, 102, 101] + [99] * 60),
            "DEF": _bars(t0 - timedelta(hours=1), [50] * 14 + [51, 53] + [53] * 60),
            "SPY": _bars(now - timedelta(days=30), np.linspace(600, 620, 30 * 288)),
            "QQQ": _bars(now - timedelta(days=30), np.linspace(500, 490, 30 * 288))}
    monkeypatch.setattr(V.Prices, "__init__", lambda self, *a: setattr(self, "cache", {}))
    monkeypatch.setattr(V.Prices, "load", lambda self, syms: self.cache.update(data))
    monkeypatch.setattr(V, "equity_history", lambda c, d: [(now - timedelta(days=29), 1000.0), (now, 1010.0)])

    import alpaca.trading.client as tc
    monkeypatch.setattr(tc, "TradingClient", lambda *a, **k: None)
    text = "\n".join(V.review_account("Main bot", "k", "s", True, 30, str(j), "main"))
    assert "Holding SPY" in text and "Holding QQQ" in text
    assert "Trades analysed against price history: 1" in text
    assert "taken" in text and "AI veto" in text
