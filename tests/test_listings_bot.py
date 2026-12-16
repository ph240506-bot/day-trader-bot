"""New-listing short paper bot: timing, fills, stops, funding, restarts, the report."""
import json

import pytest

from bot.listings import report
from bot.listings.apis import walk
from bot.listings.engine import H, Engine, Settings

T0 = 1_800_000_000_000          # a listing time (ms)


class FakeAPI:
    def __init__(self):
        self.trading = {"OLDUSDT"}
        self.first = {"OLDUSDT": T0 - 400 * 24 * H}
        self.coins = {"NEW", "kPEP", "OLD"}
        self.mid = {"NEW": 1.0, "kPEP": 0.002}
        self.funding = 0.003
        self.calls = 0

    def binance_trading_usdt(self):
        return set(self.trading)

    def binance_first_candle(self, sym):
        return self.first.get(sym)

    def binance_hours(self, sym, start, n):
        return [(start + k * H, 1.0, 1.01, 0.8) for k in range(n)]

    def hl_coins(self):
        return self.coins

    def hl_mid(self, coin):
        return self.mid.get(coin)

    def hl_book(self, coin):
        m = self.mid[coin]
        return [(m * 0.999, 1e9)], [(m * 1.001, 1e9)]

    def hl_funding_sum(self, coin, t0, t1):
        return self.funding


class Clock:
    def __init__(self, ms):
        self.t = ms / 1000

    def __call__(self):
        return self.t

    def to(self, ms):
        self.t = ms / 1000


def make(tmp_path, api=None, clock=None, **kw):
    api = api or FakeAPI()
    clock = clock or Clock(T0 - H)
    s = Settings(equity0=1000.0, discover_every_s=0, **kw)
    sent = []
    eng = Engine(api, s, str(tmp_path / "state.json"), lambda k, t, m: sent.append(t), now=clock)
    return eng, api, clock, sent


def test_walk_book():
    assert walk([(10.0, 5), (9.0, 100)], 50) == 10.0
    assert walk([(10.0, 5), (9.0, 100)], 140) == pytest.approx(140 / (5 + 90 / 9))
    assert walk([(10.0, 1)], 50) is None


def test_full_cycle_short_then_day7_cover_with_funding(tmp_path):
    eng, api, clock, sent = make(tmp_path)
    eng.tick()                                            # first run: OLD is history
    assert eng.state["status"]["OLDUSDT"] == "old"
    api.trading.add("NEWUSDT"); api.first["NEWUSDT"] = T0
    clock.to(T0 + 23 * H); eng.tick()
    assert not eng.state["open"]                          # not before 24h
    clock.to(T0 + 24 * H + 60_000); eng.tick()
    pos = eng.state["open"][0]
    assert pos["coin"] == "NEW" and pos["notional"] == 100 and pos["entry_px"] == pytest.approx(0.999)
    api.mid["NEW"] = 0.8
    clock.to(T0 + 168 * H); eng.tick()
    tr = eng.state["closed"][0]
    assert tr["reason"] == "end of day 7" and tr["exit_px"] == pytest.approx(0.8008)
    want = (0.999 - 0.8008) / 0.999 - 2 * 0.00045 + 0.003
    assert tr["net"] == pytest.approx(want) and eng.state["equity"] == pytest.approx(1000 + 100 * want)
    assert tr["backtest_net"] == pytest.approx(0.2 - 0.003 + 0.003)      # spot 1.0 -> 0.8, model costs
    assert any("SHORT" in s for s in sent) and any("cover" in s for s in sent)


def test_stop_loss(tmp_path):
    eng, api, clock, _ = make(tmp_path)
    eng.tick()
    api.trading.add("NEWUSDT"); api.first["NEWUSDT"] = T0
    clock.to(T0 + 24 * H); eng.tick()
    api.mid["NEW"] = 1.3
    clock.to(T0 + 30 * H); eng.tick()
    tr = eng.state["closed"][0]
    assert tr["reason"] == "stop +25%" and tr["net"] < -0.25


def test_skips_no_perp_late_and_full(tmp_path):
    eng, api, clock, _ = make(tmp_path, max_open=1)
    eng.tick()
    for s, t in (("NEWUSDT", T0), ("NOPERPUSDT", T0), ("PEPUSDT", T0 + 10 * H), ("LATEUSDT", T0 - 20 * H)):
        api.trading.add(s); api.first[s] = t
    api.coins.add("LATE")
    clock.to(T0 + 24 * H); eng.tick()
    st = eng.state["status"]
    assert st["NEWUSDT"] == "short" and st["NOPERPUSDT"] == "skipped: no Hyperliquid perp"
    assert st["LATEUSDT"] == "skipped: missed: bot was off at entry time"
    clock.to(T0 + 34 * H); eng.tick()
    assert st["PEPUSDT"] == "skipped: 10 shorts already open" or eng.state["status"]["PEPUSDT"].startswith("skipped: 10")


def test_k_prefixed_coin_and_restart_keeps_everything(tmp_path):
    eng, api, clock, _ = make(tmp_path)
    eng.tick()
    api.trading.add("PEPUSDT"); api.first["PEPUSDT"] = T0
    clock.to(T0 + 24 * H); eng.tick()
    assert eng.state["open"][0]["coin"] == "kPEP"
    eng2, _, _, _ = make(tmp_path, api=api, clock=clock)  # restart from the saved file
    assert eng2.state["open"][0]["coin"] == "kPEP" and eng2.state["status"]["PEPUSDT"] == "short"


def test_data_errors_dont_kill_the_loop(tmp_path):
    eng, api, clock, _ = make(tmp_path)
    api.binance_trading_usdt = lambda: (_ for _ in ()).throw(OSError("down"))
    eng.tick()                                            # logs a warning, saves, carries on
    assert (tmp_path / "state.json").exists()


def test_report_prints(tmp_path, capsys):
    eng, api, clock, _ = make(tmp_path)
    eng.tick()
    api.trading.add("NEWUSDT"); api.first["NEWUSDT"] = T0
    clock.to(T0 + 24 * H); eng.tick()
    api.mid["NEW"] = 0.9
    clock.to(T0 + 168 * H); eng.tick()
    report.main(str(tmp_path / "state.json"))
    out = capsys.readouterr().out
    assert "Closed shorts: 1" in out and "backtest promised" in out and "real fills vs the backtest" in out
