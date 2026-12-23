"""Watchlist forward-test bot: each strategy trades exactly by its rule on a fake live market, runs on its
own clock, survives a broken feed, and the report reads the result."""
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from bot.watchlist import report
from bot.watchlist.engine import CARRY_FEE, NY, Engine, bday_add

H = 3_600_000


def ny(y, m, d, hh, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=NY).astimezone(timezone.utc)


class Fake:
    def __init__(self):
        self.funding = {"BTC": [], "ETH": []}
        self.bn = {"t": [], "o": [], "c": []}
        self.cb = {"t": [], "c": []}
        self.day_bars = {}          # (sym, date) -> list of 5-min bars
        self.daily = {}             # (sym, date) -> daily bar
        self.fail = set()
        self.until = None           # last finished hour visible to the feed (like the real APIs)

    def hl_funding(self, coin, start_ms):
        if "carry" in self.fail:
            raise RuntimeError("HL down")
        return [x for x in self.funding[coin] if x[0] >= start_ms]

    def binance_btc_hours(self, start):
        i = [k for k, t in enumerate(self.bn["t"]) if t >= start and (self.until is None or t <= self.until)]
        return {k: [v[j] for j in i] for k, v in self.bn.items()}

    def coinbase_btc_hours(self, start):
        i = [k for k, t in enumerate(self.cb["t"]) if t >= start and (self.until is None or t <= self.until)]
        return {k: [v[j] for j in i] for k, v in self.cb.items()}

    def bars(self, symbols, tf, start, end):
        out = {s: [] for s in symbols}
        for s in symbols:
            if tf == "5Min":
                out[s] = self.day_bars.get((s, start.astimezone(NY).date()), [])
            elif start.year == 2016:
                out[s] = [{"t": start + timedelta(days=k), "o": 100, "h": 100, "l": 100, "c": 100 * 1.0004 ** k}
                          for k in range(300)]
            else:
                b = self.daily.get((s, end.astimezone(NY).date()))
                out[s] = [b] if b else []
        return out


def test_carry_accrues_funding_and_f4_switches(tmp_path):
    f = Fake()
    t0 = ny(2026, 1, 5, 12)
    e = Engine(f, str(tmp_path / "s.json"), log=lambda s: None)
    e.tick(t0)
    c = e.state["carry"]
    assert c["fees3"] == pytest.approx(CARRY_FEE * 1000) and c["f3"] == 0
    base = int(t0.timestamp() * 1000)
    for k in range(1, 31):
        for coin in ("BTC", "ETH"):
            f.funding[coin].append((base + k * H, 0.0001))
    e.tick(t0 + timedelta(hours=31))
    assert c["hours"] == 30 and c["f3"] == pytest.approx(30 * 0.0001 * 1000)
    assert c["f4_on"] and c["fees4"] == pytest.approx(CARRY_FEE * 1000)       # switched on after a day positive
    assert c["f4"] == pytest.approx((30 - 24) * 0.0001 * 1000)


def _btc(f, start, n, spike_at=None):
    for k in range(n):
        t = start + k * H
        px = 50000 + k
        f.bn["t"].append(t), f.bn["o"].append(px - 0.5), f.bn["c"].append(px)
        prem = 0.001 * ((k * 7919) % 11 - 5) / 5
        if spike_at is not None and k == spike_at:
            prem = 0.05
        f.cb["t"].append(t), f.cb["c"].append(px * (1 + prem))


def test_coinbase_premium_enters_next_hour_and_exits_after_24(tmp_path):
    f = Fake()
    start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    _btc(f, start, 830, spike_at=780)
    e = Engine(f, str(tmp_path / "s.json"), log=lambda s: None)
    t_signal = start + 780 * H

    def at(hours_after):
        f.until = t_signal + (hours_after - 1) * H
        e.coinbase(datetime.fromtimestamp((t_signal + hours_after * H + 60_000) / 1000, tz=timezone.utc))
    at(1)
    cb = e.state["coinbase"]
    assert cb["pending"]["side"] == 1 and cb["pending"]["entry_t"] == t_signal + H
    at(2)
    assert cb["open"]["entry"] == f.bn["o"][781]
    at(25)
    assert cb["open"] is None and len(cb["trades"]) == 1
    tr = cb["trades"][0]
    assert tr["exit"] == f.bn["c"][781 + 23]
    assert tr["net"] == pytest.approx(f.bn["c"][804] / f.bn["o"][781] - 1 - 0.0024)


def _day(f, sym, d, low_close):
    bars = []
    for k in range(78):
        t = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY) + timedelta(minutes=5 * k)
        px = 100 + (5 if k < 40 else (0.2 if low_close else 4.9))
        bars.append({"t": t.astimezone(timezone.utc), "o": px, "h": px + 0.1, "l": px - 0.1, "c": px})
    bars[0]["h"], bars[0]["l"] = 106, 99
    f.day_bars[(sym, d)] = bars


def test_ibs_buys_low_closes_and_sells_above_half(tmp_path):
    f = Fake()
    e = Engine(f, str(tmp_path / "s.json"), log=lambda s: None)
    _day(f, "SPY", date(2026, 1, 5), low_close=True)
    e.ibs(ny(2026, 1, 5, 16, 0))                                       # too early: nothing
    assert e.state["ibs"]["last_day"] is None
    e.ibs(ny(2026, 1, 5, 16, 25))
    st = e.state["ibs"]
    assert "SPY" in st["open"] and st["open"]["SPY"]["entry"] == pytest.approx(100.2)
    assert "QQQ" not in st["open"]                                     # no bars for QQQ that day
    e.ibs(ny(2026, 1, 5, 17, 0))                                       # once per day
    _day(f, "SPY", date(2026, 1, 6), low_close=False)
    e.ibs(ny(2026, 1, 6, 16, 25))
    assert not st["open"] and len(st["trades"]) == 1
    tr = st["trades"][0]
    assert tr["days"] == 1 and tr["net"] == pytest.approx(104.9 / 100.2 - 1 - 1e-4)
    assert tr["excess"] == pytest.approx(tr["net"] - st["mean_daily"]["SPY"])


def test_earnings_premium_schedule_entry_exit(tmp_path):
    f = Fake()
    uni = tmp_path / "universe.json"
    uni.write_text(json.dumps(["AAA", "BBB"]))
    last_year = (date(2026, 1, 8) - timedelta(days=364)).isoformat()
    sec = lambda syms: {"AAA": [(f"{last_year}T21:05:00", "2.02,9.01")], "BBB": [("2025-03-01T12:00:00", "5.02")]}
    e = Engine(f, str(tmp_path / "s.json"), log=lambda s: None, universe_path=str(uni), sec=sec)
    days = [date(2026, 1, 2) + timedelta(days=k) for k in range(10)]
    for d in days:
        if d.weekday() < 5:
            t = datetime(d.year, d.month, d.day, 14, 30, tzinfo=timezone.utc)
            f.daily[("SPY", d)] = {"t": t, "o": 100, "h": 100, "l": 100, "c": 100}
            k = days.index(d)
            f.daily[("AAA", d)] = {"t": t, "o": 50 + k, "h": 0, "l": 0, "c": 50.5 + k}
    for d in days:
        e.earnings(ny(d.year, d.month, d.day, 16, 45))
    st = e.state["earnings"]
    assert {t["sym"] for t in st["trades"]} == {"AAA"}                     # BBB has no earnings 8-K
    assert len(st["trades"]) == 1
    tr = st["trades"][0]
    k_in, k_out = days.index(bday_add(date(2026, 1, 8), -3)), days.index(bday_add(date(2026, 1, 8), 1))
    assert tr["net"] == pytest.approx((50.5 + k_out) / (50 + k_in) - 1 - 6e-4)


def test_broken_feed_is_isolated_and_report_reads_state(tmp_path, capsys):
    f = Fake()
    f.fail.add("carry")
    p = tmp_path / "s.json"
    e = Engine(f, str(p), log=lambda s: None, universe_path=str(tmp_path / "none.json"))
    e.tick(ny(2026, 1, 5, 12))
    e.tick(ny(2026, 1, 5, 14))
    assert "carry" in e.state["errors"]
    report.main(str(p))
    out = capsys.readouterr().out
    assert "CASH-AND-CARRY" in out and "COINBASE PREMIUM" in out and "Feeds with problems" in out


def test_bday_add():
    assert bday_add(date(2026, 1, 9), 1) == date(2026, 1, 12)             # Friday -> Monday
    assert bday_add(date(2026, 1, 12), -3) == date(2026, 1, 7)
