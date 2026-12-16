"""The paper-trading rules, exactly as backtested (N6R in the reality check):

  * a new Binance USDT listing is seen (its first hourly candle = listing time)
  * 24 hours later, if Hyperliquid has a perp for it: SHORT 10% of equity (max 10 open)
    - filled by walking Hyperliquid's real bid book at our size, plus the 0.045% taker fee
    - if the bot was off and is more than 2 hours late, the trade is skipped (no late entries)
  * close when the price is 25% above entry (stop) or at the end of day 7 (listing + 168h),
    buying back through the real ask book, plus fee; the funding actually paid/received is added
  * each closed trade is also scored the backtest's way (Binance spot candles, 0.15%/side) so we can
    see how far real fills drift from the model

State lives in journal/listings_state.json, so restarts lose nothing.
"""
import json
import logging
import os
import time
from dataclasses import dataclass, field

from .apis import walk

log = logging.getLogger("listings")
H = 3_600_000


def _env(name, default):
    return type(default)(os.getenv(name, default))


@dataclass
class Settings:
    equity0: float = field(default_factory=lambda: _env("LS_START_EQUITY", 1000.0))
    size: float = field(default_factory=lambda: _env("LS_SIZE", 0.10))
    max_open: int = field(default_factory=lambda: _env("LS_MAX_OPEN", 10))
    stop: float = field(default_factory=lambda: _env("LS_STOP", 0.25))
    fee: float = field(default_factory=lambda: _env("LS_FEE", 0.00045))
    entry_h: int = 24
    exit_h: int = 168
    max_late_h: float = 2.0
    discover_every_s: int = field(default_factory=lambda: _env("LS_DISCOVER_SEC", 300))
    bt_cost: float = 0.0015


def base_of(sym: str) -> str:
    return sym[:-4] if sym.endswith("USDT") else sym


class Engine:
    def __init__(self, api, settings: Settings, state_path: str, notify=None, now=time.time):
        self.api, self.s, self.path, self.now = api, settings, state_path, now
        self.notify = notify or (lambda kind, title, msg: None)
        self.state = self._load()
        self._last_discover = 0.0

    # ------------------------------------------------------------------ state
    def _load(self):
        if os.path.exists(self.path):
            with open(self.path) as f:
                return json.load(f)
        return {"equity": self.s.equity0, "started": None, "listings": {}, "status": {}, "open": [], "closed": []}

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self.path)

    def ms(self):
        return int(self.now() * 1000)

    # ------------------------------------------------------------------ one pass
    def tick(self):
        if self.state["started"] is None:
            self.state["started"] = self.ms()
        steps = [("discover", self._discover), ("enter", self._enter), ("manage", self._manage),
                 ("compare", self._compare)]
        for name, fn in steps:
            try:
                fn()
            except Exception as e:                       # a data hiccup must never kill the loop
                log.warning("%s step failed: %s", name, str(e)[:200])
        self.save()

    def _discover(self):
        if self.now() - self._last_discover < self.s.discover_every_s:
            return
        self._last_discover = self.now()
        live = self.api.binance_trading_usdt()
        known = self.state["listings"]
        first_run = not known
        new = sorted(s for s in live if s not in known)
        for sym in new:
            t0 = self.api.binance_first_candle(sym)
            if t0 is None:
                continue                                 # just opened, no candle yet: try next pass
            known[sym] = t0
            if not first_run or self.ms() - t0 < self.s.exit_h * H:
                log.info("listing %s at %s", sym, time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(t0 / 1000)))
        if first_run:                                    # coins listed long ago are history, not candidates
            for sym, t0 in known.items():
                if self.ms() - t0 > (self.s.entry_h + self.s.max_late_h) * H:
                    self.state["status"].setdefault(sym, "old")

    def _enter(self):
        st = self.state
        for sym, t0 in sorted(st["listings"].items(), key=lambda kv: kv[1]):
            if sym in st["status"]:
                continue
            due = t0 + self.s.entry_h * H
            if self.ms() < due:
                continue
            if self.ms() - t0 > self.s.exit_h * H:
                st["status"][sym] = "old"                # listed over a week ago: never a candidate
                continue
            if self.ms() - due > self.s.max_late_h * H:
                self._skip(sym, "missed: bot was off at entry time")
                continue
            coin = self._hl_coin(base_of(sym))
            if coin is None:
                self._skip(sym, "no Hyperliquid perp")
                continue
            if len(st["open"]) >= self.s.max_open:
                self._skip(sym, "10 shorts already open")
                continue
            notional = st["equity"] * self.s.size
            bids, _ = self.api.hl_book(coin)
            px = walk(bids, notional)
            if px is None:
                self._skip(sym, "Hyperliquid book too thin")
                continue
            pos = {"sym": sym, "coin": coin, "listing_ms": t0, "entry_ms": self.ms(), "entry_px": px,
                   "notional": notional, "stop_px": px * (1 + self.s.stop), "exit_due_ms": t0 + self.s.exit_h * H,
                   "entry_mid": self.api.hl_mid(coin)}
            st["open"].append(pos)
            st["status"][sym] = "short"
            log.info("SHORT %s (%s) $%.2f at %.6g", sym, coin, notional, px)
            self.notify("trade", f"Paper SHORT {coin}", f"New listing {sym}: shorted ${notional:.0f} at {px:.6g}. "
                        f"Stop {pos['stop_px']:.6g}, out by day 7.")

    def _manage(self):
        still = []
        for pos in self.state["open"]:
            mid = self.api.hl_mid(pos["coin"])
            reason = None
            if mid is not None and mid >= pos["stop_px"]:
                reason = "stop +25%"
            elif self.ms() >= pos["exit_due_ms"]:
                reason = "end of day 7"
            if reason is None:
                still.append(pos)
                continue
            _, asks = self.api.hl_book(pos["coin"])
            px = walk(asks, pos["notional"]) or mid
            if px is None:
                still.append(pos)                        # no price at all: try again next pass
                continue
            self._close(pos, px, reason)
        self.state["open"] = still

    def _close(self, pos, px, reason):
        funding = self.api.hl_funding_sum(pos["coin"], pos["entry_ms"], self.ms())
        gross = (pos["entry_px"] - px) / pos["entry_px"]
        net = gross - 2 * self.s.fee + funding
        pnl = pos["notional"] * net
        self.state["equity"] += pnl
        trade = {**pos, "exit_ms": self.ms(), "exit_px": px, "reason": reason, "gross": gross, "funding": funding,
                 "net": net, "pnl": pnl, "equity_after": self.state["equity"], "backtest_net": None}
        self.state["closed"].append(trade)
        log.info("COVER %s %s: %+.2f%% ($%+.2f), equity $%.2f", pos["coin"], reason, net * 100, pnl, self.state["equity"])
        self.notify("trade", f"Paper cover {pos['coin']} {net * 100:+.1f}%",
                    f"{reason}: ${pnl:+.2f} (funding {funding * 100:+.2f}%). Paper equity ${self.state['equity']:.2f}.")

    def _compare(self):
        """The backtest's version of each closed trade (Binance spot hours 24-167, same stop, 0.15%/side)."""
        for tr in self.state["closed"]:
            if tr.get("backtest_net") is not None:
                continue
            rows = self.api.binance_hours(tr["sym"], tr["listing_ms"] + self.s.entry_h * H, self.s.exit_h - self.s.entry_h)
            if len(rows) < self.s.exit_h - self.s.entry_h:
                continue
            e = rows[0][1]
            x, stop = rows[-1][3], e * (1 + self.s.stop)
            for _, o, h, _c in rows:
                if h >= stop:
                    x = max(o, stop) * 1.005
                    break
            tr["backtest_net"] = (e - x) / e - 2 * self.s.bt_cost + tr["funding"]

    # ------------------------------------------------------------------ helpers
    def _skip(self, sym, why):
        self.state["status"][sym] = "skipped: " + why
        log.info("skip %s: %s", sym, why)

    def _hl_coin(self, base):
        coins = self.api.hl_coins()
        for name in (base, "k" + base):
            if name in coins:
                return name
        return None
