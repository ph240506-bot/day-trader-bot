"""Forward test: the best candidates from the edge search, paper-traded on live data that didn't exist when
they were designed. Nothing here can place a real order.

  carry     cash-and-carry on Hyperliquid: long BTC/ETH + short perp, collect hourly funding (F3), and the
            variant that only holds while the last 7 days' funding averaged positive (F4)
  ibs       IBS on SPY/QQQ/IWM/DIA: at 15:55 NY buy if price is in the bottom 20% of the day's range; sell
            at a later 15:55 check above 50%
  earnings  buy 3 sessions before a big stock's expected earnings date, sell 1 after, vs SPY
  coinbase  Coinbase premium 2+ sd above (below) its 30-day norm -> long (short) BTC for 24 hours
  delist    Binance announces a delisting -> paper-short the coin on Hyperliquid (if it has a perp) until the
            day before the delisting (7 days if no date; 14 max), funding counted (round 8's D2)
"""
import json
import os
import statistics
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
H = 3_600_000
ETFS = ["SPY", "QQQ", "IWM", "DIA"]
CARRY_NOTIONAL = {"BTC": 500.0, "ETH": 500.0}
CARRY_FEE = 0.0007 + 0.00045                 # Hyperliquid spot taker + perp taker, per side
ETF_COST = {"SPY": 0.5e-4, "QQQ": 0.5e-4, "IWM": 0.75e-4, "DIA": 0.75e-4}
STOCK_COST, BTC_COST = 3e-4, 0.0012
DELIST_NOTIONAL, DELIST_FEE = 200.0, 0.00045


def bday_add(d, n):
    """Add n business days (weekends skipped; holidays are handled by shifting to the next real session)."""
    step = 1 if n >= 0 else -1
    while n:
        d += timedelta(days=step)
        if d.weekday() < 5:
            n -= step
    return d


class Engine:
    def __init__(self, data, path="journal/watchlist_state.json", notify=None, universe_path=None, sec=None,
                 log=print):
        self.data, self.path, self.notify, self.log = data, path, notify, log
        self.universe_path = universe_path or "journal/edge_cache/r5/universe.json"
        self.sec = sec                       # callable(symbols) -> {sym: [(acceptance iso, items)]}
        self.state = json.load(open(path)) if os.path.exists(path) else {}
        self.state.setdefault("started", None)
        self.state.setdefault("carry", {"last_ms": None, "f3": 0.0, "f4": 0.0, "fees3": 0.0, "fees4": 0.0,
                                        "hist": {}, "f4_on": False, "hours": 0})
        self.state.setdefault("ibs", {"last_day": None, "open": {}, "trades": [], "mean_daily": {}})
        self.state.setdefault("earnings", {"last_day": None, "schedule": {}, "refreshed": None, "pending": [],
                                           "open": [], "trades": []})
        self.state.setdefault("coinbase", {"last_hour": None, "open": None, "pending": None, "trades": []})
        self.state.setdefault("delist", {"seen": None, "last_check": 0, "open": [], "trades": [], "skipped": []})
        self.state.setdefault("errors", {})

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.path)

    def _say(self, title, msg):
        self.log(f"{title}: {msg}")
        if self.notify:
            try:
                self.notify("info", title, msg)
            except Exception:
                pass

    def tick(self, now=None):
        now = now or datetime.now(timezone.utc)
        if not self.state["started"]:
            self.state["started"] = now.isoformat()
        for name, fn in (("carry", self.carry), ("coinbase", self.coinbase), ("ibs", self.ibs),
                         ("earnings", self.earnings), ("delist", self.delist)):
            try:
                fn(now)
                self.state["errors"].pop(name, None)
            except Exception as e:                      # one broken feed never stops the others
                self.state["errors"][name] = f"{now:%d %b %H:%M}: {str(e)[:120]}"
        self.save()

    # ---------------------------------------------------------------- carry (hourly funding)
    def carry(self, now):
        st = self.state["carry"]
        now_ms = int(now.timestamp() * 1000)
        if st["last_ms"] is None:                       # open both legs now: pay the entry fees once
            st["last_ms"] = now_ms
            st["fees3"] += CARRY_FEE * sum(CARRY_NOTIONAL.values())
            return
        if now_ms - st["last_ms"] < H:
            return
        got = {c: [x for x in self.data.hl_funding(c, st["last_ms"] + 1) if x[0] <= now_ms] for c in CARRY_NOTIONAL}
        times = sorted({t for v in got.values() for t, _ in v})
        for t in times:
            for coin, notional in CARRY_NOTIONAL.items():
                r = dict(got[coin]).get(t)
                if r is None:
                    continue
                st["f3"] += r * notional                # the short perp receives positive funding
                hist = st["hist"].setdefault(coin, [])
                if st["f4_on"]:
                    st["f4"] += r * notional
                hist.append(r)
                del hist[:-168]
            avg = [statistics.mean(h) for h in st["hist"].values() if len(h) >= 24]
            want = bool(avg) and statistics.mean(avg) > 0
            if want != st["f4_on"]:
                st["fees4"] += CARRY_FEE * sum(CARRY_NOTIONAL.values())
                st["f4_on"] = want
            st["hours"] += 1
        if times:
            st["last_ms"] = max(times)

    # ---------------------------------------------------------------- Coinbase premium (hourly)
    def coinbase(self, now, win=720, z_in=2.0, hold=24):
        st = self.state["coinbase"]
        now_ms = int(now.timestamp() * 1000)
        last_full = (now_ms // H) * H - H                 # the latest finished hour
        if st["last_hour"] == last_full:
            return
        start = last_full - (win + 48) * H
        bn = self.data.binance_btc_hours(start)
        cb = self.data.coinbase_btc_hours(start)
        bt = {t: i for i, t in enumerate(bn["t"])}
        if st["pending"]:                                 # fill at the open of the hour after the signal
            k = bt.get(st["pending"]["entry_t"])
            if k is not None:
                st["open"] = {**st["pending"], "entry": bn["o"][k]}
                st["pending"] = None
                self._say("Watchlist: Coinbase premium", f"{'long' if st['open']['side'] > 0 else 'short'} BTC "
                          f"at {bn['o'][k]:,.0f}")
        if st["open"]:
            exit_t = st["open"]["entry_t"] + (hold - 1) * H
            k = bt.get(exit_t)
            if k is not None:
                p = st["open"]
                r = p["side"] * (bn["c"][k] / p["entry"] - 1) - 2 * BTC_COST
                st["trades"].append({"entry_t": p["entry_t"], "side": p["side"], "entry": p["entry"],
                                     "exit": bn["c"][k], "net": r})
                st["open"] = None
                self._say("Watchlist: Coinbase premium", f"closed {r * 100:+.2f}%")
        st["last_hour"] = last_full
        if st["open"] or st["pending"]:
            return
        common = [t for t in cb["t"] if t in bt]
        if len(common) < win // 2 + 2 or common[-1] != last_full:
            return
        cbc = dict(zip(cb["t"], cb["c"]))
        prem = [cbc[t] / bn["c"][bt[t]] - 1 for t in common]
        past = prem[-win - 1:-1]
        mu, sd = statistics.mean(past), statistics.pstdev(past)
        if sd <= 0:
            return
        z = (prem[-1] - mu) / sd
        if abs(z) >= z_in:
            st["pending"] = {"side": 1 if z > 0 else -1, "entry_t": last_full + H, "z": round(z, 2)}

    # ---------------------------------------------------------------- IBS (daily, after 15:55 NY)
    def ibs(self, now, lo=0.20, hi=0.50):
        st = self.state["ibs"]
        ny = now.astimezone(NY)
        day = ny.strftime("%Y%m%d")
        if ny.weekday() >= 5 or (ny.hour, ny.minute) < (16, 20) or st["last_day"] == day:
            return
        if not st["mean_daily"]:                          # long-run average day, the "just hold it" yardstick
            d = self.data.bars(ETFS, "1Day", datetime(2016, 1, 1, tzinfo=timezone.utc), now - timedelta(days=1))
            for s, rows in d.items():
                c = [b["c"] for b in rows]
                st["mean_daily"][s] = statistics.mean(c[i] / c[i - 1] - 1 for i in range(1, len(c))) if len(c) > 2 else 0
        open_ny = ny.replace(hour=9, minute=30, second=0, microsecond=0)
        bars = self.data.bars(ETFS, "5Min", open_ny.astimezone(timezone.utc),
                              ny.replace(hour=16, minute=0, second=0, microsecond=0).astimezone(timezone.utc))
        st["last_day"] = day
        for s in ETFS:
            rows = [b for b in bars.get(s, []) if b["t"].astimezone(NY).date() == ny.date()]
            before = [b for b in rows if b["t"].astimezone(NY).strftime("%H:%M") < "15:55"]
            last = [b for b in rows if b["t"].astimezone(NY).strftime("%H:%M") == "15:55"]
            if len(before) < 60 or not last:              # holiday or early close: no 15:55 decision today
                continue
            h_, l_ = max(b["h"] for b in before), min(b["l"] for b in before)
            now_px = before[-1]["c"]
            ibs = (now_px - l_) / (h_ - l_) if h_ > l_ else 0.5
            px = last[0]["o"]
            pos = st["open"].get(s)
            if pos:
                pos["days"] += 1
                if ibs > hi:
                    gross = px / pos["entry"] - 1
                    net = gross - 2 * ETF_COST[s]
                    st["trades"].append({"sym": s, "entry_day": pos["day"], "exit_day": day, "days": pos["days"],
                                         "net": net, "excess": net - st["mean_daily"].get(s, 0) * pos["days"]})
                    del st["open"][s]
                    self._say("Watchlist: IBS", f"sold {s} {net * 100:+.2f}% after {pos['days']} days")
            elif ibs < lo:
                st["open"][s] = {"day": day, "entry": px, "days": 0}
                self._say("Watchlist: IBS", f"bought {s} at {px:.2f} (IBS {ibs:.2f})")

    # ---------------------------------------------------------------- earnings premium (daily)
    def _refresh_schedule(self, today):
        st = self.state["earnings"]
        if not os.path.exists(self.universe_path) or self.sec is None:
            raise RuntimeError("waiting for round 5's stock universe (run botedge5 once)")
        universe = json.load(open(self.universe_path))
        filings = self.sec(universe)
        sched = {}
        for sym, rows in filings.items():
            dates = sorted(datetime.fromisoformat(a[:10]).date() for a, items in rows if "2.02" in items)
            if not dates:
                continue
            exp = dates[-1] + timedelta(days=364)
            if exp > today:
                sched[sym] = exp.isoformat()
        st["schedule"], st["refreshed"] = sched, today.isoformat()

    def earnings(self, now):
        st = self.state["earnings"]
        ny = now.astimezone(NY)
        today = ny.date()
        day = ny.strftime("%Y%m%d")
        if ny.weekday() >= 5 or (ny.hour, ny.minute) < (16, 30) or st["last_day"] == day:
            return
        if not st["refreshed"] or (today - datetime.fromisoformat(st["refreshed"]).date()).days >= 7:
            self._refresh_schedule(today)
        need = sorted({p["sym"] for p in st["pending"] + st["open"]} | {"SPY"})
        bars = self.data.bars(need, "1Day", datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
                              - timedelta(days=1), now)
        todays = {s: next((b for b in rows if b["t"].astimezone(NY).date() == today), None) for s, rows in bars.items()}
        st["last_day"] = day
        if not todays.get("SPY"):
            return                                       # market holiday: shift everything to the next session
        spy = todays["SPY"]
        still = []
        for p in st["pending"]:                          # entries at today's open
            b = todays.get(p["sym"])
            if b:
                st["open"].append({**p, "entry": b["o"], "spy_entry": spy["o"]})
            else:
                still.append(p)
        st["pending"] = still
        keep = []
        for p in st["open"]:                             # exits at today's close
            b = todays.get(p["sym"])
            if b and p["exit_day"] <= today.isoformat():
                r = b["c"] / p["entry"] - 1 - (spy["c"] / p["spy_entry"] - 1) - 2 * STOCK_COST
                st["trades"].append({"sym": p["sym"], "expected": p["expected"], "net": r, "exit_day": day})
                self._say("Watchlist: earnings premium", f"{p['sym']} closed {r * 100:+.2f}% vs SPY")
            else:
                keep.append(p)
        st["open"] = keep
        nxt = bday_add(today, 1)
        held = {p["sym"] for p in st["pending"] + st["open"]}
        for sym, exp in st["schedule"].items():
            e = datetime.fromisoformat(exp).date()
            if sym not in held and bday_add(e, -3) == nxt:
                st["pending"].append({"sym": sym, "expected": exp, "exit_day": bday_add(e, 1).isoformat()})

    # ---------------------------------------------------------------- Binance delistings (hourly)
    def delist(self, now):
        st = self.state["delist"]
        now_ms = int(now.timestamp() * 1000)
        if st["open"]:
            keep = []
            for p in st["open"]:
                if now_ms >= p["close_ms"]:
                    exit_px = self.data.hl_mid(p["coin"])
                    fund = sum(r for t, r in self.data.hl_funding(p["coin"], p["open_ms"]) if t <= now_ms)
                    net = -(exit_px / p["entry"] - 1) + fund - 2 * DELIST_FEE
                    st["trades"].append({"coin": p["coin"], "net": net, "funding": fund,
                                         "days": (now_ms - p["open_ms"]) / 86_400_000})
                    self._say("Watchlist: delisting short", f"{p['coin']} closed {net * 100:+.2f}% "
                              f"(funding {fund * 100:+.2f}%)")
                else:
                    keep.append(p)
            st["open"] = keep
        if now_ms - st["last_check"] < H:
            return
        st["last_check"] = now_ms
        ann = self.data.binance_delistings()
        keys = [f"{a[0]}:{b}" for a in ann for b in a[2]]
        if st["seen"] is None:                       # first run: only trade announcements made from now on
            st["seen"] = keys
            return
        new = [(a, b) for a in ann for b in a[2] if f"{a[0]}:{b}" not in st["seen"]]
        if not new:
            return
        mids = self.data.hl_mids()
        for (ms, when, _), base in new:
            st["seen"].append(f"{ms}:{base}")
            held = {p["coin"] for p in st["open"]}
            if base not in mids or base in held:
                st["skipped"].append(base)
                continue
            if when:
                close = int(datetime.strptime(str(when), "%Y%m%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
            else:
                close = now_ms + 7 * 86_400_000
            close = min(close, now_ms + 14 * 86_400_000)
            if close <= now_ms:
                continue
            st["open"].append({"coin": base, "entry": mids[base], "open_ms": now_ms, "close_ms": close})
            self._say("Watchlist: delisting short", f"paper-short {base} at {mids[base]:g} (Binance delisting)")
        st["seen"] = st["seen"][-2000:]

