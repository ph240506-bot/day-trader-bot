"""Reality check for the round-3 survivors: shorting new Binance listings.

    N4R  day 1 rose 20%+  -> short day 2 (24h)
    N6R  short days 2-7 after listing

Fixed before looking (same as every round):
  * a trade only counts if the coin had a PERP to short by entry: Binance USDT-M futures and/or
    Hyperliquid (the venue reachable from Australia), shown separately and combined
  * real FUNDING over the hold (shorts receive positive funding, pay negative), from each venue's history
  * costs 0.15%/side; STOP-LOSS when price rises 25% above entry (filled 0.5% worse, or at a worse open)
  * SIZING: 10% of the account per short, at most 10 open; P&L compounds
  * PASS: 2022-now average trade > 0 with t >= 2, both halves positive, worst drawdown < 50%
Prices are Binance spot hourly candles (a perp tracks its spot price closely).

    python -m bot.edge.shortcheck     (Pi: botshortcheck, then botshortresult)
"""
import json
import math
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from .crypto_data import S3, VISION, Binance, base_of
from .rules_niche import H, Listings, utc_day

COST, STOP, STOP_SLIP, SIZE, MAX_OPEN = 0.0015, 0.25, 0.005, 0.10, 10
HOLD_START = datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000
FAPI = ["https://fapi.binance.com"]
HL = "https://api.hyperliquid.xyz/info"


# ------------------------------------------------------------------ events and one trade
@dataclass
class Event:
    rule: str
    sym: str
    t_in: float          # entry candle open time (ms)
    t_out: float         # exit candle close time (ms)
    o: np.ndarray        # hourly opens/highs/closes from entry to exit
    h: np.ndarray
    c: np.ndarray


def events(L: Listings) -> list[Event]:
    out = []
    for it in L.items:
        a0, a23, a24 = it.at(0), it.at(23), it.at(24)
        if a0 is None or a23 is None or a24 is None:
            continue
        day1 = it.c[a23] / it.o[a0] - 1
        for rule, last in (("N4R", 47), ("N6R", 167)):
            if rule == "N4R" and day1 < 0.2:
                continue
            b = it.at(last)
            if b is None:
                continue
            sl = slice(a24, b + 1)
            out.append(Event(rule, it.sym, float(it.t[a24]), float(it.t[b] + H), it.o[sl], it.h[sl], it.c[sl]))
    return out


def short_return(ev: Event, funding: float) -> tuple[float, bool]:
    """Net return of a 1x short over the event (costs, stop, funding). Returns (return, stopped)."""
    e = ev.o[0]
    stop = e * (1 + STOP)
    for k in range(len(ev.o)):
        if ev.h[k] >= stop:
            x = max(ev.o[k], stop) * (1 + STOP_SLIP)
            frac = (k + 1) / len(ev.o)                       # funding only while the short was open
            return (e - x) / e - 2 * COST + funding * frac, True
    x = ev.c[-1]
    return (e - x) / e - 2 * COST + funding, False


# ------------------------------------------------------------------ venues
def perp_names(base: str, venue: str) -> list[str]:
    if venue == "binance":
        return [f"{base}USDT", f"1000{base}USDT", f"1000000{base}USDT"]
    return [base, f"k{base}"]


class Venues:
    """Perp listing times and funding history, Binance USDT-M and Hyperliquid, cached."""

    def __init__(self, cache: str, log=print):
        self.dir = os.path.join(cache, "perps")
        os.makedirs(self.dir, exist_ok=True)
        self.log = log
        self.bn = Binance(cache, log)              # reuse its polite HTTP + S3 helpers
        self.failures = self.bn.failures

    def _json_cache(self, name, fetch, max_age=7 * 86400):
        path = os.path.join(self.dir, name)
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age:
            return json.load(open(path))
        val = fetch()
        if val is not None:
            json.dump(val, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
        return val

    def _post(self, body: dict):
        for k in range(3):
            try:
                time.sleep(0.25)
                req = urllib.request.Request(HL, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json",
                                                      "User-Agent": "day-trader-bot research"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read())
            except Exception as e:
                last = e
                time.sleep(2 * (k + 1))
        self.failures.append(f"hyperliquid {body.get('type')}: {str(last)[:60]}")
        return None

    # ---- listing day of each perp (ms of its first daily candle), None if never listed
    def binance_listed(self, sym: str):
        def fetch():
            keys = self.bn._s3_keys(f"data/futures/um/daily/klines/{sym}/1d/")
            dates = sorted(k.rsplit("-1d-", 1)[1][:10] for k in keys if "-1d-" in k)
            if not dates:
                return {"t": None}
            d = datetime.fromisoformat(dates[0]).replace(tzinfo=timezone.utc)
            return {"t": d.timestamp() * 1000}
        return self._json_cache(f"bn_{sym}.json", fetch).get("t")

    def hl_universe(self) -> set:
        meta = self._json_cache("hl_meta.json", lambda: self._post({"type": "meta"}), max_age=86400)
        return {u["name"] for u in (meta or {}).get("universe", [])}

    def hl_listed(self, coin: str):
        def fetch():
            rows = self._post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": 0,
                                                                 "endTime": int(time.time() * 1000)}})
            return {"t": float(rows[0]["t"]) if rows else None}
        return self._json_cache(f"hl_{coin}.json", fetch).get("t")

    # ---- funding a short receives between two times (sum of rates)
    def binance_funding(self, sym: str, t0: float, t1: float):
        def fetch():
            for host in FAPI:
                raw = self.bn._try(f"{host}/fapi/v1/fundingRate?symbol={sym}&startTime={int(t0)}&endTime={int(t1)}"
                                   f"&limit=1000", tries=2)
                if raw is not None:
                    return [float(r["fundingRate"]) for r in json.loads(raw)]
            return self._binance_funding_zip(sym, t0, t1)
        rates = self._json_cache(f"bnf_{sym}_{int(t0)}_{int(t1)}.json", fetch, max_age=10 ** 9)
        return None if rates is None else float(sum(rates))

    def _binance_funding_zip(self, sym, t0, t1):
        import io
        import zipfile
        rates, got = [], 0
        months = {datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime("%Y-%m") for t in (t0, t1)}
        for m in sorted(months):
            raw = self.bn._try(f"{VISION}/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip",
                               binary=True)
            if not raw:
                continue
            got += 1
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for name in z.namelist():
                    for line in z.read(name).decode().splitlines()[1:]:
                        p = line.split(",")
                        if len(p) >= 3 and p[0].isdigit() and t0 < float(p[0]) <= t1:
                            rates.append(float(p[-1]))
        return rates if got else None            # nothing downloaded = missing, not zero

    def hl_funding(self, coin: str, t0: float, t1: float):
        def fetch():
            rates, start = [], int(t0)
            for _ in range(20):
                rows = self._post({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": int(t1)})
                if rows is None:
                    return None
                rows = [r for r in rows if t0 < float(r["time"]) <= t1]
                rates += [float(r["fundingRate"]) for r in rows]
                if len(rows) < 500:
                    break
                start = int(max(float(r["time"]) for r in rows)) + 1
            return rates
        rates = self._json_cache(f"hlf_{coin}_{int(t0)}_{int(t1)}.json", fetch, max_age=10 ** 9)
        return None if rates is None else float(sum(rates))


# ------------------------------------------------------------------ portfolio
@dataclass
class Result:
    name: str
    trades: list = field(default_factory=list)      # (exit ms, return, stopped)
    skipped_full: int = 0

    def stats(self, since=HOLD_START):
        tr = [(t, r, s) for t, r, s in self.trades if t >= since]
        if len(tr) < 5:
            return {"n": len(tr)}
        r = np.array([x[1] for x in tr])
        half = len(r) // 2
        eq, peak, dd = 1.0, 1.0, 0.0
        for x in sorted(tr):
            eq *= 1 + SIZE * x[1]
            peak = max(peak, eq)
            dd = max(dd, 1 - eq / peak)
        years = max((max(x[0] for x in tr) - min(x[0] for x in tr)) / (365.25 * 86400e3), 0.25)
        t = r.mean() / (r.std(ddof=1) / math.sqrt(len(r))) if r.std(ddof=1) > 0 else float("nan")
        return {"n": len(r), "mean": r.mean() * 100, "t": t, "win": (r > 0).mean(), "stops": np.mean([x[2] for x in tr]),
                "worst": r.min() * 100, "h1": r[:half].mean() * 100, "h2": r[half:].mean() * 100, "dd": dd * 100,
                "cagr": (eq ** (1 / years) - 1) * 100, "eq": eq}

    def verdict(self):
        s = self.stats()
        if s.get("n", 0) < 20:
            return False, "too few tradeable shorts to judge"
        if not (s["mean"] > 0 and s["t"] >= 2):
            return False, f"not reliably profitable after funding/costs (t={s['t']:.1f})"
        if not (s["h1"] > 0 and s["h2"] > 0):
            return False, "only worked in one half"
        if s["dd"] >= 50:
            return False, f"drawdown {s['dd']:.0f}% even at 10% per trade"
        return True, "PASSES"


def run_portfolio(name, evs, rets):
    """evs sorted by entry; rets[i] = (return, stopped) or None (not tradeable). 10% each, max 10 open."""
    res = Result(name)
    open_until = []
    for ev, rr in zip(evs, rets):
        if rr is None:
            continue
        open_until = [t for t in open_until if t > ev.t_in]
        if len(open_until) >= MAX_OPEN:
            res.skipped_full += 1
            continue
        open_until.append(ev.t_out)
        res.trades.append((ev.t_out, rr[0], rr[1]))
    return res


# ------------------------------------------------------------------ main
def evaluate(evs, venues: Venues, log=print):
    """For each event: Binance and Hyperliquid tradeability + funding. Returns dict venue -> list of
    (return, stopped) or None per event, plus coverage counts."""
    hl_names = venues.hl_universe()
    out = {"binance": [], "hyperliquid": [], "either": [], "no filter (unrealistic)": []}
    cov = {"binance": 0, "hyperliquid": 0, "funding missing": 0}
    for n, ev in enumerate(evs, 1):
        base = base_of(ev.sym)
        legs = {}
        for name in perp_names(base, "binance"):
            t = venues.binance_listed(name)
            if t is not None and utc_day(t) <= utc_day(ev.t_in):
                f = venues.binance_funding(name, ev.t_in, ev.t_out)
                legs["binance"] = f
                break
        for name in perp_names(base, "hl"):
            if name in hl_names:
                t = venues.hl_listed(name)
                if t is not None and utc_day(t) <= utc_day(ev.t_in):
                    legs["hyperliquid"] = venues.hl_funding(name, ev.t_in, ev.t_out)
                    break
        for v in ("binance", "hyperliquid"):
            if v in legs:
                cov[v] += 1
                if legs[v] is None:
                    cov["funding missing"] += 1
                out[v].append(short_return(ev, legs[v] or 0.0))
            else:
                out[v].append(None)
        pick = [legs[v] for v in ("hyperliquid", "binance") if v in legs]
        out["either"].append(short_return(ev, pick[0] or 0.0) if pick else None)
        out["no filter (unrealistic)"].append(short_return(ev, 0.0))
        if n % 100 == 0:
            log(f"  {n}/{len(evs)} shorts checked")
    return out, cov


def render(results: dict, cov: dict, n_events: dict, meta: list) -> str:
    L = ["SHORT-NEW-LISTINGS REALITY CHECK  " + datetime.now().strftime("%Y-%m-%d %H:%M"), *meta,
         f"Rules: perp needed, real funding, {COST * 100:.2f}%/side, stop +{STOP * 100:.0f}%, {SIZE * 100:.0f}% per short, "
         f"max {MAX_OPEN} open. Pass = 2022-now avg > 0 with t >= 2, both halves +, drawdown < 50%.", ""]
    for rule in ("N4R", "N6R"):
        title = "short day 2 after a 20%+ day 1" if rule == "N4R" else "short days 2-7 after listing"
        L.append(f"{rule} ({title}): {n_events[rule]} listings since Sep 2017")
        L.append("  venue                    shorts  avg/trade   t    win  stopped  worst   halves   drawdown  per-yr  verdict")
        for venue, res in results[rule].items():
            s = res.stats()
            if s.get("n", 0) < 5:
                L.append(f"  {venue:24s} {s.get('n', 0):5d}  (too few since 2022)")
                continue
            ok, why = res.verdict()
            halves = ("+" if s["h1"] > 0 else "-") + "/" + ("+" if s["h2"] > 0 else "-")
            L.append(f"  {venue:24s} {s['n']:5d}  {s['mean']:+7.2f}%  {s['t']:5.1f}  {s['win']:4.0%}  {s['stops']:5.0%}  "
                     f"{s['worst']:+6.1f}%   {halves}    {s['dd']:5.1f}%  {s['cagr']:+6.1f}%  {why if not ok else 'PASSES'}")
        pre = results[rule]["either"].stats(since=0)
        if pre.get("n", 0) >= 5:
            L.append(f"  (either venue, all years incl. 2019-21: {pre['n']} shorts, avg {pre['mean']:+.2f}%, t={pre['t']:.1f})")
        L.append("")
    L.append(f"Coverage: Binance perp by entry on {cov['binance']} shorts, Hyperliquid on {cov['hyperliquid']}; "
             f"funding history missing for {cov['funding missing']} (counted as zero).")
    return "\n".join(L)


def main():
    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    log = lambda s: print(s, flush=True)
    bn = Binance(cache, log)
    syms = bn.symbols()
    log(f"Listing history for {len(syms)} coins (cached from round 3)...")
    L = Listings({s: bn.first_hours(s) for s in syms})
    evs = sorted(events(L), key=lambda e: e.t_in)
    venues = Venues(cache, log)
    results, n_events = {}, {}
    cov_total = {"binance": 0, "hyperliquid": 0, "funding missing": 0}
    for rule in ("N4R", "N6R"):
        sub = [e for e in evs if e.rule == rule]
        n_events[rule] = len(sub)
        log(f"{rule}: {len(sub)} listings; checking perps + funding (first run ~10-20 min)...")
        rets, cov = evaluate(sub, venues, log)
        for k in cov_total:
            cov_total[k] += cov[k]
        results[rule] = {v: run_portfolio(v, sub, rets[v]) for v in rets}
    meta = [f"Binance spot listings with hourly data: {len(L.items)}."]
    if venues.failures:
        meta.append(f"Downloads that failed: {len(venues.failures)}, e.g. {venues.failures[0]}")
    text = render(results, cov_total, n_events, meta)
    path = os.path.join(out_dir, "shortcheck_report.txt")
    with open(path + ".tmp", "w") as f:
        f.write(text + "\n")
    os.replace(path + ".tmp", path)
    log(text)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
