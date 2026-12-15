"""Edge search round 3: niches too small for big funds.
  N  crypto new listings (Binance, first hours/days)      X  altcoins day to day (top 50)
  M  US micro-caps ($1-20, $0.5-10M a day)
Same rules: settings fixed in advance, qualify on 2016-2021, judged once on 2022-now with Holm,
both halves positive, survives double costs.     python -m bot.edge.round3   (Pi: botedge3 / botedge3result)
"""
import os
import time
from datetime import datetime

import numpy as np

from .crypto_data import Binance
from .rules_niche import M_RULES, N_RULES, X_RULES, CryptoDaily, Listings, MicroData
from .run import SPLIT, Hyp, Series, decide, render, save_json

N_COST, X_COST, M_COST = 20e-4, 12e-4, 50e-4


def build_hyps(data, rules, cost, ann=252):
    out = []
    for r in rules:
        book, hedge = r.fn(data)
        h = Hyp(r.id, r.id[0], r.title, r.source, r.pub, r.kind, data.days, SPLIT["stocks"], ann=ann)
        variants = [("base", False, 1.0), ("x2", False, 2.0)]
        if r.kind == "long":
            variants += [("flip", True, 1.0), ("flip_x2", True, 2.0)]
        for name, flip, mult in variants:
            pnl, _ = book.daily(len(data.days), cost * mult, flip)
            if r.kind == "xs-long":
                pnl = pnl - hedge
            h.v[name] = Series(pnl, book.returns(cost * mult, flip), np.asarray(book.d, int))
        if r.kind == "xs-long":
            h.bench_bp = float(np.mean(hedge[hedge != 0]) * 1e4) if (hedge != 0).any() else 0.0
        out.append(h)
    return out


def micro_select(yr):
    """Stocks that spent the year as micro-caps: median price $1-20, median dollar volume $0.3-15M."""
    g = yr.assign(dv=yr["close"] * yr["volume"]).groupby("symbol", observed=True)
    med = g[["close", "dv"]].median()
    ok = med[(med["close"] >= 1) & (med["close"] <= 20) & (med["dv"] >= 3e5) & (med["dv"] <= 1.5e7)]
    return list(ok.index.astype(str))


def main():
    from ..config import Config
    from .fetch import Fetcher

    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    started = time.time()
    log = lambda s: print(s, flush=True)
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    meta = {"version": f"{version} ROUND 3 (niches)", "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "data": [], "notes": ["Round 3: crypto too is chosen on data to 2021 and judged on 2022-now.",
                                  "R on an N idea = the reverse (a short), which needs a perpetual-futures venue."]}
    report = os.path.join(out_dir, "edge3_report.txt")

    def write(hyps, final):
        cands = decide(hyps)
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        text = render(hyps, cands, meta)
        with open(report + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report + ".tmp", report)
        save_json(os.path.join(out_dir, "edge3_results.json"), hyps, meta)
        return text

    hyps = []
    log("Part 1/3: Binance coin list and every listing's first hours (first run ~10 min)...")
    bn = Binance(cache, log)
    syms = bn.symbols()
    if not syms:
        meta["notes"].append("Binance data unreachable from the Pi: crypto ideas skipped.")
    else:
        raw = {}
        for n, s in enumerate(syms, 1):
            raw[s] = bn.first_hours(s)
            if n % 100 == 0:
                log(f"  listings {n}/{len(syms)}")
        L = Listings(raw)
        meta["data"].append(f"Binance: {len(syms)} USDT coins ever listed; {len(L.items)} new listings since "
                            f"Sep 2017 with hourly data (costs 0.2%/side).")
        hyps += build_hyps(L, N_RULES, N_COST, ann=365)
        log("Part 2/3: daily candles for every coin...")
        daily = {}
        for n, s in enumerate(syms, 1):
            daily[s] = bn.daily(s)
            if n % 100 == 0:
                log(f"  daily {n}/{len(syms)}")
        X = CryptoDaily(daily)
        meta["data"].append(f"Altcoins: top 50 a day from {sum(1 for a in daily.values() if len(a['t']))} coins "
                            f"with daily history (delisted coins missing; costs 0.12%/side).")
        hyps += build_hyps(X, X_RULES, X_COST, ann=365)
        log(write(hyps, final=False))

    log("Part 3/3: US micro-caps (daily bars; first run ~15 min)...")
    cfg = Config()
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)
    try:
        fx.check_sip()
        rawd = fx.daily_all(fx.stock_list(), select=micro_select)
        msyms = sorted(rawd["symbol"].astype(str).unique())
        log(f"  {len(msyms)} stocks were micro-caps at some point; fetching split-adjusted daily bars...")
        M = MicroData(fx.daily_ohlc(msyms), rawd)
        meta["data"].append(f"Micro-caps: {len(msyms)} stocks, ~{int(np.mean([len(m) for m in M.members])):d} "
                            f"qualifying a day (costs 0.5%/side; delisted stocks missing).")
        hyps += build_hyps(M, M_RULES, M_COST)
    except Exception as e:
        meta["notes"].append(f"Micro-caps skipped: {str(e)[:120]}")
    fails = bn.failures + fx.failures
    if fails:
        meta["notes"].append(f"Downloads that failed: {len(fails)}, e.g. {'; '.join(fails[:3])}")
    log(write(hyps, final=True))


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
