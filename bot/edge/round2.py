"""Edge search round 2: events (SEC 8-K filings, earnings), yesterday's context, overnight hold, sector
snap-back vs SPY, volatility (SVXY). Same rules as round 1: settings fixed in advance, qualify on
2016-2021, judged once on 2022-now with Holm, both halves positive, survives double costs.

    python -m bot.edge.round2      (Pi: botedge2, then botedge2result)
Reuses round 1's cache; new downloads: SVXY bars and SEC 8-K filing lists (~10 min).
"""
import os
import time
from datetime import datetime, timedelta

import numpy as np

from .grid import build_grid, int_day
from .rules_etf import Ctx
from .rules_events import (EVENT_RULES, OVERNIGHT, EData, filings_to_events, make_vol_rules, new_high_flags,
                           sector_pairs)
from .rules_xs import XData
from .run import SPLIT, Hyp, Series, decide, etf_cost, etf_hyps, render, save_json, xs_hyps

J_RULES = [("J1", "15:00", "Sector ETF 2-sigma away from SPY at 15:00 -> bet on the snap-back to the close (hedged)"),
           ("J2", "12:00", "Same, measured at 12:00, held to the close")]


def pair_hyps(grids, sectors, cal) -> list[Hyp]:
    out = []
    for rid, at, title in J_RULES:
        h = Hyp(rid, "J", title, "intraday sector/market mean reversion (pairs)", None, "both", cal, SPLIT["stocks"])
        for name, flip, mult in (("base", False, 1.0), ("x2", False, 2.0), ("flip", True, 1.0), ("flip_x2", True, 2.0)):
            daily, trades, tdays = sector_pairs(grids, sectors, cal, at=at, flip=flip, mult=mult, cost=etf_cost)
            h.v[name] = Series(daily, trades, tdays)
        out.append(h)
    return out


def main():
    from ..config import Config
    from .fetch import CORE, SECTORS, Fetcher, pick_universe

    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    top = int(os.getenv("EDGE_XS_TOP", "150"))
    started = time.time()
    log = lambda s: print(s, flush=True)
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    cfg = Config()
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)
    try:
        fx.check_sip()
    except Exception as e:
        log(f"STOPPED: Alpaca refused whole-market (SIP) history: {str(e)[:150]}")
        return
    meta = {"version": f"{version} ROUND 2", "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "data": [],
            "notes": []}
    report = os.path.join(out_dir, "edge2_report.txt")

    def write(hyps, cands, final):
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        text = render(hyps, cands, meta)
        with open(report + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report + ".tmp", report)
        save_json(os.path.join(out_dir, "edge2_results.json"), hyps, meta)
        return text

    log("Part 1/2: ETFs (cached from round 1; SVXY is new)...")
    grids, ctxs = {}, {}
    for sym in CORE + SECTORS + ["SVXY"]:
        g = build_grid(sym, fx.etf_bars(sym), 5)
        if g.ok.sum():
            grids[sym], ctxs[sym] = g, Ctx(g)
    if any(s not in grids for s in CORE):
        log("STOPPED: missing core ETF data. Run botedge2 again later.")
        return
    cal = grids["SPY"].days
    hyps = etf_hyps(grids, ctxs, CORE, cal, rules=[OVERNIGHT], log=log)
    if "SVXY" in grids:
        hyps += etf_hyps(grids, ctxs, ["SVXY"], cal, rules=make_vol_rules(grids["SPY"], ctxs["SPY"]), log=log)
        meta["data"].append(f"SVXY 5-min bars from {grids['SVXY'].days[0]} (cost 3 bp/side).")
    else:
        meta["notes"].append("SVXY: no data, volatility ideas skipped.")
    hyps += pair_hyps(grids, SECTORS, cal)
    meta["data"].append(f"Index + {len([s for s in SECTORS if s in grids])} sector ETFs, 5-min bars {cal[0]}..{cal[-1]}.")
    log(write(hyps, decide(hyps), final=False))

    log("Part 2/2: large caps + SEC filings...")
    daily = fx.daily_all(fx.stock_list())
    members, span = pick_universe(daily, top=top)
    x = XData(cal, members)
    for n, (sym, (a, b)) in enumerate(sorted(span.items()), 1):
        x.add(sym, build_grid(sym, fx.xs_bars(sym, int_day(a) - timedelta(days=30), int_day(b)), 30))
        if n % 50 == 0 or n == len(span):
            log(f"  {n}/{len(span)} stocks")
    x.finish()
    nh = new_high_flags(daily, x)
    del daily
    ua = os.getenv("SEC_USER_AGENT", "") or (f"day-trader-bot {os.getenv('SEC_CONTACT_EMAIL', '')}"
                                             if os.getenv("SEC_CONTACT_EMAIL") else "")
    if not ua:
        log("STOPPED before the news ideas: SEC_CONTACT_EMAIL (or SEC_USER_AGENT) isn't set in .env.")
        meta["notes"].append("News ideas skipped: no SEC contact in .env.")
        log(write(hyps, decide(hyps), final=True))
        return
    log(f"  SEC 8-K filings for {len(x.syms)} companies (first run ~10 min)...")
    events, checked, tz_note = filings_to_events(fx.sec_8k(x.syms, ua), x)
    e = EData(x, events, nh, checked)
    n_q = int(e.queried.sum())
    meta["data"].append(f"Large caps: top {top} a day ({len(span)} stocks), 30-min bars. SEC data for "
                        f"{len({k[1] for k in checked})} of them: overnight 8-Ks on {int(e.news.sum())} stock-days, "
                        f"earnings (item 2.02) {int(e.earn.sum())}.")
    meta["data"].append(tz_note + ".")
    hyps += xs_hyps(e, EVENT_RULES, log=log)
    if fx.failures:
        meta["notes"].append(f"Downloads that failed after 4 tries: {len(fx.failures)}, e.g. {', '.join(fx.failures[:5])}")
    meta["notes"].append("Round 1 (63 ideas) found nothing; this round's Holm correction covers round 2's qualifiers.")
    log(write(hyps, decide(hyps), final=True))


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
