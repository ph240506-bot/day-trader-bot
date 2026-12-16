"""Edge search round 4b: the @italian_founder reel's four strategies, plus the funding family re-run on fixed
data (round 4's funding download only got recent records). Same rules as every round: fixed settings,
qualify on 2016-2021 (crypto: to 2023), one look at 2022-now (crypto 2024-now), Holm across this round.

    python -m bot.edge.round4b      (Pi: botedge4b / botedge4bresult). ~20-40 min (USD/JPY download first time).
"""
import os
import time
from datetime import datetime

import numpy as np

from . import r4_rules as R
from . import r4b_rules as X
from .r4_data import MAJORS, R4Data
from .rules_niche import day_calendar
from .run import SPLIT, decide, etf_cost, render, save_json

FX_COST = 0.35e-4          # per side: ~0.5 pip spread + commission on USD/JPY at an ECN broker


def main():
    from ..config import Config
    from .fetch import CORE, Fetcher
    from .fx_data import FX
    from .grid import build_grid

    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    started = time.time()
    log = lambda s: print(s, flush=True)                  # noqa: E731
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    meta = {"version": f"{version} ROUND 4b (Instagram reel strategies + funding re-run)",
            "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "data": [],
            "notes": ["X1-X4 are long-only: scored against holding the same ETF for the same time in the market.",
                      "X3 uses US hours only (the card's Monday 01:05 server-time start is overnight futures)."]}
    report = os.path.join(out_dir, "edge4b_report.txt")
    hyps = []

    def write(final):
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        text = render(hyps, decide(hyps) if hyps else [], meta)
        with open(report + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report + ".tmp", report)
        save_json(os.path.join(out_dir, "edge4b_results.json"), hyps, meta)
        return text

    def family(name, fn):
        log(f"--- {name}")
        try:
            got = fn()
            hyps.extend(got)
            log(f"    {len(got)} idea(s) scored")
        except Exception as e:
            meta["notes"].append(f"{name}: skipped ({type(e).__name__}: {str(e)[:120]})")
            log(f"    skipped: {e}")

    cfg = Config()
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)

    # ---------------------------------------------------------------- the reel
    def reel():
        grids = {s: build_grid(s, fx.etf_bars(s), 5) for s in CORE}
        cal = grids["SPY"].days
        meta["data"].append(f"Index ETFs: 5-min bars {cal[0]}..{cal[-1]}.")

        def one(path_fn, syms):
            return X._make([(*path_fn(grids[s]), etf_cost(s)) for s in syms], cal, None)
        return [R.series_hyp("X1", "IBS < 0.20 at 15:55 -> buy SPY, sell at a later 15:55 IBS > 0.50 (vs holding)",
                             "Instagram @italian_founder; Pagonidis (2013) IBS effect", cal,
                             one(X.ibs_path, ["SPY"]), kind="xs-long"),
                R.series_hyp("X2", "Same IBS rule on SPY, QQQ, IWM and DIA, equal weight (vs holding)",
                             "IBS effect", cal, one(X.ibs_path, CORE), kind="xs-long"),
                R.series_hyp("X3", "Turnaround Tuesday DIA: Monday dip under 25-day avg -> hold to Tuesday close",
                             "Instagram @italian_founder", cal, one(X.tuesday_path, ["DIA"]), kind="xs-long"),
                R.series_hyp("X4", "12-month momentum QQQ: hold the month only if up on 12 months (vs holding)",
                             "Moskowitz, Ooi & Pedersen (2012) time-series momentum", cal,
                             one(X.momentum_path, ["QQQ"]), kind="xs-long", lags=21)]

    def usdjpy():
        f = FX(cache, log)
        m = f.minutes(2016)
        if len(m["t"]) < 100_000:
            raise RuntimeError(f"Dukascopy gave only {len(m['t'])} minutes ({'; '.join(f.failures[:2])})")
        ev = X.fx_breakout_events(m)
        cal = np.array(sorted({e["day"] for e in ev}))
        meta["data"].append(f"USD/JPY: Dukascopy minute candles, {len(m['t']):,} minutes, {len(ev)} breakout days.")
        return [R.event_hyp("X5", "USD/JPY 00:00-06:00 server-time range breakout, stop other side, out 21:00",
                            "Instagram @italian_founder", cal, ev, FX_COST, kind="levels")]

    family("X  @italian_founder reel (ETFs)", reel)
    family("X  @italian_founder reel (USD/JPY)", usdjpy)
    log(write(False))

    # ---------------------------------------------------------------- funding, on fixed data
    d = R4Data(cache, log, "")
    ccal = day_calendar()

    def funding():
        syms = [f"{m}USDT" for m in MAJORS]
        perp_d = {s: d.perp_daily(s) for s in syms}
        funds = {s: d.funding(s) for s in syms}
        meta["data"].append("Funding coverage: " + d.coverage({s: funds[s] for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")}))
        meta["data"].append("Perp daily coverage: " + d.coverage({s: perp_d[s] for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")}))
        return [
            R.event_hyp("F1", "Funding in a coin's top/bottom 5% yesterday -> bet against the crowd today",
                        "crowded-positioning reversal", ccal, R.funding_extreme_events(perp_d, funds, ccal), 0.0008,
                        "both", ann=365, min_div=5, split=SPLIT["crypto"]),
            R.event_hyp("F2", "Majors: long the 3 lowest-funding coins, short the 3 highest, daily",
                        "funding cross-section", ccal, R.funding_xs_events(perp_d, funds, ccal), 0.0008, "ls",
                        ann=365, min_div=6, split=SPLIT["crypto"]),
            R.series_hyp("F3", "Cash-and-carry BTC+ETH: long coin + short perp, collect funding (yield)",
                         "basis / funding carry", ccal, R.carry_series(funds, ccal), kind="ls", ann=365,
                         split=SPLIT["crypto"]),
            R.series_hyp("F4", "Same, only while the last 7 days' funding averaged positive",
                         "basis / funding carry", ccal, R.carry_series(funds, ccal, conditional=True), kind="ls",
                         ann=365, split=SPLIT["crypto"]),
        ]

    family("F  funding (fixed data)", funding)
    fails = d.failures + fx.failures
    if fails:
        meta["notes"].append(f"Downloads that failed: {len(fails)}, e.g. {'; '.join(fails[:3])}")
    log(write(True))


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
