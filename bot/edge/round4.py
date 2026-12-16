"""Edge search round 4: everything left that free data can test (see r4_rules.py and r4_timesfm.py).
Same rules: fixed settings, qualify on 2016-2021 (Hyperliquid: to 2024), judged once on 2022-now (2025-now),
Holm across all round-4 qualifiers, both halves positive, survives double costs.

    python -m bot.edge.round4      (Pi: botedge4 / botedge4result). First run: ~3-4 hours.
"""
import os
import time
from datetime import datetime, timezone

import numpy as np

from . import r4_rules as R
from . import r4_timesfm as T
from .r4_data import MAJORS, R4Data
from .rules_niche import day_calendar
from .run import decide, etf_cost, render, save_json

DATA_START = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000


class _Universe:                       # the minimal shape filings_to_events needs
    def __init__(self, days, syms):
        self.days, self.syms = np.asarray(days), list(syms)
        allm = np.arange(len(self.syms))
        self.members = [allm] * len(self.days)


def ohlc_dicts(df):
    out = {}
    for sym, g in df.groupby(df["symbol"].astype(str)):
        days = g["day"].astype(int).to_numpy()
        out[sym] = (dict(zip(days, g["open"].astype(float))), dict(zip(days, g["close"].astype(float))))
    return out


def main():
    from ..config import Config
    from .fetch import CORE, Fetcher, pick_universe
    from .grid import build_grid
    from .rules_events import filings_to_events

    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    started = time.time()
    log = lambda s: print(s, flush=True)
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    sec_agent = os.getenv("SEC_USER_AGENT", "") or (f"day-trader-bot {os.getenv('SEC_CONTACT_EMAIL', '')}"
                                                     if os.getenv("SEC_CONTACT_EMAIL") else "")
    d = R4Data(cache, log, sec_agent)
    meta = {"version": f"{version} ROUND 4 (everything left)", "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "data": [], "notes": ["Hyperliquid ideas: chosen on data to 2024, judged on 2025-now (its data starts 2023).",
                                  "Multi-day stock ideas are scored against SPY over the same days."]}
    report = os.path.join(out_dir, "edge4_report.txt")
    hyps = []

    def write(final):
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        cands = decide(hyps) if hyps else []
        text = render(hyps, cands, meta)
        with open(report + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report + ".tmp", report)
        save_json(os.path.join(out_dir, "edge4_results.json"), hyps, meta)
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

    ccal = day_calendar()

    # ---------------------------------------------------------------- crypto
    def perps():
        syms = d.perp_symbols()
        first = {}
        for n, s in enumerate(syms, 1):
            first[s] = d.perp_first_hours(s)
            if n % 100 == 0:
                log(f"    perp listings {n}/{len(syms)}")
        launched = [s for s, a in first.items() if len(a["t"]) and a["t"][0] >= DATA_START + 10 * R.DAY]
        funds = {s: d.funding(s) for s in launched}
        ev = R.perp_launch_events(first, funds, DATA_START)
        meta["data"].append(f"Binance perps: {len(syms)} ever listed, {len(ev)} launches since 2020 with data.")
        out = [R.event_hyp("P1", "New Binance perp: short days 2-7 (funding included)", "listing supply / hype fade",
                           ccal, ev, 0.0015, "long", ann=365)]
        coins = d.hl_coins()
        daily = {c: d.hl_daily(c) for c in coins}
        hev = R.hl_launch_events(daily, d.hl_funding)
        meta["data"].append(f"Hyperliquid: {len(coins)} perps, {len(hev)} launches after its first month.")
        out.append(R.event_hyp("P2", "New Hyperliquid perp: short day 2 open to day 7 close (funding included)",
                               "listing supply / hype fade", ccal, hev, 0.0015, "long", ann=365, split=R.HL_SPLIT))
        return out

    def delist():
        ann = d.delistings()
        if not ann:
            raise RuntimeError("Binance's announcement list wasn't reachable")
        ev = R.delisting_events(ann, d.spot_month_hours)
        meta["data"].append(f"Binance delisting announcements: {len(ann)}, {len(ev)} coins with prices.")
        return [R.event_hyp("D1", "Binance delisting announced: short from +1h for 72h", "forced selling", ccal, ev,
                            0.002, "long", ann=365)]

    def funding():
        syms = [f"{m}USDT" for m in MAJORS]
        perp_d = {s: d.perp_daily(s) for s in syms}
        funds = {s: d.funding(s) for s in syms}
        ok = [s for s in syms if len(perp_d[s]["t"]) and len(funds[s]["t"])]
        meta["data"].append(f"Funding: {len(ok)} of 20 major perps with history.")
        return [
            R.event_hyp("F1", "Funding in a coin's top/bottom 5% yesterday -> bet against the crowd today",
                        "crowded-positioning reversal", ccal, R.funding_extreme_events(perp_d, funds, ccal), 0.0008,
                        "both", ann=365, min_div=5),
            R.event_hyp("F2", "Majors: long the 3 lowest-funding coins, short the 3 highest, daily",
                        "funding cross-section", ccal, R.funding_xs_events(perp_d, funds, ccal), 0.0008, "ls",
                        ann=365, min_div=6),
            R.series_hyp("F3", "Cash-and-carry BTC+ETH: long coin + short perp, collect funding (yield)",
                         "basis / funding carry", ccal, R.carry_series(funds, ccal), kind="ls", ann=365),
            R.series_hyp("F4", "Same, only while the last 7 days' funding averaged positive",
                         "basis / funding carry", ccal, R.carry_series(funds, ccal, conditional=True), kind="ls",
                         ann=365),
        ]

    def btc_lead():
        hours = {f"{m}USDT": d.spot_hours(f"{m}USDT") for m in MAJORS}
        ev = R.btc_lead_events(hours, ccal)
        meta["data"].append(f"BTC-leads-alts: hourly history for {sum(1 for a in hours.values() if len(a['t']))} coins.")
        return [R.event_hyp("L1", "BTC hour beyond 1.5 sigma -> 19 major alts the same way next hour",
                            "crypto lead-lag", ccal, ev, 0.0012, "both", ann=365, min_div=19)]

    family("P  perp launches", perps)
    family("D  delistings", delist)
    family("F  funding", funding)
    family("L  BTC leads alts", btc_lead)
    log(write(False))

    # ---------------------------------------------------------------- stocks
    cfg = Config()
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)
    state = {}

    def stock_prep():
        fx.check_sip()
        spy = fx.daily_ohlc(["SPY"])
        cal = np.unique(spy["day"].astype(int).to_numpy())
        purchases = d.insider_purchases() if sec_agent else []
        clusters, bosses = R.insider_signals(purchases)
        cikmap = d.cik_tickers() if sec_agent else {}
        acts = [(day, cikmap[c], 1) for day, c in (d.activist_13d() if sec_agent else []) if c in cikmap]
        daily_all = fx.daily_all(fx.stock_list())
        _, span = pick_universe(daily_all, top=150)
        del daily_all
        big = sorted(span)
        filings = fx.sec_8k(big, sec_agent) if sec_agent else {}
        ev8k, _, _ = filings_to_events(filings, _Universe(cal, big)) if filings else ({}, set(), "")
        tickers = {t for _, t, _ in clusters + bosses + acts} | set(big) | {"SPY"}
        log(f"    daily bars for {len(tickers)} stocks (first run ~15 min)...")
        ohlc = ohlc_dicts(fx.daily_ohlc(sorted(tickers)))
        state.update(cal=cal, ohlc=ohlc, spy=ohlc.get("SPY"), clusters=clusters, bosses=bosses, acts=acts, ev8k=ev8k)
        meta["data"].append(f"SEC: {len(purchases)} insider purchases, {len(acts)} 13D filings on listed companies, "
                            f"{sum(1 for v in ev8k.values() if any('2.02' in t for t in v))} overnight earnings 8-Ks.")
        if not sec_agent:
            meta["notes"].append("SEC ideas skipped: SEC_CONTACT_EMAIL isn't set in .env.")
        return []

    def insiders():
        s = state
        return [R.event_hyp("I1", "3+ insiders bought within 10 days -> buy, hold 20 trading days (vs SPY)",
                            "Lakonishok & Lee (2001); Cohen, Malloy & Pomorski (2012)", s["cal"],
                            R.hold_events(s["clusters"], s["ohlc"], s["spy"], s["cal"]), 0.0025, "xs-long", lags=20,
                            min_div=5),
                R.event_hyp("I2", "CEO/CFO bought $100k+ -> buy, hold 20 trading days (vs SPY)",
                            "insider purchases", s["cal"], R.hold_events(s["bosses"], s["ohlc"], s["spy"], s["cal"]),
                            0.0025, "xs-long", lags=20, min_div=5)]

    def activists():
        s = state
        return [R.event_hyp("A1", "Activist 13D filed -> buy the target, hold 20 trading days (vs SPY)",
                            "Brav, Jiang, Partnoy & Thomas (2008)", s["cal"],
                            R.hold_events(s["acts"], s["ohlc"], s["spy"], s["cal"]), 0.0025, "xs-long", lags=20,
                            min_div=5)]

    def pead():
        s = state
        ups, downs = R.earnings_gap_signals(s["ev8k"], s["ohlc"], s["cal"])
        up_ev = R.hold_events(ups, s["ohlc"], s["spy"], s["cal"])
        dn_ev = R.hold_events(downs, s["ohlc"], s["spy"], s["cal"])
        ls = up_ev + [{**e, "side": -1} for e in dn_ev]
        return [R.event_hyp("E1", "Earnings gap UP 2%+ -> buy next open, hold 20 days (vs SPY)",
                            "post-earnings drift (Bernard & Thomas 1989)", s["cal"], up_ev, 0.0015, "xs-long", lags=20,
                            min_div=5),
                R.event_hyp("E2", "Earnings gap DOWN 2%+ -> buy next open, hold 20 days (vs SPY: overreaction?)",
                            "post-earnings drift", s["cal"], dn_ev, 0.0015, "xs-long", lags=20, min_div=5),
                R.event_hyp("E3", "Long earnings gap-ups / short gap-downs, 20 days", "post-earnings drift",
                            s["cal"], ls, 0.0015, "ls", lags=20, min_div=10)]

    def reel():
        grids = {}
        for sym in ("SPY", "QQQ", "IEF"):
            g = build_grid(sym, fx.etf_bars(sym), 5)
            if not g.ok.sum():
                raise RuntimeError(f"no 5-min data for {sym}")
            grids[sym] = g
        cal = grids["SPY"].days
        costs = (etf_cost("QQQ"), etf_cost("SPY"))
        return [R.series_hyp("R1", "Reel: QQQ vs SPY+IEF 5-min gap past its 90th pct -> snap-back, 5 min",
                             "Instagram @thatonequant stat-arb", cal, R.reel_pairs(grids, cal, 1, costs=costs)),
                R.series_hyp("R2", "Same, held 15 minutes", "Instagram @thatonequant stat-arb", cal,
                             R.reel_pairs(grids, cal, 3, costs=costs))]

    def sweeps():
        from .rules_etf import Ctx
        from .rules_sweep import S_RULES
        from .run import etf_hyps
        grids, ctxs = {}, {}
        for sym in CORE:
            g = build_grid(sym, fx.etf_bars(sym), 5)
            if not g.ok.sum():
                raise RuntimeError(f"no 5-min data for {sym}")
            grids[sym], ctxs[sym] = g, Ctx(g)
        return etf_hyps(grids, ctxs, CORE, grids["SPY"].days, rules=S_RULES, log=log)

    family("S  liquidity sweeps / ICT (the @algo.jan reel)", sweeps)
    family("   stock data (SEC + Alpaca)", stock_prep)
    if state:
        family("I  insider buying", insiders)
        family("A  activist 13D", activists)
        family("E  post-earnings drift", pead)
    family("R  the reel's pairs trade", reel)
    log(write(False))

    # ---------------------------------------------------------------- TimesFM
    def timesfm():
        fc, name = T.load_model(cache, log)
        if fc is None:
            raise RuntimeError(name)
        meta["data"].append(f"TimesFM: {name}, 512-step context, CPU.")
        series = {}
        for sym in CORE:
            g = build_grid(sym, fx.etf_bars(sym), 5)
            series[sym] = (g.days, np.log(g.day_close), etf_cost(sym))
        for sym in ("BTCUSDT", "ETHUSDT"):
            a = d.bn.daily(sym)
            dd = np.array([R.utc_day(t) for t in a["t"]])
            series[sym] = (dd, np.log(a["c"]), 0.0012)
        fcs = {}
        for sym, (days, lp, cost) in series.items():
            log(f"    {sym} daily forecasts...")
            fcs[sym] = T.forecasts(lp, fc, os.path.join(cache, f"timesfm_{sym}_1d.npz"), start=0, log=log)

        cal = np.unique(np.concatenate([v[0] for v in series.values()]))
        cpos = {int(x): k for k, x in enumerate(cal)}

        def daily_make(confident):
            def make(flip, mult):
                total = np.zeros(len(cal))
                for sym, (days, lp, cost) in series.items():
                    pos = T.positions(lp, fcs[sym], confident) * (-1 if flip else 1)
                    p = T.pnl(lp, pos, cost * mult)
                    for dd, v in zip(days, p):
                        total[cpos[int(dd)]] += v / len(series)
                nz = np.where(total != 0)[0]
                return total, total[nz], nz
            return make

        btc = d.spot_hours("BTCUSDT")
        keep = btc["t"] >= DATA_START - T.CONTEXT * R.H
        bt, blp = btc["t"][keep], np.log(btc["c"][keep])
        log("    BTC hourly forecasts (the slow part)...")
        bf = T.forecasts(blp, fc, os.path.join(cache, "timesfm_BTC_1h.npz"), start=T.CONTEXT, log=log)

        def hourly_make(flip, mult):
            pos = T.positions(blp, bf) * (-1 if flip else 1)
            p = T.pnl(blp, pos, 0.0012 * mult)
            total = np.zeros(len(ccal))
            cp = {int(x): k for k, x in enumerate(ccal)}
            for t, v in zip(bt, p):
                k = cp.get(R.utc_day(t))
                if k is not None:
                    total[k] += v
            nz = np.where(total != 0)[0]
            return total, total[nz], nz

        return [R.series_hyp("T1", "TimesFM daily forecast direction, always in (4 ETFs + BTC + ETH)",
                             "Google TimesFM (Das et al. 2024)", cal, daily_make(False), ann=252),
                R.series_hyp("T2", "TimesFM daily, only when its 10-90% band is all one side",
                             "Google TimesFM", cal, daily_make(True), ann=252),
                R.series_hyp("T3", "TimesFM Bitcoin hourly direction, always in (2020-)", "Google TimesFM", ccal,
                             hourly_make, ann=365)]

    if os.getenv("EDGE_TIMESFM", "1") != "0":
        family("T  TimesFM", timesfm)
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
