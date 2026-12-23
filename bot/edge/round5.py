"""Edge search round 5: every remaining likely edge we can test with free data (see r5_rules.py).
Same rules as every round: settings fixed in advance, qualify on 2016-2021 (crypto: to 2023), one look at
2022-now (crypto 2024-now), Holm across this round, both halves positive, still positive at double costs.

    python -m bot.edge.round5      (Pi: botedge5 / botedge5result). First run 2-4 hours (downloads).
"""
import os
import time
from datetime import datetime

import numpy as np

from . import r4_rules as R
from . import r4b_rules as X
from . import r5_rules as F
from .r4_data import MAJORS, R4Data
from .r5_data import R5Data
from .rules_niche import day_calendar
from .run import SPLIT, decide, render, save_json

CORN_BELT = {"desmoines": (41.59, -93.62), "champaign": (40.12, -88.24)}
NORTHEAST = {"nyc": (40.71, -74.01), "chicago": (41.88, -87.63), "boston": (42.36, -71.06),
             "philly": (39.95, -75.17)}
STOCK_COST, PAIR_COST, ETF_COST = 3e-4, 4e-4, 1.5e-4


def main():
    from ..config import Config
    from .fetch import Fetcher, pick_universe
    from .round4 import _Universe, ohlc_dicts
    from .rules_events import filings_to_events

    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    started = time.time()
    log = lambda s: print(s, flush=True)                  # noqa: E731
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    sec_agent = os.getenv("SEC_USER_AGENT", "") or (f"day-trader-bot {os.getenv('SEC_CONTACT_EMAIL', '')}"
                                                    if os.getenv("SEC_CONTACT_EMAIL") else "")
    meta = {"version": f"{version} ROUND 5 (everything left: weather, crypto quirks, flows, attention, ML)",
            "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "data": [],
            "notes": ["W ideas are scored against holding the same ETF for the same time (W3 is a short).",
                      "S, P, V, A trade stock-minus-SPY or stock-minus-stock spreads, so market moves cancel."]}
    report = os.path.join(out_dir, "edge5_report.txt")
    hyps, state = [], {}

    def write(final):
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        text = render(hyps, decide(hyps) if hyps else [], meta)
        with open(report + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report + ".tmp", report)
        save_json(os.path.join(out_dir, "edge5_results.json"), hyps, meta)
        return text

    def family(name, fn):
        log(f"--- {name}")
        try:
            got = fn()
            hyps.extend(got)
            log(f"    {len(got)} idea(s) scored")
        except Exception as e:
            meta["notes"].append(f"{name.strip()}: skipped ({type(e).__name__}: {str(e)[:120]})")
            log(f"    skipped: {e}")
        write(False)

    cfg = Config()
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)
    d4, d5 = R4Data(cache, log, sec_agent), R5Data(cache, log)
    ccal = day_calendar()

    # ---------------------------------------------------------------- ETFs: flows, auctions, ML
    def etfs():
        fx.check_sip()
        o = ohlc_dicts(fx.daily_ohlc(["SPY", "TLT", "CORN", "UNG"]))
        cal = np.array(sorted(o["SPY"][1]))
        state.update(cal=cal, etf=o)
        meta["data"].append(f"ETFs (daily): {cal[0]}..{cal[-1]}.")
        return [R.event_hyp("M1", "Month-end rebalancing: stocks beat bonds 3%+ MTD -> short SPY/long TLT last 3 days",
                            "Harvey, Mazzoleni & Melone (2025) pension rebalancing", cal,
                            F.month_end_events(cal, o["SPY"][1], o["TLT"][1]), 2e-4, "both"),
                R.series_hyp("ML1", "Ridge regression on SPY's price history, retrained yearly -> trade tomorrow",
                             "machine learning on prices (stand-in for LSTM/TimesFM)", cal,
                             F.ridge_series(cal, o["SPY"][1], 0.5e-4))]

    def auctions():
        cal, o = state["cal"], state["etf"]
        au = d5.auctions()
        meta["data"].append(f"Treasury: {len(au)} 10-year/30-year auctions.")
        return [R.event_hyp("T1", "Short TLT the 5 sessions before each 10y/30y Treasury auction",
                            "Lou, Yan & Zhang (2013)", cal, F.auction_events(cal, o["TLT"][1], au, pre=True),
                            ETF_COST, "both"),
                R.event_hyp("T2", "Long TLT the 5 sessions after each 10y/30y Treasury auction",
                            "Lou, Yan & Zhang (2013)", cal, F.auction_events(cal, o["TLT"][1], au, pre=False),
                            ETF_COST, "both")]

    # ---------------------------------------------------------------- weather
    def weather():
        cal, o = state["cal"], state["etf"]
        belt = [d5.weather(k, *v) for k, v in CORN_BELT.items()]
        ne = [d5.weather(k, *v) for k, v in NORTHEAST.items()]
        wd = belt[0]["day"]
        soil = F.rolling7(wd, np.nanmean([w["soil"] for w in belt], axis=0))
        tmax = F.rolling7(wd, np.nanmean([w["tmax"] for w in belt], axis=0))
        heat = tmax - F.climatology(wd, tmax)
        nd = ne[0]["day"]
        h7 = F.rolling7(nd, np.nanmean([F.hdd(w["tmean"]) for w in ne], axis=0))
        clim = F.climatology(nd, h7)
        with np.errstate(invalid="ignore", divide="ignore"):
            anom = np.where(clim > 1, h7 / clim - 1, np.nan)
        meta["data"].append(f"Weather (Open-Meteo): {wd[0]}..{wd[-1]}, soil temperature from "
                            f"{wd[np.isfinite(soil)][0] if np.isfinite(soil).any() else 'none'}.")

        def path(sym, days_sig, side):
            cd = o[sym][1]
            days = np.array([d for d in cal if d in cd])
            return X._make([(*F.window_path(days, [cd[d] for d in days], days_sig, side), ETF_COST)], cal, None)
        corn_cal = [d for d in cal if d in o["CORN"][1]]
        ung_cal = [d for d in cal if d in o["UNG"][1]]
        cold_soil = F.weather_signal_days(wd, soil, (415, 531), lambda v: v < 10.0, corn_cal)
        hot = F.weather_signal_days(wd, heat, (701, 815), lambda v: v > 3.0, corn_cal)
        cold = F.weather_signal_days(nd, anom, (1101, 331), lambda v: v > 0.30, ung_cal)
        warm = F.weather_signal_days(nd, anom, (1101, 331), lambda v: v < -0.30, ung_cal)
        return [R.series_hyp("W1", "Cold Iowa/Illinois soil (<10°C) in planting season -> long corn (CORN) 5 days",
                             "your soil-temperature idea; planting delays", cal, path("CORN", cold_soil, 1),
                             kind="xs-long"),
                R.series_hyp("W2", "US north-east cold snap (heating demand 30%+ above normal) -> long nat gas (UNG)",
                             "weather-driven gas demand", cal, path("UNG", cold, 1), kind="xs-long"),
                R.series_hyp("W3", "North-east warm spell (heating demand 30%+ below normal) -> short nat gas (UNG)",
                             "weather-driven gas demand", cal, path("UNG", warm, -1), kind="xs-long"),
                R.series_hyp("W4", "Corn Belt heat (week 3°C+ hotter than normal, Jul-mid Aug) -> long corn",
                             "pollination heat stress", cal, path("CORN", hot, 1), kind="xs-long")]

    # ---------------------------------------------------------------- crypto
    def crypto():
        btc = d4.spot_hours("BTCUSDT")
        cb = d5.coinbase_hours("BTC-USD")
        syms = [f"{m}USDT" for m in MAJORS]
        hours = {s: d4.spot_hours(s) for s in syms}
        funds = {s: d4.funding(s) for s in syms}
        meta["data"].append(f"Crypto: Binance BTC hours {len(btc['t']):,}, Coinbase BTC hours {len(cb['t']):,}, "
                            f"funding for {sum(len(f['t']) > 0 for f in funds.values())} majors.")
        return [R.event_hyp("C1", "CME bitcoin weekend gap 1%+ -> trade toward the Friday price (fill or 5 days)",
                            "'CME gaps always fill' folklore", ccal, F.cme_gap_events(btc), 0.0012, "levels",
                            ann=365, split=SPLIT["crypto"]),
                R.event_hyp("C2", "Coinbase premium 2+ sd above (below) normal -> long (short) BTC 24h",
                            "US-demand signal popular on crypto Twitter", ccal, F.coinbase_premium_events(cb, btc),
                            0.0012, "both", ann=365, split=SPLIT["crypto"]),
                R.event_hyp("C3", "Funding strongly positive -> short the hour before it settles (and mirror)",
                            "pre-funding position closing", ccal, F.funding_hour_events(hours, funds), 0.0008,
                            "both", ann=365, min_div=5, split=SPLIT["crypto"])]

    # ---------------------------------------------------------------- stocks
    def stock_prep():
        cal = state["cal"]
        daily_all = fx.daily_all(fx.stock_list())
        _, span = pick_universe(daily_all, top=150)
        del daily_all
        big = sorted(span)
        import json as _json
        _json.dump(big, open(os.path.join(cache, "r5", "universe.json"), "w"))
        cons, changes = d5.sp500()
        filings = fx.sec_8k(big, sec_agent) if sec_agent else {}
        ev8k, _, _ = filings_to_events(filings, _Universe(cal, big)) if filings else ({}, set(), "")
        ch_ticks = {t for _, a, r in changes for t in (a, r) if t}
        tickers = set(big) | set(cons) | ch_ticks | {"SPY"}
        log(f"    daily bars for {len(tickers)} stocks (first run ~30 min)...")
        ohlc = ohlc_dicts(fx.daily_ohlc(sorted(tickers)))
        state.update(big=big, cons=cons, changes=changes, ev8k=ev8k, ohlc=ohlc, spy=ohlc.get("SPY"))
        meta["data"].append(f"Stocks: {len(big)}-stock universe, {len(cons)} S&P 500 members, {len(changes)} "
                            f"index changes, {sum(1 for v in ev8k.values() if any('2.02' in t for t in v))} "
                            f"earnings 8-Ks.")
        if not sec_agent:
            meta["notes"].append("E1 skipped: SEC_CONTACT_EMAIL isn't set in .env.")
        return []

    def earnings():
        s = state
        if not s["ev8k"]:
            raise RuntimeError("no SEC earnings data")
        ev = R.hold_events(F.expected_earnings_signals(s["ev8k"], s["cal"]), s["ohlc"], s["spy"], s["cal"], hold=5)
        return [R.event_hyp("E1", "Buy 3 sessions before the expected earnings date, sell 1 after (vs SPY)",
                            "Frazzini & Lamont (2007); Barber et al. (2013) announcement premium", s["cal"], ev,
                            STOCK_COST, "xs-long", min_div=3)]

    def index_changes():
        s = state
        add = R.hold_events(F.sp_change_signals(s["changes"], s["cal"], "add"), s["ohlc"], s["spy"], s["cal"])
        rem = R.hold_events(F.sp_change_signals(s["changes"], s["cal"], "remove"), s["ohlc"], s["spy"], s["cal"])
        return [R.event_hyp("S1", "Stock added to the S&P 500 -> short it vs SPY for 20 sessions from the change",
                            "post-inclusion reversal (Petajisto 2011)", s["cal"], F.to_spread_events(add, -1),
                            STOCK_COST, "both", lags=20, min_div=3),
                R.event_hyp("S2", "Stock removed from the S&P 500 -> buy it vs SPY for 20 sessions",
                            "post-deletion rebound", s["cal"], F.to_spread_events(rem, 1), STOCK_COST, "both",
                            lags=20, min_div=3)]

    def pairs():
        s = state
        closes = {t: s["ohlc"][t][1] for t in s["big"] if t in s["ohlc"]}
        return [R.event_hyp("P1", "Pairs trading: 20 closest stock pairs, trade 2-sd divergences until they meet",
                            "Gatev, Goetzmann & Rouwenhorst (2006)", s["cal"], F.pairs_events(s["cal"], closes),
                            PAIR_COST, "both", lags=20, min_div=5)]

    def attention():
        s = state
        sig = []
        todo = [t for t in s["cons"] if t in s["ohlc"]]
        for i, t in enumerate(todo):
            sig += F.attention_signals(d5.pageviews(s["cons"][t]), t)
            if (i + 1) % 100 == 0:
                log(f"    Wikipedia views: {i + 1}/{len(todo)}")
        ev = R.hold_events(sig, s["ohlc"], s["spy"], s["cal"], hold=5)
        meta["data"].append(f"Wikipedia: views for {len(todo)} S&P 500 companies, {len(sig)} attention spikes.")
        return [R.event_hyp("A1", "Wikipedia page views 4x normal -> short the stock vs SPY for 5 sessions",
                            "Barber & Odean (2008) attention-grabbing stocks", s["cal"], F.to_spread_events(ev, -1),
                            STOCK_COST, "both", min_div=3)]

    def short_volume():
        s = state
        days = [int(d) for d in s["cal"] if d >= 20180801]
        sv = d5.short_volume(days, s["big"])
        opens = {t: s["ohlc"][t][0] for t in s["big"] if t in s["ohlc"]}
        closes = {t: s["ohlc"][t][1] for t in s["big"] if t in s["ohlc"]}
        meta["data"].append(f"FINRA short volume: {sum(1 for v in sv.values() if v)} days with data.")
        return [R.event_hyp("V1", "Weekly: buy the 15 least-shorted big stocks, short the 15 most-shorted, 5 days",
                            "Boehmer, Jones & Zhang (2008) informed short selling", s["cal"],
                            F.short_volume_events(s["cal"], sv, opens, closes), PAIR_COST, "both", min_div=1)]

    family("M/ML  month-end flows + machine learning (ETFs)", etfs)
    family("T  Treasury auction cycle", auctions)
    family("W  weather -> corn & natural gas", weather)
    family("C  crypto quirks", crypto)
    family("   stock data (Alpaca + SEC + Wikipedia)", stock_prep)
    family("E  earnings-announcement premium", earnings)
    family("S  S&P 500 additions/deletions", index_changes)
    family("P  pairs trading", pairs)
    family("A  Wikipedia attention", attention)
    family("V  FINRA short volume", short_volume)
    meta["notes"].extend(d5.notes)
    fails = d4.failures + d5.failures + fx.failures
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
