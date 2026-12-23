"""Edge search round 6: places big funds can't or won't go (see r6_rules.py). Same rules as always: fixed
settings, qualify on 2016-2021, one look at 2022-now (Hyperliquid: chosen on 2023-24, judged 2025-now).

    python -m bot.edge.round6      (Pi: botedge6 / botedge6result). First run 2-4 hours (downloads).
"""
import os
import time
from datetime import datetime

import numpy as np

from . import r4_rules as R
from . import r6_rules as S
from .r4_data import MAJORS, R4Data
from .r6_data import R6Data
from .rules_niche import day_calendar
from .run import decide, render, save_json

REVERSE_FORMS = "8-K,DEF 14A,PRE 14A,DEF 14C,PRE 14C"


def main():
    from ..config import Config
    from .fetch import Fetcher
    from .round4 import ohlc_dicts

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
    cfg = Config()
    meta = {"version": f"{version} ROUND 6 (overlooked niches: round-ups, odd lots, funding gaps, ASX, contracts, spin-offs)",
            "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "data": [],
            "notes": ["R and O are scored per trade on the money put in (1 share / 99 shares), after $3 commissions;",
                      "  they only pay if your broker passes the round-up / accepts tenders - check before trading.",
                      "A1 is scored vs the average ASX stock; G1 and N1 vs SPY."]}
    report = os.path.join(out_dir, "edge6_report.txt")
    hyps, state = [], {}

    def write(final):
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        text = render(hyps, decide(hyps) if hyps else [], meta)
        with open(report + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report + ".tmp", report)
        save_json(os.path.join(out_dir, "edge6_results.json"), hyps, meta)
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

    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)
    d6 = R6Data(cache, log, sec_agent, (cfg.alpaca_key, cfg.alpaca_secret))
    d4 = R4Data(cache, log, sec_agent)

    def calendar():
        o = ohlc_dicts(fx.daily_ohlc(["SPY"]))
        cal = np.array(sorted(o["SPY"][1]))
        state.update(cal=cal, spy=o["SPY"], titles=d6.company_titles())
        state["cik_ticker"] = {c: t for c, (t, _) in state["titles"].items()}
        return []

    def round_ups():
        hits = d6.fts('"rounded up" "reverse stock split"', REVERSE_FORMS)
        seen, splits, checked = set(), [], 0
        for h in sorted(hits, key=lambda h: h["date"]):
            tick = state["cik_ticker"].get(h["cik"])
            if not tick or (tick, h["date"] // 100) in seen:
                continue
            seen.add((tick, h["date"] // 100))
            if not S.says_round_up(d6.doc_text(h["cik"], h["adsh"], h["file"])):
                continue
            checked += 1
            d0 = S.to_date(h["date"])
            bars = d6.daily_raw_adj(tick, d0.strftime("%Y-%m-%d"), (d0.replace(year=d0.year + 1)).strftime("%Y-%m-%d"))
            sp = S.find_reverse_split(bars, h["date"])
            if sp:
                splits.append(sp)
        cal = state["cal"]
        e_open, e_10 = S.round_up_events(splits, "open"), S.round_up_events(splits, "later")
        dollars = [e["dollars"] for e in e_10]
        meta["data"].append(f"Reverse splits with round-up wording: {len(hits)} filings, {checked} confirmed in the "
                            f"text, {len(splits)} splits found in prices. Per event (+10 sessions): median "
                            f"${np.median(dollars) if dollars else 0:,.0f}, total ${sum(dollars):,.0f}.")
        return [R.event_hyp("R1", "Reverse-split round-up: own 1 share through the split, sell at the first open",
                            "r/ReverseSplitArbitrage; fractional round-up", cal, e_open, 0.0, "levels"),
                R.event_hyp("R2", "Same, but sell 10 sessions after the split (when the rounded share has arrived)",
                            "r/ReverseSplitArbitrage", cal, e_10, 0.0, "levels")]

    def odd_lots():
        hits = d6.fts('"odd lot"', "SC TO-I")
        tenders, seen = [], {}
        for h in sorted(hits, key=lambda h: h["date"]):
            tick = state["cik_ticker"].get(h["cik"])
            if not tick or (tick in seen and h["date"] - seen[tick] < 300):       # one per offer
                continue
            p = S.parse_tender(d6.doc_text(h["cik"], h["adsh"], h["file"]))
            if p:
                seen[tick] = h["date"]
                tenders.append((h["date"], tick, p[0], p[1]))
        o = ohlc_dicts(fx.daily_ohlc(sorted({t for _, t, _, _ in tenders}))) if tenders else {}
        ev = S.odd_lot_events(tenders, o, state["cal"])
        dollars = [e["dollars"] for e in ev]
        meta["data"].append(f"Odd-lot tenders: {len(hits)} filings, {len(tenders)} offers with a readable price, "
                            f"{len(ev)} worth buying. Per offer on 99 shares: median ${np.median(dollars) if dollars else 0:,.0f}, "
                            f"total ${sum(dollars):,.0f}.")
        return [R.event_hyp("O1", "Odd-lot tender: buy 99 shares the session after filing, tender at the offer floor",
                            "odd-lot priority in issuer tender offers", state["cal"], ev, 0.0, "levels")]

    def funding_gap():
        ccal = day_calendar()
        pairs = {}
        for m in MAJORS:
            bn = d4.funding(f"{m}USDT")
            hl = d6.hl_funding_series(d4._post_hl, m)
            if len(bn["t"]) and len(hl["t"]):
                pairs[m] = (bn, hl)
        meta["data"].append(f"Funding gap: {len(pairs)} coins on both Binance and Hyperliquid.")
        return [R.series_hyp("X1", "Cross-exchange funding: short the higher-funding perp, long the lower (HL vs Binance)",
                             "funding-rate arbitrage between venues", ccal, S.cross_funding_series(pairs, ccal),
                             kind="ls", ann=365, split=R.HL_SPLIT)]

    def asx():
        codes = d6.asx_codes()
        prices = {}
        for i, c in enumerate(codes):
            p = d6.yahoo_daily(f"{c}.AX")
            if len(p) > 250:
                prices[c] = p
            if (i + 1) % 200 == 0:
                log(f"    ASX prices: {i + 1}/{len(codes)}")
        if len(prices) < 200:
            raise RuntimeError(f"only {len(prices)} ASX price histories came back (Yahoo blocked?)")
        years = range(2016, datetime.now().year + 1)
        ev = S.asx_tax_events(prices, years)
        cal = np.array(sorted({e["day"] for e in ev})) if ev else np.array([20160624])
        meta["data"].append(f"ASX: {len(prices)} stocks with prices, {len(ev)} tax-loss trades over {len(years)} years.")
        return [R.event_hyp("A1", "ASX tax-year losers: buy late June, sell late July, vs the average ASX stock",
                            "Australian end-of-financial-year tax-loss selling", cal, ev, 0.004, "xs-long",
                            min_div=3, lags=20)]

    def contracts():
        aw = d6.contract_awards()
        matched = S.match_awards(aw, state["titles"])
        ticks = sorted({t for _, t, _ in matched})
        df = fx.daily_ohlc(ticks + ["SPY"])
        ohlcv = {s: {int(d): (float(c), float(v)) for d, c, v in zip(g["day"], g["close"], g["volume"])}
                 for s, g in df.groupby("symbol")}
        o = ohlc_dicts(df)
        sig = S.award_signals(matched, ohlcv)
        ev = R.hold_events(sig, o, o.get("SPY", state["spy"]), state["cal"], hold=20)
        meta["data"].append(f"Contracts: {len(aw)} awards of $25M+, {len(matched)} matched to listed companies, "
                            f"{len(sig)} big relative to trading.")
        return [R.event_hyp("G1", "Federal contract 5x+ daily trading volume -> buy 5 business days later, 20 sessions vs SPY",
                            "USAspending.gov award data", state["cal"], ev, 3e-4, "xs-long", min_div=3, lags=20)]

    def spinoffs():
        fil = d6.form_filings("10-12B")
        ticks = sorted({state["cik_ticker"][c] for _, c in fil if c in state["cik_ticker"]})
        o = ohlc_dicts(fx.daily_ohlc(ticks + ["SPY"])) if ticks else {}
        first = {t: min(v[1]) for t, v in o.items() if v[1]}
        sig = S.spinoff_signals(fil, state["cik_ticker"], first, cal=state["cal"])
        ev = R.hold_events(sig, o, o.get("SPY", state["spy"]), state["cal"], hold=120)
        meta["data"].append(f"Spin-offs: {len(fil)} Form 10 registrations, {len(sig)} spun-off companies with prices.")
        return [R.event_hyp("N1", "Spin-off: buy 20 sessions after it starts trading, hold 120 sessions vs SPY",
                            "Greenblatt; Cusatis, Miles & Woolridge (1993)", state["cal"], ev, 3e-4, "xs-long",
                            min_div=3, lags=60)]

    family("   calendar + SEC company list", calendar)
    family("R  reverse-split round-ups", round_ups)
    family("O  odd-lot tender offers", odd_lots)
    family("X  cross-exchange funding gap", funding_gap)
    family("N  spin-offs", spinoffs)
    family("G  federal contract awards", contracts)
    family("A  Australian tax-year effect", asx)
    meta["notes"].extend(d6.notes)
    fails = d4.failures + d6.failures + fx.failures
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
