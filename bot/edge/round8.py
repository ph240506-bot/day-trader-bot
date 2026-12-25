"""Round 8: niches that are local, small or awkward, so big funds skip them. All free data.

  K  Franking credits (ASX): buy the day before ex-dividend, sell the ex-day open, counting the franking credit
     (K1), without it (K2, does the price drop by less than the cash?), and selling at the ex-day close (K3).
  S  ASIC short positions (ASX): the most-shorted tenth (S1) and the tenth whose short % rose most (S2),
     shorted against the average ASX stock, monthly.
  W  Stablecoin wobbles (Binance USDC/FDUSD/TUSD vs USDT): resting buy at 0.9985, sell at 0.9998 (W1);
     deeper dips, 0.997 -> 0.9995 (W2).
  D  Binance delistings: short from the day after the announcement to the day before delisting (D2).
  L  Leveraged-ETF rebalancing: SPY/QQQ/IWM 1%+ (L1) or 2%+ (L2) from yesterday's close at 3:30pm -> trade
     that direction to the close.
  M  Bond month-end: TLT (M1) / IEF (M2) over the last 3 trading days of each month, vs a random 3 days.
  A  AFL + NRL closing odds: back home underdogs (A1), heavy favourites under 1.30 (A2), big underdogs over 4.0 (A3).
Rules fixed in advance; qualify on 2016-2021 (crypto to 2023), one look at the rest.

    python -m bot.edge.round8      (Pi: botedge8 / botedge8result). First run ~2-4 hours (downloads).
"""
import os
import time
from datetime import datetime

import numpy as np

from . import r4_rules as R
from . import r8_rules as K
from .r6_data import R6Data
from .r8_data import R8Data
from .round7 import SLIP, back, bets_series
from .rules_niche import day_calendar
from .run import SPLIT, decide, render, save_json

STABLES = ["USDCUSDT", "FDUSDUSDT", "TUSDUSDT"]
ETFS = ["SPY", "QQQ", "IWM"]


def main():
    from ..config import Config
    from .fetch import Fetcher
    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    started = time.time()
    log = lambda s: print(s, flush=True)                  # noqa: E731
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    d = R8Data(cache, log)
    d6 = R6Data(cache, log)
    meta = {"version": f"{version} ROUND 8 (franking, ASIC shorts, stablecoins, delistings, ETF close, bonds, footy)",
            "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "data": [], "notes": []}
    report = os.path.join(out_dir, "edge8_report.txt")
    hyps = []

    def write(final):
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        text = render(hyps, decide(hyps) if hyps else [], meta)
        with open(report + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report + ".tmp", report)
        save_json(os.path.join(out_dir, "edge8_results.json"), hyps, meta)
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
        write(False)

    # ---------------------------------------------------------------- ASX
    def franking():
        data = {c: d.asx_divs(c) for c in K.FULLY_FRANKED}
        data = {c: v for c, v in data.items() if v.get("days")}
        if not data:
            raise RuntimeError("no Yahoo dividend data came back")
        cal = sorted({x for v in data.values() for x in v["days"]})
        n_div = sum(len(v.get("divs") or {}) for v in data.values())
        meta["data"].append(f"ASX dividends: {len(data)} fully franked payers, {n_div} ex-dividend days.")
        ev = lambda **kw: [e for v in data.values() for e in K.franking_events(v, **kw)]   # noqa: E731
        return [R.event_hyp("K1", "Buy day before ex-div, sell ex-day open, WITH franking credit", "franking credits",
                            cal, ev(credit=True), 0.0015, "long", min_div=3),
                R.event_hyp("K2", "Same, cash dividend only (does the price drop less than the cash?)", "dividend drop",
                            cal, ev(credit=False), 0.0015, "long", min_div=3),
                R.event_hyp("K3", "Buy day before ex-div, sell ex-day CLOSE, with franking credit", "franking credits",
                            cal, ev(credit=True, exit_at="close"), 0.0015, "long", min_div=3)]

    def asic():
        monthly = d.asic_monthly()
        if len(monthly) < 36:
            raise RuntimeError(f"only {len(monthly)} months of ASIC files came back")
        counts = {}
        for _, m in monthly:
            for c in m:
                counts[c] = counts.get(c, 0) + 1
        try:
            listed = set(d6.asx_codes())
        except Exception:
            listed = set(counts)
        latest = set(monthly[-1][1])
        uni = sorted((c for c in counts if c in latest and c in listed and len(c) == 3 and counts[c] >= 24),
                     key=lambda c: -counts[c])[:450]
        log(f"    Yahoo prices for {len(uni)} ASX stocks (first run ~5 min) ...")
        prices = {c: {k: v[0] for k, v in d6.yahoo_daily(c + ".AX").items()} for c in uni}
        prices = {c: p for c, p in prices.items() if len(p) > 250}
        cal = sorted({x for p in prices.values() for x in p})
        meta["data"].append(f"ASIC short positions: {len(monthly)} months ({monthly[0][0]}..{monthly[-1][0]}), "
                            f"{len(prices)} stocks with prices.")
        mon = [(dd, {c: v for c, v in m.items() if c in prices}) for dd, m in monthly]
        return [R.event_hyp("S1", "Short the most-shorted tenth of ASX stocks vs the average, monthly",
                            "short interest (Asquith et al.)", cal, K.short_interest_events(mon, prices, cal),
                            0.003, "xs-long", lags=21, min_div=10),
                R.event_hyp("S2", "Short the tenth whose short % rose most last month vs the average",
                            "short interest changes", cal, K.short_interest_events(mon, prices, cal, change=True),
                            0.003, "xs-long", lags=21, min_div=10)]

    # ---------------------------------------------------------------- crypto
    ccal = day_calendar()

    def stables():
        arrs = {s: d.stable_minutes(s) for s in STABLES}
        meta["data"].append("Stablecoin minutes: " + ", ".join(f"{s} {len(a['t']):,}" for s, a in arrs.items()))
        w1 = [e for a in arrs.values() for e in K.stable_events(a, 0.9985, 0.9998)]
        w2 = [e for a in arrs.values() for e in K.stable_events(a, 0.997, 0.9995)]
        return [R.event_hyp("W1", "Stablecoin dips: resting buy 0.9985, sell 0.9998 (7 days max)", "peg reversion",
                            ccal, w1, 0.00025, "long", ann=365, split=SPLIT["crypto"]),
                R.event_hyp("W2", "Deeper stablecoin dips: buy 0.997, sell 0.9995 (7 days max)", "peg reversion",
                            ccal, w2, 0.00025, "long", ann=365, split=SPLIT["crypto"])]

    def delist():
        ann = d.delistings()
        if not ann:
            raise RuntimeError("no delisting announcements")
        ev = K.delisting_events(ann, d.spot_daily)
        meta["data"].append(f"Binance delisting announcements: {len(ann)}, {len(ev)} coins with prices.")
        return [R.event_hyp("D2", "Binance delisting: short from next day to the day before delisting",
                            "forced selling", ccal, ev, 0.001, "long", ann=365, split=SPLIT["crypto"])]

    # ---------------------------------------------------------------- US ETFs
    cfg = Config()
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)

    def etf_close():
        bars = {s: fx.etf_bars(s, 5) for s in ETFS}
        cal = sorted({e["day"] for s in ETFS for e in K.close_push_events(bars[s], 0.0)})
        return [R.event_hyp(f"L{i}", f"SPY/QQQ/IWM {int(th * 100)}%+ from yesterday at 3:30pm -> ride it to the close",
                            "leveraged-ETF rebalancing (Cheng & Madhavan)", cal,
                            [e for s in ETFS for e in K.close_push_events(bars[s], th)], 0.0001, "both")
                for i, th in ((1, 0.01), (2, 0.02))]

    def bonds():
        df = fx.daily_ohlc(["TLT", "IEF"])
        cal = sorted(set(df["day"].astype(int)))
        return [R.event_hyp(hid, f"{sym}: hold the last 3 trading days of each month (vs a random 3 days)",
                            "bond index month-end extension", cal,
                            K.month_end_events(df[df["symbol"] == sym][["day", "close"]]), 0.0001, "xs-long")
                for hid, sym in (("M1", "TLT"), ("M2", "IEF"))]

    # ---------------------------------------------------------------- footy
    def footy():
        rows = d.footy("afl") + d.footy("nrl")
        if not rows:
            raise RuntimeError("no AFL/NRL odds")
        b = K.footy_bets(rows)
        cal = np.array(sorted(set(b["day"].tolist())))
        meta["data"].append(f"AFL + NRL: {len(rows):,} games, {cal[0]}..{cal[-1]}.")
        out = []
        for hid, title, m in [("A1", "Back home underdogs at closing odds", b["home"] & ~b["fav"]),
                              ("A2", "Back heavy favourites (under 1.30)", b["odds"] < 1.30),
                              ("A3", "Back big underdogs (over 4.0)", b["odds"] > 4.0)]:
            o, w = b["odds"][m], b["won"][m]
            out.append(R.series_hyp(hid, title, "footy betting biases", cal,
                                    bets_series(b["day"][m], cal, lambda mult, o=o, w=w: back(o, w, SLIP * mult)),
                                    kind="levels", ann=365))
        return out

    family("K  franking credits", franking)
    family("S  ASIC short positions", asic)
    family("W  stablecoin wobbles", stables)
    family("D  Binance delistings", delist)
    family("L  ETF close push", etf_close)
    family("M  bond month-end", bonds)
    family("A  AFL / NRL odds", footy)
    meta["notes"] += d.notes + [
        "K: assumes every listed payer is fully franked and you can use the whole credit (tax rate under 30%, and",
        "   under $5,000 of credits a year so the 45-day holding rule doesn't apply). Check both before trading.",
        "S: shorting ASX small caps is hard for individuals; a pass would mean 'avoid these', not 'short them'.",
        "W/D: Binance prices; D ignores funding/borrow costs and assumes the coin was shortable somewhere.",
        "A: % figures are per $1 bet (bp/day +500 = 5c per $1). Bookmakers limit accounts that keep winning.",
        "Gambling Help Online (free, confidential): 1800 858 858."]
    print(write(True))


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
