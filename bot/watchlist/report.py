"""wlreport: how each forward-tested candidate is doing on live data, next to what the backtest said."""
import json
import math
import os
from datetime import datetime, timezone

EXPECT = {
    "carry": "backtest 2022-now: ~6.8%/yr on the notional (F3), similar for F4",
    "ibs": "backtest 2022-now: +1.9 bp/day vs holding (not statistically strong)",
    "earnings": "backtest 2022-now: +13.8 bp/day vs SPY (not statistically strong)",
    "coinbase": "backtest 2024-now: +5.2 bp/day (not statistically strong)",
    "delist": "backtest: strong 2024-now (+93 bp/day) but weak before, so only this forward test can confirm it",
}


def _stats(r):
    n = len(r)
    if not n:
        return "no closed trades yet"
    m = sum(r) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in r) / (n - 1)) if n > 1 else float("nan")
    t = m / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    return f"{n} trades, wins {sum(x > 0 for x in r)}, avg {m * 100:+.2f}%, total {sum(r) * 100:+.1f}%, t={t:.1f}"


def main(path="journal/watchlist_state.json"):
    if not os.path.exists(path):
        print("Watchlist hasn't started yet (it creates journal/watchlist_state.json on its first pass).")
        return
    st = json.load(open(path))
    started = datetime.fromisoformat(st["started"]) if st.get("started") else datetime.now(timezone.utc)
    days = (datetime.now(timezone.utc) - started).total_seconds() / 86400
    print(f"WATCHLIST FORWARD TEST (paper, live prices)   running {days:.0f} days")
    print("Judge after 6-12 months: only what keeps working on new data counts.\n")

    c = st["carry"]
    notional = 1000.0
    yrs = max(c["hours"], 1) / 8760
    net3, net4 = c["f3"] - c["fees3"], c["f4"] - c["fees4"]
    print("CASH-AND-CARRY (Hyperliquid BTC+ETH, $1,000 notional)")
    print(f"  always on (F3): funding ${c['f3']:+.2f}, fees ${c['fees3']:.2f}, net ${net3:+.2f}"
          f"  ({net3 / notional / yrs * 100:+.1f}%/yr over {c['hours']} hours)" if c["hours"] else
          "  waiting for the first hour of funding")
    if c["hours"]:
        print(f"  only when funding positive (F4): net ${net4:+.2f}  (now {'ON' if c['f4_on'] else 'OFF'})")
    print(f"  {EXPECT['carry']}\n")

    i = st["ibs"]
    print("IBS (SPY, QQQ, IWM, DIA)")
    print(f"  {_stats([t['net'] for t in i['trades']])}")
    if i["trades"]:
        ex = [t["excess"] for t in i["trades"]]
        print(f"  vs just holding the same days: avg {sum(ex) / len(ex) * 100:+.2f}% per trade")
    for s, p in i["open"].items():
        print(f"  holding {s} since {p['day']} at {p['entry']:.2f}")
    print(f"  {EXPECT['ibs']}\n")

    e = st["earnings"]
    print("EARNINGS PREMIUM (buy 3 sessions before the expected report, sell 1 after, vs SPY)")
    print(f"  {_stats([t['net'] for t in e['trades']])}")
    print(f"  upcoming: {len(e['schedule'])} stocks scheduled, {len(e['pending'])} buying next session, "
          f"{len(e['open'])} held")
    print(f"  {EXPECT['earnings']}\n")

    cb = st["coinbase"]
    print("COINBASE PREMIUM (BTC, 24 hours)")
    print(f"  {_stats([t['net'] for t in cb['trades']])}")
    if cb["open"]:
        print(f"  open: {'long' if cb['open']['side'] > 0 else 'short'} BTC at {cb['open']['entry']:,.0f}")
    print(f"  {EXPECT['coinbase']}\n")

    dl = st.get("delist", {"open": [], "trades": [], "skipped": []})
    print("BINANCE DELISTING SHORTS (Hyperliquid perps, until the day before delisting)")
    print(f"  {_stats([t['net'] for t in dl['trades']])}")
    for p in dl["open"]:
        left = (p["close_ms"] - datetime.now(timezone.utc).timestamp() * 1000) / 86_400_000
        print(f"  short {p['coin']} at {p['entry']:g}, closes in {left:.1f} days")
    if dl["skipped"]:
        print(f"  not on Hyperliquid (skipped): {', '.join(dl['skipped'][-10:])}")
    print(f"  {EXPECT['delist']}")
    if st.get("errors"):
        print("\nFeeds with problems (retrying every 5 min):")
        for k, v in st["errors"].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
