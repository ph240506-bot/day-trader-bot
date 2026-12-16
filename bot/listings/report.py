"""lsreport: how the paper shorts are doing, against what the backtest promised."""
import json
import math
import os
import time

PROMISE = 4.84      # backtest average per short on Hyperliquid-tradeable listings, 2022-now (%)


def main(path="journal/listings_state.json", api=None):
    if not os.path.exists(path):
        print("No paper trades yet (the bot creates journal/listings_state.json on its first pass).")
        return
    st = json.load(open(path))
    eq0 = float(os.getenv("LS_START_EQUITY", "1000"))
    closed, open_ = st["closed"], st["open"]
    days = (time.time() * 1000 - (st["started"] or time.time() * 1000)) / 86_400_000
    print(f"NEW-LISTING SHORTS (paper, Hyperliquid real prices)   running {days:.0f} days")
    print(f"Paper equity ${st['equity']:.2f} (started ${eq0:.0f}, {(st['equity'] / eq0 - 1) * 100:+.1f}%)")
    if closed:
        r = [t["net"] * 100 for t in closed]
        n = len(r)
        mean = sum(r) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in r) / (n - 1)) if n > 1 else float("nan")
        t = mean / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
        bt = [t_["backtest_net"] * 100 for t_ in closed if t_.get("backtest_net") is not None]
        print(f"Closed shorts: {n}   wins {sum(x > 0 for x in r)}   avg {mean:+.2f}% (backtest promised {PROMISE:+.2f}%)   t={t:.1f}")
        print(f"  stopped out: {sum('stop' in x['reason'] for x in closed)}   avg funding {sum(x['funding'] for x in closed) / n * 100:+.2f}%")
        if bt:
            same = [t_ for t_ in closed if t_.get("backtest_net") is not None]
            gap = sum((x["net"] - x["backtest_net"]) * 100 for x in same) / len(same)
            print(f"  real fills vs the backtest's model on the same trades: {gap:+.2f}% per trade")
        if n < 30:
            print(f"  (judge it after ~30 shorts; at the backtest's pace that's a few months)")
        print("Last trades:")
        for x in closed[-8:]:
            when = time.strftime("%d %b", time.gmtime(x["exit_ms"] / 1000))
            print(f"  {when}  {x['coin']:10s} {x['net'] * 100:+6.1f}%  ${x['pnl']:+7.2f}  {x['reason']}")
    else:
        print("Closed shorts: none yet")
    print(f"Open shorts: {len(open_)}")
    for p in open_:
        left = (p["exit_due_ms"] - time.time() * 1000) / 86_400_000
        print(f"  {p['coin']:10s} shorted {p['entry_px']:.6g}, stop {p['stop_px']:.6g}, closes in {left:.1f} days")
    skipped = {}
    for v in st["status"].values():
        if v.startswith("skipped"):
            skipped[v] = skipped.get(v, 0) + 1
    if skipped:
        print("Listings not traded: " + ", ".join(f"{k[9:]} {v}" for k, v in sorted(skipped.items())))


if __name__ == "__main__":
    main()
