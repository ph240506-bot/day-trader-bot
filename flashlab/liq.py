"""Liquidations: is there room for a slower bot?

When a borrower's collateral falls too far, anyone may repay part of their loan and take collateral at a
bonus (usually 5-10%). A flash loan can fund the repayment. The race starts when the price oracle updates:
that's the moment a loan becomes liquidatable. So for every Aave V3 liquidation this measures how many
blocks it came AFTER the last price update of its two assets:

  same transaction / same block   taken instantly (pro bots that back-run the oracle)
  1 block later                   still a race
  2+ blocks later                 sat there: a slower bot could have had it

and what it was worth: collateral bonus minus the liquidator's real gas cost.

    CHAIN=ethereum python3 liq.py      (or base / arbitrum; settings in flashlab/.env)
"""
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ethrpc import RPC, LogFetcher, RPCError                                 # noqa: E402
from pools import addr_of, word, words                                        # noqa: E402

LIQ = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"
ANSWER = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
SEL = {"provider": "0x0542975c", "oracle": "0xfca513a8", "reserves": "0xd1946dbc", "source": "0x92bf2be0",
       "aggregator": "0x245a7bfc", "price": "0xb3596f07", "decimals": "0x313ce567", "symbol": "0x95d89b41"}
# Aave V3 Pool per network (checked against Aave's docs / address book).
AAVE = {"ethereum": ("0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2", 12, 30),
        "arbitrum": ("0x794a61358d6845594f94dc1db02a252b5b4814ad", 0.25, 0.5),
        "base": ("0xa238dd80c259a72e81d7e4664a9801593f98d1c5", 2, 3)}       # (pool, block seconds, default days)
BUCKETS = [("same transaction as the price update", "tx"), ("same block", "block"), ("1 block later", "1"),
           ("2-10 blocks later", "2-10"), ("11+ blocks later", "11+"), ("no price update seen in the window", "none")]


def dyn_addresses(hexdata):
    """Decode an ABI-encoded address[] return value."""
    w = words(hexdata)
    if len(w) < 2:
        return []
    n = int(w[1], 16)
    return [addr_of(x) for x in w[2:2 + n]]


def discover(rpc, pool):
    """Assets, their price-feed aggregators (which emit AnswerUpdated), decimals, symbols, and the oracle."""
    provider = addr_of(words(rpc.eth_call(pool, SEL["provider"], "latest"))[0])
    oracle = addr_of(words(rpc.eth_call(provider, SEL["oracle"], "latest"))[0])
    assets = dyn_addresses(rpc.eth_call(pool, SEL["reserves"], "latest"))
    info = {}
    for a in assets:
        try:
            src = addr_of(words(rpc.eth_call(oracle, SEL["source"] + word(a), "latest"))[0])
        except (RPCError, IndexError):
            continue
        agg = None
        try:
            r = rpc.eth_call(src, SEL["aggregator"], "latest")
            agg = addr_of(words(r)[0]) if r and len(r) >= 66 else None
        except RPCError:
            agg = None                                  # an adapter (e.g. capped price); timing unknown for it
        try:
            dec = int(words(rpc.eth_call(a, SEL["decimals"], "latest"))[0], 16)
        except (RPCError, IndexError):
            dec = 18
        info[a] = {"agg": agg, "dec": dec}
    return oracle, info


def bucket(delay, same_tx):
    if delay is None:
        return "none"
    if same_tx:
        return "tx"
    if delay == 0:
        return "block"
    if delay == 1:
        return "1"
    return "2-10" if delay <= 10 else "11+"


def analyse(liqs, updates, info, prices, receipts, weth_usd):
    """liqs/updates: decoded logs sorted by (block, logIndex). Returns one row per liquidation."""
    by_agg = {}
    for u in updates:
        by_agg.setdefault(u["agg"], []).append(u)
    rows = []
    for L in liqs:
        last = None
        for asset in (L["coll"], L["debt"]):
            agg = info.get(asset, {}).get("agg")
            for u in reversed(by_agg.get(agg, [])):
                if (u["block"], u["li"]) < (L["block"], L["li"]):
                    if last is None or (u["block"], u["li"]) > (last["block"], last["li"]):
                        last = u
                    break
        delay = None if last is None else L["block"] - last["block"]
        same_tx = last is not None and last["tx"] == L["tx"]
        pc, pd = prices.get((L["block"], L["coll"])), prices.get((L["block"], L["debt"]))
        bonus = None
        if pc and pd:
            bonus = (L["coll_amt"] / 10 ** info[L["coll"]]["dec"] * pc - L["debt_amt"] / 10 ** info[L["debt"]]["dec"] * pd) / 1e8
        rc = receipts.get(L["tx"])
        gas_usd = rc["gas"] * rc["price"] / 1e18 * weth_usd.get(L["block"], 0) if rc else None
        rows.append({"block": L["block"], "tx": L["tx"], "liquidator": L["liquidator"], "delay": delay,
                     "bucket": bucket(delay, same_tx), "bonus_usd": bonus, "gas_usd": gas_usd,
                     "net_usd": (bonus - gas_usd) if bonus is not None and gas_usd is not None else None})
    return rows


def render(chain, rows, days, n_feeds):
    lines = [f"LIQUIDATIONS ON AAVE V3 ({chain}), last {days:g} days", "=" * 70,
             f"{len(rows)} liquidations; price feeds watched: {n_feeds}.", ""]
    if not rows:
        return "\n".join(lines + ["No liquidations in this window. Try more DAYS."])
    lines.append(f"  {'when it happened (after the price update)':<44}{'count':>6}{'net $':>10}{'median $':>10}")
    for title, key in BUCKETS:
        sel = [r for r in rows if r["bucket"] == key]
        nets = [r["net_usd"] for r in sel if r["net_usd"] is not None]
        lines.append(f"  {title:<44}{len(sel):>6}{sum(nets):>10,.0f}"
                     f"{(statistics.median(nets) if nets else 0):>10,.0f}")
    slow = [r for r in rows if r["bucket"] in ("2-10", "11+") and (r["net_usd"] or 0) > 0]
    libs = {}
    for r in rows:
        libs[r["liquidator"]] = libs.get(r["liquidator"], 0) + 1
    top = sorted(libs.items(), key=lambda kv: -kv[1])[:3]
    lines += ["", f"Profitable liquidations that sat 2+ blocks: {len(slow)}, worth ${sum(r['net_usd'] for r in slow):,.0f} "
                  f"after the liquidator's gas (~${sum(r['net_usd'] for r in slow) / days * 30:,.0f} per 30 days).",
              f"Different liquidators: {len(libs)}. Busiest: " +
              ", ".join(f"{a[:8]}..{a[-4:]} x{n} ({n / len(rows):.0%})" for a, n in top), "",
              "How to read this: if most of the money is in 'same block' / 'same transaction', it's a pro race.",
              "If real money sits in '2+ blocks later', there's room for a slower bot - the next step would be",
              "a live watcher that spots liquidatable loans and simulates the liquidation (still no money)."]
    return "\n".join(lines)


def main(rpc=None):
    from scan import load_env, rpc_url
    load_env()
    chain = os.environ.get("CHAIN", "ethereum").strip().lower()
    if chain not in AAVE:
        sys.exit(f"CHAIN must be one of {', '.join(AAVE)}")
    pool, block_s, default_days = AAVE[chain]
    days = float(os.environ.get("LIQ_DAYS", default_days))
    out = os.path.join(os.environ.get("FLASH_OUT", os.path.join(HERE, "out")), "liq")
    os.makedirs(out, exist_ok=True)
    rpc = rpc or RPC(rpc_url(chain), log=print)
    oracle, info = discover(rpc, pool)
    aggs = {v["agg"]: a for a, v in info.items() if v["agg"]}
    end = rpc.block_number() - 20
    start = end - int(days * 86400 / block_s) + 1
    print(f"{chain}: {len(info)} assets, {len(aggs)} price feeds; blocks {start:,}-{end:,} ({days:g} days)")
    liqs, ups = [], []

    def keep(frm, to, logs):
        for l in logs:
            b, li = int(l["blockNumber"], 16), int(l["logIndex"], 16)
            if l["topics"][0] == LIQ and l["address"].lower() == pool:
                w = words(l["data"])
                liqs.append({"block": b, "li": li, "tx": l["transactionHash"], "coll": addr_of(l["topics"][1]),
                             "debt": addr_of(l["topics"][2]), "debt_amt": int(w[0], 16), "coll_amt": int(w[1], 16),
                             "liquidator": addr_of(w[2])})
            elif l["topics"][0] == ANSWER:
                ups.append({"block": b, "li": li, "tx": l["transactionHash"], "agg": l["address"].lower()})
        print(f"  {(to - start + 1) / (end - start + 1):6.1%}  liquidations so far: {len(liqs)}", end="\r", flush=True)

    t0 = time.time()
    LogFetcher(rpc, start_chunk=2000).fetch([pool] + list(aggs), [LIQ, ANSWER], start, end, keep)
    print(f"\n  logs done in {(time.time() - t0) / 60:.0f} min")
    liqs.sort(key=lambda x: (x["block"], x["li"]))
    ups.sort(key=lambda x: (x["block"], x["li"]))
    weth = next((a for a in info if _symbol(rpc, a) == "WETH"), None)
    prices, receipts, weth_usd = {}, {}, {}
    for L in liqs:
        for a in (L["coll"], L["debt"]) + ((weth,) if weth else ()):
            if (L["block"], a) not in prices:
                try:
                    prices[(L["block"], a)] = int(words(rpc.eth_call(oracle, SEL["price"] + word(a), L["block"]))[0], 16)
                except (RPCError, IndexError):
                    pass
        if weth and (L["block"], weth) in prices:
            weth_usd[L["block"]] = prices[(L["block"], weth)] / 1e8
        if L["tx"] not in receipts:
            rc = rpc.call("eth_getTransactionReceipt", [L["tx"]])
            receipts[L["tx"]] = {"gas": int(rc["gasUsed"], 16), "price": int(rc.get("effectiveGasPrice", "0x0"), 16)}
    rows = analyse(liqs, ups, info, prices, receipts, weth_usd)
    text = render(chain, rows, days, len(aggs))
    open(os.path.join(out, f"liq_{chain}.txt"), "w").write(text + "\n")
    json.dump(rows, open(os.path.join(out, f"liq_{chain}.json"), "w"), indent=1)
    print(text)


def _symbol(rpc, a):
    try:
        w = words(rpc.eth_call(a, SEL["symbol"], "latest"))
        n = int(w[1], 16)
        return bytes.fromhex("".join(w[2:])[:2 * n]).decode(errors="ignore")
    except Exception:
        return ""


if __name__ == "__main__":
    main()
