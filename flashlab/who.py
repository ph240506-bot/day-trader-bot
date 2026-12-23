"""Step 3: who took each gap, and what did they pay to get it?

For every gap scan.py found, looks at the block where it closed: the first transaction there that touched
one of that pair's pools. Records where it sat in the block (0 = very top), whether it traded two of the
pair's pools at once (an arbitrage bot) or just one (an ordinary trade that happened to close the gap),
who sent it, and what it paid the block builder: the priority fee plus any direct payment to the builder.

The builder payment as a share of the gap is "the price of winning". If bots routinely hand over ~90%,
that's what you'd have to beat, and only the remaining ~10% is left for you.

    python3 who.py            (after scan.py; uses the same flashlab/.env)
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pools as P                                                             # noqa: E402
from ethrpc import RPC, RPCError                                              # noqa: E402
from scan import load_env                                                     # noqa: E402


def builder_transfers(rpc, tx_hash, block, miner, state):
    """Wei sent straight to the builder by this transaction (not via gas). None if no way to see it."""
    if state.get("trace", True):
        try:
            t = rpc.call("debug_traceTransaction", [tx_hash, {"tracer": "callTracer"}])
            total = 0

            def walk(c):
                nonlocal total
                if c.get("to", "").lower() == miner and c.get("type") in ("CALL", None) and c.get("value"):
                    total += int(c["value"], 16)
                for sub in c.get("calls") or []:
                    walk(sub)
            for sub in t.get("calls") or []:          # the top-level call is the tx itself (gas, not tips)
                walk(sub)
            if t.get("to", "").lower() == miner and t.get("value"):
                total += int(t["value"], 16)
            return total
        except RPCError:
            state["trace"] = False                   # plan doesn't allow traces: use the transfers API
    if state.get("transfers", True):
        try:
            r = rpc.call("alchemy_getAssetTransfers", [{"fromBlock": hex(block), "toBlock": hex(block),
                                                        "toAddress": miner, "category": ["external", "internal"],
                                                        "excludeZeroValue": True}])
            wei = 0
            for t in r.get("transfers", []):
                if t.get("hash", "").lower() == tx_hash.lower():
                    raw = (t.get("rawContract") or {}).get("value")
                    wei += int(raw, 16) if raw else int(float(t.get("value") or 0) * 1e18)
            return wei
        except RPCError:
            state["transfers"] = False
    return None


def closer(rpc, ep, pair_pools, cache, state):
    """What closed one gap. None if the scan ended with it still open."""
    if ep.get("open_at_end"):
        return None
    blk_n = ep["start"] + ep["len"]
    logs = rpc.call("eth_getLogs", [{"fromBlock": hex(blk_n), "toBlock": hex(blk_n), "address": pair_pools,
                                     "topics": [P.TOPICS]}])
    out = {"block": blk_n, "pair": ep["pair"], "lasted": ep["len"], "gap_usd": ep["last_gross"]}
    if not logs:
        out["how"] = "no trade (gas price or another pool moved)"
        return out
    logs.sort(key=lambda l: (int(l["transactionIndex"], 16), int(l["logIndex"], 16)))
    h, pos = logs[0]["transactionHash"], int(logs[0]["transactionIndex"], 16)
    touched = {l["address"].lower() for l in logs if l["transactionHash"] == h}
    if blk_n not in cache:
        b = rpc.call("eth_getBlockByNumber", [hex(blk_n), False])
        cache[blk_n] = (int(b["baseFeePerGas"], 16), b["miner"].lower(), len(b["transactions"]))
    base, miner, n_tx = cache[blk_n]
    tx = rpc.call("eth_getTransactionByHash", [h])
    rc = rpc.call("eth_getTransactionReceipt", [h])
    gas, price = int(rc["gasUsed"], 16), int(rc["effectiveGasPrice"], 16)
    prio = max(0, price - base) * gas
    direct = builder_transfers(rpc, h, blk_n, miner, state)
    eth = ep["eth_last"]
    paid = (prio + (direct or 0)) / 1e18 * eth
    out.update(how="arb bot" if len(touched) >= 2 else "single trade", pos=pos, n_tx=n_tx, tx=h,
               sender=tx["from"].lower(), contract=(tx.get("to") or "").lower(), gas=gas,
               prio_usd=prio / 1e18 * eth, direct_usd=None if direct is None else direct / 1e18 * eth,
               paid_usd=paid, share=paid / ep["last_gross"] if ep["last_gross"] > 0 else None)
    return out


def summarize(rows, title):
    lines = [title]
    if not rows:
        return lines + ["  none"]
    arbs = [r for r in rows if r.get("how") == "arb bot"]
    lines.append(f"  {len(rows)} gaps. Closed by an arbitrage bot: {len(arbs)}  |  ordinary trade: "
                 f"{sum(r.get('how') == 'single trade' for r in rows)}  |  nobody traded: "
                 f"{sum(r.get('how', '').startswith('no trade') for r in rows)}")
    if arbs:
        shares = [r["share"] for r in arbs if r.get("share") is not None]
        pos = [r["pos"] for r in arbs]
        lines.append(f"  Arb bots' position in the block: median {statistics.median(pos):.0f} "
                     f"(0 = very top); at the top 3: {sum(p <= 2 for p in pos)} of {len(pos)}")
        if shares:
            lines.append(f"  Share of the gap they paid the builder: median {statistics.median(shares):.0%}, "
                         f"80%+ in {sum(s >= 0.8 for s in shares)} of {len(shares)}")
        lines.append(f"  Gap value ${sum(r['gap_usd'] for r in arbs):,.0f}, paid to builders "
                     f"${sum(r['paid_usd'] for r in arbs):,.0f}, left for the bot "
                     f"~${sum(r['gap_usd'] - r['paid_usd'] for r in arbs):,.0f} (before its gas)")
        bots = {}
        for r in arbs:
            bots[r["contract"]] = bots.get(r["contract"], 0) + 1
        top = sorted(bots.items(), key=lambda kv: -kv[1])[:3]
        lines.append(f"  Different bots: {len(bots)}. Busiest: " +
                     ", ".join(f"{a[:8]}..{a[-4:]} x{n}" for a, n in top))
    return lines


def render(rows, saw_direct):
    lasting = [r for r in rows if r["lasted"] >= 2]
    quick = [r for r in rows if r["lasted"] == 1]
    lines = ["WHO TOOK THE GAPS, AND WHAT THEY PAID", "=" * 70, ""]
    lines += summarize(lasting, "GAPS THAT LASTED A FULL BLOCK (the ones a slower bot could aim for):")
    lines.append("")
    lines += summarize(quick, "GAPS GONE AFTER ONE BLOCK (the pros' race):")
    lines += ["", "Lasting gaps, one by one:",
              f"  {'closed in':>10} {'pair':<10}{'gap $':>8}  {'how':<14}{'pos':>4}{'paid $':>9}{'share':>7}  bot"]
    for r in sorted(lasting, key=lambda r: -r["gap_usd"])[:25]:
        if r.get("how") in ("arb bot", "single trade"):
            sh = f"{r['share']:.0%}" if r.get("share") is not None else "-"
            lines.append(f"  {r['block']:>10} {r['pair']:<10}{r['gap_usd']:>8,.0f}  {r['how']:<14}{r['pos']:>4}"
                         f"{r['paid_usd']:>9,.0f}{sh:>7}  {r['contract'][:10]}..")
        else:
            lines.append(f"  {r['block']:>10} {r['pair']:<10}{r['gap_usd']:>8,.0f}  {r['how']}")
    if not saw_direct:
        lines += ["", "NOTE: your data plan didn't allow looking for direct payments to builders, so 'paid' only",
                  "counts priority fees. Real payments may be higher."]
    lines += ["", "How to read this: 'share' is the price of winning. If arb bots hand builders 80-95% of each gap,",
              "you'd have to bid more than that to win, so only the leftover few percent could ever be yours.",
              "If lasting gaps were mostly closed by ordinary trades, or bots paid little, there's real room."]
    return "\n".join(lines)


def main(rpc=None):
    load_env()
    from scan import rpc_url as _rpc_url
    chain = os.environ.get("CHAIN", "ethereum").strip().lower()
    P.use_chain(chain)
    out = os.environ.get("FLASH_OUT", os.path.join(HERE, "out"))
    out = out if chain == "ethereum" else os.path.join(out, chain)
    data = json.load(open(os.path.join(out, "opportunities.json")))
    rpc = rpc or RPC(_rpc_url(chain))
    pairs = data.get("pairs", {})
    cache, state, rows = {}, {}, []
    eps = data["episodes"]
    for i, ep in enumerate(eps, 1):
        if ep["pair"] not in pairs:
            continue
        try:
            r = closer(rpc, ep, pairs[ep["pair"]], cache, state)
        except RPCError as e:
            print(f"  gap at block {ep['start']}: {e}")
            continue
        if r:
            rows.append(r)
        if i % 20 == 0:
            print(f"  who took it: {i}/{len(eps)}", flush=True)
    saw = any(r.get("direct_usd") is not None for r in rows)
    text = render(rows, saw)
    open(os.path.join(out, "who_report.txt"), "w").write(text + "\n")
    json.dump(rows, open(os.path.join(out, "who.json"), "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
