"""Second look at the liquidations that seemed to 'sit there'.

liq.py measures delay from the last Chainlink price update it could find. But it only found feeds for some
assets (10 of 69 on Ethereum), and loans also become liquidatable through interest building up or
exchange-rate oracles (wstETH, weETH...) that don't emit those updates. So a "2+ blocks later" liquidation may
really have been taken the very first block it was possible.

This asks Aave directly: for the most valuable slow-looking liquidations, what was the borrower's health factor
in each block before the liquidation? The first block it went below 1 is when the race really started.

    CHAIN=ethereum python3 liq_check.py        (needs out/liq/liq_<chain>.json from liq.py)
Reads only; sends nothing.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ethrpc import RPC, RPCError                                             # noqa: E402
from liq import AAVE, LIQ                                                    # noqa: E402
from pools import addr_of, word, words                                        # noqa: E402

UAD = "0xbf92857c"          # getUserAccountData(address) -> (..., healthFactor)
TOP = int(os.environ.get("LIQ_CHECK_TOP", "60"))
BACK = int(os.environ.get("LIQ_CHECK_BACK", "300"))


def health(rpc, pool, user, block):
    w = words(rpc.eth_call(pool, UAD + word(user), block))
    return int(w[5], 16) / 1e18


def borrower(rpc, pool, tx):
    rc = rpc.call("eth_getTransactionReceipt", [tx])
    for l in rc.get("logs", []):
        if l["topics"] and l["topics"][0] == LIQ and l["address"].lower() == pool and len(l["topics"]) > 3:
            return addr_of(l["topics"][3])
    return None


def real_wait(rpc, pool, user, liq_block, back=BACK):
    """Blocks between the loan first ending a block below health 1 and its liquidation.
    0 = it became liquidatable inside the liquidation's own block (a race). Returns (wait, capped)."""
    hi = liq_block - 1
    if health(rpc, pool, user, hi) >= 1:
        return 0, False
    lo = liq_block - back
    if health(rpc, pool, user, lo) < 1:
        return back, True
    while hi - lo > 1:                      # lo: healthy, hi: liquidatable
        mid = (lo + hi) // 2
        if health(rpc, pool, user, mid) < 1:
            hi = mid
        else:
            lo = mid
    return liq_block - hi, False


def bucket(w, capped):
    return f"{BACK}+" if capped else "0 (race)" if w == 0 else "1" if w == 1 else "2-10" if w <= 10 else "11+"


def main(rpc=None):
    from scan import load_env, rpc_url
    load_env()
    chain = os.environ.get("CHAIN", "ethereum").strip().lower()
    pool, block_s, _ = AAVE[chain]
    out = os.path.join(os.environ.get("FLASH_OUT", os.path.join(HERE, "out")), "liq")
    rows = json.load(open(os.path.join(out, f"liq_{chain}.json")))
    rpc = rpc or RPC(rpc_url(chain), log=print)
    cand = [r for r in rows if r["bucket"] in ("2-10", "11+", "none") and (r.get("net_usd") or 0) > 0]
    cand.sort(key=lambda r: -r["net_usd"])
    cand = cand[:TOP]
    print(f"Checking the {len(cand)} most valuable slow-looking liquidations on {chain} ...")
    done = []
    for i, r in enumerate(cand, 1):
        try:
            user = borrower(rpc, pool, r["tx"])
            if not user:
                continue
            w, capped = real_wait(rpc, pool, user, r["block"])
        except (RPCError, IndexError, KeyError) as e:
            print(f"  skip {r['tx'][:10]}: {str(e)[:80]}")
            continue
        done.append({**r, "user": user, "wait": w, "capped": capped, "real": bucket(w, capped)})
        print(f"  {i}/{len(cand)}", end="\r", flush=True)
    lines = [f"LIQUIDATION RE-CHECK ({chain}): the {len(done)} most valuable 'slow' ones, timed from when the loan",
             "really became liquidatable (Aave's own health factor), not from the last price update.", ""]
    order = ["0 (race)", "1", "2-10", "11+", f"{BACK}+"]
    lines.append(f"  {'real wait (blocks)':<22}{'count':>6}{'net $':>14}")
    for b in order:
        sel = [d for d in done if d["real"] == b]
        lines.append(f"  {b:<22}{len(sel):>6}{sum(d['net_usd'] for d in sel):>14,.0f}")
    slow = [d for d in done if d["real"] not in ("0 (race)", "1")]
    lines += ["", f"Truly sat 2+ blocks: {len(slow)} of {len(done)}, worth ${sum(d['net_usd'] for d in slow):,.0f} "
                  f"(1 block = {block_s:g}s).", "", "  Biggest ones:"]
    for d in sorted(done, key=lambda d: -d["net_usd"])[:15]:
        lines.append(f"    ${d['net_usd']:>11,.0f}  wait {d['real']:<9} block {d['block']}  liquidator {d['liquidator'][:10]}  "
                     f"tx {d['tx'][:14]}")
    lines += ["", "Still not counted: payments to block builders made outside gas (common for fast liquidators),",
              "the cost of selling the seized collateral, and flash-loan fees. 'Net $' is an upper bound.",
              "If most money is in '0 (race)', the earlier 'sat 2+ blocks' figure was a measurement artefact."]
    text = "\n".join(lines)
    open(os.path.join(out, f"liq_check_{chain}.txt"), "w").write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
