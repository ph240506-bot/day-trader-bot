"""Step 2: replay the biggest gaps from scan.py on an exact copy of Ethereum (Foundry fork) and see what
they really paid, with real swaps, a real flash loan and real gas.

Each gap is replayed at the end of the block where it was seen, i.e. as if your transaction were the
very first one in the next block. Lasting gaps are replayed at their second block (the "one block late"
case); one-block gaps at their first block (the "won the race" case).

    python3 verify.py            (after scan.py; uses the same flashlab/.env)
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pools as P                                                             # noqa: E402
from scan import load_env                                                     # noqa: E402

LINE = re.compile(r"(RESULT|FAILED) (\d+) (\S+)(?: (\d+))?")
SCALES = (0.25, 0.5, 1.0, 1.5)
DEC = {a: d for a, d in P.TOKENS.values()}
SYM = {a: s for s, (a, d) in P.TOKENS.items()}


def forge_bin():
    for c in (os.environ.get("FORGE"), shutil.which("forge"), os.path.expanduser("~/.foundry/bin/forge")):
        if c and os.path.exists(c):
            return c
    sys.exit("Foundry isn't installed - run ./setup.sh first.")


def run_forge(forge, rpc_url, block, rt, use_aave, runner=subprocess.run):
    amounts = sorted({max(1, int(rt["amount"] * s)) for s in SCALES})
    env = dict(os.environ, REPLAY="true", MORPHO=P.LENDERS["MORPHO"], AAVE=P.LENDERS["AAVE"],
               LOAN=rt["loan"], MID=rt["mid"], POOL_BUY=rt["pool_buy"], KIND_BUY=str(rt["kind_buy"]),
               POOL_SELL=rt["pool_sell"], KIND_SELL=str(rt["kind_sell"]),
               AMOUNTS=",".join(map(str, amounts)), USE_AAVE="true" if use_aave else "false")
    cmd = [forge, "test", "--match-test", "test_replay", "--fork-url", rpc_url,
           "--fork-block-number", str(block), "-vv"]
    p = runner(cmd, cwd=os.path.join(HERE, "contracts"), env=env, capture_output=True, text=True, timeout=900)
    return parse(p.stdout + p.stderr)


def parse(text):
    out = []
    for m in LINE.finditer(text):
        kind, amt, a, b = m.groups()
        if kind == "RESULT":
            out.append(("ok", int(amt), int(a), int(b)))
        else:
            out.append(("fail", int(amt), a, None))
    return out


def judge(results, rt, eth_usd, base_fee, tip_gwei):
    """Best amount's net dollars after gas, or None if nothing ran."""
    oks = [r for r in results if r[0] == "ok"]
    if not oks:
        return None
    usd_y = eth_usd if SYM.get(rt["loan"]) == "WETH" else 1.0
    best = None
    for _, amt, prof, gas in oks:
        gross = prof / 10 ** DEC[rt["loan"]] * usd_y
        gas_total = gas + 21_000 + 3_000 if prof >= 0 else 0
        net = gross - gas_total * (base_fee + tip_gwei * 1e9) * 1e-18 * eth_usd
        if prof < 0:
            net = gross                                    # couldn't repay: never sent, but shows the shortfall
        if best is None or net > best["net"]:
            best = {"amount": amt, "gross": gross, "gas": gas_total, "net": net}
    return best


def pick(eps, n_late, n_first):
    late = sorted([e for e in eps if e["second_net"] is not None], key=lambda e: -e["second_net"])[:n_late]
    first = sorted([e for e in eps if e["len"] == 1], key=lambda e: -e["first_net"])[:n_first]
    jobs = [("late", e, e["start"] + 1, e["route_second"], e["eth_second"], e["fee_second"]) for e in late]
    jobs += [("race", e, e["start"], e["route_first"], e["eth_first"], e["fee_first"]) for e in first]
    return jobs


def main(runner=subprocess.run):
    global DEC, SYM
    load_env()
    from scan import rpc_url as _rpc_url
    chain = os.environ.get("CHAIN", "ethereum").strip().lower()
    P.use_chain(chain)
    DEC = {a: d for a, d in P.TOKENS.values()}
    SYM = {a: s for s, (a, d) in P.TOKENS.items()}
    out = os.environ.get("FLASH_OUT", os.path.join(HERE, "out"))
    out = out if chain == "ethereum" else os.path.join(out, chain)
    data = json.load(open(os.path.join(out, "opportunities.json")))
    rpc_url = os.environ.get("FORK_RPC_URL") or _rpc_url(chain)
    forge = forge_bin() if runner is subprocess.run else "forge"
    jobs = pick(data["episodes"], int(os.environ.get("VERIFY_LATE", "15")), int(os.environ.get("VERIFY_RACE", "10")))
    rows = []
    for i, (kind, e, block, rt, eth, fee) in enumerate(jobs, 1):
        print(f"  [{i}/{len(jobs)}] {e['pair']} block {block} ({kind}) ...", flush=True)
        res = run_forge(forge, rpc_url, block, rt, False, runner)
        lender = "Morpho"
        if not any(r[0] == "ok" for r in res):
            res = run_forge(forge, rpc_url, block, rt, True, runner)
            lender = "Aave"
        best = judge(res, rt, eth, fee, data["tip_gwei"])
        est = e["second_net"] if kind == "late" else e["first_net"]
        rows.append({"kind": kind, "pair": e["pair"], "block": block, "len": e["len"], "est": est,
                     "lender": lender, "best": best, "route": rt["names"],
                     "error": None if best else (res[0][2][:60] if res else "no output from forge")})
    text = render(rows)
    open(os.path.join(out, "verify_report.txt"), "w").write(text + "\n")
    json.dump(rows, open(os.path.join(out, "verify.json"), "w"), indent=1)
    print(text)


def render(rows):
    lines = ["FLASH-LOAN REPLAY ON A COPY OF ETHEREUM", "=" * 70,
             "Each gap re-run with the real contracts at that block: real swaps, real flash loan, real gas.", "",
             f"  {'case':<5}{'pair':<11}{'block':>10}{'lasted':>7}{'scan $':>9}{'REAL $':>9}  lender / note"]
    for r in rows:
        real = f"{r['best']['net']:,.0f}" if r["best"] else "-"
        note = r["lender"] if r["best"] else f"failed: {r['error']}"
        lines.append(f"  {r['kind']:<5}{r['pair']:<11}{r['block']:>10}{r['len']:>7}{r['est']:>9,.0f}{real:>9}  {note}")
    for kind, title in (("late", "ONE BLOCK LATE (gaps nobody took for a full block)"),
                        ("race", "WON THE RACE (gaps that vanished after one block)")):
        sel = [r for r in rows if r["kind"] == kind]
        if not sel:
            continue
        good = [r for r in sel if r["best"] and r["best"]["net"] > 0]
        lines += ["", f"{title}: {len(good)} of {len(sel)} were real after gas, "
                      f"worth ${sum(r['best']['net'] for r in good):,.0f} in total."]
    lines += ["",
              "How to read this: if the 'late' gaps are mostly fake or tiny, there's no room for a slow bot.",
              "The 'race' gaps may be real, but you only get them by beating professional bots to the very next",
              "block, which needs builder deals and data-centre speed - see README.md."]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
