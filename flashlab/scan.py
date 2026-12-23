"""Step 1: measure every two-pool price gap on Ethereum, block by block, and how long each one lasted.

Rebuilds every watched pool's state at the end of each block from its events, finds the most
profitable flash-loan arbitrage between any two pools of the same pair, takes off gas at the next
block's real base fee, and records "episodes": runs of consecutive blocks where a gap was worth at least
MIN_USD.

Why the length matters: the state at the end of block N is public. If a gap is gone by the end of N+1,
someone (usually a pro bot) closed it inside block N+1, so you'd have had to win that race. If it's still
there at the end of N+1, nobody wanted it, and a slow bot one block late could have had it.

    python3 scan.py            (settings in flashlab/.env; see .env.example)
"""
import json
import os
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from amm import two_pool                                                       # noqa: E402
from ethrpc import RPC, LogFetcher                                            # noqa: E402
import pools as P                                                             # noqa: E402

BLOCKS_PER_DAY = 7200
STABLES = {"USDC", "USDT", "DAI"}
GAS_BASE = 21_000 + 3_000 + 45_000          # transaction + calldata + flash loan and transfers
GAS_LEG = {"v2": 70_000, "v3": 120_000, "aero": 90_000}
KIND_ID = {"v2": 0, "v3": 1, "aero": 2}
L1_FEE_USD = 0.0           # L2s also charge for posting the transaction to Ethereum (set per network)


def load_env(path=os.path.join(HERE, ".env")):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def rpc_url(chain):
    """RPC_URL_BASE etc. if set; for Base, an Alchemy Ethereum URL is converted automatically."""
    url = os.environ.get(f"RPC_URL_{chain.upper()}", "").strip()
    main = os.environ.get("RPC_URL", "").strip()
    if not url and chain == "ethereum":
        url = main
    if not url and "eth-mainnet.g.alchemy.com" in main:
        sub = {"base": "base-mainnet", "arbitrum": "arb-mainnet"}.get(chain)
        url = main.replace("eth-mainnet", sub) if sub else ""
    return url


def settings():
    global L1_FEE_USD
    load_env()
    chain = os.environ.get("CHAIN", "ethereum").strip().lower()
    c = P.use_chain(chain)
    url = rpc_url(chain)
    if not url:
        sys.exit(f"Put your RPC_URL (or RPC_URL_{chain.upper()}) in flashlab/.env first (see README.md).")
    L1_FEE_USD = float(os.environ.get("L1_FEE_USD", c["l1_fee_usd"]))
    default_tip = "0.1" if chain == "ethereum" else "0.001"
    out = os.environ.get("FLASH_OUT", os.path.join(HERE, "out"))
    return {"url": url, "chain": chain,
            "days": float(os.environ.get("DAYS", c["days"])),
            "min_usd": float(os.environ.get("MIN_USD", "5")),
            "tip_gwei": float(os.environ.get("TIP_GWEI", default_tip)),
            "start": int(os.environ["START_BLOCK"]) if os.environ.get("START_BLOCK") else None,
            "end": int(os.environ["END_BLOCK"]) if os.environ.get("END_BLOCK") else None,
            "chunk": int(os.environ.get("LOG_CHUNK", "2000")),
            "out": out if chain == "ethereum" else os.path.join(out, chain)}


# ------------------------------------------------------------------ data
def get_basefees(rpc, start, end, path, log):
    """{block: base fee} for start..end+1 (a transaction seen after block b lands in b+1)."""
    have = {}
    if os.path.exists(path):
        have = {int(k): v for k, v in json.load(open(path)).items()}
    top = end + 1
    while top >= start:
        lo = max(start, top - 1023)
        if all(b in have for b in range(lo, top + 1)):
            top = lo - 1
            continue
        got = rpc.fee_history(top, top - lo + 1)
        have.update({b: f for b, f in got.items() if start <= b <= end + 1})
        top = (min(got) - 1) if got else lo - 1
    json.dump({str(k): v for k, v in have.items()}, open(path, "w"))
    return have


def fetch_logs(rpc, pools, start, end, out, chunk, log):
    """Logs go to a JSONL file; a .done marker with the last finished block lets a rerun resume."""
    import hashlib
    tag = hashlib.sha1(",".join(sorted(p.addr for p in pools)).encode()).hexdigest()[:8]
    path = os.path.join(out, f"logs_{start}_{end}_{tag}.jsonl")
    done_path = path + ".done"
    done = int(open(done_path).read()) if os.path.exists(done_path) else start - 1
    if done >= end:
        return path
    if done < start:
        open(path, "w").close()
    fetcher = LogFetcher(rpc, start_chunk=chunk)
    addrs = [p.addr for p in pools]
    t0, total = time.time(), end - start + 1

    def keep(frm, to, logs):
        rows = sorted(((int(l["blockNumber"], 16), int(l["logIndex"], 16), l["address"].lower(),
                        l["topics"], l["data"]) for l in logs), key=lambda r: (r[0], r[1]))
        with open(path, "a") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        with open(done_path, "w") as f:
            f.write(str(to))
        pct = (to - start + 1) / total
        if pct > 0:
            left = (time.time() - t0) / max(1e-9, (to - done) / total) * (1 - pct)
            log(f"  logs {pct:6.1%}  block {to}  ~{left / 60:.0f} min left  ({fetcher.chunk} blocks/query)", end="\r")

    fetcher.fetch(addrs, P.TOPICS, done + 1, end, keep)
    log("")
    return path


def read_blocks(path):
    """Yields (block, [rows]) in order."""
    cur, rows = None, []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r[0] != cur:
                if rows:
                    yield cur, rows
                cur, rows = r[0], []
            rows.append(r)
    if rows:
        yield cur, rows


# ------------------------------------------------------------------ gap finding
class PairBook:
    """The pools of one pair, and the best gap found per gas class (number of V3 legs)."""

    def __init__(self, x, y, pools):
        self.x, self.y = x, y
        self.ax = P.TOKENS[x][0]
        self.dx, self.dy = 10 ** P.TOKENS[x][1], 10 ** P.TOKENS[y][1]
        self.pools = pools
        self.best = {}

    def recompute(self):
        res = []
        for p in self.pools:
            r0, r1 = p.reserves()
            rx, ry = (r0, r1) if p.t0 == self.ax else (r1, r0)
            res.append((p, rx, ry, p.gamma()))
        best = {}
        for a, xa, ya, ga in res:
            for b, xb, yb, gb in res:
                if a is b or min(xa, ya, xb, yb) <= 0:
                    continue
                if (yb / xb) * gb * ga <= ya / xa:                 # quick check: no gap after fees
                    continue
                dy, prof = two_pool(ya, xa, ga, xb, yb, gb)
                if prof <= 0:
                    continue
                cls = (a.kind == "v3") + (b.kind == "v3")
                if prof > best.get(cls, (0,))[0]:
                    best[cls] = (prof / self.dy, int(dy), a, b)
        self.best = best

    def net(self, usd_y, gas_usd_per_unit):
        top = None
        for cls, (prof_y, dy, a, b) in self.best.items():
            gas = GAS_BASE + GAS_LEG[a.kind] + GAS_LEG[b.kind]
            net = prof_y * usd_y - gas * gas_usd_per_unit - L1_FEE_USD
            if top is None or net > top[0]:
                top = (net, prof_y * usd_y, dy, a, b, gas)
        return top


def route(book, dy, a, b):
    return {"loan": P.TOKENS[book.y][0], "mid": book.ax, "pool_buy": a.addr, "kind_buy": KIND_ID[a.kind],
            "pool_sell": b.addr, "kind_sell": KIND_ID[b.kind], "amount": dy, "names": [a.name, b.name]}


def eth_usd(price_pool):
    """Dollar price of WETH from a WETH/USDC pool, whichever token sorts first on that network."""
    r0, r1 = price_pool.reserves()
    if r0 <= 0 or r1 <= 0:
        return None
    weth, usdc = P.TOKENS["WETH"][0], P.TOKENS["USDC"][0]
    if price_pool.t0 == usdc and price_pool.t1 == weth:
        return (r0 / 1e6) / (r1 / 1e18)
    return (r1 / 1e6) / (r0 / 1e18)


def replay(pools, logs_path, start, end, basefees, min_usd, tip_gwei, log=print):
    by_addr = {p.addr: p for p in pools}
    books = []
    for x, y in P.PAIRS:
        ps = [p for p in pools if p.name.endswith(f" {x}/{y}")]
        if len(ps) >= 2:
            books.append(PairBook(x, y, ps))
    pair_of = {}
    for bk in books:
        for p in bk.pools:
            pair_of[p.addr] = bk
    eth_pools = sorted([p for p in pools if p.name.endswith(" WETH/USDC")],
                       key=lambda p: (p.kind != "v3", p.fee != 500))
    if not eth_pools:
        raise SystemExit("no WETH/USDC pool found - can't price ETH")
    price_pool = eth_pools[0]
    for bk in books:
        bk.recompute()

    episodes, open_eps, last_eth = [], {}, None
    gen = read_blocks(logs_path)
    nxt = next(gen, None)
    t0, n = time.time(), end - start + 1
    for b in range(start, end + 1):
        changed = set()
        if nxt and nxt[0] == b:
            for _, _, addr, topics, data in nxt[1]:
                p = by_addr.get(addr)
                if p and p.apply(topics[0], topics, data) and addr in pair_of:
                    changed.add(pair_of[addr])
            nxt = next(gen, None)
        for bk in changed:
            bk.recompute()
        e = eth_usd(price_pool) or last_eth
        last_eth = e
        fee = basefees.get(b + 1)
        if not e or fee is None:
            continue
        gas_usd = (fee + tip_gwei * 1e9) * 1e-18 * e
        for bk in books:
            top = bk.net(e if bk.y == "WETH" else 1.0, gas_usd)              # quote tokens are WETH or dollars
            key = f"{bk.x}/{bk.y}"
            ep = open_eps.get(key)
            if top and top[0] >= min_usd:
                net, gross, dy, pa, pb, gas = top
                if ep is None:
                    open_eps[key] = {"pair": key, "start": b, "len": 1, "first_net": net, "first_gross": gross,
                                     "second_net": None, "peak": net, "route_first": route(bk, dy, pa, pb),
                                     "route_second": None, "eth_first": e, "fee_first": fee, "gas_est": gas,
                                     "eth_second": None, "fee_second": None, "last_gross": gross,
                                     "eth_last": e}
                else:
                    ep["len"] += 1
                    ep["peak"] = max(ep["peak"], net)
                    ep["last_gross"], ep["eth_last"] = gross, e
                    if ep["len"] == 2:
                        ep.update(second_net=net, route_second=route(bk, dy, pa, pb), eth_second=e, fee_second=fee)
            elif ep is not None:
                episodes.append(open_eps.pop(key))
        if (b - start) % 5000 == 0:
            log(f"  replay {(b - start + 1) / n:6.1%}", end="\r")
    for ep in open_eps.values():
        ep["open_at_end"] = True
        episodes.append(ep)
    log("")
    return episodes, books


# ------------------------------------------------------------------ report
BUCKETS = [("gone after 1 block", 1, 1), ("lasted 2 blocks", 2, 2), ("3-5 blocks", 3, 5),
           ("6-20 blocks", 6, 20), ("21+ blocks (suspicious)", 21, 10 ** 9)]


def report(eps, books, start, end, cfg):
    days = (end - start + 1) / cfg.get("per_day", BLOCKS_PER_DAY)
    lines = [f"FLASH-LOAN ARBITRAGE SCAN ({P.CHAIN})", "=" * 70,
             f"Blocks {start:,} to {end:,} (~{days:.1f} days).  Generated {datetime.now():%Y-%m-%d %H:%M}.",
             f"Gaps counted if worth at least ${cfg['min_usd']:.0f} after gas (base fee + {cfg['tip_gwei']} gwei tip).",
             "Pools: " + ", ".join(f"{b.x}/{b.y} x{len(b.pools)}" for b in books), ""]
    first_all = sum(e["first_net"] for e in eps)
    late = [e for e in eps if e["len"] >= 2 and e["second_net"] is not None]
    late_sum = sum(e["second_net"] for e in late)
    lines += [f"Gaps found: {len(eps):,}", ""]
    lines.append(f"  {'how long it lasted':<26}{'gaps':>8}{'$ if first every time':>24}")
    for name, lo, hi in BUCKETS:
        sel = [e for e in eps if lo <= e["len"] <= hi]
        lines.append(f"  {name:<26}{len(sel):>8,}{sum(e['first_net'] for e in sel):>24,.0f}")
    lines += ["",
              f"IF YOU WON EVERY RACE (first in the very next block, every time): ${first_all:,.0f}"
              f"  (~${first_all / days * 365:,.0f}/yr)",
              f"IF YOU WERE ONE BLOCK LATE (only gaps nobody took for a whole block): ${late_sum:,.0f}"
              f"  from {len(late):,} gaps  (~${late_sum / days * 365:,.0f}/yr)", ""]
    real_late = [e for e in late if e["len"] <= 20]
    lines.append(f"  ...of which from gaps lasting 2-20 blocks: ${sum(e['second_net'] for e in real_late):,.0f}."
                 "  Gaps that last 21+ blocks are usually an illusion (a")
    lines.append("  tiny pool, or a price range my quick maths can't see). verify.py checks the biggest ones exactly.")
    lines += ["", "By pair:", f"  {'pair':<12}{'gaps':>7}{'1-block':>9}{'lasting':>9}{'$ first':>11}{'$ late':>10}"]
    for bk in books:
        k = f"{bk.x}/{bk.y}"
        sel = [e for e in eps if e["pair"] == k]
        lt = [e for e in sel if e["second_net"] is not None]
        lines.append(f"  {k:<12}{len(sel):>7,}{sum(e['len'] == 1 for e in sel):>9,}{len(lt):>9,}"
                     f"{sum(e['first_net'] for e in sel):>11,.0f}{sum(e['second_net'] for e in lt):>10,.0f}")
    lines += ["", "Biggest gaps that lasted at least one full block:",
              f"  {'block':>10} {'pair':<10}{'blocks':>7}{'$ late':>9}  route"]
    for e in sorted(late, key=lambda e: -e["second_net"])[:15]:
        r = e["route_second"]
        lines.append(f"  {e['start']:>10} {e['pair']:<10}{e['len']:>7}{e['second_net']:>9,.0f}  "
                     f"buy {r['names'][0].split()[0]} -> sell {r['names'][1].split()[0]}")
    lines += ["", "Next: python3 verify.py  (replays the biggest gaps on an exact copy of Ethereum)"]
    return "\n".join(lines)


def main():
    cfg = settings()
    os.makedirs(cfg["out"], exist_ok=True)
    log = lambda s, end="\n": print(s, end=end, flush=True)                 # noqa: E731
    rpc = RPC(cfg["url"], log=log)
    end = cfg["end"] or rpc.block_number() - 64
    start = cfg["start"] or end - int(cfg["days"] * BLOCKS_PER_DAY) + 1
    per_day = 86400 // P.CHAINS[cfg["chain"]]["block_s"]
    if not cfg["start"]:
        start = end - int(cfg["days"] * per_day) + 1
    log(f"Scanning {cfg['chain']} blocks {start:,}-{end:,} ({(end - start + 1) / per_day:.1f} days)")
    pools = P.discover(rpc, start - 1, log)
    pools = P.load_state(rpc, pools, start - 1)
    log(f"loaded state for {len(pools)} pools at block {start - 1}")
    basefees = get_basefees(rpc, start, end, os.path.join(cfg["out"], "basefees.json"), log)
    log(f"base fees for {len(basefees):,} blocks")
    path = fetch_logs(rpc, pools, start, end, cfg["out"], cfg["chunk"], log)
    eps, books = replay(pools, path, start, end, basefees, cfg["min_usd"], cfg["tip_gwei"], log)
    pairs = {f"{b.x}/{b.y}": [p.addr for p in b.pools] for b in books}
    json.dump({"start": start, "end": end, "tip_gwei": cfg["tip_gwei"], "episodes": eps, "pairs": pairs},
              open(os.path.join(cfg["out"], "opportunities.json"), "w"))
    text = report(eps, books, start, end, {**cfg, "per_day": per_day})
    open(os.path.join(cfg["out"], "flash_report.txt"), "w").write(text + "\n")
    print(text)
    log(f"\n({rpc.calls:,} RPC calls)")


if __name__ == "__main__":
    main()
