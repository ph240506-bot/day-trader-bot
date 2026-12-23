"""Which pools to watch, how to find them on-chain and how to keep their state up to date from events."""

TOKENS = {   # symbol: (address, decimals)
    "WETH": ("0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2", 18),
    "USDC": ("0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", 6),
    "USDT": ("0xdac17f958d2ee523a2206206994597c13d831ec7", 6),
    "DAI": ("0x6b175474e89094c44da98b954eedeac495271d0f", 18),
    "WBTC": ("0x2260fac5e5542a773aa44fbcfedf7c193bc2c599", 8),
}
# (traded token X, quote/loan token Y): profit is measured in Y, which is what gets flash-borrowed.
PAIRS = [("WETH", "USDC"), ("WETH", "USDT"), ("WETH", "DAI"), ("WBTC", "WETH"), ("WBTC", "USDC"),
         ("USDT", "USDC"), ("DAI", "USDC")]

V2_FACTORIES = {"UniV2": "0x5c69bee701ef814a2b6a3edd4b1652cb9cc5aa6f",
                "Sushi": "0xc0aee478e3658e2610c5f7a4a2e1777ce9e4f2ac"}
V3_FACTORY = "0x1f98431c8ad98523631ae4a59f267346ea31f984"
V3_FEES = (100, 500, 3000, 10000)

LENDERS = {"MORPHO": "0xBBBBBbbBBb9cC5e90e3b3Af64bdAF62C37EEFFCb",     # Morpho Blue: free flash loans
           "AAVE": "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"}       # Aave V3 Pool: 0.05% fee

SYNC = "0x1c411e9a96e071241c2f21f7726b17ae89e3cab4c78be50e062b03a9fffbbad1"
SWAP3 = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
MINT3 = "0x7a53080ba414158be7ec69b987b5fb7d07dee101fe85488f0853ae16239d0bde"
BURN3 = "0x0c396cd989a39f4459b5fa1aed6a9a8dcdbc45908acfd67e028cd568da98982c"
SYNC_AERO = "0xcf2aa50876cdfbb541206f89af0ee78d44a2abf8d328e37fa4917f982149848a"   # Aerodrome: Sync(uint256,uint256)
TOPICS = [SYNC, SWAP3, MINT3, BURN3, SYNC_AERO]
AERO_FACTORY = None

# ------------------------------------------------------------------ networks
# Every address below was checked against official docs (Uniswap, Base, Aave, Aerodrome, Coinbase).
CHAINS = {
    "ethereum": {
        "tokens": dict(TOKENS), "pairs": list(PAIRS), "v2": dict(V2_FACTORIES), "v3": V3_FACTORY, "aero": None,
        "lenders": dict(LENDERS), "block_s": 12, "days": 30, "l1_fee_usd": 0.0, "price_pair": "WETH/USDC",
    },
    "base": {
        "tokens": {"WETH": ("0x4200000000000000000000000000000000000006", 18),
                   "USDC": ("0x833589fcd6edb6e08f4c7c32d4f71b54bda02913", 6),
                   "USDbC": ("0xd9aaec86b65d86f6a7b5b1b0c42ffa531710b6ca", 6),
                   "cbBTC": ("0xcbb7c0000ab88b473b1f5afd9ef808440eed33bf", 8)},
        "pairs": [("WETH", "USDC"), ("cbBTC", "USDC"), ("cbBTC", "WETH"), ("WETH", "USDbC"), ("USDbC", "USDC")],
        "v2": {"UniV2": "0x8909dc15e40173ff4699343b6eb8132c65e18ec6"},
        "v3": "0x33128a8fc17869897dce68ed026d694621f6fdfd",
        "aero": "0x420dd381b31aef6683db6b902084cb0ffece40da",
        "lenders": {"MORPHO": "0xBBBBBbbBBb9cC5e90e3b3Af64bdAF62C37EEFFCb",
                    "AAVE": "0xA238Dd80C259a72e81d7e4664a9801593F98d1c5"},
        "block_s": 2, "days": 3, "l1_fee_usd": 0.02, "price_pair": "WETH/USDC",
    },
}
CHAIN = "ethereum"


def use_chain(name):
    """Point the module at one network's tokens, pairs, exchanges and lenders."""
    global TOKENS, PAIRS, V2_FACTORIES, V3_FACTORY, AERO_FACTORY, LENDERS, CHAIN
    if name not in CHAINS:
        raise SystemExit(f"CHAIN must be one of {', '.join(CHAINS)}")
    c = CHAINS[name]
    TOKENS, PAIRS, V2_FACTORIES, V3_FACTORY = dict(c["tokens"]), list(c["pairs"]), dict(c["v2"]), c["v3"]
    AERO_FACTORY, LENDERS, CHAIN = c["aero"], dict(c["lenders"]), name
    return c

SEL = {"getPair": "0xe6a43905", "getPool": "0x1698ee82", "getReserves": "0x0902f1ac",
       "aeroGetPool": "0x79bc57d5", "aeroGetFee": "0xcc56b2c5",
       "slot0": "0x3850c7bd", "liquidity": "0x1a686502"}
ZERO = "0x" + "0" * 40


def word(x):
    if isinstance(x, str):
        return x.lower().replace("0x", "").rjust(64, "0")
    return format(x % (1 << 256), "064x")


def words(hexdata):
    h = hexdata[2:] if hexdata.startswith("0x") else hexdata
    return [h[i:i + 64] for i in range(0, len(h), 64)]


def signed(w, bits=256):
    v = int(w, 16)
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def addr_of(w):
    return "0x" + w[-40:]


class Pool:
    __slots__ = ("addr", "name", "kind", "fee", "t0", "t1", "r0", "r1", "sqrtp", "liq", "tick")

    def __init__(self, addr, name, kind, fee, t0, t1):
        self.addr, self.name, self.kind, self.fee, self.t0, self.t1 = addr.lower(), name, kind, fee, t0, t1
        self.r0 = self.r1 = self.sqrtp = self.liq = 0
        self.tick = 0

    def gamma(self):
        bps = {"v2": 30, "aero": self.fee}.get(self.kind, self.fee / 100)
        return 1 - bps / 10_000

    def reserves(self):
        """Virtual (reserve0, reserve1) in raw units."""
        if self.kind in ("v2", "aero"):
            return float(self.r0), float(self.r1)
        from amm import v3_virtual
        return v3_virtual(self.sqrtp, self.liq)

    def apply(self, topic0, topics, data):
        """Update from one event. Returns True if the tradable state changed."""
        w = words(data)
        if self.kind in ("v2", "aero"):
            if topic0 != (SYNC if self.kind == "v2" else SYNC_AERO):
                return False
            self.r0, self.r1 = int(w[0], 16), int(w[1], 16)
            return True
        if topic0 == SWAP3:
            self.sqrtp, self.liq, self.tick = int(w[2], 16), int(w[3], 16), signed(w[4])
            return True
        if topic0 in (MINT3, BURN3):
            lo, hi = signed(topics[2][2:]), signed(topics[3][2:])
            amount = int(w[1] if topic0 == MINT3 else w[0], 16)
            if lo <= self.tick < hi:                        # only in-range liquidity moves the price curve
                self.liq += amount if topic0 == MINT3 else -amount
                return True
        return False


def sort2(a, b):
    return (a, b) if a < b else (b, a)


def _lookup(rpc, to, data, block, what, log, tries=4, sleep=None):
    """Address returned by a factory lookup. An empty reply (a provider hiccup) is retried; if it stays
    empty, that pool is skipped with a note instead of crashing the whole scan."""
    import time
    sleep = sleep or time.sleep
    for k in range(tries):
        r = rpc.eth_call(to, data, block) or "0x"
        w = words(r)
        if w:
            return addr_of(w[0])
        sleep(1 + k)
    log(f"  (no answer for {what} - skipped)")
    return ZERO


def discover(rpc, block, log=print, sleep=None):
    """Find every V2/Sushi/V3 pool for PAIRS that exists at `block`."""
    found = []
    for x, y in PAIRS:
        ax, ay = TOKENS[x][0], TOKENS[y][0]
        t0, t1 = sort2(ax, ay)
        for name, fac in V2_FACTORIES.items():
            a = _lookup(rpc, fac, SEL["getPair"] + word(ax) + word(ay), block, f"{name} {x}/{y}", log, sleep=sleep)
            if a != ZERO:
                found.append(Pool(a, f"{name} {x}/{y}", "v2", 30, t0, t1))
        if AERO_FACTORY:                                    # Aerodrome volatile (constant-product) pools
            a = _lookup(rpc, AERO_FACTORY, SEL["aeroGetPool"] + word(ax) + word(ay) + word(0), block,
                        f"Aerodrome {x}/{y}", log, sleep=sleep)
            if a != ZERO:
                fee = int(words(rpc.eth_call(AERO_FACTORY, SEL["aeroGetFee"] + word(a) + word(0), block) or "0x" + word(30))[0], 16)
                found.append(Pool(a, f"Aero-{fee / 100:g}% {x}/{y}", "aero", fee or 30, t0, t1))
        for fee in V3_FEES:
            a = _lookup(rpc, V3_FACTORY, SEL["getPool"] + word(ax) + word(ay) + word(fee), block,
                        f"UniV3 {fee} {x}/{y}", log, sleep=sleep)
            if a != ZERO:
                found.append(Pool(a, f"UniV3-{fee / 10000:g}% {x}/{y}", "v3", fee, t0, t1))
    log(f"found {len(found)} pools")
    return found


def _call(rpc, to, data, block, need, tries=4):
    import time
    r = "0x"
    for k in range(tries):
        r = rpc.eth_call(to, data, block) or "0x"
        if len(r) >= need:
            return r
        time.sleep(1 + k)
    return r


def load_state(rpc, pools, block):
    """Read each pool's state at the end of `block` (needs archive access)."""
    keep = []
    for p in pools:
        if p.kind in ("v2", "aero"):
            r = _call(rpc, p.addr, SEL["getReserves"], block, 2 + 128)
            if len(r) < 2 + 128:
                continue
            w = words(r)
            p.r0, p.r1 = int(w[0], 16), int(w[1], 16)
        else:
            s = _call(rpc, p.addr, SEL["slot0"], block, 2 + 128)
            l = _call(rpc, p.addr, SEL["liquidity"], block, 2 + 64)
            if len(s) < 2 + 128 or len(l) < 2 + 64:
                continue
            w = words(s)
            p.sqrtp, p.tick, p.liq = int(w[0], 16), signed(w[1]), int(words(l)[0], 16)
        keep.append(p)
    return keep
