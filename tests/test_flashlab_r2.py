"""flashlab round 2: networks, Aerodrome pools, WETH pricing on Base, and the liquidation-timing study."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "flashlab"))
import liq                                                                      # noqa: E402
import pools as P                                                               # noqa: E402
import scan                                                                     # noqa: E402

w = P.word


@pytest.fixture(autouse=True)
def back_to_ethereum():
    yield
    P.use_chain("ethereum")


def test_use_chain_and_rpc_urls(monkeypatch):
    c = P.use_chain("base")
    assert P.TOKENS["WETH"][0] == "0x4200000000000000000000000000000000000006" and P.AERO_FACTORY and c["block_s"] == 2
    P.use_chain("ethereum")
    assert P.TOKENS["WETH"][0].startswith("0xc02aaa") and P.AERO_FACTORY is None
    monkeypatch.setenv("RPC_URL", "https://eth-mainnet.g.alchemy.com/v2/KEY")
    monkeypatch.delenv("RPC_URL_BASE", raising=False)
    assert scan.rpc_url("base") == "https://base-mainnet.g.alchemy.com/v2/KEY"
    assert scan.rpc_url("arbitrum") == "https://arb-mainnet.g.alchemy.com/v2/KEY"
    monkeypatch.setenv("RPC_URL_BASE", "https://other/base")
    assert scan.rpc_url("base") == "https://other/base"


def test_aerodrome_pool_events_and_fee():
    p = P.Pool("0xaa", "Aero-0.3% WETH/USDC", "aero", 30, "0x42", "0x83")
    assert p.gamma() == pytest.approx(0.997)
    assert not p.apply(P.SYNC, [P.SYNC], "0x" + w(1) + w(2))                    # Uniswap's Sync isn't Aerodrome's
    assert p.apply(P.SYNC_AERO, [P.SYNC_AERO], "0x" + w(10) + w(20)) and (p.r0, p.r1) == (10, 20)


def test_discover_finds_aerodrome_pools():
    P.use_chain("base")

    class R:
        def eth_call(self, to, data, block):
            if to == P.AERO_FACTORY and data.startswith(P.SEL["aeroGetPool"]):
                return "0x" + w("0x" + "ae" * 20)
            if to == P.AERO_FACTORY and data.startswith(P.SEL["aeroGetFee"]):
                return "0x" + w(5)
            return "0x" + w(0)
    found = P.discover(R(), 1, log=lambda s: None, sleep=lambda s: None)
    assert len(found) == len(P.PAIRS) and all(f.kind == "aero" and f.fee == 5 for f in found)
    assert found[0].name.startswith("Aero-0.05%")


def test_weth_price_whichever_token_sorts_first():
    P.use_chain("base")                                                         # WETH 0x42.. < USDC 0x83..
    p = P.Pool("0x1", "UniV2 WETH/USDC", "v2", 30, P.TOKENS["WETH"][0], P.TOKENS["USDC"][0])
    p.r0, p.r1 = 10 * 10**18, 30_000 * 10**6
    assert scan.eth_usd(p) == pytest.approx(3000)
    P.use_chain("ethereum")
    q = P.Pool("0x2", "UniV2 WETH/USDC", "v2", 30, P.TOKENS["USDC"][0], P.TOKENS["WETH"][0])
    q.r0, q.r1 = 30_000 * 10**6, 10 * 10**18
    assert scan.eth_usd(q) == pytest.approx(3000)


# ------------------------------------------------------------------ liquidations
def test_dyn_addresses_and_buckets():
    data = "0x" + w(32) + w(2) + w("0x" + "11" * 20) + w("0x" + "22" * 20)
    assert liq.dyn_addresses(data) == ["0x" + "11" * 20, "0x" + "22" * 20]
    assert liq.bucket(None, False) == "none" and liq.bucket(0, True) == "tx" and liq.bucket(0, False) == "block"
    assert liq.bucket(1, False) == "1" and liq.bucket(7, False) == "2-10" and liq.bucket(50, False) == "11+"


def test_analyse_timing_and_value():
    info = {"C": {"agg": "aggC", "dec": 18}, "D": {"agg": "aggD", "dec": 6}}
    liqs = [{"block": 100, "li": 5, "tx": "t1", "coll": "C", "debt": "D", "coll_amt": 10**18, "debt_amt": 1900 * 10**6,
             "liquidator": "bot1"},
            {"block": 200, "li": 1, "tx": "t2", "coll": "C", "debt": "D", "coll_amt": 10**18, "debt_amt": 1900 * 10**6,
             "liquidator": "me"}]
    ups = [{"block": 100, "li": 2, "tx": "t0", "agg": "aggC"},                   # same block, earlier log
           {"block": 196, "li": 9, "tx": "tx", "agg": "aggD"}]                   # 4 blocks before the second
    prices = {(b, a): p for b in (100, 200) for a, p in (("C", 2000 * 10**8), ("D", 1 * 10**8))}
    receipts = {"t1": {"gas": 300_000, "price": 10 * 10**9}, "t2": {"gas": 300_000, "price": 10 * 10**9}}
    rows = liq.analyse(liqs, ups, info, prices, receipts, {100: 2000.0, 200: 2000.0})
    assert [r["bucket"] for r in rows] == ["block", "2-10"] and rows[1]["delay"] == 4
    assert rows[0]["bonus_usd"] == pytest.approx(100.0)                        # $2000 collateral for $1900 debt
    assert rows[0]["net_usd"] == pytest.approx(100 - 300_000 * 10e9 / 1e18 * 2000)
    text = liq.render("ethereum", rows, 30, 2)
    assert "sat 2+ blocks: 1" in text and "Different liquidators: 2" in text


class FakeChain:
    """Aave pool with two assets, one price feed each, one liquidation 3 blocks after a price update."""
    pool, prov, orac = liq.AAVE["ethereum"][0], "0x" + "a1" * 20, "0x" + "a2" * 20
    C, D, aggC, aggD = "0x" + "c0" * 20, "0x" + "d0" * 20, "0x" + "e1" * 20, "0x" + "e2" * 20

    def block_number(self):
        return 10_000

    def eth_call(self, to, data, block):
        s = liq.SEL
        if to == self.pool and data == s["provider"]:
            return "0x" + w(self.prov)
        if to == self.prov and data == s["oracle"]:
            return "0x" + w(self.orac)
        if to == self.pool and data == s["reserves"]:
            return "0x" + w(32) + w(2) + w(self.C) + w(self.D)
        if to == self.orac and data.startswith(s["source"]):
            return "0x" + w("0x" + ("f1" if self.C[2:] in data else "f2") * 20)
        if data == s["aggregator"]:
            return "0x" + w(self.aggC if to == "0x" + "f1" * 20 else self.aggD)
        if data == s["decimals"]:
            return "0x" + w(18 if to == self.C else 6)
        if data == s["symbol"]:
            sym = b"WETH" if to == self.C else b"USDC"
            return "0x" + w(32) + w(len(sym)) + sym.hex().ljust(64, "0")
        if to == self.orac and data.startswith(s["price"]):
            return "0x" + w((2000 if self.C[2:] in data else 1) * 10**8)
        raise AssertionError((to, data))

    def call(self, method, params):
        if method == "eth_getLogs":
            q = params[0]
            a, b = int(q["fromBlock"], 16), int(q["toBlock"], 16)
            logs = []
            if a <= 5000 <= b:
                logs.append({"blockNumber": hex(5000), "logIndex": hex(1), "transactionHash": "0xup",
                             "address": self.aggC, "topics": [liq.ANSWER, "0x0", "0x0"], "data": "0x" + w(0)})
            if a <= 5003 <= b:
                logs.append({"blockNumber": hex(5003), "logIndex": hex(4), "transactionHash": "0xliq",
                             "address": self.pool, "topics": [liq.LIQ, "0x" + w(self.C), "0x" + w(self.D), "0x" + w(1)],
                             "data": "0x" + w(1900 * 10**6) + w(10**18) + w("0x" + "b0" * 20) + w(0)})
            return logs
        if method == "eth_getTransactionReceipt":
            return {"gasUsed": hex(400_000), "effectiveGasPrice": hex(5 * 10**9)}
        raise AssertionError(method)


def test_liq_main_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASH_OUT", str(tmp_path))
    monkeypatch.setenv("CHAIN", "ethereum")
    monkeypatch.setenv("LIQ_DAYS", "1")
    liq.main(rpc=FakeChain())
    rows = json.load(open(tmp_path / "liq" / "liq_ethereum.json"))
    assert len(rows) == 1 and rows[0]["delay"] == 3 and rows[0]["bucket"] == "2-10"
    assert rows[0]["bonus_usd"] == pytest.approx(100) and rows[0]["net_usd"] == pytest.approx(100 - 4)
    assert "LIQUIDATIONS ON AAVE V3 (ethereum)" in (tmp_path / "liq" / "liq_ethereum.txt").read_text()


# ------------------------------------------------------------------ liquidation re-check
def test_liq_check_finds_real_wait(tmp_path, monkeypatch):
    import json as _json
    import liq_check as LC
    pool = liq.AAVE["ethereum"][0]
    user = "0x" + "be" * 20
    w = lambda v: format(v, "064x")                                                    # noqa: E731

    class Chain:
        def __init__(self, start):     # loan ends blocks >= start below health 1
            self.start = start

        def eth_call(self, to, data, block):
            hf = 0.97e18 if block >= self.start else 1.05e18
            return "0x" + w(0) * 5 + w(int(hf))

        def call(self, method, params):
            return {"logs": [{"address": pool, "topics": [liq.LIQ, "0x" + w(1), "0x" + w(2), "0x" + w(int(user, 16))]}]}

    assert LC.real_wait(Chain(995), pool, user, 1000) == (5, False)
    assert LC.real_wait(Chain(1000), pool, user, 1000) == (0, False)
    assert LC.real_wait(Chain(100), pool, user, 1000) == (300, True)
    out = tmp_path / "liq"
    out.mkdir()
    rows = [{"block": 1000, "tx": "0xaaa", "liquidator": "0xbot", "bucket": "2-10", "net_usd": 5000.0},
            {"block": 1000, "tx": "0xbbb", "liquidator": "0xbot", "bucket": "block", "net_usd": 9000.0}]
    (out / "liq_ethereum.json").write_text(_json.dumps(rows))
    monkeypatch.setenv("FLASH_OUT", str(tmp_path))
    monkeypatch.setenv("CHAIN", "ethereum")
    LC.main(rpc=Chain(1000))
    text = (out / "liq_check_ethereum.txt").read_text()
    assert "Truly sat 2+ blocks: 0 of 1" in text and "0 (race)" in text
