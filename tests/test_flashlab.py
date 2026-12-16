"""flashlab: pool maths, event decoding, self-sizing log queries, gap episodes, replay plumbing."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "flashlab"))
import amm                                                                     # noqa: E402
import ethrpc                                                                  # noqa: E402
import pools as P                                                              # noqa: E402
import scan                                                                    # noqa: E402
import verify                                                                  # noqa: E402

WETH, USDC = P.TOKENS["WETH"][0], P.TOKENS["USDC"][0]


# ------------------------------------------------------------------ maths
def test_two_pool_matches_brute_force():
    y1, x1, g1 = 2_000_000.0, 1000.0, 0.997          # ETH at 2000 here
    x2, y2, g2 = 1000.0, 2_100_000.0, 0.9995         # and 2100 there
    dy, prof = amm.two_pool(y1, x1, g1, x2, y2, g2)
    brute = max((amm.chain_out(d, y1, x1, g1, x2, y2, g2) - d, d) for d in range(100, 60_000, 10))
    assert prof == pytest.approx(brute[0], rel=1e-4) and dy == pytest.approx(brute[1], abs=20)
    assert amm.two_pool(y2, x2, g2, x1, y1, g1) == (0.0, 0.0)          # wrong way round: nothing
    assert amm.two_pool(y1, x1, g1, x1, y1 * 1.004, g1) == (0.0, 0.0)  # gap smaller than the fees


def test_v2_out_and_v3_virtual():
    assert amm.v2_out(1000, 10**6, 10**6) == 1000 * 997 * 10**6 // (10**6 * 1000 + 1000 * 997)
    sp = int(1.5 * amm.Q96)
    r0, r1 = amm.v3_virtual(sp, 10**12)
    assert r1 / r0 == pytest.approx(2.25) and r0 * r1 == pytest.approx(1e24)


# ------------------------------------------------------------------ event decoding
def w(x):
    return P.word(x)


def test_pool_events():
    v2 = P.Pool("0xAA", "UniV2 WETH/USDC", "v2", 30, USDC, WETH)
    assert v2.apply(P.SYNC, [P.SYNC], "0x" + w(5) + w(7)) and (v2.r0, v2.r1) == (5, 7)
    assert not v2.apply(P.SWAP3, [P.SWAP3], "0x" + w(1) * 5)
    v3 = P.Pool("0xBB", "UniV3-0.05% WETH/USDC", "v3", 500, USDC, WETH)
    data = "0x" + w(-100) + w(3) + w(12345) + w(999) + w(-200000)
    assert v3.apply(P.SWAP3, [P.SWAP3, "0x0", "0x0"], data)
    assert (v3.sqrtp, v3.liq, v3.tick) == (12345, 999, -200000)
    mint = lambda lo, hi, amt: ([P.MINT3, "0x" + w("0x1"), "0x" + w(lo), "0x" + w(hi)],
                                 "0x" + w("0x2") + w(amt) + w(1) + w(1))
    assert v3.apply(P.MINT3, *mint(-200100, -199900, 1)) and v3.liq == 1000               # in range: counts
    assert not v3.apply(P.MINT3, *mint(-199000, -198000, 5)) and v3.liq == 1000           # out of range: no
    burn = [P.BURN3, "0x" + w("0x1"), "0x" + w(-200100), "0x" + w(-199000)], "0x" + w(400) + w(1) + w(1)
    assert v3.apply(P.BURN3, *burn) and v3.liq == 600
    assert v3.gamma() == pytest.approx(0.9995) and v2.gamma() == pytest.approx(0.997)


# ------------------------------------------------------------------ RPC plumbing
class FakeRPC:
    def __init__(self, max_range):
        self.max_range, self.asked = max_range, []

    def call(self, method, params):
        q = params[0]
        a, b = int(q["fromBlock"], 16), int(q["toBlock"], 16)
        if b - a + 1 > self.max_range:
            raise ethrpc.RPCError("Under the Free tier plan, you can make eth_getLogs requests with up to a 10 block range")
        self.asked.append((a, b))
        return []


def test_log_fetcher_shrinks_to_the_limit_and_covers_everything():
    rpc = FakeRPC(10)
    seen = []
    f = ethrpc.LogFetcher(rpc, start_chunk=2000)
    f.fetch(["0x1"], P.TOPICS, 100, 1099, lambda a, b, logs: seen.append((a, b)))
    assert seen[0][0] == 100 and seen[-1][1] == 1099
    assert all(seen[i][1] + 1 == seen[i + 1][0] for i in range(len(seen) - 1))
    assert f.ceiling <= 10 and max(b - a + 1 for a, b in seen) <= 10
    assert len(seen) <= 1000 // 7 + 2                                      # settles near the limit


def test_rpc_retries_rate_limits():
    r = ethrpc.RPC("http://x", sleep=lambda s: None)
    replies = iter([{"error": {"code": 429, "message": "Too many requests"}}, {"result": "0x10"}])
    r._post = lambda body: next(replies)
    assert r.block_number() == 16 and r.calls == 2
    r._post = lambda body: {"error": {"code": -32000, "message": "execution reverted"}}
    with pytest.raises(ethrpc.RPCError):
        r.call("eth_call", [])


# ------------------------------------------------------------------ replay -> episodes
def make_pools():
    a = P.Pool("0x" + "a" * 40, "UniV2 WETH/USDC", "v2", 30, USDC, WETH)
    b = P.Pool("0x" + "b" * 40, "Sushi WETH/USDC", "v2", 30, USDC, WETH)
    for p in (a, b):
        p.r0, p.r1 = 20_000_000 * 10**6, 10_000 * 10**18                    # ETH at $2000, deep pools
    return a, b


def sync(block, idx, pool, usd, eth):
    return [block, idx, pool.addr, [P.SYNC], "0x" + w(int(usd * 1e6)) + w(int(eth * 1e18))]


def test_replay_finds_lasting_and_one_block_gaps(tmp_path):
    a, b = make_pools()
    rows = [sync(105, 0, b, 20_600_000, 10_000),           # Sushi jumps to $2060: gap opens
            sync(109, 0, b, 20_000_000, 10_000),           # closed 4 blocks later
            sync(120, 0, a, 19_500_000, 10_000),           # UniV2 dips to $1950...
            sync(121, 3, a, 20_000_000, 10_000)]           # ...and is fixed in the very next block
    path = tmp_path / "logs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    fees = {b_: 10 * 10**9 for b_ in range(100, 202)}
    eps, books = scan.replay([a, b], str(path), 100, 200, fees, min_usd=5, tip_gwei=0.1, log=lambda *x, **k: None)
    assert [(e["start"], e["len"]) for e in eps] == [(105, 4), (120, 1)]
    first, second = eps
    assert first["route_first"]["pool_buy"] == a.addr and first["route_first"]["pool_sell"] == b.addr
    assert first["route_first"]["loan"] == USDC and first["route_first"]["mid"] == WETH
    assert first["second_net"] == pytest.approx(first["first_net"]) and first["first_net"] > 1000
    assert second["second_net"] is None and second["route_first"]["pool_buy"] == a.addr
    gas_usd = (scan.GAS_BASE + 2 * scan.GAS_LEG["v2"]) * 10.1e9 * 1e-18 * 2000
    assert first["first_net"] == pytest.approx(first["first_gross"] - gas_usd, rel=1e-3)
    text = scan.report(eps, books, 100, 200, {"min_usd": 5, "tip_gwei": 0.1})
    assert "lasted 3-5" not in text and "IF YOU WERE ONE BLOCK LATE" in text


def test_replay_gas_can_kill_a_gap(tmp_path):
    a, b = make_pools()
    path = tmp_path / "logs.jsonl"
    path.write_text(json.dumps(sync(105, 0, b, 20_010_000, 10_000)) + "\n")     # tiny 0.05% move
    fees = {b_: 10 * 10**9 for b_ in range(100, 202)}
    eps, _ = scan.replay([a, b], str(path), 100, 200, fees, 5, 0.1, log=lambda *x, **k: None)
    assert eps == []


def test_basefees_cover_range(tmp_path):
    class R:
        def fee_history(self, newest, count):
            return {b: b * 10 for b in range(newest - count + 1, newest + 2)}
    got = scan.get_basefees(R(), 1000, 4000, str(tmp_path / "f.json"), print)
    assert all(got[b] == b * 10 for b in range(1000, 4002))


# ------------------------------------------------------------------ verify plumbing
FORGE_OUT = """
Ran 1 test for test/Replay.t.sol:Replay
[PASS] test_replay() (gas: 1)
Logs:
  RESULT 500000000 -1200 0
  RESULT 1000000000 9000000 160000
  RESULT 2000000000 15000000 161000
  FAILED 3000000000 0x1234
"""


def test_verify_parse_and_judge():
    res = verify.parse(FORGE_OUT)
    assert res[1] == ("ok", 1000000000, 9000000, 160000) and res[3][0] == "fail"
    rt = {"loan": USDC, "amount": 2000000000}
    best = verify.judge(res, rt, eth_usd=2000, base_fee=10**9, tip_gwei=0)
    gas_usd = (161000 + 24000) * 1e9 * 1e-18 * 2000
    assert best["amount"] == 2000000000 and best["net"] == pytest.approx(15 - gas_usd)


def test_verify_main_falls_back_to_aave(tmp_path, monkeypatch):
    rt = {"loan": USDC, "mid": WETH, "pool_buy": "0x1", "kind_buy": 0, "pool_sell": "0x2", "kind_sell": 1,
          "amount": 10**9, "names": ["UniV2 WETH/USDC", "UniV3-0.05% WETH/USDC"]}
    ep = {"pair": "WETH/USDC", "start": 500, "len": 3, "first_net": 50, "second_net": 40, "route_first": rt,
          "route_second": rt, "eth_first": 2000, "eth_second": 2000, "fee_first": 10**9, "fee_second": 10**9}
    (tmp_path / "opportunities.json").write_text(json.dumps({"start": 1, "end": 9, "tip_gwei": 0.1, "episodes": [ep]}))
    monkeypatch.setenv("FLASH_OUT", str(tmp_path))
    monkeypatch.setenv("RPC_URL", "http://node")
    calls = []

    class Done:
        def __init__(self, out):
            self.stdout, self.stderr = out, ""

    def runner(cmd, cwd, env, **kw):
        calls.append((cmd, env["USE_AAVE"], env["AMOUNTS"]))
        return Done("FAILED 1 0xdead" if env["USE_AAVE"] == "false" else "RESULT 1000000000 60000000 150000")
    verify.main(runner=runner)
    assert [c[1] for c in calls] == ["false", "true"]
    assert "--fork-block-number" in calls[0][0] and calls[0][0][calls[0][0].index("--fork-block-number") + 1] == "501"
    assert calls[0][2] == "250000000,500000000,1000000000,1500000000"
    rep = (tmp_path / "verify_report.txt").read_text()
    assert "1 of 1 were real" in rep and "Aave" in rep


def test_discover_retries_empty_replies_and_skips_dead_ones():
    calls = {"n": 0}

    class R:
        def eth_call(self, to, data, block):
            calls["n"] += 1
            if to == P.V2_FACTORIES["Sushi"]:
                return "0x"                                       # never answers: skipped
            if calls["n"] == 1:
                return "0x"                                       # one hiccup: retried
            return "0x" + w("0x" + "ab" * 20) if to != P.V3_FACTORY else "0x" + w(0)
    notes = []
    found = P.discover(R(), 100, log=notes.append, sleep=lambda s: None)
    assert len(found) == len(P.PAIRS)                            # one UniV2 pool per pair
    assert all(f.name.startswith("UniV2") for f in found)
    assert sum("Sushi" in n and "skipped" in n for n in notes) == len(P.PAIRS)


# ------------------------------------------------------------------ who took it
import who                                                                     # noqa: E402


class WhoRPC:
    """A closing block: tx 0 is a bot swapping in both pools and paying the builder 0.5 ETH directly."""

    def __init__(self, trace_ok=True):
        self.trace_ok = trace_ok

    def call(self, method, params):
        h = "0x" + "ab" * 32
        if method == "eth_getLogs":
            mk = lambda addr, ti, li, hh: {"address": addr, "transactionIndex": hex(ti), "logIndex": hex(li),
                                           "transactionHash": hh}
            return [mk("0xP2", 0, 1, h), mk("0xP1", 0, 0, h), mk("0xP1", 4, 9, "0x" + "cd" * 32)]
        if method == "eth_getBlockByNumber":
            return {"baseFeePerGas": hex(10 * 10**9), "miner": "0xBUILDER", "transactions": ["x"] * 150}
        if method == "eth_getTransactionByHash":
            return {"from": "0xSEARCHER", "to": "0xBOTCONTRACT"}
        if method == "eth_getTransactionReceipt":
            return {"gasUsed": hex(200_000), "effectiveGasPrice": hex(12 * 10**9)}
        if method == "debug_traceTransaction":
            if not self.trace_ok:
                raise ethrpc.RPCError("-32601: method not available on free tier")
            return {"to": "0xbotcontract", "calls": [{"type": "CALL", "to": "0xbuilder", "value": hex(5 * 10**17)}]}
        if method == "alchemy_getAssetTransfers":
            return {"transfers": [{"hash": h, "rawContract": {"value": hex(5 * 10**17)}}]}
        raise AssertionError(method)


@pytest.mark.parametrize("trace_ok", [True, False])
def test_who_finds_the_bot_and_its_payment(trace_ok):
    ep = {"start": 100, "len": 2, "pair": "WETH/USDC", "last_gross": 1200.0, "eth_last": 2000.0}
    state = {}
    r = who.closer(WhoRPC(trace_ok), ep, ["0xp1", "0xp2"], {}, state)
    assert r["block"] == 102 and r["how"] == "arb bot" and r["pos"] == 0 and r["n_tx"] == 150
    prio = 2e9 * 200_000 / 1e18 * 2000                         # 2 gwei over base fee x gas = $0.80
    assert r["prio_usd"] == pytest.approx(prio) and r["direct_usd"] == pytest.approx(1000.0)
    assert r["share"] == pytest.approx((1000 + prio) / 1200)
    assert state.get("trace", True) is trace_ok
    text = who.render([r, {**r, "lasted": 1}], True)
    assert "median 83%" in text and "Different bots: 1" in text


def test_who_skips_gaps_still_open():
    assert who.closer(WhoRPC(), {"open_at_end": True}, [], {}, {}) is None
