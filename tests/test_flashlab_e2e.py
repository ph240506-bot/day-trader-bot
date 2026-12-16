"""End to end on a local anvil chain: stand-in tokens/pools/lender at the real mainnet addresses, a planted
4-block gap and a 1-block gap -> scan.py must find both over real JSON-RPC, and verify.py must replay them
with real Foundry forks and get real profits. Skipped when Foundry isn't installed."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(__file__)
LAB = os.path.join(HERE, "..", "flashlab")
sys.path.insert(0, LAB)
import pools as P                                                             # noqa: E402

FDRY = os.environ.get("FOUNDRY_DIR", "/tmp/fdry")
TOOLS = {t: shutil.which(t) or os.path.join(FDRY, t) for t in ("anvil", "cast", "forge")}
pytestmark = pytest.mark.skipif(not all(os.path.exists(p) for p in TOOLS.values()), reason="Foundry not installed")

ACCT = "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"         # anvil's first dev account
PAIR_A, PAIR_B = "0x" + "11" * 20, "0x" + "22" * 20
USDC, WETH = P.TOKENS["USDC"][0], P.TOKENS["WETH"][0]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def chain():
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([TOOLS["anvil"], "--port", str(port), "--silent"], stdout=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    yield url
    proc.terminate()


def cast(url, *args):
    out = subprocess.run([TOOLS["cast"], *args, "--rpc-url", url], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def send(url, to, sig, *args):
    cast(url, "send", "--unlocked", "--from", ACCT, to, sig, *map(str, args))


def code(name):
    cdir = os.path.join(LAB, "contracts")
    out = subprocess.run([TOOLS["forge"], "build"], cwd=cdir, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    art = json.load(open(os.path.join(cdir, "out", "E2EMocks.sol", f"{name}.json")))
    return art["deployedBytecode"]["object"]


def block(url):
    return int(cast(url, "block-number"))


def test_scan_and_replay_end_to_end(chain, tmp_path, monkeypatch):
    url = chain
    tok, fac, pair, lend = code("E2EToken"), code("E2EFactory"), code("E2EPair"), code("E2EMorpho")
    for a, c in [(USDC, tok), (WETH, tok), (P.V2_FACTORIES["UniV2"], fac), (P.V2_FACTORIES["Sushi"], fac),
                 (P.V3_FACTORY, fac), (PAIR_A, pair), (PAIR_B, pair), (P.LENDERS["MORPHO"], lend)]:
        cast(url, "rpc", "anvil_setCode", a, c)
    for p, f in ((PAIR_A, "UniV2"), (PAIR_B, "Sushi")):
        send(url, p, "init(address,address)", USDC, WETH)
        send(url, P.V2_FACTORIES[f], "setPair(address,address,address)", USDC, WETH, p)
    send(url, USDC, "setBalance(address,uint256)", P.LENDERS["MORPHO"], 10**15 * 10**6)
    even = (20_000_000 * 10**6, 10_000 * 10**18)                      # ETH at $2000
    send(url, PAIR_A, "set(uint112,uint112)", *even)
    send(url, PAIR_B, "set(uint112,uint112)", *even)
    start = block(url) + 1
    cast(url, "rpc", "anvil_mine", "3")
    send(url, PAIR_B, "set(uint112,uint112)", 20_600_000 * 10**6, 10_000 * 10**18)   # Sushi to $2060
    g = block(url)
    cast(url, "rpc", "anvil_mine", "3")
    send(url, PAIR_B, "set(uint112,uint112)", *even)                                 # closed after 4 blocks
    cast(url, "rpc", "anvil_mine", "3")
    send(url, PAIR_A, "set(uint112,uint112)", 19_500_000 * 10**6, 10_000 * 10**18)   # UniV2 dips to $1950
    h = block(url)
    send(url, PAIR_A, "set(uint112,uint112)", *even)                                 # fixed next block
    cast(url, "rpc", "anvil_mine", "5")
    end = block(url) - 2

    out = tmp_path / "out"
    for k, v in {"RPC_URL": url, "START_BLOCK": str(start), "END_BLOCK": str(end), "FLASH_OUT": str(out),
                 "MIN_USD": "5", "FORGE": TOOLS["forge"]}.items():
        monkeypatch.setenv(k, v)
    import scan
    import verify
    scan.main()
    data = json.load(open(out / "opportunities.json"))
    eps = [(e["start"], e["len"]) for e in data["episodes"]]
    assert eps == [(g, 4), (h, 1)], eps
    assert data["episodes"][0]["route_second"]["pool_buy"] == PAIR_A.lower()

    verify.main()
    rows = json.load(open(out / "verify.json"))
    by = {r["kind"]: r for r in rows}
    assert by["late"]["block"] == g + 1 and by["race"]["block"] == h
    for r in rows:
        assert r["best"] and r["best"]["net"] > 500, r                 # real swaps, real loan, real profit
        assert r["best"]["net"] == pytest.approx(r["est"], rel=0.2)    # scan's estimate was close
    assert "were real after gas" in (out / "verify_report.txt").read_text()

    import who
    who.main()
    closes = {r["block"]: r for r in json.load(open(out / "who.json"))}
    assert closes[g + 4]["how"] == "single trade" and closes[g + 4]["sender"] == ACCT.lower()
    assert closes[h + 1]["pos"] == 0 and closes[h + 1]["direct_usd"] == 0
    assert "WHO TOOK THE GAPS" in (out / "who_report.txt").read_text()
