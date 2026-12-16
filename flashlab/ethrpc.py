"""Tiny Ethereum JSON-RPC client (standard library only) with retries and self-sizing log queries.

Free plans limit how many blocks one eth_getLogs may cover (Alchemy: 10, others 100-10,000), so
LogFetcher starts big, halves on a range/size error, remembers the largest size that ever failed and
never tries it again.
"""
import json
import time
import urllib.error
import urllib.request

RANGE_HINTS = ("range", "limit", "too many", "exceed", "10000", "10,000", "response size", "max results",
               "query returned more", "block range", "-32005", "-32602", "413", "free tier")


class RPCError(Exception):
    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code


class RPC:
    def __init__(self, url, log=print, sleep=time.sleep, timeout=60, min_gap=0.0):
        self.url, self.log, self.sleep, self.timeout, self.min_gap = url, log, sleep, timeout, min_gap
        self.calls = 0
        self._last = 0.0
        self._id = 0

    def _post(self, body):
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", "user-agent": "flashlab/1"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def call(self, method, params, tries=6):
        for k in range(tries):
            if self.min_gap:
                wait = self._last + self.min_gap - time.time()
                if wait > 0:
                    self.sleep(wait)
            self._id += 1
            self.calls += 1
            self._last = time.time()
            try:
                out = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
            except urllib.error.HTTPError as e:
                text = e.read().decode(errors="replace")[:300]
                if e.code == 429 or e.code >= 500:
                    self.sleep(min(30, 2 ** k))
                    continue
                raise RPCError(f"HTTP {e.code}: {text}", e.code)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                self.sleep(min(30, 2 ** k))
                last = e
                continue
            if "error" in out:
                err = out["error"]
                msg = str(err.get("message", err))
                if err.get("code") == 429 or "rate" in msg.lower() or "capacity" in msg.lower():
                    self.sleep(min(30, 2 ** k))
                    continue
                raise RPCError(f"{err.get('code')}: {msg}", err.get("code"))
            return out["result"]
        raise RPCError(f"{method} kept failing after {tries} tries")

    # ---- helpers
    def block_number(self):
        return int(self.call("eth_blockNumber", []), 16)

    def eth_call(self, to, data, block):
        return self.call("eth_call", [{"to": to, "data": data}, hex(block) if isinstance(block, int) else block])

    def fee_history(self, newest, count=1024):
        """{block: baseFee} for `count` blocks ending at `newest`, plus newest+1 (the next block's fee)."""
        r = self.call("eth_feeHistory", [hex(count), hex(newest), []])
        first = int(r["oldestBlock"], 16)
        return {first + i: int(x, 16) for i, x in enumerate(r["baseFeePerGas"])}


def is_range_error(e):
    m = str(e).lower()
    return any(h in m for h in RANGE_HINTS)


class LogFetcher:
    def __init__(self, rpc, start_chunk=2000, max_chunk=10_000):
        self.rpc = rpc
        self.chunk = start_chunk
        self.ceiling = max_chunk          # largest size allowed to try (shrinks when a size fails)
        self.ok_streak = 0

    def fetch(self, addresses, topics, frm, to, on_chunk):
        """Calls on_chunk(frm, to, logs) for consecutive ranges covering [frm, to]."""
        b = frm
        while b <= to:
            size = max(1, min(self.chunk, self.ceiling))
            e = min(to, b + size - 1)
            try:
                logs = self.rpc.call("eth_getLogs", [{"fromBlock": hex(b), "toBlock": hex(e),
                                                      "address": addresses, "topics": [topics]}])
            except RPCError as err:
                if size > 1 and is_range_error(err):
                    self.ceiling = size - 1
                    self.chunk = max(1, size // 2)
                    self.ok_streak = 0
                    continue
                raise
            on_chunk(b, e, logs)
            b = e + 1
            self.ok_streak += 1
            if self.ok_streak >= 5 and self.chunk < self.ceiling:
                self.chunk = min(self.ceiling, self.chunk * 2)
                self.ok_streak = 0
