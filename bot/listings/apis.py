"""Public market data: Binance spot (new listings) and Hyperliquid perps (prices, books, funding)."""
import json
import logging
import time
import urllib.parse
import urllib.request

log = logging.getLogger("listings.api")
BINANCE = ["https://api.binance.com", "https://data-api.binance.vision"]
HL = "https://api.hyperliquid.xyz/info"


def _get(url, timeout=20):
    url = urllib.parse.quote(url, safe=":/?&=%")
    req = urllib.request.Request(url, headers={"User-Agent": "day-trader-bot listings"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _post(body, timeout=20):
    req = urllib.request.Request(HL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "day-trader-bot listings"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class MarketData:
    def __init__(self):
        self._meta, self._meta_at = None, 0.0

    def _binance(self, path):
        last = None
        for host in BINANCE:
            try:
                return _get(host + path)
            except Exception as e:
                last = e
        raise last

    # ---- Binance
    def binance_trading_usdt(self) -> set:
        info = self._binance("/api/v3/exchangeInfo?permissions=SPOT")
        return {s["symbol"] for s in info.get("symbols", [])
                if s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"}

    def binance_first_candle(self, sym):
        rows = self._binance(f"/api/v3/klines?symbol={sym}&interval=1h&startTime=0&limit=1")
        return int(rows[0][0]) if rows else None

    def binance_hours(self, sym, start_ms, n):
        """Hourly candles from start_ms: list of (open_ms, open, high, close)."""
        rows = self._binance(f"/api/v3/klines?symbol={sym}&interval=1h&startTime={int(start_ms)}&limit={int(n)}")
        return [(int(r[0]), float(r[1]), float(r[2]), float(r[4])) for r in rows]

    # ---- Hyperliquid
    def hl_coins(self) -> set:
        if self._meta is None or time.time() - self._meta_at > 600:
            meta = _post({"type": "meta"})
            self._meta = {u["name"] for u in meta.get("universe", []) if not u.get("isDelisted")}
            self._meta_at = time.time()
        return self._meta

    def hl_mid(self, coin):
        mids = _post({"type": "allMids"})
        v = mids.get(coin)
        return float(v) if v is not None else None

    def hl_book(self, coin):
        book = _post({"type": "l2Book", "coin": coin})
        bids, asks = book.get("levels", [[], []])
        f = lambda side: [(float(x["px"]), float(x["sz"])) for x in side]
        return f(bids), f(asks)

    def hl_funding_sum(self, coin, t0, t1):
        total, start = 0.0, int(t0)
        for _ in range(20):
            rows = _post({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": int(t1)})
            rows = [r for r in rows if t0 < float(r["time"]) <= t1]
            total += sum(float(r["fundingRate"]) for r in rows)
            if len(rows) < 500:
                break
            start = int(max(float(r["time"]) for r in rows)) + 1
        return total


def walk(levels, notional):
    """Average fill price for `notional` dollars against book levels [(px, size)], best first.
    None if the book is too thin to fill it."""
    left, qty = notional, 0.0
    for px, sz in levels:
        take = min(left, px * sz)
        qty += take / px
        left -= take
        if left <= 1e-9:
            return notional / qty
    return None
