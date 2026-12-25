"""Live market data for the watchlist paper bot (free, no trading accounts touched).

  Hyperliquid info API   funding history, mid prices
  Alpaca market data     US stock/ETF bars (SIP, using the keys already in .env; read-only)
  Binance public data    BTC-USDT hourly candles
  Coinbase Exchange      BTC-USD hourly candles
"""
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

HL = "https://api.hyperliquid.xyz/info"
ALPACA = "https://data.alpaca.markets/v2/stocks/bars"
BINANCE = "https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1h&limit=1000&startTime={s}"
COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600&start={s}&end={e}"
H = 3_600_000


def _req(url, body=None, headers=None, timeout=30, tries=3):
    last = None
    for k in range(tries):
        try:
            data = json.dumps(body).encode() if body is not None else None
            h = {"User-Agent": "day-trader-bot watchlist", **(headers or {})}
            if body is not None:
                h["Content-Type"] = "application/json"
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url[:60]}: {last}")


class LiveData:
    def __init__(self):
        self.key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID", "")
        self.secret = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY", "")

    # ---------------------------------------------------------------- Hyperliquid
    def hl_funding(self, coin, start_ms) -> list:
        """[(time ms, hourly funding rate)] since start_ms."""
        out, s = [], int(start_ms)
        for _ in range(20):
            got = _req(HL, {"type": "fundingHistory", "coin": coin, "startTime": s})
            if not got:
                break
            out += [(int(x["time"]), float(x["fundingRate"])) for x in got]
            if len(got) < 500:
                break
            s = int(got[-1]["time"]) + 1
        return out

    def hl_mid(self, coin) -> float:
        return float(_req(HL, {"type": "allMids"})[coin])

    def hl_mids(self) -> dict:
        return {k: float(v) for k, v in _req(HL, {"type": "allMids"}).items() if not k.startswith("@")}

    # ---------------------------------------------------------------- Binance announcements
    def binance_delistings(self) -> list:
        """[(announcement ms, delisting yyyymmdd or 0, [bases])], newest page only."""
        from ..edge.r8_data import CMS_URLS, parse_delist
        last = None
        for tmpl in CMS_URLS:
            try:
                got = _req(tmpl.format(page=1), headers={"clienttype": "web", "lang": "en"})
                arts = got["data"]["catalogs"][0]["articles"]
            except Exception as e:
                last = e
                continue
            out = []
            for a in arts:
                bases, when = parse_delist(a.get("title", ""))
                if bases and a.get("releaseDate"):
                    out.append((int(a["releaseDate"]), when, bases))
            return out
        raise RuntimeError(f"Binance announcements: {last}")

    # ---------------------------------------------------------------- Alpaca
    def bars(self, symbols, timeframe, start: datetime, end: datetime) -> dict:
        """{symbol: [{t (UTC datetime), o, h, l, c}]} from Alpaca's SIP feed (data only)."""
        out, token = {s: [] for s in symbols}, None
        hdr = {"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret}
        for _ in range(100):
            q = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start.isoformat().replace("+00:00", "Z"),
                 "end": end.isoformat().replace("+00:00", "Z"), "limit": 10000, "adjustment": "split", "feed": "sip"}
            if token:
                q["page_token"] = token
            j = _req(ALPACA + "?" + urllib.parse.urlencode(q), headers=hdr)
            for sym, rows in (j.get("bars") or {}).items():
                for b in rows:
                    out[sym].append({"t": datetime.fromisoformat(b["t"].replace("Z", "+00:00")), "o": b["o"],
                                     "h": b["h"], "l": b["l"], "c": b["c"]})
            token = j.get("next_page_token")
            if not token:
                break
        return out

    # ---------------------------------------------------------------- BTC hourly
    def binance_btc_hours(self, start_ms) -> dict:
        t, o, c = [], [], []
        s = int(start_ms)
        for _ in range(10):
            rows = _req(BINANCE.format(s=s))
            if not rows:
                break
            for r in rows:
                t.append(int(r[0]))
                o.append(float(r[1]))
                c.append(float(r[4]))
            if len(rows) < 1000:
                break
            s = int(rows[-1][0]) + H
        now = time.time() * 1000
        keep = [i for i in range(len(t)) if t[i] + H <= now]                  # finished hours only
        return {"t": [t[i] for i in keep], "o": [o[i] for i in keep], "c": [c[i] for i in keep]}

    def coinbase_btc_hours(self, start_ms) -> dict:
        got = {}
        s = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc)
        now = datetime.now(timezone.utc)
        while s < now:
            e = min(s + timedelta(hours=299), now)
            for row in _req(COINBASE.format(s=s.strftime("%Y-%m-%dT%H:%M:%SZ"), e=e.strftime("%Y-%m-%dT%H:%M:%SZ"))):
                got[int(row[0]) * 1000] = float(row[4])
            s = e + timedelta(hours=1)
        t = sorted(k for k in got if k + H <= now.timestamp() * 1000)
        return {"t": t, "c": [got[k] for k in t]}
