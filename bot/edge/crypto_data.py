"""Binance public market data (no account needed), cached in journal/edge_cache/binance.

  symbols:  every USDT pair Binance ever listed, from the public data bucket (includes delisted coins),
            plus the live exchange list
  klines:   REST /api/v3/klines (api.binance.com, falling back to the data-api.binance.vision mirror);
            for delisted coins, the monthly zip files on data.binance.vision
"""
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION = "https://data.binance.vision"
REST = ["https://api.binance.com", "https://data-api.binance.vision"]
STABLE = {"USDC", "BUSD", "TUSD", "PAX", "USDP", "FDUSD", "DAI", "UST", "USTC", "SUSD", "EUR", "GBP", "AUD", "TRY",
          "BRL", "RUB", "UAH", "NGN", "BIDR", "IDRT", "BVND", "BKRW", "ZAR", "USDS", "USDSB", "PAXG", "AEUR", "EURI",
          "XUSD", "USD1", "BFUSD", "RLUSD", "USDE"}
LEVERAGED = re.compile(r"(UP|DOWN|BULL|BEAR)$")


def base_of(sym: str) -> str:
    return sym[:-4] if sym.endswith("USDT") else sym


def tradable_base(sym: str) -> bool:
    b = base_of(sym)
    return sym.endswith("USDT") and b not in STABLE and not LEVERAGED.search(b) and len(b) >= 2


class Binance:
    def __init__(self, cache: str, log=print, gap: float = 0.12):
        self.dir = os.path.join(cache, "binance")
        os.makedirs(self.dir, exist_ok=True)
        self.log, self.gap = log, gap
        self.failures: list[str] = []
        self._last = 0.0

    def _http(self, url: str, binary=False):
        wait = self.gap - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        url = urllib.parse.quote(url, safe=":/?&=%")         # coins with non-ASCII names
        req = urllib.request.Request(url, headers={"User-Agent": "day-trader-bot research"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        return raw if binary else raw.decode()

    def _try(self, url, binary=False, tries=3):
        last = None
        for k in range(tries):
            try:
                return self._http(url, binary)
            except urllib.error.HTTPError as e:
                if e.code in (400, 404, 451):          # bad/unknown symbol, missing file, or region block: no retry
                    return None
                last = e
            except Exception as e:
                last = e
            time.sleep(2 * (k + 1))
        self.failures.append(f"{url[-60:]}: {str(last)[:60]}")
        return None

    # ------------------------------------------------------------------ symbols
    def _s3_prefixes(self, prefix: str) -> list[str]:
        out, marker = [], ""
        for _ in range(50):
            xml = self._try(f"{S3}?delimiter=/&prefix={prefix}" + (f"&marker={marker}" if marker else ""))
            if not xml:
                break
            root = ET.fromstring(xml)
            ns = {"s": root.tag[1:root.tag.index("}")]} if root.tag.startswith("{") else {}
            q = (lambda t: f"s:{t}") if ns else (lambda t: t)
            got = [p.findtext(q("Prefix"), "", ns) for p in root.findall(q("CommonPrefixes"), ns)]
            out += got
            if (root.findtext(q("IsTruncated"), "false", ns) or "").lower() != "true" or not got:
                break
            marker = root.findtext(q("NextMarker"), "", ns) or got[-1]
        return out

    def symbols(self) -> list[str]:
        path = os.path.join(self.dir, "symbols.json")
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 86400:
            return json.load(open(path))
        names = set()
        for pre in ("data/spot/monthly/klines/", "data/spot/daily/klines/"):
            names |= {p.rstrip("/").split("/")[-1] for p in self._s3_prefixes(pre)}
        info = self._rest("/api/v3/exchangeInfo")
        if info:
            names |= {s["symbol"] for s in json.loads(info).get("symbols", [])}
        syms = sorted(s for s in names if tradable_base(s))
        if syms:
            json.dump(syms, open(path, "w"))
        return syms

    def _rest(self, path: str):
        for host in REST:
            raw = self._try(host + path, tries=2)
            if raw is not None:
                return raw
        return None

    # ------------------------------------------------------------------ klines
    @staticmethod
    def _rows_to_arrays(rows) -> dict:
        if not rows:
            return {k: np.zeros(0) for k in ("t", "o", "h", "l", "c", "qv")}
        a = np.array([[float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])] for r in rows])
        t = a[:, 0]
        t = np.where(t > 1e14, t / 1000.0, t)            # Binance files switched to microseconds in 2025
        order = np.argsort(t, kind="stable")
        a, t = a[order], t[order]
        keep = np.r_[True, np.diff(t) > 0]
        return {"t": t[keep].astype(np.int64), "o": a[keep, 1], "h": a[keep, 2], "l": a[keep, 3],
                "c": a[keep, 4], "qv": a[keep, 5]}

    def _zip_rows(self, sym: str, interval: str, first_only: int | None = None) -> list:
        keys = self._s3_keys(f"data/spot/monthly/klines/{sym}/{interval}/")
        keys = sorted(k for k in keys if k.endswith(".zip"))
        if first_only:
            keys = keys[:first_only]
        rows = []
        for k in keys:
            raw = self._try(f"{VISION}/{k}", binary=True)
            if not raw:
                continue
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for name in z.namelist():
                    for line in z.read(name).decode().splitlines():
                        parts = line.split(",")
                        if parts and parts[0].strip().isdigit():
                            rows.append(parts)
        return rows

    def _s3_keys(self, prefix: str) -> list[str]:
        """Every key under prefix (S3 lists 1,000 per page; follows the marker past that)."""
        keys, marker = [], ""
        for _ in range(50):
            url = f"{S3}?prefix={prefix}" + (f"&marker={urllib.parse.quote(marker, safe='')}" if marker else "")
            xml = self._try(url)
            if not xml:
                break
            root = ET.fromstring(xml)
            ns = {"s": root.tag[1:root.tag.index("}")]} if root.tag.startswith("{") else {}
            q = (lambda t: f"s:{t}") if ns else (lambda t: t)
            page = [c.findtext(q("Key"), "", ns) for c in root.findall(q("Contents"), ns)]
            keys += page
            if (root.findtext(q("IsTruncated"), "false", ns) or "").lower() != "true" or not page:
                break
            marker = page[-1]
        return keys

    def first_hours(self, sym: str) -> dict:
        """The coin's first ~1000 hourly candles (its listing period)."""
        path = os.path.join(self.dir, f"{sym}_1h.npz")
        if os.path.exists(path):
            return dict(np.load(path))
        raw = self._rest(f"/api/v3/klines?symbol={sym}&interval=1h&startTime=0&limit=1000")
        rows = json.loads(raw) if raw else []
        if not rows:                                       # delisted: monthly files
            rows = self._zip_rows(sym, "1h", first_only=2)
        arr = self._rows_to_arrays(rows)
        recent = len(arr["t"]) and arr["t"][-1] > (time.time() - 15 * 86400) * 1000
        if not (len(arr["t"]) < 1000 and recent):          # a coin listed days ago: ask again next run
            np.savez_compressed(path, **arr)               # (cached even if empty: delisted with no files)
        return arr

    def daily(self, sym: str) -> dict:
        """All daily candles. Live coins via REST (refreshed daily); delisted coins aren't fetched daily
        (thousands of files) and are left out of the daily ideas."""
        path = os.path.join(self.dir, f"{sym}_1d.npz")
        have = dict(np.load(path)) if os.path.exists(path) else None
        if have is not None and time.time() - os.path.getmtime(path) < 20 * 3600:
            return have
        start = int(have["t"][-1]) + 1 if have is not None and len(have["t"]) else 0
        rows = []
        for _ in range(10):
            raw = self._rest(f"/api/v3/klines?symbol={sym}&interval=1d&startTime={start}&limit=1000")
            got = json.loads(raw) if raw else []
            if not got:
                break
            rows += got
            if len(got) < 1000:
                break
            start = int(got[-1][0]) + 1
        new = self._rows_to_arrays(rows)
        done = new["t"] + 86_400_000 <= time.time() * 1000      # drop today's unfinished candle
        new = {k: v[done] for k, v in new.items()}
        if have is not None and len(have["t"]):
            arr = {k: np.r_[have[k], new[k]] for k in have}
            arr = self._rows_dedupe(arr)
        else:
            arr = new
        np.savez_compressed(path, **arr)
        return arr

    @staticmethod
    def _rows_dedupe(arr):
        order = np.argsort(arr["t"], kind="stable")
        arr = {k: v[order] for k, v in arr.items()}
        keep = np.r_[True, np.diff(arr["t"]) > 0]
        return {k: v[keep] for k, v in arr.items()}
