"""Free USD/JPY minute candles from Dukascopy's public archive (one compressed file per day, GMT).

Each file is LZMA-compressed binary: records of 6 x 4 bytes = time offset (s), four prices as integers and
a volume float. The price order and scale are checked against the data itself (low <= open, close <= high,
and a plausible level) rather than assumed, so a format surprise fails loudly instead of silently.
"""
import lzma
import os
import struct
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

import numpy as np

URL = "https://datafeed.dukascopy.com/datafeed/{pair}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"
ORDERS = {"ochl": (0, 3, 2, 1), "ohlc": (0, 1, 2, 3)}     # where (o, h, l, c) sit among the 4 stored prices


def decode(raw: bytes, day_ms: int, scale: float, order: str):
    data = lzma.decompress(raw)
    n = len(data) // 24
    rec = struct.unpack(">" + "iiiiif" * n, data[: n * 24])
    a = np.array(rec, float).reshape(n, 6)
    p = a[:, 1:5] / scale
    io, ih, il, ic = ORDERS[order]
    return day_ms + a[:, 0].astype(np.int64) * 1000, p[:, io], p[:, ih], p[:, il], p[:, ic]


def sniff(raw: bytes, day_ms: int, lo=50, hi=300):
    """Which price order and scale make sense for this file."""
    for scale in (1000.0, 100000.0):
        for order in ORDERS:
            t, o, h, l, c = decode(raw, day_ms, scale, order)
            if not len(t):
                continue
            ok = (l <= np.minimum(o, c) + 1e-9) & (h >= np.maximum(o, c) - 1e-9)
            if ok.mean() > 0.99 and lo < np.median(c) < hi:
                return scale, order
    raise ValueError("Dukascopy file format not recognised")


class FX:
    def __init__(self, cache, log=print, pair="USDJPY"):
        self.dir = os.path.join(cache, "fx")
        os.makedirs(self.dir, exist_ok=True)
        self.log, self.pair = log, pair
        self.fmt = None
        self.failures = []

    def _get(self, url):
        for k in range(3):
            try:
                time.sleep(0.15)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return b""
                last = e
            except Exception as e:
                last = e
            time.sleep(2 * (k + 1))
        self.failures.append(f"{url[-40:]}: {str(last)[:60]}")
        return None

    def month(self, y, m) -> dict:
        path = os.path.join(self.dir, f"{self.pair}_{y}{m:02d}.npz")
        today = date.today()
        if os.path.exists(path) and (y, m) != (today.year, today.month):
            return dict(np.load(path))
        cols = [[], [], [], [], []]
        d = date(y, m, 1)
        while d.month == m and d < today:
            if d.weekday() != 5:                               # Saturdays are empty
                raw = self._get(URL.format(pair=self.pair, y=y, m=m - 1, d=d.day))   # months are 0-based
                if raw:
                    day_ms = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)
                    if self.fmt is None:
                        self.fmt = sniff(raw, day_ms)
                    for c, v in zip(cols, decode(raw, day_ms, *self.fmt)):
                        c.append(v)
            d += timedelta(days=1)
        arr = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in zip("tohlc", cols)}
        arr["t"] = arr["t"].astype(np.int64)
        np.savez_compressed(path, **arr)
        return arr

    def minutes(self, start_year=2016) -> dict:
        today = date.today()
        parts = []
        for y in range(start_year, today.year + 1):
            for m in range(1, 13):
                if (y, m) > (today.year, today.month):
                    break
                parts.append(self.month(y, m))
            self.log(f"    USD/JPY {y} done")
        out = {k: np.concatenate([p[k] for p in parts]) for k in "tohlc"}
        order = np.argsort(out["t"], kind="stable")
        return {k: v[order] for k, v in out.items()}
