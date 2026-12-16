"""Round-4 downloads, all free and cached in journal/edge_cache/r4. Every source fails soft: if one site is
unreachable from the Pi, only the ideas that need it are skipped (and the report says so).

  Binance futures (USDT-M)  perp list, each perp's first ~1000 hours, daily candles, full funding history
  Binance spot              full hourly history for BTC + top alts; months around delisting announcements
  Binance announcements     the delisting list (public website JSON)
  Hyperliquid               coin list, daily candles, funding
  SEC                       insider transactions (quarterly Form 3/4/5 data sets), 13D filings (full index)
"""
import csv
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone

import numpy as np

from .crypto_data import Binance, VISION

FAPI = ["https://fapi.binance.com"]
HL = "https://api.hyperliquid.xyz/info"
CMS = ("https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
       "?type=1&catalogId=161&pageNo={page}&pageSize=50")
MAJORS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "LINK", "LTC", "DOT", "AVAX", "TRX", "BCH", "ETC",
          "ATOM", "FIL", "UNI", "NEAR", "XLM", "EOS"]
H = 3_600_000
DAY = 86_400_000


class R4Data:
    def __init__(self, cache: str, log=print, sec_agent: str = ""):
        self.dir = os.path.join(cache, "r4")
        os.makedirs(self.dir, exist_ok=True)
        self.log = log
        self.bn = Binance(cache, log)
        self.failures = self.bn.failures
        self.sec_agent = sec_agent

    # ------------------------------------------------------------------ plumbing
    def _path(self, name):
        return os.path.join(self.dir, name)

    def _cached_json(self, name, fetch, max_age=None):
        p = self._path(name)
        if os.path.exists(p) and (max_age is None or time.time() - os.path.getmtime(p) < max_age):
            with open(p) as f:
                return json.load(f)
        val = fetch()
        if val is not None:
            with open(p + ".tmp", "w") as f:
                json.dump(val, f)
            os.replace(p + ".tmp", p)
        return val

    def _get(self, url, headers=None, binary=False, tries=3):
        url = urllib.parse.quote(url, safe=":/?&=%")
        for k in range(tries):
            try:
                time.sleep(0.12)
                req = urllib.request.Request(url, headers=headers or {"User-Agent": "day-trader-bot research"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    raw = r.read()
                return raw if binary else raw.decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code in (400, 403, 404, 451):
                    if e.code in (403, 451):
                        self.failures.append(f"{url[:70]}: HTTP {e.code}")
                    return None
                last = e
            except Exception as e:
                last = e
            time.sleep(2 * (k + 1))
        self.failures.append(f"{url[:70]}: {str(last)[:60]}")
        return None

    def _post_hl(self, body):
        for k in range(3):
            try:
                time.sleep(0.25)
                req = urllib.request.Request(HL, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json",
                                                      "User-Agent": "day-trader-bot research"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read())
            except Exception as e:
                last = e
                time.sleep(2 * (k + 1))
        self.failures.append(f"hyperliquid {body.get('type')}: {str(last)[:60]}")
        return None

    def _klines(self, host_paths, sym, interval, start, limit=1000):
        for hp in host_paths:
            raw = self._get(f"{hp}?symbol={sym}&interval={interval}&startTime={int(start)}&limit={limit}", tries=2)
            if raw is not None:
                try:
                    return json.loads(raw)
                except ValueError:
                    continue
        return None

    def _paged_klines(self, host_paths, sym, interval, step):
        rows, start = [], 0
        for _ in range(200):
            got = self._klines(host_paths, sym, interval, start)
            if not got:
                break
            rows += got
            if len(got) < 1000:
                break
            start = int(got[-1][0]) + step
        done = [r for r in rows if int(r[0]) + step <= time.time() * 1000]       # finished candles only
        return Binance._rows_to_arrays(done)

    @staticmethod
    def _save_arr(path, arr):
        np.savez_compressed(path, **arr)

    # ------------------------------------------------------------------ Binance futures
    def perp_symbols(self) -> list[str]:
        def fetch():
            names = set()
            for pre in ("data/futures/um/monthly/klines/", "data/futures/um/daily/klines/"):
                names |= {p.rstrip("/").split("/")[-1] for p in self.bn._s3_prefixes(pre)}
            return sorted(n for n in names if n.endswith("USDT"))
        return self._cached_json("perp_symbols.json", fetch, max_age=7 * 86400) or []

    def perp_first_hours(self, sym) -> dict:
        p = self._path(f"perp1h_{sym}.npz")
        if os.path.exists(p):
            return dict(np.load(p))
        rows = self._klines([h + "/fapi/v1/klines" for h in FAPI], sym, "1h", 0) or []
        if not rows:
            keys = sorted(k for k in self.bn._s3_keys(f"data/futures/um/monthly/klines/{sym}/1h/") if k.endswith(".zip"))
            rows = self._zip_rows(keys[:2])
        arr = Binance._rows_to_arrays(rows)
        recent = len(arr["t"]) and arr["t"][-1] > (time.time() - 15 * 86400) * 1000
        if not (len(arr["t"]) < 1000 and recent):
            self._save_arr(p, arr)
        return arr

    def _zip_rows(self, keys) -> list:
        rows = []
        for k in keys:
            raw = self._get(f"{VISION}/{k}", binary=True)
            if not raw:
                continue
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for name in z.namelist():
                    for line in z.read(name).decode().splitlines():
                        parts = line.split(",")
                        if parts and parts[0].strip().isdigit():
                            rows.append(parts)
        return rows

    def perp_daily(self, sym) -> dict:
        p = self._path(f"perp1d_{sym}.npz")
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < 20 * 3600:
            return dict(np.load(p))
        arr = self._paged_klines([h + "/fapi/v1/klines" for h in FAPI], sym, "1d", DAY)
        if len(arr["t"]):
            self._save_arr(p, arr)
        return arr

    def funding(self, sym) -> dict:
        """Full funding history {t: ms array, r: rate array}."""
        p = self._path(f"funding_{sym}.npz")
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < 20 * 3600:
            return dict(np.load(p))
        t, r, start = [], [], 0
        for _ in range(100):
            raw = None
            for h in FAPI:
                raw = self._get(f"{h}/fapi/v1/fundingRate?symbol={sym}&startTime={start}&limit=1000", tries=2)
                if raw is not None:
                    break
            got = json.loads(raw) if raw else []
            if not got:
                break
            t += [int(x["fundingTime"]) for x in got]
            r += [float(x["fundingRate"]) for x in got]
            if len(got) < 1000:
                break
            start = t[-1] + 1
        if not t:                                       # REST blocked: monthly files
            keys = sorted(k for k in self.bn._s3_keys(f"data/futures/um/monthly/fundingRate/{sym}/") if k.endswith(".zip"))
            for k in keys:
                raw = self._get(f"{VISION}/{k}", binary=True)
                if not raw:
                    continue
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    for name in z.namelist():
                        for line in z.read(name).decode().splitlines():
                            q = line.split(",")
                            if q and q[0].isdigit():
                                t.append(int(q[0]))
                                r.append(float(q[-1]))
        arr = {"t": np.array(t, np.int64), "r": np.array(r, float)}
        if len(t):
            order = np.argsort(arr["t"])
            arr = {k: v[order] for k, v in arr.items()}
            self._save_arr(p, arr)
        return arr

    # ------------------------------------------------------------------ Binance spot
    def spot_hours(self, sym) -> dict:
        p = self._path(f"spot1h_{sym}.npz")
        have = dict(np.load(p)) if os.path.exists(p) else None
        if have is not None and time.time() - os.path.getmtime(p) < 20 * 3600:
            return have
        arr = self._paged_klines([h + "/api/v3/klines" for h in ("https://api.binance.com", "https://data-api.binance.vision")],
                                 sym, "1h", H)
        if len(arr["t"]):
            self._save_arr(p, arr)
        return arr

    def spot_month_hours(self, sym, ym: str) -> dict:
        """Hourly candles of one month (YYYY-MM), for coins that may since have been delisted."""
        p = self._path(f"spotm_{sym}_{ym}.npz")
        if os.path.exists(p):
            return dict(np.load(p))
        y, m = map(int, ym.split("-"))
        start = int(datetime(y, m, 1, tzinfo=timezone.utc).timestamp() * 1000)
        rows = self._klines([h + "/api/v3/klines" for h in ("https://api.binance.com", "https://data-api.binance.vision")],
                            sym, "1h", start) or []
        rows = [r for r in rows if int(r[0]) < start + 32 * DAY]
        if not rows:
            rows = self._zip_rows([f"data/spot/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip"])
        arr = Binance._rows_to_arrays(rows)
        self._save_arr(p, arr)
        return arr

    def delistings(self) -> list:
        """[(announcement ms, [base tickers])] from Binance's delisting announcements."""
        def fetch():
            out = []
            for page in range(1, 40):
                raw = self._get(CMS.format(page=page), headers={"User-Agent": "Mozilla/5.0", "clienttype": "web"})
                if not raw:
                    break
                try:
                    data = json.loads(raw)["data"]["catalogs"][0]["articles"]
                except (ValueError, KeyError, IndexError, TypeError):
                    break
                if not data:
                    break
                for a in data:
                    bases = parse_delist_title(a.get("title", ""))
                    if bases and a.get("releaseDate"):
                        out.append([int(a["releaseDate"]), bases])
            return out or None
        return self._cached_json("delistings.json", fetch, max_age=86400) or []

    # ------------------------------------------------------------------ Hyperliquid
    def hl_coins(self) -> list:
        meta = self._cached_json("hl_meta.json", lambda: self._post_hl({"type": "meta"}), max_age=86400) or {}
        return [u["name"] for u in meta.get("universe", [])]

    def hl_daily(self, coin) -> dict:
        p = self._path(f"hl1d_{coin}.npz")
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < 20 * 3600:
            return dict(np.load(p))
        rows = self._post_hl({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": 0,
                                                                 "endTime": int(time.time() * 1000)}}) or []
        done = [r for r in rows if int(r["t"]) + DAY <= time.time() * 1000]
        arr = {"t": np.array([int(r["t"]) for r in done], np.int64), "o": np.array([float(r["o"]) for r in done]),
               "h": np.array([float(r["h"]) for r in done]), "c": np.array([float(r["c"]) for r in done])}
        self._save_arr(p, arr)
        return arr

    def hl_funding(self, coin, t0, t1) -> float | None:
        def fetch():
            total, start = 0.0, int(t0)
            for _ in range(30):
                rows = self._post_hl({"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": int(t1)})
                if rows is None:
                    return None
                rows = [r for r in rows if t0 < float(r["time"]) <= t1]
                total += sum(float(r["fundingRate"]) for r in rows)
                if len(rows) < 500:
                    break
                start = int(max(float(r["time"]) for r in rows)) + 1
            return [total]
        v = self._cached_json(f"hlf_{coin}_{int(t0)}_{int(t1)}.json", fetch)
        return None if v is None else float(v[0])

    # ------------------------------------------------------------------ SEC
    def _sec(self, url, binary=False):
        if not self.sec_agent:
            return None
        return self._get(url, headers={"User-Agent": self.sec_agent}, binary=binary)

    def insider_purchases(self, first_year=2016) -> list:
        """Open-market insider PURCHASES (Form 4 code P): [(filing yyyymmdd, ticker, owner id, value $, is_ceo_cfo)]."""
        now = datetime.now(timezone.utc)
        out = []
        for y in range(first_year, now.year + 1):
            for q in range(1, 5):
                if (y, q) > (now.year, (now.month - 1) // 3 + 1):
                    break
                name = f"insider_{y}q{q}.json"
                current = (y, q) == (now.year, (now.month - 1) // 3 + 1)
                rows = self._cached_json(name, lambda: self._insider_quarter(y, q),
                                         max_age=86400 if current else None)
                out += [tuple(r) for r in (rows or [])]
        return out

    def _insider_quarter(self, y, q):
        url = f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
        raw = self._sec(url, binary=True)
        if not raw:
            return None
        z = zipfile.ZipFile(io.BytesIO(raw))
        files = {n.split("/")[-1].upper(): n for n in z.namelist()}

        def table(name):
            f = files.get(name)
            if not f:
                return []
            text = z.read(f).decode("utf-8", "replace")
            return list(csv.DictReader(io.StringIO(text), delimiter="\t"))

        subs = {r["ACCESSION_NUMBER"]: r for r in table("SUBMISSION.TSV")}
        owners = {}
        for r in table("REPORTINGOWNER.TSV"):
            owners.setdefault(r["ACCESSION_NUMBER"], []).append(r)
        out = []
        for r in table("NONDERIV_TRANS.TSV"):
            if r.get("TRANS_CODE") != "P" or r.get("TRANS_ACQUIRED_DISP_CD") != "A":
                continue
            s = subs.get(r["ACCESSION_NUMBER"])
            if not s or s.get("DOCUMENT_TYPE", "4") not in ("4", "4/A"):
                continue
            tick = (s.get("ISSUERTRADINGSYMBOL") or "").strip().upper()
            if not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", tick):
                continue
            try:
                value = float(r.get("TRANS_SHARES") or 0) * float(r.get("TRANS_PRICEPERSHARE") or 0)
            except ValueError:
                continue
            fd = _sec_date(s.get("FILING_DATE", ""))
            if not fd or value <= 0:
                continue
            own = owners.get(r["ACCESSION_NUMBER"], [{}])[0]
            title = (own.get("RPTOWNER_TITLE") or "").upper()
            ceo_cfo = bool(re.search(r"\b(CEO|CFO|CHIEF EXECUTIVE|CHIEF FINANCIAL)\b", title))
            out.append([fd, tick, own.get("RPTOWNERCIK", "?"), value, ceo_cfo])
        return out

    def activist_13d(self, first_year=2016) -> list:
        """Original 13D filings: [(filing yyyymmdd, cik)] (both subject and filer appear; mapping to a ticker
        keeps the listed company)."""
        now = datetime.now(timezone.utc)
        out = []
        for y in range(first_year, now.year + 1):
            for q in range(1, 5):
                if (y, q) > (now.year, (now.month - 1) // 3 + 1):
                    break
                current = (y, q) == (now.year, (now.month - 1) // 3 + 1)
                rows = self._cached_json(f"13d_{y}q{q}.json", lambda: self._index_13d(y, q),
                                         max_age=86400 if current else None)
                out += [tuple(r) for r in (rows or [])]
        return out

    def _index_13d(self, y, q):
        raw = self._sec(f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.idx")
        if not raw:
            return None
        out = []
        for line in raw.splitlines():
            if line.startswith("SC 13D ") or line.startswith("SCHEDULE 13D "):
                if "/A" in line[:20]:
                    continue
                m = re.search(r"\s(\d{1,10})\s+(\d{4}-\d{2}-\d{2})\s", line)
                if m:
                    out.append([int(m.group(2).replace("-", "")), int(m.group(1))])
        return out

    def cik_tickers(self) -> dict:
        raw = self._cached_json("company_tickers.json",
                                lambda: json.loads(self._sec("https://www.sec.gov/files/company_tickers.json") or "null"),
                                max_age=7 * 86400) or {}
        return {int(v["cik_str"]): str(v["ticker"]).upper().replace("-", ".") for v in raw.values()}


def parse_delist_title(title: str) -> list:
    """'Binance Will Delist ABC, DEF and GHI on 2024-05-10' -> ['ABC', 'DEF', 'GHI']."""
    m = re.search(r"\bWill Delist\s+(.+?)(?:\s+on\s+\d{4}-\d{2}-\d{2}|\s*$)", title, re.I)
    if not m:
        return []
    part = re.split(r"\s+(?:on|from|in)\s", m.group(1))[0]
    names = re.split(r",\s*|\s+and\s+|\s*&\s*", part)
    return [n.strip().upper() for n in names if re.fullmatch(r"[A-Za-z0-9]{2,12}", n.strip())]


def _sec_date(s: str):
    s = s.strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            d = datetime.strptime(s, fmt)
            return d.year * 10000 + d.month * 100 + d.day
        except ValueError:
            continue
    return None
