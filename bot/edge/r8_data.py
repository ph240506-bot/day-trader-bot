"""Round 8 data: ASX dividends (Yahoo), ASIC short positions, Binance stablecoin minutes and delisting
announcements, AFL/NRL odds (aussportsbetting.com). All free. Cached under journal/edge_cache/r8/."""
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
from datetime import date, datetime, timedelta, timezone

import numpy as np

YAHOO_DIV = ("https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={a}&period2={b}"
             "&interval=1d&events=div")
ASIC_URLS = ["https://download.asic.gov.au/short-selling/RR{d}-001-SSDailyAggShortPos.csv",
             "https://asic.gov.au/Reports/Daily/{y}/{m}/RR{d}-001-SSDailyAggShortPos.csv"]
VISION = "https://data.binance.vision"
CMS_URLS = ["https://www.binance.com/bapi/apex/v1/public/apex/cms/article/list/query"
            "?type=1&catalogId=161&pageNo={page}&pageSize=20",
            "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
            "?type=1&catalogId=161&pageNo={page}&pageSize=50"]
ASB = "https://www.aussportsbetting.com/historical_data/{sport}.xlsx"
UA = {"User-Agent": "Mozilla/5.0 (research; edge search)"}


class R8Data:
    def __init__(self, cache, log=print, sleep=time.sleep):
        self.dir = os.path.join(cache, "r8")
        os.makedirs(self.dir, exist_ok=True)
        self.log, self.sleep = log, sleep
        self.notes = []

    # ---------------------------------------------------------------- plumbing
    def _path(self, name):
        return os.path.join(self.dir, name)

    def _get(self, url, binary=False, headers=None, tries=3, pause=0.15):
        for k in range(tries):
            try:
                self.sleep(pause)
                req = urllib.request.Request(url, headers={**UA, **(headers or {})})
                with urllib.request.urlopen(req, timeout=60) as r:
                    raw = r.read()
                    return raw if binary else raw.decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code in (400, 403, 404, 410):
                    return None
                self.sleep(2 * (k + 1))
            except Exception:
                self.sleep(2 * (k + 1))
        return None

    def _cached(self, name, fn, max_age=None):
        p = self._path(name)
        if os.path.exists(p) and (max_age is None or time.time() - os.path.getmtime(p) < max_age):
            with open(p) as f:
                return json.load(f)
        val = fn()
        if val is not None:
            with open(p, "w") as f:
                json.dump(val, f)
        return val

    # ---------------------------------------------------------------- ASX dividends (Yahoo)
    def asx_divs(self, code, start=datetime(2012, 1, 1, tzinfo=timezone.utc)):
        """-> {"days": [yyyymmdd], "open": [...], "close": [...], "divs": {ex yyyymmdd: amount}} (split-adjusted,
        NOT dividend-adjusted, so the ex-dividend drop is visible)."""
        def get():
            raw = self._get(YAHOO_DIV.format(sym=urllib.parse.quote(code + ".AX"), a=int(start.timestamp()),
                                             b=int(time.time())), pause=0.4)
            return parse_yahoo_divs(raw) if raw else None
        return self._cached(f"div_{code}.json", get, max_age=7 * 86400) or {}

    # ---------------------------------------------------------------- ASIC short positions
    def asic_day(self, d: date):
        """{code: % of shares shorted} for one position date, or None if no file that day."""
        name = f"asic_{d:%Y%m%d}.json"
        p = self._path(name)
        if os.path.exists(p):
            with open(p) as f:
                v = json.load(f)
            return v or None
        out = None
        for u in ASIC_URLS:
            raw = self._get(u.format(d=f"{d:%Y%m%d}", y=f"{d:%Y}", m=f"{d:%m}"), binary=True, tries=2)
            if raw:
                out = parse_asic(raw)
                if out:
                    break
        if d < date.today() - timedelta(days=10):
            with open(p, "w") as f:
                json.dump(out or {}, f)
        return out

    def asic_monthly(self, first=date(2012, 1, 1)):
        """[(position date, {code: pct})], one file per month: the last one at least 7 days before month-end
        (ASIC publishes a few business days after the position date)."""
        out = []
        y, m = first.year, first.month
        today = date.today()
        while (y, m) <= (today.year, today.month):
            nxt = date(y + (m == 12), m % 12 + 1, 1)
            d = nxt - timedelta(days=8)
            got = None
            for _ in range(6):
                if d.weekday() < 5:
                    got = self.asic_day(d)
                    if got:
                        break
                d -= timedelta(days=1)
            if got and nxt <= today:
                out.append((d, got))
            y, m = nxt.year, nxt.month
        self.log(f"    ASIC short positions: {len(out)} monthly files")
        return out

    # ---------------------------------------------------------------- Binance stablecoins (1-minute)
    def _s3_keys(self, prefix):
        keys, marker = [], ""
        for _ in range(50):
            url = f"https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix={prefix}" + (
                f"&marker={urllib.parse.quote(marker)}" if marker else "")
            raw = self._get(url)
            if not raw:
                break
            got = re.findall(r"<Key>([^<]+)</Key>", raw)
            keys += got
            if "<IsTruncated>true</IsTruncated>" not in raw or not got:
                break
            marker = got[-1]
        return sorted(k for k in keys if k.endswith(".zip"))

    def stable_minutes(self, sym):
        """{t: ms, l: low, h: high, c: close} 1-minute bars for a Binance spot pair, month by month."""
        p = self._path(f"st1m_{sym}.npz")
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < 20 * 86400:
            return dict(np.load(p))
        T, L, H, C = [], [], [], []
        keys = self._s3_keys(f"data/spot/monthly/klines/{sym}/1m/")
        for k in keys:
            raw = self._get(f"{VISION}/{k}", binary=True)
            if not raw:
                continue
            t, lo, hi, c = parse_kline_zip(raw)
            T.append(t), L.append(lo), H.append(hi), C.append(c)
        arr = {"t": np.concatenate(T) if T else np.array([], np.int64), "l": np.concatenate(L) if L else np.array([]),
               "h": np.concatenate(H) if H else np.array([]), "c": np.concatenate(C) if C else np.array([])}
        if len(arr["t"]):
            np.savez_compressed(p, **arr)
        self.log(f"    {sym}: {len(arr['t']):,} minutes from {len(keys)} monthly files")
        return arr

    def spot_daily(self, sym):
        """{t: ms, o, c} daily candles from Binance's monthly archive (includes delisted coins)."""
        p = self._path(f"sp1d_{sym}.npz")
        if os.path.exists(p) and time.time() - os.path.getmtime(p) < 20 * 86400:
            return dict(np.load(p))
        T, O, C = [], [], []
        for k in self._s3_keys(f"data/spot/monthly/klines/{sym}/1d/"):
            raw = self._get(f"{VISION}/{k}", binary=True)
            if raw:
                for row in _zip_lines(raw):
                    T.append(_ms(row[0])), O.append(float(row[1])), C.append(float(row[4]))
        arr = {"t": np.array(T, np.int64), "o": np.array(O), "c": np.array(C)}
        np.savez_compressed(p, **arr)
        return arr

    # ---------------------------------------------------------------- Binance delistings
    def delistings(self):
        """[(announcement ms, delisting yyyymmdd or 0, [bases])]."""
        def get():
            for tmpl in CMS_URLS:
                out = []
                for page in range(1, 60):
                    raw = self._get(tmpl.format(page=page), headers={"clienttype": "web", "lang": "en"})
                    if not raw:
                        break
                    try:
                        arts = json.loads(raw)["data"]["catalogs"][0]["articles"]
                    except (ValueError, KeyError, IndexError, TypeError):
                        break
                    if not arts:
                        break
                    for a in arts:
                        bases, when = parse_delist(a.get("title", ""))
                        if bases and a.get("releaseDate"):
                            out.append([int(a["releaseDate"]), when, bases])
                if out:
                    return out
            return None
        got = self._cached("delistings.json", get, max_age=86400)
        if not got:
            self.notes.append("Binance's announcement list didn't respond from here: delisting test skipped.")
        return got or []

    # ---------------------------------------------------------------- AFL / NRL odds
    def footy(self, sport):
        """aussportsbetting.com history -> [(yyyymmdd, home won 1/0/None draw, home odds, away odds)]."""
        p = self._path(f"{sport}.xlsx")
        if not os.path.exists(p) or time.time() - os.path.getmtime(p) > 7 * 86400:
            raw = self._get(ASB.format(sport=sport), binary=True)
            if raw:
                with open(p, "wb") as f:
                    f.write(raw)
        if not os.path.exists(p):
            self.notes.append(f"{sport.upper()} odds file didn't download.")
            return []
        try:
            import openpyxl
        except ImportError:
            self.notes.append("openpyxl missing (run botupdate so the container rebuilds): AFL/NRL skipped.")
            return []
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        return parse_footy_rows(list(wb.worksheets[0].iter_rows(values_only=True)))


# ---------------------------------------------------------------- parsers (pure, tested on real formats)
def parse_yahoo_divs(raw):
    r = (json.loads(raw).get("chart", {}).get("result") or [None])[0]
    if not r or not r.get("timestamp"):
        return None
    tz = r.get("meta", {}).get("gmtoffset", 36000)
    q = r["indicators"]["quote"][0]
    days, opens, closes = [], [], []
    for t, o, c in zip(r["timestamp"], q.get("open") or [], q.get("close") or []):
        if o and c:
            days.append(int(datetime.fromtimestamp(t + tz, tz=timezone.utc).strftime("%Y%m%d")))
            opens.append(float(o)), closes.append(float(c))
    divs = {}
    for v in (r.get("events", {}).get("dividends") or {}).values():
        d = int(datetime.fromtimestamp(int(v["date"]) + tz, tz=timezone.utc).strftime("%Y%m%d"))
        divs[str(d)] = divs.get(str(d), 0.0) + float(v["amount"])
    return {"days": days, "open": opens, "close": closes, "divs": divs}


def parse_asic(raw: bytes):
    """ASIC aggregated short positions file (UTF-16 or UTF-8, tab or comma) -> {code: pct short}."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or raw[1:2] == b"\x00":
        text = raw.decode("utf-16", "replace")
    else:
        text = raw.decode("utf-8-sig", "replace")
    out = {}
    for line in text.splitlines():
        cells = [c.strip().strip('"') for c in (line.split("\t") if "\t" in line else next(csv.reader([line]), []))]
        code = next((c for c in cells[1:3] if re.fullmatch(r"[A-Z0-9]{3,4}", c)), None)
        if not code:
            continue
        try:
            pct = float(cells[-1].replace(",", ""))
        except (ValueError, IndexError):
            continue
        if 0 <= pct <= 100:
            out[code[:3] if len(code) == 3 else code] = pct
    return out if len(out) >= 50 else None


def _zip_lines(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            for line in z.read(name).decode().splitlines():
                parts = line.split(",")
                if parts and parts[0].strip().isdigit():
                    yield parts


def _ms(x):
    v = int(x)
    return v // 1000 if v > 10 ** 14 else v          # Binance switched spot archives to microseconds in 2025


def parse_kline_zip(raw):
    t, lo, hi, c = [], [], [], []
    for p in _zip_lines(raw):
        t.append(_ms(p[0])), hi.append(float(p[2])), lo.append(float(p[3])), c.append(float(p[4]))
    return np.array(t, np.int64), np.array(lo), np.array(hi), np.array(c)


def parse_delist(title):
    """'Binance Will Delist ABC, DEF and GHI on 2024-05-10' -> (['ABC','DEF','GHI'], 20240510)."""
    m = re.search(r"\bWill Delist\s+(.+?)(?:\s+on\s+(\d{4})-(\d{2})-(\d{2})|\s*$)", title or "", re.I)
    if not m:
        return [], 0
    names = re.split(r",\s*|\s+and\s+|\s*&\s*", m.group(1))
    bases = [n.strip().upper() for n in names if re.fullmatch(r"[A-Za-z0-9]{2,12}", n.strip())]
    when = int(m.group(2) + m.group(3) + m.group(4)) if m.group(2) else 0
    return bases, when


def _num(x):
    try:
        v = float(x)
        return v if v > 1.0 else None
    except (TypeError, ValueError):
        return None


def parse_footy_rows(rows):
    head_i = next((i for i, r in enumerate(rows[:10]) if r and any(str(c).strip() == "Home Team" for c in r if c)), None)
    if head_i is None:
        return []
    head = [str(c).strip() if c is not None else "" for c in rows[head_i]]
    col = {n: i for i, n in enumerate(head)}

    def pick(*names):
        return next((col[n] for n in names if n in col), None)
    di, hs, as_ = pick("Date"), pick("Home Score"), pick("Away Score")
    ho, ao = pick("Home Odds Close", "Home Odds"), pick("Away Odds Close", "Away Odds")
    if None in (di, hs, as_, ho, ao):
        return []
    out = []
    for r in rows[head_i + 1:]:
        if not r or r[di] is None:
            continue
        d = r[di]
        if isinstance(d, datetime):
            day = int(d.strftime("%Y%m%d"))
        else:
            try:
                day = int(datetime.strptime(str(d)[:10], "%Y-%m-%d").strftime("%Y%m%d"))
            except ValueError:
                continue
        h, a = _num(r[ho]), _num(r[ao])
        try:
            s1, s2 = float(r[hs]), float(r[as_])
        except (TypeError, ValueError):
            continue
        if h and a:
            out.append((day, None if s1 == s2 else int(s1 > s2), h, a))
    return out
