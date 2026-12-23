"""Round 5 data: all free, no keys.

  Open-Meteo archive   daily temperatures + hourly soil temperature (ERA5 reanalysis) for any lat/lon
  Coinbase Exchange    hourly BTC-USD candles (to compare with Binance's BTC-USDT)
  Wikipedia            the S&P 500 constituents table (ticker -> article), its "selected changes" table,
                       and daily page views per article (Wikimedia REST API)
  FINRA                daily short-sale volume files (Reg SHO), consolidated NMS
  US Treasury          auction dates (fiscaldata.treasury.gov)
"""
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

import numpy as np

UA = {"User-Agent": "day-trader-bot research (personal project)"}
WIKI_SP = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
PAGEVIEWS = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
             "{a}/daily/20150701/{end}")
METEO = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=2015-01-01"
         "&end_date={end}&daily=temperature_2m_mean,temperature_2m_max&hourly=soil_temperature_0_to_7cm"
         "&timezone=America%2FChicago")
CB = "https://api.exchange.coinbase.com/products/{p}/candles?granularity=3600&start={s}&end={e}"
FINRA = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d}.txt"
AUCTIONS = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
            "?filter=security_type:in:(Note,Bond),auction_date:gte:2015-06-01&page[size]=10000&page[number]={n}")
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}


class R5Data:
    def __init__(self, cache, log=print, sleep=time.sleep):
        self.dir = os.path.join(cache, "r5")
        os.makedirs(self.dir, exist_ok=True)
        self.log, self.sleep = log, sleep
        self.failures = []
        self.notes = []

    def _path(self, name):
        return os.path.join(self.dir, name)

    def _get(self, url, binary=False, tries=3, pause=0.1):
        last = None
        for k in range(tries):
            try:
                self.sleep(pause)
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                    raw = r.read()
                return raw if binary else raw.decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                last = e
                if e.code in (400, 401, 403, 451):
                    break
            except Exception as e:
                last = e
            self.sleep(2 * (k + 1))
        self.failures.append(f"{url[:70]}: {str(last)[:60]}")
        return None

    def _fresh(self, p, hours=20):
        return os.path.exists(p) and time.time() - os.path.getmtime(p) < hours * 3600

    # ------------------------------------------------------------------ weather
    def weather(self, name, lat, lon) -> dict:
        """{day: yyyymmdd ints, tmean, tmax (°C), soil (daily mean of hourly 0-7cm soil temp, °C)}."""
        p = self._path(f"wx_{name}.npz")
        if self._fresh(p, 72):
            return dict(np.load(p))
        end = (date.today() - timedelta(days=7)).isoformat()            # archive lags about 5 days
        raw = self._get(METEO.format(lat=lat, lon=lon, end=end))
        if not raw:
            raise RuntimeError(f"Open-Meteo gave nothing for {name}")
        j = json.loads(raw)
        d = j["daily"]
        days = np.array([int(x.replace("-", "")) for x in d["time"]])
        tmean = np.array([np.nan if v is None else v for v in d["temperature_2m_mean"]], float)
        tmax = np.array([np.nan if v is None else v for v in d["temperature_2m_max"]], float)
        h = j.get("hourly", {})
        soil = np.full(len(days), np.nan)
        if h.get("time"):
            hd = np.array([int(x[:10].replace("-", "")) for x in h["time"]])
            hv = np.array([np.nan if v is None else v for v in h["soil_temperature_0_to_7cm"]], float)
            pos = {int(x): i for i, x in enumerate(days)}
            sums, cnt = np.zeros(len(days)), np.zeros(len(days))
            for dd, v in zip(hd, hv):
                i = pos.get(int(dd))
                if i is not None and np.isfinite(v):
                    sums[i] += v
                    cnt[i] += 1
            soil = np.where(cnt >= 18, sums / np.maximum(cnt, 1), np.nan)
        arr = {"day": days, "tmean": tmean, "tmax": tmax, "soil": soil}
        np.savez_compressed(p, **arr)
        return arr

    # ------------------------------------------------------------------ Coinbase
    def coinbase_hours(self, product="BTC-USD", start=datetime(2016, 1, 1, tzinfo=timezone.utc)) -> dict:
        """Hourly candles {t (ms, hour open), o, h, l, c}. Coinbase returns at most 300 per request."""
        p = self._path(f"cb_{product}.npz")
        have = dict(np.load(p)) if os.path.exists(p) else {"t": np.zeros(0, np.int64)}
        if self._fresh(p):
            return have
        rows = {int(t): None for t in []}
        got = {}
        s = start
        if len(have["t"]):
            for i, t in enumerate(have["t"]):
                got[int(t)] = (have["o"][i], have["h"][i], have["l"][i], have["c"][i])
            s = datetime.fromtimestamp(int(have["t"][-1]) / 1000, tz=timezone.utc) + timedelta(hours=1)
        now = datetime.now(timezone.utc)
        n = 0
        while s < now:
            e = min(s + timedelta(hours=299), now)
            raw = self._get(CB.format(p=product, s=s.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      e=e.strftime("%Y-%m-%dT%H:%M:%SZ")), pause=0.25)
            if raw:
                for t, lo, hi, op, cl, _v in json.loads(raw):       # [time, low, high, open, close, volume]
                    got[int(t) * 1000] = (float(op), float(hi), float(lo), float(cl))
            s = e + timedelta(hours=1)
            n += 1
            if n % 50 == 0:
                self.log(f"    Coinbase hourly: {s:%Y-%m}")
        del rows
        t = np.array(sorted(got), np.int64)
        done = t[t + 3_600_000 <= now.timestamp() * 1000]
        v = np.array([got[int(x)] for x in done], float).reshape(-1, 4)
        arr = {"t": done, "o": v[:, 0], "h": v[:, 1], "l": v[:, 2], "c": v[:, 3]}
        if len(done):
            np.savez_compressed(p, **arr)
        return arr

    # ------------------------------------------------------------------ Wikipedia
    def sp500_page(self) -> str:
        p = self._path("sp500.html")
        if self._fresh(p, 72):
            return open(p, encoding="utf-8").read()
        raw = self._get(WIKI_SP)
        if not raw:
            raise RuntimeError("couldn't download the Wikipedia S&P 500 page")
        open(p, "w", encoding="utf-8").write(raw)
        return raw

    def sp500(self):
        """(members {ticker: article title}, changes [(yyyymmdd, added or '', removed or '')]). If the page no
        longer has the change history, additions come from the members' "Date added" column (current members
        only, so stocks added and later removed are missing; removals are unavailable)."""
        cons, changes, added = parse_sp500(self.sp500_page())
        if len(cons) < 300:
            raise RuntimeError(f"couldn't read the S&P 500 members table (got {len(cons)})")
        if not changes:
            changes = sorted((d, t, "") for t, d in added.items() if d >= 20150101)
            self.notes.append("S&P changes table not on the page: additions taken from 'Date added' "
                              "(current members only); removals not available.")
        return cons, changes

    def pageviews(self, article) -> dict:
        """{day: views} for an English Wikipedia article since July 2015."""
        safe = re.sub(r"[^A-Za-z0-9]", "_", article)[:80]
        p = self._path(f"pv_{safe}.json")
        if self._fresh(p, 72):
            return {int(k): v for k, v in json.load(open(p)).items()}
        end = (date.today() - timedelta(days=1)).strftime("%Y%m%d")
        raw = self._get(PAGEVIEWS.format(a=urllib.parse.quote(article, safe=""), end=end), pause=0.05)
        out = {}
        if raw:
            for it in json.loads(raw).get("items", []):
                out[int(it["timestamp"][:8])] = int(it["views"])
        json.dump({str(k): v for k, v in out.items()}, open(p, "w"))
        return out

    # ------------------------------------------------------------------ FINRA short volume
    def short_volume(self, days, symbols) -> dict:
        """{day: {symbol: short volume / total volume}} for the given trading days, cached per day (only the
        symbols asked for are kept)."""
        want = set(symbols)
        p = self._path("finra_short.json")
        store = json.load(open(p)) if os.path.exists(p) else {}
        asked = set(store.get("_symbols", []))
        if not want <= asked:
            store = {"_symbols": sorted(want | asked)}
        todo = [d for d in days if str(d) not in store]
        for i, d in enumerate(todo):
            raw = self._get(FINRA.format(d=d), pause=0.05, tries=2)
            row = {}
            if raw:
                for line in raw.splitlines()[1:]:
                    q = line.split("|")
                    if len(q) >= 5 and q[1] in want:
                        try:
                            tot = float(q[4])
                            if tot > 0:
                                row[q[1]] = float(q[2]) / tot
                        except ValueError:
                            pass
            store[str(d)] = row
            if (i + 1) % 100 == 0:
                self.log(f"    FINRA short volume: {i + 1}/{len(todo)} days")
                json.dump(store, open(p, "w"))
        json.dump(store, open(p, "w"))
        return {int(k): v for k, v in store.items() if k != "_symbols"}

    # ------------------------------------------------------------------ Treasury auctions
    def auctions(self) -> list:
        """[(yyyymmdd, '10y' | '30y')] for 10-year note and 30-year bond auctions (incl. reopenings)."""
        p = self._path("auctions.json")
        if self._fresh(p, 72):
            return [tuple(x) for x in json.load(open(p))]
        out = []
        for n in range(1, 20):
            raw = self._get(AUCTIONS.format(n=n))
            if not raw:
                break
            data = json.loads(raw).get("data", [])
            for r in data:
                kind = auction_kind(r)
                d = r.get("auction_date") or ""
                if kind and re.match(r"\d{4}-\d{2}-\d{2}", d):
                    out.append((int(d[:10].replace("-", "")), kind))
            if len(data) < 10000:
                break
        out = sorted(set(out))
        if not out:
            raise RuntimeError("no Treasury auctions came back")
        json.dump(out, open(p, "w"))
        return out


def auction_kind(r: dict):
    """'10y' / '30y' from an auction record; reopenings are labelled like '9-Year 10-Month'."""
    term = (r.get("original_security_term") or r.get("security_term") or "").lower()
    m = re.match(r"(\d+)-year", term)
    if not m:
        return None
    yrs = int(m.group(1))
    if yrs in (9, 10):
        return "10y"
    if yrs in (29, 30):
        return "30y"
    return None


# ------------------------------------------------------------------ Wikipedia parsing (no lxml needed)
def _cells(row_html):
    cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, flags=re.S)
    return cells


def _text(cell):
    return html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()


def _table(page, table_id):
    """A table by id; if Wikipedia renamed the ids, fall back to the page's wikitables in order
    (the first is the constituents list, the second the changes)."""
    m = re.search(r'<table[^>]*id="' + table_id + r'"[^>]*>(.*?)</table>', page, flags=re.S)
    if m:
        return m.group(1)
    tables = re.findall(r'<table[^>]*class="[^"]*wikitable[^"]*"[^>]*>(.*?)</table>', page, flags=re.S)
    k = {"constituents": 0, "changes": 1}.get(table_id, 99)
    return tables[k] if k < len(tables) else ""


def _date(s):
    m = re.match(r"([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", s.strip())
    if not m or m.group(1).lower() not in MONTHS:
        return None
    return int(f"{m.group(3)}{MONTHS[m.group(1).lower()]:02d}{int(m.group(2)):02d}")


WIKI_LINK = re.compile(r'href="(?:https?://en\.wikipedia\.org|\.)?/wiki/([^"#?]+)"')


def parse_sp500(page):
    """(members {ticker: article}, changes [(yyyymmdd, added, removed)], added {ticker: yyyymmdd}).
    Links may be relative (/wiki/X) or absolute (https://en.wikipedia.org/wiki/X)."""
    cons, added = {}, {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", _table(page, "constituents"), flags=re.S):
        c = _cells(row)
        if len(c) < 2 or "<th" in row[:20]:
            continue
        tick = _text(c[0]).replace(".", "-")
        link = WIKI_LINK.search(c[1])
        if tick and link and re.fullmatch(r"[A-Z][A-Z\-]{0,6}", tick):
            cons[tick] = urllib.parse.unquote(link.group(1))
            for cell in c[2:]:
                m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", _text(cell)[:10])
                if m:
                    added[tick] = int("".join(m.groups()))
                    break
    changes, cur = [], None
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", _table(page, "changes"), flags=re.S):
        c = _cells(row)
        if not c:
            continue
        d = _date(_text(c[0]))
        if d:
            cur, rest = d, c[1:]
        elif cur:
            rest = c
        else:
            continue
        if len(rest) >= 4:
            add, rem = _text(rest[0]).replace(".", "-"), _text(rest[2]).replace(".", "-")
            changes.append((cur, add if re.fullmatch(r"[A-Z\-]{1,6}", add) else "",
                            rem if re.fullmatch(r"[A-Z\-]{1,6}", rem) else ""))
    return cons, changes, added
