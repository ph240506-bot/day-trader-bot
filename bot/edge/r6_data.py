"""Round 6 data (all free): SEC full-text search + filing documents, SEC quarterly form indexes, Alpaca raw vs
split-adjusted daily bars (to find reverse splits), USAspending contract awards, Yahoo daily prices for ASX
stocks and the ASX company list, and full Hyperliquid funding histories."""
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

FTS = "https://efts.sec.gov/LATEST/search-index?q={q}&forms={forms}&startdt={s}&enddt={e}&from={frm}"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{file}"
FORM_IDX = "https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.idx"
ALPACA_BARS = "https://data.alpaca.markets/v2/stocks/bars"
USASPENDING = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={a}&period2={b}&interval=1d&events=split"
ASX_LISTS = ["https://www.asx.com.au/asx/research/ASXListedCompanies.csv",
             "https://asx.api.markitdigital.com/asx-research/1.0/companies/directory/file"]


class R6Data:
    def __init__(self, cache, log=print, sec_agent="", alpaca=("", ""), sleep=time.sleep):
        self.dir = os.path.join(cache, "r6")
        os.makedirs(self.dir, exist_ok=True)
        self.log, self.sec_agent, self.alpaca, self.sleep = log, sec_agent, alpaca, sleep
        self.failures, self.notes = [], []

    def _path(self, name):
        return os.path.join(self.dir, re.sub(r"[^A-Za-z0-9_.\-]", "_", name))

    def _req(self, url, body=None, headers=None, tries=3, pause=0.12, binary=False):
        last = None
        for k in range(tries):
            try:
                self.sleep(pause)
                h = {"User-Agent": "day-trader-bot research", **(headers or {})}
                data = None
                if body is not None:
                    data = json.dumps(body).encode()
                    h["Content-Type"] = "application/json"
                with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=90) as r:
                    raw = r.read()
                return raw if binary else raw.decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                last = e
                if e.code in (400, 401, 403):
                    break
            except Exception as e:
                last = e
            self.sleep(2 * (k + 1))
        self.failures.append(f"{url[:70]}: {str(last)[:60]}")
        return None

    def _cached(self, name, fn, max_age=None):
        p = self._path(name)
        if os.path.exists(p) and (max_age is None or time.time() - os.path.getmtime(p) < max_age):
            return json.load(open(p))
        v = fn()
        if v is not None:
            json.dump(v, open(p, "w"))
        return v

    def _sec(self, url):
        if not self.sec_agent:
            raise RuntimeError("SEC_CONTACT_EMAIL isn't set in .env")
        return self._req(url, headers={"User-Agent": self.sec_agent}, pause=0.15)

    # ---------------------------------------------------------------- SEC full-text search
    def fts(self, query, forms, first_year=2016):
        """Every filing matching `query` (phrase search, quotes included) in `forms`, year by year (each
        request returns 100 hits). [{adsh, file, cik, name, date (yyyymmdd), form}]"""
        out = []
        this_year = date.today().year
        for y in range(first_year, this_year + 1):
            def year():
                rows, frm = [], 0
                while frm < 2000:
                    raw = self._sec(FTS.format(q=urllib.parse.quote(query), forms=urllib.parse.quote(forms),
                                               s=f"{y}-01-01", e=f"{y}-12-31", frm=frm))
                    if not raw:
                        break
                    hits = json.loads(raw).get("hits", {}).get("hits", [])
                    for h in hits:
                        src = h.get("_source", {})
                        adsh, _, file = h.get("_id", ":").partition(":")
                        if src.get("ciks"):
                            rows.append({"adsh": adsh, "file": file, "cik": int(src["ciks"][0]),
                                         "name": (src.get("display_names") or [""])[0],
                                         "date": int(str(src.get("file_date", "0000-00-00")).replace("-", "")),
                                         "form": src.get("form") or src.get("file_type", "")})
                    if len(hits) < 100:
                        break
                    frm += 100
                return rows
            out += self._cached(f"fts_{query}_{forms}_{y}.json", year, max_age=86400 if y == this_year else None) or []
        return out

    def doc_text(self, cik, adsh, file, limit=400_000):
        """A filing document as plain text (cached)."""
        def get():
            raw = self._sec(ARCHIVE.format(cik=cik, folder=adsh.replace("-", ""), file=file))
            if raw is None:
                return None
            txt = re.sub(r"<[^>]+>", " ", raw[:limit])
            return re.sub(r"\s+", " ", html.unescape(txt))
        return self._cached(f"doc_{adsh}_{file}.json", get) or ""

    def form_filings(self, form, first_year=2016):
        """Original filings of `form` from the quarterly indexes: [(yyyymmdd, cik)]."""
        now = datetime.now(timezone.utc)
        out = []
        for y in range(first_year, now.year + 1):
            for q in range(1, 5):
                if (y, q) > (now.year, (now.month - 1) // 3 + 1):
                    break
                cur = (y, q) == (now.year, (now.month - 1) // 3 + 1)

                def get():
                    raw = self._sec(FORM_IDX.format(y=y, q=q))
                    if not raw:
                        return None
                    rows = []
                    for line in raw.splitlines():
                        if line.startswith(form + " "):
                            m = re.search(r"\s(\d{1,10})\s+(\d{4}-\d{2}-\d{2})\s", line)
                            if m:
                                rows.append([int(m.group(2).replace("-", "")), int(m.group(1))])
                    return rows
                out += [tuple(r) for r in (self._cached(f"idx_{form}_{y}q{q}.json", get,
                                                        max_age=86400 if cur else None) or [])]
        return out

    def company_titles(self):
        """{cik: (ticker, company title)} from SEC's company_tickers.json."""
        raw = self._cached("company_tickers.json",
                           lambda: json.loads(self._sec("https://www.sec.gov/files/company_tickers.json") or "null"),
                           max_age=7 * 86400) or {}
        return {int(v["cik_str"]): (str(v["ticker"]).upper().replace("-", "."), str(v["title"])) for v in raw.values()}

    # ---------------------------------------------------------------- Alpaca raw vs split-adjusted
    def daily_raw_adj(self, sym, start, end):
        """{day: (raw open, raw close, split-adjusted close)} from Alpaca (data only)."""
        def get():
            out = {}
            for adj in ("raw", "split"):
                token = None
                for _ in range(20):
                    q = {"symbols": sym, "timeframe": "1Day", "start": start, "end": end, "limit": 10000,
                         "adjustment": adj, "feed": "sip"}
                    if token:
                        q["page_token"] = token
                    raw = self._req(ALPACA_BARS + "?" + urllib.parse.urlencode(q),
                                    headers={"APCA-API-KEY-ID": self.alpaca[0], "APCA-API-SECRET-KEY": self.alpaca[1]},
                                    pause=0.3)
                    if not raw:
                        break
                    j = json.loads(raw)
                    for b in (j.get("bars") or {}).get(sym, []):
                        d = b["t"][:10].replace("-", "")
                        out.setdefault(d, {})[adj] = (b["o"], b["c"])
                    token = j.get("next_page_token")
                    if not token:
                        break
            return {d: [v["raw"][0], v["raw"][1], v["split"][1]] for d, v in out.items() if "raw" in v and "split" in v}
        return {int(k): tuple(v) for k, v in (self._cached(f"rawadj_{sym}_{start}_{end}.json", get) or {}).items()}

    # ---------------------------------------------------------------- USAspending
    def contract_awards(self, first_fy=2016, min_amount=25e6):
        """Big federal contract awards: [(start yyyymmdd, recipient name, amount $)]."""
        today = date.today()
        out = []
        for fy in range(first_fy, today.year + 2):
            a, b = date(fy - 1, 10, 1), min(date(fy, 9, 30), today)
            if a > today:
                break

            def get():
                rows, page = [], 1
                while page <= 200:
                    body = {"filters": {"award_type_codes": ["A", "B", "C", "D"],
                                        "time_period": [{"start_date": a.isoformat(), "end_date": b.isoformat()}],
                                        "award_amounts": [{"lower_bound": min_amount}]},
                            "fields": ["Award ID", "Recipient Name", "Start Date", "Award Amount"],
                            "page": page, "limit": 100, "sort": "Award Amount", "order": "desc"}
                    raw = self._req(USASPENDING, body=body, pause=0.3)
                    if not raw:
                        break
                    j = json.loads(raw)
                    for r in j.get("results", []):
                        sd = (r.get("Start Date") or "")[:10]
                        if re.match(r"\d{4}-\d{2}-\d{2}", sd) and r.get("Recipient Name"):
                            rows.append([int(sd.replace("-", "")), r["Recipient Name"], float(r.get("Award Amount") or 0)])
                    if not j.get("page_metadata", {}).get("hasNext"):
                        break
                    page += 1
                return rows
            cur = fy >= today.year
            out += [tuple(r) for r in (self._cached(f"awards_fy{fy}.json", get, max_age=86400 if cur else None) or [])]
            self.log(f"    USAspending FY{fy}: {len(out)} awards so far")
        return out

    # ---------------------------------------------------------------- ASX
    def asx_codes(self):
        def get():
            for url in ASX_LISTS:
                raw = self._req(url)
                if raw and "," in raw:
                    codes = set()
                    for line in raw.splitlines():
                        for cell in line.split(",")[:3]:
                            c = cell.strip().strip('"')
                            if re.fullmatch(r"[A-Z0-9]{3}", c):
                                codes.add(c)
                                break
                    if len(codes) > 500:
                        return sorted(codes)
            return None
        codes = self._cached("asx_codes.json", get, max_age=7 * 86400)
        if not codes:
            raise RuntimeError("couldn't download the ASX company list")
        return codes

    def yahoo_daily(self, sym, start=datetime(2015, 1, 1, tzinfo=timezone.utc)):
        """{day: (adjusted close, volume)} for a Yahoo symbol (e.g. 'BHP.AX')."""
        def get():
            raw = self._req(YAHOO.format(sym=urllib.parse.quote(sym), a=int(start.timestamp()),
                                         b=int(time.time())), pause=0.4)
            if not raw:
                return {}
            r = (json.loads(raw).get("chart", {}).get("result") or [None])[0]
            if not r or not r.get("timestamp"):
                return {}
            ind = r.get("indicators", {})
            adj = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
            vol = ind["quote"][0].get("volume") or [0] * len(adj)
            tz = r.get("meta", {}).get("gmtoffset", 36000)
            out = {}
            for t, c, v in zip(r["timestamp"], adj, vol):
                if c:
                    d = datetime.fromtimestamp(t + tz, tz=timezone.utc).strftime("%Y%m%d")
                    out[d] = [float(c), float(v or 0)]
            return out
        return {int(k): tuple(v) for k, v in (self._cached(f"yh_{sym}.json", get, max_age=7 * 86400) or {}).items()}

    # ---------------------------------------------------------------- Hyperliquid funding history
    def hl_funding_series(self, post_hl, coin, start_ms=1672531200000):
        """Full hourly funding history {t: ms array, r: rates} for a Hyperliquid coin (from 2023)."""
        def get():
            rows, s = {}, start_ms
            now = int(time.time() * 1000)
            for _ in range(400):
                got = post_hl({"type": "fundingHistory", "coin": coin, "startTime": s, "endTime": now})
                if not got:
                    break
                for x in got:
                    rows[int(x["time"])] = float(x["fundingRate"])
                if len(got) < 500:
                    break
                s = int(got[-1]["time"]) + 1
            return [[t, rows[t]] for t in sorted(rows)]
        rows = self._cached(f"hlfund_{coin}.json", get, max_age=20 * 3600) or []
        return {"t": np.array([r[0] for r in rows], np.int64), "r": np.array([r[1] for r in rows], float)}
