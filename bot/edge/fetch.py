"""Downloads for the edge search, cached in journal/edge_cache so reruns only fetch what's new.

Pace: at most one request batch per second, i.e. roughly 120 requests a minute at worst. Alpaca allows
200 a minute per key, so the live bots keep headroom.
"""
import os
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd


def int_to_date(x: int) -> date:
    return date(int(x) // 10000, int(x) // 100 % 100, int(x) % 100)

CORE = ["SPY", "QQQ", "IWM", "DIA"]
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB"]
CRYPTO = ["BTC/USD", "ETH/USD"]
START = date(2016, 1, 1)
COLS = ["open", "high", "low", "close", "volume", "vwap"]


def save_bars(path: str, df: pd.DataFrame):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = pd.DatetimeIndex(df.index)
    t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    arrays = {"t": t.as_unit("ns").asi8}                      # explicit unit: pandas may hold us or s
    for k in COLS:
        if k in df:
            arrays[k] = df[k].to_numpy(np.float32)          # 7 significant digits: plenty for returns
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_bars(path: str) -> pd.DataFrame:
    z = np.load(path)
    idx = pd.DatetimeIndex(pd.to_datetime(z["t"], unit="ns", utc=True))
    return pd.DataFrame({k: z[k].astype(np.float64) for k in z.files if k != "t"}, index=idx)


def regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep bars starting 9:30-15:59 New York time (what the grids use); saves ~half the disk."""
    if df is None or df.empty:
        return df
    ny = pd.DatetimeIndex(df.index).tz_convert("America/New_York")
    m = ny.hour * 60 + ny.minute
    return df[(m >= 570) & (m < 960)]


def split_symbols(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if df is None or df.empty:
        return {}
    if isinstance(df.index, pd.MultiIndex):
        return {s: g.droplevel(0) for s, g in df.groupby(level=0)}
    return {"": df}


class Fetcher:
    def __init__(self, key: str, secret: str, cache: str, log=print, gap: float = 1.0, paper: bool = True):
        from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
        self.key, self.secret, self.paper = key, secret, paper
        self.stock = StockHistoricalDataClient(key, secret)
        self.crypto = CryptoHistoricalDataClient()
        self.cache, self.log, self.gap = cache, log, gap
        os.makedirs(cache, exist_ok=True)
        self._last = 0.0
        self.end = datetime.now(timezone.utc) - timedelta(minutes=20)     # SIP is free once 15+ min old
        self.failures: list[str] = []

    # ------------------------------------------------------------------ plumbing
    def _pace(self):
        wait = self.gap - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def _get(self, what: str, call):
        for attempt in range(4):
            self._pace()
            try:
                return call()
            except Exception as e:                       # network blips, 5xx, rate limits past the SDK's retries
                msg = str(e)[:120]
                if "forbidden" in msg.lower() or "subscription" in msg.lower():
                    raise
                if attempt == 3:
                    self.log(f"  gave up on {what}: {msg}")
                    self.failures.append(what)
                    return None
                time.sleep(5 * 3 ** attempt)
        return None

    def _stock(self, symbols, timeframe, start, end, adjustment):
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=timeframe, start=start, end=end,
                               feed=DataFeed.SIP, adjustment=Adjustment(adjustment))
        return self.stock.get_stock_bars(req).df

    @staticmethod
    def _tf(minutes):
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        if minutes == "day":
            return TimeFrame.Day
        if minutes == 60:
            return TimeFrame.Hour
        return TimeFrame(minutes, TimeFrameUnit.Minute)

    def check_sip(self):
        """Fail fast with a clear message if the account can't read whole-market history."""
        self._pace()
        self._stock("SPY", self._tf("day"), self.end - timedelta(days=10), self.end, "raw")

    # ------------------------------------------------------------------ index ETFs, 5-minute bars
    def etf_bars(self, sym: str, minutes: int = 5) -> pd.DataFrame:
        parts = []
        this_year = self.end.year
        for y in range(START.year, this_year + 1):
            path = os.path.join(self.cache, f"etf{minutes}", f"{sym}_{y}.npz")
            fresh = os.path.exists(path) and (y < this_year or time.time() - os.path.getmtime(path) < 6 * 3600)
            if fresh:
                parts.append(load_bars(path))
                continue
            s = datetime(y, 1, 1, tzinfo=timezone.utc)
            e = min(datetime(y + 1, 1, 1, tzinfo=timezone.utc), self.end)
            df = self._get(f"{sym} {y}", lambda: self._stock(sym, self._tf(minutes), s, e, "all"))
            if df is None:
                continue
            one = regular_hours(split_symbols(df).get(sym, pd.DataFrame()))
            if len(one):
                save_bars(path, one)
                parts.append(load_bars(path))          # same precision as a cached rerun: same answer
        return pd.concat(parts).sort_index() if parts else pd.DataFrame()

    # ------------------------------------------------------------------ large caps
    def stock_list(self) -> list[str]:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest
        from ..funds import looks_like_fund
        from ..smallcap.catalysts import is_common_stock_symbol
        tc = TradingClient(self.key, self.secret, paper=self.paper)
        assets = self._get("asset list", lambda: tc.get_all_assets(
            GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY))) or []
        major = {"NASDAQ", "NYSE", "AMEX", "ARCA", "BATS"}
        return sorted(a.symbol for a in assets if a.tradable and is_common_stock_symbol(a.symbol)
                      and str(getattr(a.exchange, "value", a.exchange)).upper() in major
                      and not looks_like_fund(getattr(a, "name", "")))

    def daily_all(self, symbols: list[str], keep_per_year: int = 1000, select=None) -> pd.DataFrame:
        """Daily close and volume, long format (symbol, day, close, volume). Every stock is cached; only each
        year's `keep_per_year` most-traded (by 90th-percentile dollar volume) are returned, which is a
        generous superset of any day's top 150 and keeps memory small."""
        frames = []
        this_year = self.end.year
        for y in range(START.year - 1, this_year + 1):            # the year before START: warm-up only
            path = os.path.join(self.cache, "daily", f"{y}.npz")
            fresh = os.path.exists(path) and (y < this_year or time.time() - os.path.getmtime(path) < 6 * 3600)
            if fresh:
                z = np.load(path, allow_pickle=False)
                yr = pd.DataFrame({"symbol": z["symbol"].astype(str), "day": z["day"],
                                   "close": z["close"].astype(np.float64), "volume": z["volume"].astype(np.float64)})
            else:
                s = datetime(y, 11, 15, tzinfo=timezone.utc) if y < START.year else datetime(y, 1, 1, tzinfo=timezone.utc)
                e = min(datetime(y + 1, 1, 1, tzinfo=timezone.utc), self.end)
                rows = []
                for k in range(0, len(symbols), 200):
                    chunk = symbols[k:k + 200]
                    df = self._get(f"daily {y} {chunk[0]}..", lambda: self._stock(chunk, self._tf("day"), s, e, "raw"))
                    if df is None or df.empty:
                        continue
                    d = df.reset_index()
                    ts = pd.DatetimeIndex(d["timestamp"]).tz_convert("America/New_York")
                    rows.append(pd.DataFrame({"symbol": d["symbol"].astype(str),
                                              "day": ts.year * 10000 + ts.month * 100 + ts.day,
                                              "close": d["close"].astype(float), "volume": d["volume"].astype(float)}))
                if not rows:
                    continue
                yr = pd.concat(rows, ignore_index=True)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path + ".tmp.npz"
                np.savez_compressed(tmp, symbol=yr["symbol"].to_numpy(str), day=yr["day"].to_numpy(np.int64),
                                    close=yr["close"].to_numpy(np.float32), volume=yr["volume"].to_numpy(np.float32))
                os.replace(tmp, path)
                self.log(f"  daily bars {y}: {yr['symbol'].nunique()} stocks")
            if select is not None:
                keep = set(select(yr))
            else:
                dv = (yr["close"] * yr["volume"]).groupby(yr["symbol"]).quantile(0.9)
                keep = set(dv.nlargest(keep_per_year).index)
            yr = yr[yr["symbol"].isin(keep)]
            yr["symbol"] = yr["symbol"].astype("category")
            frames.append(yr)
        if not frames:
            return pd.DataFrame()
        from pandas.api.types import union_categoricals
        out = pd.concat([f.drop(columns="symbol") for f in frames], ignore_index=True)
        out["symbol"] = union_categoricals([f["symbol"] for f in frames])      # ~3M rows: no string copies
        return out

    def daily_ohlc(self, symbols: list[str]) -> pd.DataFrame:
        """Split-adjusted daily open/close/volume (for open-to-close returns) for `symbols`, cached per year.
        A rerun only fetches symbols a year's file hasn't asked about yet."""
        frames, this_year = [], self.end.year
        want = sorted(set(symbols))
        for y in range(START.year, this_year + 1):
            path = os.path.join(self.cache, "dailyohlc", f"{y}.npz")
            asked, parts = set(), []
            if os.path.exists(path):
                z = np.load(path, allow_pickle=False)
                asked = set(z["asked"].astype(str))
                stale = y == this_year and time.time() - os.path.getmtime(path) > 6 * 3600
                if stale:
                    asked = set()
                else:
                    parts.append(pd.DataFrame({"symbol": z["symbol"].astype(str), "day": z["day"], "open": z["open"],
                                               "close": z["close"], "volume": z["volume"]}))
            todo = [s_ for s_ in want if s_ not in asked]
            s0 = datetime(y, 1, 1, tzinfo=timezone.utc)
            e0 = min(datetime(y + 1, 1, 1, tzinfo=timezone.utc), self.end)
            for k in range(0, len(todo), 200):
                chunk = todo[k:k + 200]
                df = self._get(f"ohlc {y} {chunk[0]}..", lambda: self._stock(chunk, self._tf("day"), s0, e0, "split"))
                if df is None or df.empty:
                    continue
                d = df.reset_index()
                ts = pd.DatetimeIndex(d["timestamp"]).tz_convert("America/New_York")
                parts.append(pd.DataFrame({"symbol": d["symbol"].astype(str),
                                           "day": ts.year * 10000 + ts.month * 100 + ts.day,
                                           "open": d["open"].astype(np.float32), "close": d["close"].astype(np.float32),
                                           "volume": d["volume"].astype(np.float32)}))
            if not parts:
                continue
            yr = pd.concat(parts, ignore_index=True).drop_duplicates(["symbol", "day"], keep="last")
            if todo:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.savez_compressed(path + ".tmp.npz", symbol=yr["symbol"].to_numpy(str), day=yr["day"].to_numpy(np.int64),
                                    open=yr["open"].to_numpy(np.float32), close=yr["close"].to_numpy(np.float32),
                                    volume=yr["volume"].to_numpy(np.float32),
                                    asked=np.array(sorted(asked | set(todo)), dtype=str))
                os.replace(path + ".tmp.npz", path)
                self.log(f"  micro-cap daily bars {y}: {yr['symbol'].nunique()} stocks")
            frames.append(yr[yr["symbol"].isin(set(want))])
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["symbol", "day", "open", "close", "volume"])

    def xs_bars(self, sym: str, start: date, end: date, minutes: int = 30) -> pd.DataFrame:
        path = os.path.join(self.cache, f"xs{minutes}", f"{sym}.npz")
        want_end = min(datetime(end.year, end.month, end.day, tzinfo=timezone.utc) + timedelta(days=1), self.end)
        have = load_bars(path) if os.path.exists(path) else pd.DataFrame()
        start = max(start, START)                       # history starts here: older can't be in the cache
        s = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
        if len(have) and have.index.min() <= s + timedelta(days=7):
            if have.index.max() >= want_end - timedelta(days=4):
                return have
            s = have.index.max() + timedelta(minutes=1)
        else:
            have = pd.DataFrame()
        df = self._get(f"{sym} 30-min", lambda: self._stock(sym, self._tf(minutes), s, want_end, "all"))
        new = regular_hours(split_symbols(df).get(sym, pd.DataFrame())) if df is not None else pd.DataFrame()
        out = pd.concat([have, new]).sort_index() if len(have) else new
        out = out[~out.index.duplicated(keep="last")] if len(out) else out
        if len(out):
            save_bars(path, out)
            return load_bars(path)
        return out

    # ------------------------------------------------------------------ SEC 8-K filings (round 2)
    def sec_8k(self, symbols, user_agent: str) -> dict:
        """{symbol: [(acceptanceDateTime string, items)]} for every 8-K / 8-K/A since 2015, from EDGAR's
        per-company submissions files. Cached per company for a week. Symbols with no SEC match are left out."""
        import json
        import urllib.request
        import gzip

        def get(url):
            time.sleep(0.15)                                   # SEC asks for <= 10 requests a second
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        raw = r.read()
                        raw = gzip.decompress(raw) if r.headers.get("Content-Encoding") == "gzip" else raw
                        return json.loads(raw)
                except Exception as e:
                    if attempt == 2:
                        self.failures.append(f"SEC {url[-40:]}: {str(e)[:60]}")
                        return None
                    time.sleep(3 * (attempt + 1))

        base = os.path.join(self.cache, "sec")
        os.makedirs(base, exist_ok=True)
        tick_path = os.path.join(base, "company_tickers.json")
        if os.path.exists(tick_path) and time.time() - os.path.getmtime(tick_path) < 7 * 86400:
            tickers = json.load(open(tick_path))
        else:
            tickers = get("https://www.sec.gov/files/company_tickers.json") or {}
            if tickers:
                json.dump(tickers, open(tick_path, "w"))
        cik = {str(v["ticker"]).upper().replace("-", "."): int(v["cik_str"]) for v in tickers.values()}
        out = {}
        syms = sorted(symbols)
        for n, sym in enumerate(syms, 1):
            c = cik.get(sym.upper())
            if c is None:
                continue
            path = os.path.join(base, f"{c}.json")
            if os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 86400:
                out[sym] = [tuple(r) for r in json.load(open(path))]
                continue
            sub = get(f"https://data.sec.gov/submissions/CIK{c:010d}.json")
            if not sub:
                continue
            blocks = [sub.get("filings", {}).get("recent", {})]
            for f in sub.get("filings", {}).get("files", []):
                if f.get("filingTo", "9999") >= "2015-01-01":
                    older = get(f"https://data.sec.gov/submissions/{f['name']}")
                    if older:
                        blocks.append(older)
            rows = []
            for b in blocks:
                for form, acc, items in zip(b.get("form", []), b.get("acceptanceDateTime", []), b.get("items", [])):
                    if form in ("8-K", "8-K/A") and acc >= "2015":
                        rows.append((acc, items or ""))
            json.dump(rows, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
            out[sym] = rows
            if n % 50 == 0:
                self.log(f"  SEC filings: {n}/{len(syms)} companies")
        return out

    # ------------------------------------------------------------------ crypto
    def crypto_bars(self, sym: str) -> pd.DataFrame:
        from alpaca.data.requests import CryptoBarsRequest
        path = os.path.join(self.cache, "crypto", sym.replace("/", "_") + ".npz")
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
            return load_bars(path)
        s = datetime(2018, 1, 1, tzinfo=timezone.utc)
        df = self._get(f"{sym} hourly", lambda: self.crypto.get_crypto_bars(CryptoBarsRequest(
            symbol_or_symbols=sym, timeframe=self._tf(60), start=s, end=self.end)).df)
        one = split_symbols(df).get(sym, pd.DataFrame()) if df is not None else pd.DataFrame()
        if len(one):
            save_bars(path, one)
            return load_bars(path)
        return one


def pick_universe(daily: pd.DataFrame, top: int = 150, min_price: float = 5.0, lookback: int = 20):
    """Each day: the `top` stocks by median dollar volume over the prior `lookback` days, priced >= $5 the
    day before. Returns ({day: [symbols]}, {symbol: (first day, last day)})."""
    if daily.empty:
        return {}, {}
    daily = daily.drop_duplicates(["symbol", "day"], keep="last")
    if isinstance(daily["symbol"].dtype, pd.CategoricalDtype):
        daily = daily.assign(symbol=daily["symbol"].cat.remove_unused_categories())
    dv = daily.assign(dv=daily["close"] * daily["volume"]).pivot(index="day", columns="symbol", values="dv")
    px = daily.pivot(index="day", columns="symbol", values="close").reindex(index=dv.index, columns=dv.columns)
    dv, px = dv.sort_index().astype("float32"), px.sort_index().astype("float32")
    med = pd.concat([dv[cols].rolling(lookback, min_periods=lookback - 5).median().shift(1)
                     for cols in np.array_split(dv.columns, max(1, len(dv.columns) // 500))], axis=1)
    med = med.where(px.shift(1) >= min_price)
    ranks = med.rank(axis=1, ascending=False, method="first")
    members, span = {}, {}
    start_int = START.year * 10000 + START.month * 100 + START.day
    for day, row in ranks.iterrows():
        if day < start_int:
            continue
        syms = row.index[(row <= top).to_numpy()].tolist()
        members[int(day)] = syms
        for s in syms:
            a, b = span.get(s, (day, day))
            span[s] = (min(a, day), max(b, day))
    return members, span
