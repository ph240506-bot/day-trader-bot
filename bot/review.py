"""30-day review: what the bots did vs what the prices say they COULD have done. Paste the output to Claude.

For every completed trade it pulls the 5-minute price history and works out:
  - the best and worst point while the trade was open (how much was there, how much was captured)
  - what would have happened holding to the close instead (did exits come too early or too late?)
For every signal the bots saw but didn't take (AI vetoes, risk skips, small-cap filters) it replays the plan
on the real prices, so you can see whether the filters are blocking winners or saving you from losers.
And it compares the accounts with just holding SPY / QQQ over the same month.

Run on the Pi:   botreview            (DAYS=30 by default)   -> journal/review.txt
"""
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .report import _ts, filter_kind, money, read_csv, round_trips

NY = ZoneInfo("America/New_York")
CRYPTO_QUOTES = ("USD", "USDT", "USDC")


def crypto(sym):
    return "/" in sym or (sym.endswith(CRYPTO_QUOTES) and len(sym) >= 6)


def pair(sym):
    """BTCUSD -> BTC/USD (Alpaca's crypto data wants the slash)."""
    if "/" in sym:
        return sym
    for q in CRYPTO_QUOTES:
        if sym.endswith(q):
            return sym[:-len(q)] + "/" + q
    return sym


def session_end(t, sym):
    """Where 'held to the close' ends: 4pm New York the same day for stocks, 24 hours later for crypto."""
    if crypto(sym):
        return t + timedelta(hours=24)
    ny = t.astimezone(NY)
    end = ny.replace(hour=16, minute=0, second=0, microsecond=0)
    return (end if ny < end else end + timedelta(days=1)).astimezone(timezone.utc)


def _window(bars, a, b):
    if bars is None or bars.empty:
        return bars
    return bars[(bars.index >= a) & (bars.index < b)]


# ---------------------------------------------------------------- completed trades
def analyse_trade(t, bars):
    """-> dict of % moves from the entry price (positive = good for the trade's side), or None."""
    qty = t.get("qty") or 0
    opened, closed = _ts(t["opened"]), _ts(t["closed"])
    if not qty or opened is None or closed is None or bars is None or bars.empty:
        return None
    sign = 1 if t["side"] == "long" else -1
    entry = t["cost"] / qty
    actual = t["pnl"] / t["cost"] * 100 if t["cost"] else 0.0
    held = _window(bars, opened.replace(second=0, microsecond=0) - timedelta(minutes=4), closed + timedelta(minutes=1))
    end = session_end(closed, t["symbol"])
    rest = _window(bars, opened, end)
    if held.empty or rest.empty:
        return None
    fav = lambda d: ((d["high"].max() - entry) if sign > 0 else (entry - d["low"].min())) / entry * 100   # noqa: E731
    adv = lambda d: ((entry - d["low"].min()) if sign > 0 else (d["high"].max() - entry)) / entry * 100   # noqa: E731
    return {"symbol": t["symbol"], "side": t["side"], "opened": opened, "pnl": t["pnl"], "cost": t["cost"],
            "actual": actual, "best_held": max(fav(held), 0.0), "worst_held": max(adv(held), 0.0),
            "best_to_close": max(fav(rest), 0.0), "to_close": sign * (rest["close"].iloc[-1] - entry) / entry * 100,
            "minutes": (closed - opened).total_seconds() / 60}


def trade_lines(rows):
    if not rows:
        return ["  No trades with price history to analyse."]
    a = pd.DataFrame(rows)
    usd = lambda pct: float((a["cost"] * pct / 100).sum())                                              # noqa: E731
    actual, to_close, best_held, best_close = usd(a["actual"]), usd(a["to_close"]), usd(a["best_held"]), usd(a["best_to_close"])
    cap = actual / best_held * 100 if best_held > 0 else 0
    gave_back = a[(a["best_held"] >= 1.0) & (a["actual"] <= 0)]
    early = a[(a["actual"] > 0) & (a["best_to_close"] >= 2 * a["actual"] + 1.0)]
    stopped_then_ran = a[(a["actual"] < 0) & (a["to_close"] > 0)]
    lines = [f"  Trades analysed against price history: {len(a)}",
             f"  Actual P&L on these:                         {money(actual)}",
             f"  If every trade had been held to the close:   {money(to_close)}",
             f"  Best exit while each trade was open (ceiling): {money(best_held)}   -> you captured {cap:.0f}% of it",
             f"  Best exit any time up to the close (ceiling):  {money(best_close)}",
             f"  Avg trade: actual {a['actual'].mean():+.2f}% | best while open {a['best_held'].mean():+.2f}% | "
             f"worst while open -{a['worst_held'].mean():.2f}% | held to close {a['to_close'].mean():+.2f}%",
             f"  Median time in trade: {a['minutes'].median():.0f} min",
             f"  Were up 1%+ but finished at a loss: {len(gave_back)} of {len(a)}",
             f"  Took a profit but price went at least twice as far: {len(early)} of {len(a)}",
             f"  Exited at a loss but the price was positive by the close: {len(stopped_then_ran)} of {len(a)}"]
    for side, g in a.groupby("side"):
        lines.append(f"  {side:5}: {len(g)} trades, actual {g['actual'].mean():+.2f}% avg, held to close "
                     f"{g['to_close'].mean():+.2f}%, win rate {(g['actual'] > 0).mean() * 100:.0f}%")
    a["hour"] = [t.astimezone(NY).hour for t in a["opened"]]
    by_hour = a.groupby("hour")["actual"].agg(["count", "mean"])
    lines.append("  By entry hour (NY): " + ", ".join(f"{h}h {int(r['count'])}x {r['mean']:+.2f}%"
                                                     for h, r in by_hour.iterrows()))
    lines.append("  Biggest money left on the table (best while open minus actual):")
    a["left"] = a["best_held"] - a["actual"]
    for _, r in a.sort_values("left", ascending=False).head(6).iterrows():
        lines.append(f"    {r['opened'].astimezone(NY):%m-%d %H:%M} {r['symbol']:8} {r['side']:5} actual {r['actual']:+.2f}% "
                     f"| best open {r['best_held']:+.2f}% | to close {r['to_close']:+.2f}% | {money(r['pnl'])}")
    return lines


# ---------------------------------------------------------------- signals not taken
def replay_plan(side, price, stop, target, bars):
    """Enter at price, exit at stop or target (stop first if both in one bar), else at the window's last close.
    -> % result for the trade's side, or None."""
    if bars is None or bars.empty or not price:
        return None
    sign = 1 if side in ("buy", "long") else -1
    for _, b in bars.iterrows():
        hit_stop = stop and ((b["low"] <= stop) if sign > 0 else (b["high"] >= stop))
        hit_tgt = target and ((b["high"] >= target) if sign > 0 else (b["low"] <= target))
        if hit_stop:
            return sign * (stop - price) / price * 100
        if hit_tgt:
            return sign * (target - price) / price * 100
    return sign * (bars["close"].iloc[-1] - price) / price * 100


def _f(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def main_signal_lines(rows, bars_for):
    groups = defaultdict(list)
    for r in rows:
        act, sym = r.get("action", ""), r.get("symbol", "")
        t, price = _ts(r.get("time")), _f(r.get("price"))
        if not sym or t is None or not price or act not in ("ordered", "skipped", "dry-run"):
            continue
        res = replay_plan(r.get("side", "buy"), price, _f(r.get("stop")), _f(r.get("target")),
                          _window(bars_for(sym), t, session_end(t, sym)))
        if res is None:
            continue
        key = "taken" if act == "ordered" else ("AI veto" if r.get("llm_decision") == "veto" else "skipped (risk/other)")
        groups[key].append(res)
    if not groups:
        return ["  No journal signals with price/stop/target to replay."]
    lines = ["  Each signal's plan (entry, stop, target) replayed on real prices until the close:"]
    for k, v in groups.items():
        v = np.array(v)
        lines.append(f"    {k:22} {len(v):4} signals | win {np.mean(v > 0) * 100:3.0f}% | avg {v.mean():+.2f}% | total {v.sum():+.1f}%")
    return lines


def smallcap_signal_lines(rows, bars_for, limit=400):
    keep = [r for r in rows if r.get("action") in ("filtered", "pass", "watch-failed", "faded", "bought") and _f(r.get("price"))]
    keep = keep[-limit:]
    groups = defaultdict(list)
    for r in keep:
        sym, t, price = r["symbol"], _ts(r.get("time")), _f(r.get("price"))
        if t is None:
            continue
        b = _window(bars_for(sym), t, session_end(t, sym))
        if b is None or b.empty:
            continue
        first30 = b[b.index < t + timedelta(minutes=30)]
        run30 = (first30["high"].max() - price) / price * 100 if not first30.empty else np.nan
        eod = (b["close"].iloc[-1] - price) / price * 100
        key = "BOUGHT" if r["action"] == "bought" else (
            f"filtered: {filter_kind(r.get('reason') or '')}" if r["action"] == "filtered" else r["action"])
        groups[key].append((run30, eod))
    if not groups:
        return ["  No small-cap signals with prices to replay."]
    lines = ["  What happened after each kind of decision (from the price the bot saw):",
             "    decision                                       n | best in next 30m | at the close | up at close"]
    for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:14]:
        v = np.array(v, float)
        lines.append(f"    {k[:44]:44} {len(v):4} | {np.nanmean(v[:, 0]):+15.2f}% | {np.nanmean(v[:, 1]):+11.2f}% "
                     f"| {np.mean(v[:, 1] > 0) * 100:4.0f}%")
    return lines


# ---------------------------------------------------------------- benchmark
def equity_history(client, days):
    h = client.get("/account/portfolio/history", {"period": f"{max(days // 7, 1)}W" if days < 30 else "1M",
                                                   "timeframe": "1D"}) or {}
    ts, eq = h.get("timestamp") or [], h.get("equity") or []
    pts = [(datetime.fromtimestamp(a, timezone.utc), float(b)) for a, b in zip(ts, eq) if b]
    return pts


def benchmark_lines(pts, bench):
    """pts: [(time, equity)], bench: {symbol: daily close Series}."""
    if len(pts) < 2:
        return ["  Not enough account history for a comparison."]
    (t0, e0), (t1, e1) = pts[0], pts[-1]
    lines = [f"  Account {t0:%m-%d} -> {t1:%m-%d}: ${e0:,.2f} -> ${e1:,.2f} ({(e1 / e0 - 1) * 100:+.2f}%, {money(e1 - e0)})"]
    for sym, s in bench.items():
        s = s[(s.index >= t0.date().isoformat()) & (s.index <= t1.date().isoformat())] if len(s) else s
        if len(s) >= 2:
            r = s.iloc[-1] / s.iloc[0] - 1
            lines.append(f"  Holding {sym} with the same starting money: {r * 100:+.2f}% ({money(e0 * r)})"
                         f"  -> bots {'beat' if e1 / e0 - 1 > r else 'trailed'} it by {money(e1 - e0 - e0 * r)}")
    return lines


# ---------------------------------------------------------------- data + run
class Prices:
    def __init__(self, key, secret, start, end):
        from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
        self.stocks, self.crypto = StockHistoricalDataClient(key, secret), CryptoHistoricalDataClient(key, secret)
        self.start, self.end, self.cache = start, end, {}

    def load(self, symbols):
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        tf = TimeFrame(5, TimeFrameUnit.Minute)
        todo = [s for s in set(symbols) if s not in self.cache]
        st, cr = [s for s in todo if not crypto(s)], [s for s in todo if crypto(s)]
        for i in range(0, len(st), 25):
            try:
                df = self.stocks.get_stock_bars(StockBarsRequest(symbol_or_symbols=st[i:i + 25], timeframe=tf,
                                                                 start=self.start, end=self.end, feed=DataFeed.SIP)).df
                self._put(df, {s: s for s in st[i:i + 25]})
            except Exception as e:
                print(f"  (price fetch failed for {len(st[i:i + 25])} stocks: {str(e)[:80]})")
        if cr:
            try:
                names = {pair(s): s for s in cr}
                df = self.crypto.get_crypto_bars(CryptoBarsRequest(symbol_or_symbols=list(names), timeframe=tf,
                                                                   start=self.start, end=self.end)).df
                self._put(df, names)
            except Exception as e:
                print(f"  (crypto price fetch failed: {str(e)[:80]})")
        for s in todo:
            self.cache.setdefault(s, pd.DataFrame())

    def _put(self, df, names):
        if df is None or df.empty:
            return
        for sym in df.index.get_level_values(0).unique():
            d = df.xs(sym, level=0)
            d = d[[k for k in ("open", "high", "low", "close", "volume") if k in d]].astype(float)
            d.index = pd.to_datetime(d.index, utc=True)
            self.cache[names.get(sym, sym)] = d

    def get(self, sym):
        return self.cache.get(sym)

    def daily(self, sym):
        d = self.cache.get(sym)
        if d is None or d.empty:
            return pd.Series(dtype=float)
        ny = d.copy()
        ny.index = ny.index.tz_convert(NY)
        ny = ny.between_time("09:30", "15:59")
        s = ny["close"].groupby(ny.index.date).last()
        s.index = [x.isoformat() for x in s.index]
        return s


def review_account(title, key, secret, paper, days, journal, kind):
    from alpaca.trading.client import TradingClient
    from .report import fetch_fills
    lines = [f"=== {title} ==="]
    now = datetime.now(timezone.utc)
    start, end = now - timedelta(days=days + 1), now - timedelta(minutes=16)
    try:
        fills, acct, positions, _ = fetch_fills(key, secret, paper, days)
    except Exception as e:
        return lines + [f"  Couldn't reach Alpaca: {e}"]
    trades = round_trips(fills)
    jrows = read_csv(journal, start.isoformat(timespec="seconds"))
    px = Prices(key, secret, start, end)
    syms = {t["symbol"] for t in trades} | {"SPY", "QQQ"}
    if kind == "main":
        syms |= {r["symbol"] for r in jrows if r.get("action") in ("ordered", "skipped", "dry-run") and r.get("symbol")}
    else:
        syms |= {r["symbol"] for r in jrows[-400:] if r.get("symbol") and _f(r.get("price"))}
    print(f"  {title}: {len(trades)} trades, {len(jrows)} journal rows, loading prices for {len(syms)} symbols ...",
          flush=True)
    px.load(sorted(syms))
    lines.append(f"  Open now: " + (", ".join(f"{p.symbol} {float(p.unrealized_pl):+.2f}" for p in positions) or "none"))
    lines.append("")
    lines.append("  -- vs the market --")
    try:
        lines += benchmark_lines(equity_history(TradingClient(key, secret, paper=paper), days),
                                 {"SPY": px.daily("SPY"), "QQQ": px.daily("QQQ")})
    except Exception as e:
        lines.append(f"  (no account history: {str(e)[:80]})")
    lines.append("")
    lines.append(f"  -- completed trades vs what the prices allowed ({len(trades)} trades, total "
                 f"{money(sum(t['pnl'] for t in trades))}) --")
    lines += trade_lines([r for r in (analyse_trade(t, px.get(t["symbol"])) for t in trades) if r])
    lines.append("")
    lines.append("  -- signals: taken vs not taken --")
    lines += (main_signal_lines(jrows, px.get) if kind == "main" else smallcap_signal_lines(jrows, px.get))
    return lines


def main():
    from .config import Config
    from .smallcap.config import SCConfig
    days = int(os.getenv("DAYS", "30"))
    cfg, sc = Config(), SCConfig()
    vf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VERSION")
    version = open(vf).read().strip() if os.path.exists(vf) else "unknown"
    out = [f"REVIEW of the last {days} days, {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC | bot version {version}",
           "Percentages are per trade from its entry price; $ figures use each trade's real size.", ""]
    out += review_account("Main bot", cfg.alpaca_key, cfg.alpaca_secret, cfg.paper, days, cfg.journal_path, "main")
    if sc.alpaca_key:
        out += [""] + review_account("Small-cap bot", sc.alpaca_key, sc.alpaca_secret, sc.paper, days,
                                     sc.journal_path, "smallcap")
    text = "\n".join(out)
    path = os.path.join(os.path.dirname(cfg.journal_path) or ".", "review.txt")
    open(path, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
