"""Edge search runner: download, test every idea, choose on 2016-2021, judge once on 2022-today, report.

    python -m bot.edge          (the Pi shortcut 'botedge' runs this in the background)
Env: EDGE_XS=0 skips the large-cap stage; EDGE_XS_TOP=150 universe size; EDGE_DIR=journal output folder.
"""
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import stats as st
from .grid import build_grid
from .rules_crypto import CRULES, build_hour_grid
from .rules_etf import RULES, Ctx
from .rules_xs import XRULES, XData

ETF_COST = {"SPY": 0.5e-4, "QQQ": 0.5e-4, "IWM": 0.75e-4, "DIA": 0.75e-4, "SVXY": 3e-4}
ETF_COST_OTHER = 1.5e-4
XS_COST = 2.0e-4
CRYPTO_COST = 20e-4
SPLIT = {"stocks": (20160101, 20211231, 20220101), "crypto": (0, 20231231, 20240101)}


def etf_cost(sym: str) -> float:
    return ETF_COST.get(sym, ETF_COST_OTHER)


@dataclass
class Series:
    daily: np.ndarray        # P&L per calendar day (0 = no trade)
    trades: np.ndarray       # P&L of each trade
    tdays: np.ndarray        # calendar index of each trade


@dataclass
class Hyp:
    id: str
    family: str
    title: str
    source: str
    pub: int | None
    kind: str                       # 'both', 'long' (ETF; flippable via inverse ETFs), 'xs-long', 'ls', 'crypto'
    cal: np.ndarray                 # int yyyymmdd
    split: tuple
    v: dict = field(default_factory=dict)        # 'base', 'x2', and for flippable ones 'flip', 'flip_x2'
    ann: int = 252
    lags: int = 5                   # Newey-West lags: raise for multi-day holds whose trades overlap
    pick: str | None = None
    dev: dict | None = None
    hold: dict | None = None
    hold2x: dict | None = None
    post: dict | None = None
    holm_p: float = 1.0
    edge: bool = False
    why: str = ""
    breadth: str = ""

    @property
    def flippable(self) -> bool:
        return self.kind in ("both", "long")

    def period(self, which: str):
        d0, d1, h0 = self.split
        if which == "dev":
            return (self.cal >= d0) & (self.cal <= d1)
        if which == "hold":
            return self.cal >= h0
        return np.zeros(len(self.cal), bool)

    def stats(self, variant: str, mask) -> dict:
        s = self.v[variant]
        tmask = mask[s.tdays] if len(s.tdays) else np.zeros(0, bool)
        out = st.summary(s.daily[mask], s.trades[tmask], self.lags)
        if self.ann != 252 and out["days"] >= 20:
            out["sharpe"] *= np.sqrt(self.ann / 252)
            out["ann_pct"] *= self.ann / 252
        return out


# ------------------------------------------------------------------ building hypotheses
def _to_cal(cal, days, pnl):
    pos = np.searchsorted(cal, days)
    inside = (pos < len(cal)) & (cal[np.minimum(pos, len(cal) - 1)] == days)
    return pos, inside


def etf_series(books: dict, grids: dict, cal, syms, flip: bool, mult: float) -> Series:
    daily = np.zeros(len(cal))
    trades, tdays = [], []
    for sym in syms:
        g, b = grids[sym], books[sym]
        cost = etf_cost(sym) * mult
        pnl, _ = b.daily(len(g.days), cost, flip)
        pos, inside = _to_cal(cal, g.days, pnl)
        daily[pos[inside]] += pnl[inside] / len(syms)
        if len(b):
            r = b.returns(cost, flip)
            p = pos[np.asarray(b.d)]
            ok = inside[np.asarray(b.d)]
            trades.append(r[ok])
            tdays.append(p[ok])
    return Series(daily, np.concatenate(trades) if trades else np.zeros(0),
                  np.concatenate(tdays) if tdays else np.zeros(0, int))


def etf_hyps(grids: dict, ctxs: dict, syms, cal, rules=RULES, log=print) -> list[Hyp]:
    out = []
    for rule in rules:
        t0 = time.time()
        books = {s: rule.fn(grids[s], ctxs[s]) for s in syms}
        kind = rule.sides
        h = Hyp(rule.id, rule.id[0], rule.title, rule.source, rule.pub, kind, cal, SPLIT["stocks"])
        h.v["base"] = etf_series(books, grids, cal, syms, False, 1.0)
        h.v["x2"] = etf_series(books, grids, cal, syms, False, 2.0)
        h.v["flip"] = etf_series(books, grids, cal, syms, True, 1.0)
        h.v["flip_x2"] = etf_series(books, grids, cal, syms, True, 2.0)
        h._books = books
        out.append(h)
        log(f"  {rule.id:4s} {len(h.v['base'].trades):6d} trades  ({time.time() - t0:.0f}s)")
    return out


def xs_hyps(x: XData, rules=XRULES, log=print) -> list[Hyp]:
    out = []
    for rule in rules:
        book, hedge = rule.fn(x)
        kind = "ls" if rule.kind == "ls" else "xs-long"
        h = Hyp(rule.id, "F", rule.title, rule.source, rule.pub, kind, x.days, SPLIT["stocks"])
        for name, mult in (("base", 1.0), ("x2", 2.0)):
            pnl, _ = book.daily(len(x.days), XS_COST * mult)
            daily = pnl - hedge                  # long-only: judged against the average stock (hedge = 0 for L/S)
            h.v[name] = Series(daily, book.returns(XS_COST * mult), np.asarray(book.d, int))
        h.bench_bp = float(np.mean(hedge[hedge != 0]) * 1e4) if (hedge != 0).any() else 0.0
        out.append(h)
        log(f"  {rule.id:4s} {len(book):6d} trades")
    return out


def crypto_hyps(hgrids: dict, rules=CRULES) -> list[Hyp]:
    if not hgrids:
        return []
    cal = np.unique(np.concatenate([g.days for g in hgrids.values()]))
    out = []
    for rule in rules:
        h = Hyp(rule.id, "G", rule.title, rule.source, rule.pub, "crypto", cal, SPLIT["crypto"], ann=365)
        books = {s: rule.fn(g) for s, g in hgrids.items()}
        for name, mult in (("base", 1.0), ("x2", 2.0)):
            daily = np.zeros(len(cal))
            trades, tdays = [], []
            for s, g in hgrids.items():
                b = books[s]
                pnl, _ = b.daily(len(g.days), CRYPTO_COST * mult)
                pos, inside = _to_cal(cal, g.days, pnl)
                daily[pos[inside]] += pnl[inside] / len(hgrids)
                if len(b):
                    trades.append(b.returns(CRYPTO_COST * mult))
                    tdays.append(pos[np.asarray(b.d)])
            h.v[name] = Series(daily, np.concatenate(trades) if trades else np.zeros(0),
                               np.concatenate(tdays) if tdays else np.zeros(0, int))
        out.append(h)
    return out


# ------------------------------------------------------------------ the decision
def decide(hyps: list[Hyp]) -> list[Hyp]:
    """Qualify on dev (t >= 2, positive; or a strongly negative idea's mirror image), then judge every
    qualifier once on the holdout with one Holm correction across the whole search."""
    for h in hyps:
        dev_m, hold_m = h.period("dev"), h.period("hold")
        h.dev = h.stats("base", dev_m)
        h.pick = None
        if h.dev["t"] >= st.DEV_T and h.dev["mean_bp"] > 0:
            h.pick = "base"
        elif h.flippable and h.dev["t"] <= -st.DEV_T:
            fd = h.stats("flip", dev_m)
            if fd["t"] >= st.DEV_T and fd["mean_bp"] > 0:
                h.pick, h.dev = "flip", fd
        v = h.pick or "base"
        h.hold = h.stats(v, hold_m)
        h.hold2x = h.stats(v + "_x2" if v == "flip" else "x2", hold_m)
        if h.pub:
            pm = h.cal >= h.pub
            h.post = h.stats(v, pm) if pm.sum() >= 120 else None
    cands = [h for h in hyps if h.pick]
    adj = st.holm([st.p_one_sided(h.hold["t"]) for h in cands])
    for h, p in zip(cands, adj):
        h.holm_p = p
        h.edge, h.why = st.verdict(h.dev, h.hold, p, h.hold2x)
    return cands


def breadth(h: Hyp, grids: dict, ctxs: dict, rules_by_id: dict, syms) -> str:
    """For a qualified ETF idea: how it did on the 9 sector ETFs over the holdout (information only)."""
    rule = rules_by_id.get(h.id)
    have = [s for s in syms if s in grids]
    if rule is None or not have:
        return ""
    pos, means = 0, []
    for s in have:
        b = rule.fn(grids[s], ctxs[s])
        g = grids[s]
        pnl, _ = b.daily(len(g.days), etf_cost(s), h.pick == "flip")
        m = g.days >= h.split[2]
        if m.sum() > 20:
            means.append(pnl[m].mean())
            pos += pnl[m].mean() > 0
    if not means:
        return ""
    return f"sectors positive on the holdout: {pos}/{len(means)}"


# ------------------------------------------------------------------ report
def _f(x, nd=1):
    return "  n/a" if x is None or not np.isfinite(x) else f"{x:5.{nd}f}"


def render(hyps: list[Hyp], cands: list[Hyp], meta: dict) -> str:
    L = []
    L.append(f"EDGE SEARCH  v{meta.get('version', '?')}   {meta.get('when', '')}   ({meta.get('took', '?')})")
    for line in meta.get("data", []):
        L.append("  " + line)
    L.append(f"Ideas tested: {len(hyps)}. To qualify: t >= 2 and profitable on 2016-2021 after costs (crypto:")
    L.append("  to 2023). Then ONE look at 2022-now (crypto 2024-now): Holm-corrected p < 0.05, both halves")
    L.append("  positive, still positive at double costs. Only that counts as an edge.")
    L.append("")
    edges = [h for h in cands if h.edge]
    if edges:
        L.append(f"VERDICT: {len(edges)} idea(s) passed every test:")
        for h in edges:
            flip = " (traded in REVERSE)" if h.pick == "flip" else ""
            L.append(f"  {h.id} {h.title}{flip}")
            L.append(f"     2022-now: {h.hold['mean_bp']:.2f} bp/day, {h.hold['ann_pct']:.1f}%/yr unlevered, "
                     f"Sharpe {h.hold['sharpe']:.2f}, worst drawdown {h.hold['dd_pct']:.1f}%, "
                     f"{h.hold['trades']} trades")
    else:
        L.append("VERDICT: no idea passed every test.")
    L.append("")
    L.append(f"QUALIFIED ON 2016-2021: {len(cands)} of {len(hyps)}  (pure luck would get about "
             f"{max(1, round(0.023 * len(hyps) * 0.6))}; the holdout sorts luck from edge)")
    if cands:
        L.append("  id   bp/day  t   | 2022-now: bp/day   t   Holm-p halves 2x-cost  after-paper  verdict")
        for h in sorted(cands, key=lambda h: h.holm_p):
            halves = ("+" if h.hold["h1_bp"] > 0 else "-") + "/" + ("+" if h.hold["h2_bp"] > 0 else "-")
            post = f"t={h.post['t']:.1f}" if h.post else "  -  "
            rev = "R" if h.pick == "flip" else " "
            L.append(f"  {h.id:4s}{rev}{_f(h.dev['mean_bp'], 2)} {_f(h.dev['t'])} |       {_f(h.hold['mean_bp'], 2)} "
                     f"{_f(h.hold['t'])}  {h.holm_p:5.2f}   {halves}  {_f(h.hold2x['mean_bp'], 2)}   {post:9s}  "
                     f"{'EDGE' if h.edge else h.why}")
            L.append(f"        {h.title}" + (f"  [{h.breadth}]" if h.breadth else ""))
        L.append("  (R = the idea's mirror image: it lost reliably on 2016-2021, so its reverse was tested.)")
    L.append("")
    L.append("ALL IDEAS (2016-2021 | 2022-now; bp/day after costs, t; trades/yr). Holdout numbers of ideas")
    L.append("that didn't qualify are shown for the record only: they don't count.")
    for h in hyps:
        n_years = max(1e-9, len(h.cal) / h.ann)
        tpy = len(h.v["base"].trades) / n_years
        rev = "R" if h.pick == "flip" else " "
        L.append(f"  {h.id:4s}{rev}{_f(h.dev['mean_bp'], 2)} {_f(h.dev['t'])} | {_f(h.hold['mean_bp'], 2)} "
                 f"{_f(h.hold['t'])}  {tpy:5.0f}/yr  {h.title[:58]}")
    xs = [h for h in hyps if h.kind == "xs-long"]
    if xs:
        L.append("")
        L.append("Long-only stock/coin ideas are scored minus the average of their universe over the same window ("
                 f"avg {np.mean([getattr(h, 'bench_bp', 0) for h in xs]):.1f} bp/trade-day).")
    for line in meta.get("notes", []):
        L.append(line)
    return "\n".join(L)


def save_json(path: str, hyps: list[Hyp], meta: dict):
    def clean(d):
        return None if d is None else {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                       for k, v in d.items()}
    rows = [{"id": h.id, "title": h.title, "source": h.source, "pub": h.pub, "kind": h.kind, "pick": h.pick,
             "dev": clean(h.dev), "hold": clean(h.hold), "hold2x": clean(h.hold2x), "post": clean(h.post),
             "holm_p": h.holm_p, "edge": h.edge, "why": h.why, "breadth": h.breadth} for h in hyps]
    with open(path, "w") as f:
        json.dump({"meta": {k: v for k, v in meta.items() if k != "data"}, "ideas": rows}, f, indent=1,
                  default=float)


# ------------------------------------------------------------------ main
def main():
    from ..config import Config
    from .fetch import CORE, CRYPTO, SECTORS, Fetcher, pick_universe

    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    use_xs = os.getenv("EDGE_XS", "1") != "0"
    top = int(os.getenv("EDGE_XS_TOP", "150"))
    started = time.time()
    log = lambda s: print(s, flush=True)
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    cfg = Config()
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, cache, log, paper=cfg.paper)
    try:
        fx.check_sip()
    except Exception as e:
        log(f"STOPPED: Alpaca refused whole-market (SIP) history: {str(e)[:150]}")
        log("This search needs it (IEX alone is ~2% of trading). Check the keys in .env.")
        return

    meta = {"version": version, "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "data": [], "notes": []}
    report_path = os.path.join(out_dir, "edge_report.txt")

    def write(hyps, cands, final):
        meta["took"] = f"took {(time.time() - started) / 60:.0f} min" + ("" if final else ", STILL RUNNING")
        text = render(hyps, cands, meta)
        with open(report_path + ".tmp", "w") as f:
            f.write(text + "\n")
        os.replace(report_path + ".tmp", report_path)
        save_json(os.path.join(out_dir, "edge_results.json"), hyps, meta)
        return text

    # ---- stage 1: index ETFs
    log("Stage 1/3: index ETF 5-minute bars (cached after the first run)...")
    grids, ctxs = {}, {}
    for sym in CORE + SECTORS:
        df = fx.etf_bars(sym)
        g = build_grid(sym, df, 5)
        if not g.ok.sum():
            log(f"  {sym}: no data")
            continue
        grids[sym], ctxs[sym] = g, Ctx(g)
        log(f"  {sym}: {int(g.ok.sum())} full days {g.days[0]}..{g.days[-1]}")
    if any(s not in grids for s in CORE):
        log("STOPPED: missing core ETF data (see above). Run botedge again later; finished parts are cached.")
        return
    cal = grids["SPY"].days
    meta["data"].append(f"Index ETFs {', '.join(CORE)}: 5-min bars {cal[0]}..{cal[-1]} ({len(cal)} days); "
                        f"{len([s for s in SECTORS if s in grids])} sector ETFs for breadth.")
    meta["data"].append("Costs per side: SPY/QQQ 0.5bp, IWM/DIA 0.75bp, other ETFs 1.5bp, large caps 2bp, "
                        "crypto 20bp.")
    log("Testing index-ETF ideas...")
    hyps = etf_hyps(grids, ctxs, CORE, cal, log=log)

    # ---- stage 2: crypto
    log("Stage 2/3: crypto hourly bars...")
    hgrids = {}
    for sym in CRYPTO:
        hg = build_hour_grid(sym, fx.crypto_bars(sym))
        if hg.ok.sum() > 300:
            hgrids[sym] = hg
            log(f"  {sym}: {int(hg.ok.sum())} days {hg.days[0]}..{hg.days[-1]}")
    if hgrids:
        hyps += crypto_hyps(hgrids)
        c = np.unique(np.concatenate([g.days for g in hgrids.values()]))
        meta["data"].append(f"Crypto {', '.join(hgrids)}: hourly {c[0]}..{c[-1]} (choose to 2023, judge 2024-now).")
    else:
        meta["notes"].append("Crypto: no data came back, so the crypto ideas were skipped.")

    cands = decide(hyps)
    rules_by_id = {r.id: r for r in RULES}
    for h in cands:
        if h.id in rules_by_id:
            h.breadth = breadth(h, grids, ctxs, rules_by_id, SECTORS)
    log(write(hyps, cands, final=not use_xs))

    # ---- stage 3: large caps
    if use_xs:
        log("Stage 3/3: large caps. Stock list + daily bars for every stock (first run ~15 min)...")
        syms = fx.stock_list()
        daily = fx.daily_all(syms)
        members, span = pick_universe(daily, top=top)
        del daily
        log(f"  {len(span)} different stocks were in the daily top {top}. 30-minute bars (first run ~20-30 min)...")
        from .grid import int_day
        from datetime import timedelta
        x = XData(cal, members)
        for n, (sym, (a, b)) in enumerate(sorted(span.items()), 1):
            df = fx.xs_bars(sym, int_day(a) - timedelta(days=30), int_day(b))
            x.add(sym, build_grid(sym, df, 30))
            if n % 25 == 0 or n == len(span):
                log(f"  {n}/{len(span)} stocks")
        x.finish()
        meta["data"].append(f"Large caps: top {top} by dollar volume each day ({len(span)} stocks over the period), "
                            "30-min bars; delisted stocks missing.")
        log("Testing large-cap ideas...")
        hyps += xs_hyps(x)
        cands = decide(hyps)
        for h in cands:
            if h.id in rules_by_id:
                h.breadth = breadth(h, grids, ctxs, rules_by_id, SECTORS)
    if fx.failures:
        meta["notes"].append(f"Downloads that failed after 4 tries (results exclude them): {len(fx.failures)}, "
                             f"e.g. {', '.join(fx.failures[:5])}")
    log(write(hyps, cands, final=True))


if __name__ == "__main__":
    main()
