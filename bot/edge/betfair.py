"""Horse racing on Betfair: is the favourite-longshot bias big enough to beat commission?

Data: Betfair's free daily Starting Price files (promo.betfair.com/betfairsp/prices), one row per horse with
its Betfair Starting Price (BSP) and whether it won. Every bet here is placed AT the BSP, so there's no
question of whether you'd have got the price.

Rules, fixed before looking (win markets, UK + Ireland + Australia if published):
  B1  back the favourite (lowest BSP) in every race
  B2  back every horse with BSP under 2.0
  B3  lay every horse with BSP between 15 and 50 (you win the $1 stake unless it wins)
  B4  lay every horse with BSP over 50 (you win the $1 stake unless it wins)
Each is $1 a bet, after 5% commission on winnings (doubled for the "still positive at double costs" check).
Betfair's free files start in Feb 2023: rules are chosen on 2023-2024 and judged once on 2025-now.

    python -m bot.edge.betfair      (Pi: botbetfair / botbetfairresult). First run ~1-2 hours (downloads).
"""
import csv
import io
import os
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta

import numpy as np

from . import r4_rules as R
from .run import decide, render, save_json

URL = "https://promo.betfair.com/betfairsp/prices/dwbfprices{region}{kind}{d}.csv"
REGIONS = ["uk", "ire", "aus"]
COMMISSION = 0.05
BUCKETS = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0, 1001.0]


def parse_rows(text):
    """-> list of (race day, event id, selection id, bsp, won, morning wap, morning volume, race minute
    yyyymmddHHMM) for runners with a real BSP."""
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            bsp = float(row.get("bsp") or 0)
            dt = datetime.strptime(row["event_dt"].strip()[:16], "%d-%m-%Y %H:%M")
            won = int(float(row.get("win_lose") or 0))
            ev, sel = int(row["event_id"]), int(row["selection_id"])
            mwap = float(row.get("morningwap") or 0)
            mvol = float(row.get("morningtradedvol") or 0)
        except (KeyError, ValueError):
            continue
        if bsp > 1.01:
            out.append((int(dt.strftime("%Y%m%d")), ev, sel, bsp, won, mwap, mvol, int(dt.strftime("%Y%m%d%H%M"))))
    return out


def parse_csv(text):
    """-> list of (yyyymmdd race day, event id, bsp, won)."""
    return [(r[0], r[1], r[3], r[4]) for r in parse_rows(text)]


FIELDS = [("day", np.int64), ("ev", np.int64), ("sel", np.int64), ("bsp", float), ("won", np.int8),
          ("mwap", float), ("mvol", float), ("dt", np.int64)]


class BetfairData:
    def __init__(self, cache, log=print, sleep=time.sleep):
        self.dir = os.path.join(cache, "betfair")
        os.makedirs(self.dir, exist_ok=True)
        self.log, self.sleep = log, sleep
        self.failures = []

    def _get(self, url):
        for k in range(3):
            try:
                self.sleep(0.15)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
            except Exception as e:
                last = e
                self.sleep(2 * (k + 1))
                continue
        self.failures.append(url[-40:])
        return None

    def year(self, region, kind, y):
        """All runners for one region/market type/year, cached as arrays (current year refreshed daily)."""
        p = os.path.join(self.dir, f"{region}_{kind}_{y}_v2.npz")
        cur = y == date.today().year
        if os.path.exists(p) and (not cur or time.time() - os.path.getmtime(p) < 20 * 3600):
            return dict(np.load(p))
        rows, d, missing = [], date(y, 1, 1), 0
        end = min(date(y, 12, 31), date.today() - timedelta(days=1))
        while d <= end:
            txt = self._get(URL.format(region=region, kind=kind, d=d.strftime("%d%m%Y")))
            if txt:
                rows += parse_rows(txt)
            else:
                missing += 1
            if region == "aus" and d.month == 1 and d.day == 31 and not rows:
                break                                      # no Australian files published: stop early
            d += timedelta(days=1)
        arr = {name: np.array([r[k] for r in rows], dt) for k, (name, dt) in enumerate(FIELDS)}
        np.savez_compressed(p, **arr)
        self.log(f"    {region} {kind} {y}: {len(rows):,} runners")
        return arr


def load_all(bf, kind, regions=REGIONS):
    parts = [a for region in regions for y in range(2016, date.today().year + 1)
             for a in [bf.year(region, kind, y)] if len(a["day"])]
    if not parts:
        raise SystemExit("No Betfair files came back - is promo.betfair.com reachable from here?")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def favourites(ev, bsp):
    """Mask of the lowest-BSP runner in each event (first one on ties)."""
    order = np.lexsort((bsp, ev))
    first = np.r_[True, ev[order][1:] != ev[order][:-1]]
    m = np.zeros(len(ev), bool)
    m[order[first]] = True
    return m


def bet_returns(bsp, won, side, commission):
    """$1 bets at BSP. Back: +(bsp-1)*(1-c) if it wins, -1 if not. Lay ($1 backer's stake): +1*(1-c) if it
    loses, -(bsp-1) if it wins."""
    if side > 0:
        return np.where(won == 1, (bsp - 1) * (1 - commission), -1.0)
    return np.where(won == 1, -(bsp - 1), 1 - commission)


def rule_series(data, mask, side, cal):
    """Daily average return per $1 bet for the selected runners; make(flip, mult) scales commission."""
    day, bsp, won = data["day"][mask], data["bsp"][mask], data["won"][mask]
    pos = {int(d): k for k, d in enumerate(cal)}
    idx = np.array([pos.get(int(d), -1) for d in day])
    keep = idx >= 0
    idx, bsp, won = idx[keep], bsp[keep], won[keep]

    def make(flip, mult):
        r = bet_returns(bsp, won, side, COMMISSION * mult)
        sums = np.bincount(idx, weights=r, minlength=len(cal))
        cnt = np.bincount(idx, minlength=len(cal))
        daily = np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0)
        return daily, r, idx
    return make


def calibration(data):
    """Rows: (price range, runners, implied win %, actual win %, back return per $1 before / after 5%)."""
    rows = []
    for lo, hi in zip(BUCKETS[:-1], BUCKETS[1:]):
        m = (data["bsp"] >= lo) & (data["bsp"] < hi)
        if not m.any():
            continue
        b, w = data["bsp"][m], data["won"][m]
        rows.append((f"{lo:g}-{hi:g}", int(m.sum()), float(np.mean(1 / b)), float(np.mean(w)),
                     float(np.mean(bet_returns(b, w, 1, 0.0))), float(np.mean(bet_returns(b, w, 1, COMMISSION)))))
    return rows


def main():
    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    started = time.time()
    log = lambda s: print(s, flush=True)                  # noqa: E731
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    bf = BetfairData(cache, log)
    parts = []
    data = load_all(bf, "win")
    cal = np.array(sorted(set(data["day"].tolist())))
    fav = favourites(data["ev"], data["bsp"])
    bsp = data["bsp"]
    hyps = [R.series_hyp("B1", "Back the favourite (lowest BSP) in every race", "favourite-longshot bias",
                         cal, rule_series(data, fav, 1, cal), kind="levels", ann=365, split=R.HL_SPLIT),
            R.series_hyp("B2", "Back every horse with BSP under 2.0", "favourite-longshot bias",
                         cal, rule_series(data, bsp < 2.0, 1, cal), kind="levels", ann=365, split=R.HL_SPLIT),
            R.series_hyp("B3", "Lay every horse with BSP 15-50 ($1 backer's stake)", "favourite-longshot bias",
                         cal, rule_series(data, (bsp >= 15) & (bsp <= 50), -1, cal), kind="levels", ann=365, split=R.HL_SPLIT),
            R.series_hyp("B4", "Lay every horse with BSP over 50 ($1 backer's stake)", "favourite-longshot bias",
                         cal, rule_series(data, bsp > 50, -1, cal), kind="levels", ann=365, split=R.HL_SPLIT)]
    meta = {"version": f"{version} BETFAIR RACING (favourite-longshot bias at Starting Price)",
            "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "took": f"took {(time.time() - started) / 60:.0f} min",
            "data": [f"Win markets ({', '.join(r for r in REGIONS)} where published): {len(bsp):,} runners in "
                     f"{len(set(data['ev'].tolist())):,} races, {cal[0]}..{cal[-1]}.",
                     "Price calibration (all years): price range | runners | implied win% | actual win% | "
                     "back $1 before / after 5% commission"]
                    + [f"  {r[0]:>9} | {r[1]:>9,} | {r[2]:6.1%} | {r[3]:6.1%} | {r[4]:+.3f} / {r[5]:+.3f}"
                       for r in calibration(data)],
            "notes": ["Returns are per $1 bet (bp/day = average bet's return x 10,000, per racing day).",
                      "IGNORE the %/yr, Sharpe and drawdown figures for these: they assume one bet a day.",
                      "Use bp/day: +500 means each $1 bet returns 5c on average after commission.",
                      "If longshots win less often than their price implies, laying them should profit before",
                      "commission; the question is whether it survives commission on data it hasn't seen.",
                      "Gambling Help Online (free, confidential): 1800 858 858."]}
    if bf.failures:
        meta["notes"].append(f"Downloads that failed: {len(bf.failures)}")
    text = render(hyps, decide(hyps), meta)
    path = os.path.join(out_dir, "edge_betfair_report.txt")
    open(path, "w").write(text + "\n")
    save_json(os.path.join(out_dir, "edge_betfair_results.json"), hyps, meta)
    print(text)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
