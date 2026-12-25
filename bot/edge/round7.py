"""Round 7: betting markets the trading world ignores. Free data only, all testable on the Pi.

Horse racing (Betfair Starting Price files, UK + Ireland, win AND place markets):
  B5  Place market vs win market: the win prices imply a chance of finishing in the places (Harville
      formula). Back a horse in the PLACE market when that chance makes the place BSP worth +5% or more.
  B6  The same, laying in the place market when the win prices say the place price is too short.
  B7  Steamers: horses whose price shortened a lot from the morning (BSP <= 0.7 x morning price, with real
      morning money traded). Back at BSP: does the late money know something the final price doesn't?
  B8  Drifters: price lengthened a lot (BSP >= 1.5 x morning price). Lay at BSP.
Football (football-data.co.uk, ~20 European leagues, odds from Pinnacle - the sharpest bookmaker - next to
bet365 and the best price available, collected at the same moment):
  F1  Back any result where bet365's odds beat Pinnacle's fair odds (margin removed) by 3%+.
  F2  The same using the best price across all bookmakers (needs many accounts; an upper bound).
  F3  Back heavy favourites (Pinnacle fair odds under 1.4) at Pinnacle.
  F4  Back the draw at Pinnacle in evenly matched games.
Fixed in advance. Football: qualify on 2016-2021, one look at 2022-now. Racing (Betfair files start Feb 2023):
qualify on 2023-2024, one look at 2025-now.

    python -m bot.edge.round7      (Pi: botedge7 / botedge7result). First run ~2-3 hours (downloads).
"""
import csv
import io
import os
import time
import urllib.error
import urllib.request
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import betfair as BF
from . import r4_rules as R
from .run import decide, render, save_json

EV_EDGE = 0.05
STEAM, DRIFT, MIN_MORNING_VOL = 0.7, 1.5, 50.0
VALUE_EDGE, FAV_ODDS, DRAW_GAP = 1.03, 1.4, 0.08
SLIP = 0.01            # bookmaker bets: lose 1% of winnings to price moves before you get on (2% in stress test)

FD_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
FD_DIVS = ["E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "D1", "D2", "I1", "I2", "SP1", "SP2", "F1", "F2",
           "N1", "B1", "P1", "T1", "G1"]


# ---------------------------------------------------------------- horse racing
def harville_place(p, k):
    """Chance each runner finishes in the first k (k = 1, 2 or 3), from win chances p (summing to 1)."""
    p = np.asarray(p, float)
    out = p.copy()
    if k >= 2:
        A = p[:, None] * p[None, :] / np.clip(1 - p[:, None], 1e-9, None)     # A[j, i]: j first, i second
        np.fill_diagonal(A, 0)
        out += A.sum(0)
        if k >= 3:
            D = np.clip(1 - p[:, None] - p[None, :], 1e-9, None)
            T = A / D                                                        # T[j, l] / p_i: j, l, then i
            np.fill_diagonal(T, 0)
            out += p * (T.sum() - T.sum(1) - T.sum(0))
    return np.clip(out, 0, 1)


def place_table(win, place):
    """Join win and place markets by race time + horse. -> DataFrame with day, win bsp, place bsp, placed,
    k (places paid) and q (Harville place chance from the win prices)."""
    w = pd.DataFrame({k: win[k] for k in ("day", "ev", "sel", "bsp", "dt")})
    pl = pd.DataFrame({"pev": place["ev"], "sel": place["sel"], "dt": place["dt"], "pbsp": place["bsp"],
                       "placed": place["won"]})
    pl["k"] = pl.groupby("pev")["placed"].transform("sum")
    m = w.merge(pl, on=["dt", "sel"], how="inner")
    # every runner of the race must be matched, or the win chances are wrong
    m["n_w"] = m.groupby("ev")["sel"].transform("size")
    full = w.groupby("ev")["sel"].size().rename("n_all")
    m = m.join(full, on="ev")
    m = m[(m["n_w"] == m["n_all"]) & m["k"].between(2, 3) & (m["n_all"] > m["k"])].copy()
    m.sort_values(["ev"], inplace=True)
    q = np.empty(len(m))
    ev, bsp, kk = m["ev"].to_numpy(), m["bsp"].to_numpy(), m["k"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ev[1:] != ev[:-1]) + 1, len(m)]
    for a, b in zip(starts[:-1], starts[1:]):
        inv = 1 / bsp[a:b]
        q[a:b] = harville_place(inv / inv.sum(), int(kk[a]))
    m["q"] = q
    return m.reset_index(drop=True)


def bets_series(day, cal, ret):
    """ret(mult) -> per-bet returns. Daily average per $1 bet, for series_hyp."""
    pos = {int(d): k for k, d in enumerate(cal)}
    idx = np.array([pos.get(int(d), -1) for d in day], int)
    keep = idx >= 0

    def make(flip, mult):
        r = np.asarray(ret(mult), float)[keep]
        i = idx[keep]
        sums = np.bincount(i, weights=r, minlength=len(cal))
        cnt = np.bincount(i, minlength=len(cal))
        return np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0), r, i
    return make


def back(odds, won, cost):
    return np.where(won == 1, (odds - 1) * (1 - cost), -1.0)


def lay(odds, won, cost):
    return np.where(won == 1, -(odds - 1), 1 - cost)


def racing_hyps(win, place, cal):
    c = BF.COMMISSION
    hyps = []
    if place is not None and len(place["day"]):
        t = place_table(win, place)
        q, pb, placed = t["q"].to_numpy(), t["pbsp"].to_numpy(), t["placed"].to_numpy()
        ev_back = q * (pb - 1) * (1 - c) - (1 - q)
        ev_lay = (1 - q) * (1 - c) - q * (pb - 1)
        for hid, title, m, fn in [
                ("B5", "Back in the PLACE market when win prices say it's worth +5%", ev_back > EV_EDGE, back),
                ("B6", "Lay in the PLACE market when win prices say the price is too short", ev_lay > EV_EDGE, lay)]:
            o, w = pb[m], placed[m]
            hyps.append(R.series_hyp(hid, title, "place vs win market (Harville)", cal,
                                     bets_series(t["day"].to_numpy()[m], cal,
                                                 lambda mult, o=o, w=w, fn=fn: fn(o, w, c * mult)),
                                     kind="levels", ann=365, split=R.HL_SPLIT))
    ok = (win["mvol"] >= MIN_MORNING_VOL) & (win["mwap"] > 1.01)
    for hid, title, m, fn in [
            ("B7", "Back steamers (BSP <= 0.7 x morning price)", ok & (win["bsp"] <= STEAM * win["mwap"]), back),
            ("B8", "Lay drifters (BSP >= 1.5 x morning price)", ok & (win["bsp"] >= DRIFT * win["mwap"]), lay)]:
        o, w = win["bsp"][m], win["won"][m]
        hyps.append(R.series_hyp(hid, title, "morning-to-off price moves", cal,
                                 bets_series(win["day"][m], cal, lambda mult, o=o, w=w, fn=fn: fn(o, w, c * mult)),
                                 kind="levels", ann=365, split=R.HL_SPLIT))
    return hyps


# ---------------------------------------------------------------- football
def _f(row, *names):
    for n in names:
        v = (row.get(n) or "").strip()
        if v:
            try:
                x = float(v)
                if x > 1.0:
                    return x
            except ValueError:
                pass
    return np.nan


def parse_fd(text):
    """football-data.co.uk CSV -> list of (day, result 'H'/'D'/'A', pinnacle H/D/A, bet365 H/D/A, best H/D/A)."""
    out = []
    for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
        d, res = (row.get("Date") or "").strip(), (row.get("FTR") or "").strip()
        if not d or res not in ("H", "D", "A"):
            continue
        try:
            dt = datetime.strptime(d, "%d/%m/%Y" if len(d.split("/")[-1]) == 4 else "%d/%m/%y")
        except ValueError:
            continue
        pin = [_f(row, f"PS{s}", f"P{s}") for s in "HDA"]
        b365 = [_f(row, f"B365{s}") for s in "HDA"]
        best = [_f(row, f"Max{s}", f"BbMx{s}") for s in "HDA"]
        out.append((int(dt.strftime("%Y%m%d")), res, pin, b365, best))
    return out


class FootballData:
    def __init__(self, cache, log=print, sleep=time.sleep):
        self.dir = os.path.join(cache, "football")
        os.makedirs(self.dir, exist_ok=True)
        self.log, self.sleep = log, sleep

    def _get(self, url):
        for k in range(3):
            try:
                self.sleep(0.3)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read().decode("latin-1")
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
            except Exception:
                self.sleep(2 * (k + 1))
        return None

    def season(self, season, div):
        p = os.path.join(self.dir, f"{season}_{div}.csv")
        y = date.today().year % 100
        current = season == f"{(y - 1) % 100:02d}{y:02d}" or season == f"{y:02d}{(y + 1) % 100:02d}"
        if os.path.exists(p) and (not current or time.time() - os.path.getmtime(p) < 20 * 3600):
            return open(p, encoding="latin-1").read()
        txt = self._get(FD_URL.format(season=season, div=div)) or ""
        open(p, "w", encoding="latin-1").write(txt)
        return txt

    def all(self):
        rows = []
        y = date.today().year % 100
        for start in range(13, y + 1):
            season = f"{start:02d}{start + 1:02d}"
            n0 = len(rows)
            for div in FD_DIVS:
                rows += parse_fd(self.season(season, div))
            self.log(f"    football {season}: {len(rows) - n0:,} matches")
        return rows


def football_bets(rows):
    """One row per match outcome with a full set of Pinnacle prices."""
    D, P, O365, OMAX, OPIN, W, KIND, GAP = [], [], [], [], [], [], [], []
    for day, res, pin, b365, best in rows:
        if any(np.isnan(pin)):
            continue
        inv = 1 / np.array(pin)
        fair = inv / inv.sum()
        for i, s in enumerate("HDA"):
            D.append(day), P.append(fair[i]), O365.append(b365[i]), OMAX.append(best[i]), OPIN.append(pin[i])
            W.append(int(res == s)), KIND.append(s), GAP.append(abs(fair[0] - fair[2]))
    return {"day": np.array(D, np.int64), "p": np.array(P), "b365": np.array(O365), "max": np.array(OMAX),
            "pin": np.array(OPIN), "won": np.array(W, np.int8), "kind": np.array(KIND), "gap": np.array(GAP)}


def football_hyps(fb, cal):
    p, won = fb["p"], fb["won"]
    hyps = []
    for hid, title, odds_key, m in [
            ("F1", "Back at bet365 when it beats Pinnacle's fair odds by 3%+", "b365",
             np.nan_to_num(fb["b365"]) * p > VALUE_EDGE),
            ("F2", "Back at the best price anywhere when it beats Pinnacle's fair odds by 3%+", "max",
             np.nan_to_num(fb["max"]) * p > VALUE_EDGE),
            ("F3", "Back heavy favourites (fair odds under 1.4) at Pinnacle", "pin", (1 / p) < FAV_ODDS),
            ("F4", "Back the draw at Pinnacle in evenly matched games", "pin",
             (fb["kind"] == "D") & (fb["gap"] < DRAW_GAP))]:
        o, w = fb[odds_key][m], won[m]
        hyps.append(R.series_hyp(hid, title, "bookmaker vs sharp line", cal,
                                 bets_series(fb["day"][m], cal, lambda mult, o=o, w=w: back(o, w, SLIP * mult)),
                                 kind="levels", ann=365))
    return hyps


# ---------------------------------------------------------------- run
def main():
    out_dir = os.getenv("EDGE_DIR", "journal")
    cache = os.path.join(out_dir, "edge_cache")
    started = time.time()
    log = lambda s: print(s, flush=True)                  # noqa: E731
    try:
        version = open("VERSION").read().strip()
    except OSError:
        version = "?"
    notes, data_lines, hyps = [], [], []

    log("Horse racing: Betfair win + place files ...")
    bf = BF.BetfairData(cache, log)
    try:
        win = BF.load_all(bf, "win", ["uk", "ire"])
        try:
            place = BF.load_all(bf, "place", ["uk", "ire"])
        except SystemExit:
            place = None
            notes.append("No place-market files came back: B5/B6 skipped.")
        cal = np.array(sorted(set(win["day"].tolist())))
        hyps += racing_hyps(win, place, cal)
        data_lines.append(f"Racing: {len(win['day']):,} win-market runners"
                          + (f", {len(place['day']):,} place-market runners" if place is not None else "")
                          + f", {cal[0]}..{cal[-1]}.")
    except SystemExit as e:
        notes.append(f"Racing skipped: {e}")

    log("Football: football-data.co.uk ...")
    fd = FootballData(cache, log)
    fb = football_bets(fd.all())
    if len(fb["day"]):
        fcal = np.array(sorted(set(fb["day"].tolist())))
        hyps += football_hyps(fb, fcal)
        data_lines.append(f"Football: {len(fb['day']) // 3:,} matches with Pinnacle prices, {fcal[0]}..{fcal[-1]}.")
    else:
        notes.append("Football: no data came back from football-data.co.uk.")
    if not hyps:
        raise SystemExit("No data at all - check the Pi's internet connection.")

    meta = {"version": f"{version} ROUND 7 (betting markets: place vs win, price moves, soft books vs Pinnacle)",
            "when": datetime.now().strftime("%Y-%m-%d %H:%M"), "took": f"took {(time.time() - started) / 60:.0f} min",
            "data": data_lines,
            "notes": notes + [
                "Returns are per $1 bet: bp/day +500 = each $1 bet returns 5c on average after costs.",
                "IGNORE the %/yr, Sharpe and drawdown figures here: they assume one bet a day.",
                "Racing bets use the final Starting Price as a stand-in for the near-final price shown just",
                "before the off. Football: bookmakers limit accounts that keep winning (bet365 especially).",
                "Gambling Help Online (free, confidential): 1800 858 858."]}
    text = render(hyps, decide(hyps), meta)
    open(os.path.join(out_dir, "edge7_report.txt"), "w").write(text + "\n")
    save_json(os.path.join(out_dir, "edge7_results.json"), hyps, meta)
    print(text)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except BaseException:
        traceback.print_exc()
        print("FAILED - send the lines above to Claude", flush=True)
