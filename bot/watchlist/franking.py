"""Franking-credit alerts (round 8's K1: the one idea that passed every test).

The trade: buy a fully franked ASX dividend payer at the close the day BEFORE its ex-dividend date, sell at the
ex-day open. The share price drops by about the cash dividend; the franking credit comes back at tax time
(in full if your tax rate is under 30%). This module never trades: it tells you when and what, you place it.

Each day it:
  1. reads upcoming ASX dividends (smallcaps.com.au's table, plus anything you add to journal/franking_manual.csv)
  2. keeps the stocks the backtest covered (FRANK_CODES to change), works out the franking credit, the stock's
     usual extra price drop on ex-day (from its last dividends) and your brokerage
  3. sends a phone alert around 11am Melbourne time on the day to buy, and a reminder at 9:45am to sell

Commands (Pi):  frankcheck            what it can see right now, and the estimated profit per trade
                franktook CBA 160     record that you bought 160 CBA for its next dividend (credits ledger)
                frankreport           this tax year's credits vs the $5,000 small-shareholder limit
Settings (.env): FRANK_POSITION=5000  FRANK_BROKERAGE=5  FRANK_MIN_PROFIT=10  FRANK_CODES=CBA,WBC,...

Not tax advice: check the 45-day rule exemption and your tax rate with the ATO or a tax agent.
"""
import csv
import html
import json
import os
import re
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

MEL = ZoneInfo("Australia/Melbourne")
SOURCE = "https://www.smallcaps.com.au/upcoming-dividends"
FRANK = 0.30 / 0.70
CREDIT_LIMIT = 5000.0
DEFAULT_CODES = ["CBA", "WBC", "NAB", "ANZ", "BHP", "RIO", "FMG", "WES", "WOW", "COL", "TLS", "SUN", "JBH", "BEN",
                 "BOQ", "MPL", "HVN", "SUL", "WHC", "NHC"]
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], 1)}


def settings():
    codes = [c.strip().upper() for c in os.getenv("FRANK_CODES", "").split(",") if c.strip()] or DEFAULT_CODES
    return {"position": float(os.getenv("FRANK_POSITION", "5000")), "brokerage": float(os.getenv("FRANK_BROKERAGE", "5")),
            "min_profit": float(os.getenv("FRANK_MIN_PROFIT", "10")), "codes": codes}


# ---------------------------------------------------------------- reading upcoming dividends
def _date(s, today):
    s = s.strip()
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", s)
    if m:
        y = int(m[3]) + (2000 if len(m[3]) == 2 else 0)
        return date(y, int(m[2]), int(m[1]))
    m = re.search(r"(\d{1,2})[\s-]+([A-Za-z]{3})[a-z]*[\s-]*(\d{4})?", s)
    if m and m[2].lower() in MONTHS:
        y = int(m[3]) if m[3] else today.year
        d = date(y, MONTHS[m[2].lower()], int(m[1]))
        if not m[3] and d < today - timedelta(days=60):
            d = date(y + 1, d.month, d.day)
        return d
    m = re.search(r"\b(1[6-9]\d{8})\b", s)                     # unix seconds in a data attribute
    if m:
        return datetime.fromtimestamp(int(m[1]), MEL).date()
    return None


def parse_table(page, today):
    """HTML with one <tr> per dividend -> [{code, ex, amount, franking}]. Looks for the ex-date in the row's
    text AND its attributes (sites often keep the real date in data-order / datetime)."""
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S | re.I):
        cells = re.findall(r"<t[dh]([^>]*)>(.*?)</t[dh]>", row, re.S | re.I)
        if len(cells) < 4:
            continue
        texts = [html.unescape(re.sub(r"<[^>]+>", " ", c[1])).strip() for c in cells]
        raw = [c[0] + " " + c[1] for c in cells]
        code = next((t for t in texts if re.fullmatch(r"[A-Z0-9]{3}", t)), None)
        amt = next((float(m[1]) for t in texts for m in [re.fullmatch(r"\$\s*([\d.]+)", t)] if m), None)
        fr = next((float(m[1]) / 100 for t in texts for m in [re.fullmatch(r"([\d.]+)\s*%", t)] if m), None)
        if not code or not amt or fr is None:
            continue
        ex = None                                   # first date in the row = the ex-date (payment date comes after)
        for t, r in zip(texts, raw):
            if re.fullmatch(r"\$?\s*[\d.]+\s*%?", t or "x"):
                continue                            # an amount, yield or franking cell
            ex = _date(t, today) or _date(r, today)
            if ex:
                break
        if ex:
            out.append({"code": code, "ex": ex.isoformat(), "amount": amt, "franking": fr})
    return out


def read_manual(path, today):
    """journal/franking_manual.csv: code,ex_date (YYYY-MM-DD or 30/12/2026),amount,franking% (e.g. CBA,2027-02-19,2.25,100)."""
    out = []
    if not os.path.exists(path):
        return out
    for r in csv.reader(open(path)):
        if len(r) < 4 or r[0].strip().lower() in ("code", ""):
            continue
        d = _date(r[1], today)
        try:
            amt, fr = float(r[2].strip().lstrip("$")), float(r[3].strip().rstrip("%")) / 100
        except ValueError:
            continue
        if d:
            out.append({"code": r[0].strip().upper(), "ex": d.isoformat(), "amount": amt, "franking": fr})
    return out


def fetch_page(url=SOURCE):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (franking alert)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def cum_day(ex):
    d = ex - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


# ---------------------------------------------------------------- the estimate
def estimate(div, price, extra_drop, s):
    """$ profit for one trade: credit - usual extra ex-day drop - brokerage both ways."""
    shares = int(s["position"] // price) if price > 0 else 0
    credit = shares * div["amount"] * div["franking"] * FRANK
    drop = shares * price * extra_drop
    return {"shares": shares, "credit": credit, "drop": drop, "brokerage": 2 * s["brokerage"],
            "profit": credit - drop - 2 * s["brokerage"]}


def history(code, cache="journal/edge_cache"):
    """(last price, average extra drop as a fraction of price over the last 6 dividends) from Yahoo."""
    from ..edge.r8_data import R8Data
    d = R8Data(cache, log=lambda s: None).asx_divs(code)
    days, opens, closes = d.get("days", []), d.get("open", []), d.get("close", [])
    if not days:
        return None, 0.0
    pos = {x: i for i, x in enumerate(days)}
    extra = []
    for ex, amt in sorted((d.get("divs") or {}).items())[-6:]:
        i = pos.get(int(ex))
        if i:
            extra.append((closes[i - 1] - opens[i] - amt) / closes[i - 1])
    return closes[-1], (sum(extra) / len(extra) if extra else 0.0)


# ---------------------------------------------------------------- the daily job
class Franking:
    def __init__(self, path="journal/franking_state.json", notify=None, log=print, page=fetch_page, hist=history,
                 manual="journal/franking_manual.csv"):
        self.path, self.notify, self.log, self.page, self.hist, self.manual = path, notify, log, page, hist, manual
        self.state = json.load(open(path)) if os.path.exists(path) else {}
        self.state.setdefault("upcoming", [])
        self.state.setdefault("refreshed", 0)
        self.state.setdefault("sent", {})
        self.state.setdefault("error", None)

    def save(self):
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.state, f)
        os.replace(self.path + ".tmp", self.path)

    def refresh(self, today):
        rows = []
        try:
            rows = parse_table(self.page(), today)
            self.state["error"] = None if rows else "no rows with an ex-date found on the dividends page"
        except Exception as e:
            self.state["error"] = f"dividends page: {str(e)[:100]}"
        rows += read_manual(self.manual, today)
        s = settings()
        keep = {}
        for r in rows:
            if r["code"] in s["codes"] and r["ex"] >= today.isoformat() and r["franking"] > 0:
                keep[(r["code"], r["ex"])] = r                     # manual rows (read last) win
        self.state["upcoming"] = sorted(keep.values(), key=lambda r: r["ex"])
        self.state["refreshed"] = time.time()

    def plan(self, div):
        price, extra = self.hist(div["code"])
        if not price:
            return None
        return {**div, "price": price, "extra_drop": extra, **estimate(div, price, extra, settings())}

    def tick(self, now=None):
        now = (now or datetime.now(timezone.utc)).astimezone(MEL)
        today = now.date()
        if time.time() - self.state["refreshed"] > 6 * 3600 or not self.state["upcoming"]:
            self.refresh(today)
        s = settings()
        for div in self.state["upcoming"]:
            ex = date.fromisoformat(div["ex"])
            buy_day = cum_day(ex)
            key = f"{div['code']}:{div['ex']}"
            sent = self.state["sent"].setdefault(key, [])
            if today == buy_day and (now.hour, now.minute) >= (11, 0) and "buy" not in sent:
                p = self.plan(div)
                sent.append("buy")
                if p and p["profit"] >= s["min_profit"] and p["shares"] > 0:
                    div["planned"] = p
                    self._say(f"Franking: buy {div['code']} before 4pm today",
                              f"{p['shares']} x {div['code']} (~${p['shares'] * p['price']:,.0f}). Ex-dividend tomorrow: "
                              f"${div['amount']:.3f}/share, {div['franking']:.0%} franked.\nCredit ~${p['credit']:.2f}, "
                              f"usual extra drop ~${p['drop']:.2f}, brokerage ${p['brokerage']:.0f} -> est. "
                              f"${p['profit']:+.2f}.\nCheck the franking % on the ASX announcement first. "
                              f"Sell at tomorrow's open. Then: franktook {div['code']} {p['shares']}")
                elif p:
                    self.log(f"franking: {key} skipped, est. ${p['profit']:+.2f} under ${s['min_profit']:.0f}")
            if today == ex and (now.hour, now.minute) >= (9, 45) and "sell" not in sent and "planned" in div:
                sent.append("sell")
                self._say(f"Franking: sell {div['code']} at the open", f"{div['code']} goes ex-dividend today. "
                          "Sell at the open (10:00am); you keep the dividend and the credit.")
        self.save()

    def _say(self, title, msg):
        self.log(f"{title}: {msg}")
        if self.notify:
            try:
                self.notify("alert", title, msg)
            except Exception:
                pass


# ---------------------------------------------------------------- ledger + commands
LEDGER = "journal/franking_ledger.csv"


def fy_start(d):
    return date(d.year if d.month >= 7 else d.year - 1, 7, 1)


def took(code, shares, state_path="journal/franking_state.json", ledger=LEDGER, today=None):
    today = today or datetime.now(MEL).date()
    st = json.load(open(state_path)) if os.path.exists(state_path) else {"upcoming": []}
    div = next((d for d in st["upcoming"] if d["code"] == code and d["ex"] >= (today - timedelta(days=3)).isoformat()),
               None)
    if not div:
        raise SystemExit(f"No upcoming {code} dividend in the list (frankcheck shows what's there).")
    credit = shares * div["amount"] * div["franking"] * FRANK
    new = not os.path.exists(ledger)
    with open(ledger, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["recorded", "code", "ex_date", "shares", "dividend", "franking", "credit"])
        w.writerow([today.isoformat(), code, div["ex"], shares, div["amount"], div["franking"], round(credit, 2)])
    return credit, credit_total(ledger, today)


def credit_total(ledger=LEDGER, today=None):
    today = today or datetime.now(MEL).date()
    if not os.path.exists(ledger):
        return 0.0
    start = fy_start(today).isoformat()
    return sum(float(r["credit"]) for r in csv.DictReader(open(ledger)) if r["ex_date"] >= start)


def check():
    f = Franking(log=lambda s: None)
    today = datetime.now(MEL).date()
    f.refresh(today)
    f.save()
    s = settings()
    print(f"FRANKING ALERTS: position ${s['position']:,.0f}, brokerage ${s['brokerage']:.0f}/trade, alert if est. "
          f">= ${s['min_profit']:.0f}")
    if f.state["error"]:
        print(f"  Source problem: {f.state['error']} (add rows to journal/franking_manual.csv meanwhile)")
    if not f.state["upcoming"]:
        print(f"  No upcoming franked dividends for: {', '.join(s['codes'])}.")
        print("  The big banks and miners mostly go ex-dividend in Feb-Mar and Aug-Nov.")
    for div in f.state["upcoming"]:
        p = f.plan(div)
        tail = (f"est. ${p['profit']:+.2f} on {p['shares']} shares (credit ${p['credit']:.2f}, usual extra drop "
                f"${p['drop']:.2f}, brokerage ${p['brokerage']:.0f})") if p else "no price history"
        print(f"  {div['code']}  ex {div['ex']} (buy {cum_day(date.fromisoformat(div['ex']))})  ${div['amount']:.3f} "
              f"{div['franking']:.0%} franked  -> {tail}")
    print(f"  Credits recorded this tax year: ${credit_total():,.2f} of the ${CREDIT_LIMIT:,.0f} limit")


def report():
    today = datetime.now(MEL).date()
    total = credit_total()
    print(f"FRANKING CREDITS, tax year from {fy_start(today):%d %b %Y}: ${total:,.2f} recorded "
          f"(${CREDIT_LIMIT - total:,.2f} left under the small-shareholder limit)")
    if os.path.exists(LEDGER):
        for r in csv.DictReader(open(LEDGER)):
            if r["ex_date"] >= fy_start(today).isoformat():
                print(f"  {r['ex_date']}  {r['code']:4} {r['shares']:>6} shares  credit ${float(r['credit']):,.2f}")
    if total > 0.8 * CREDIT_LIMIT:
        print("  Getting close to $5,000: above it the 45-day holding rule applies and this trade stops working.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "took" and len(sys.argv) >= 4:
        c, t = took(sys.argv[2].upper(), int(sys.argv[3]))
        print(f"Recorded: credit ~${c:.2f}. This tax year: ${t:,.2f} of ${CREDIT_LIMIT:,.0f}.")
    elif cmd == "report":
        report()
    else:
        check()
