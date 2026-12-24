import asyncio
import json
import threading
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import bot.smallcap.engine as eng
from bot.smallcap.brain import Brain, parse
from bot.smallcap.broker import AlpacaBroker, Quote, RateLimiter, round_price
from bot.smallcap.catalysts import triage, triage_form
from bot.smallcap.config import SCConfig
from bot.smallcap.engine import Engine, Watch, pullback_step, session
from bot.smallcap.feeds import Event, load_cik_map, parse_edgar_atom, parse_halts

NY = eng.NY


def run(c):
    return asyncio.run(c)


# ======================= fakes =======================
class FakeBroker:
    def __init__(self, quote, shares=10e6, vwap=None):
        self.q = quote
        self.per_symbol = {}
        self.shares = shares
        self.vwap_val = vwap
        self.day_high = None
        self.orders, self.placed = {}, []
        self.fill_mode = "full"     # full | none | partial
        self.equity = (1000.0, 1000.0)

    def clock(self): return True, None, None, None
    def asset_ok(self, s): return True
    def quote(self, s): return self.per_symbol.get(s, self.q)
    def quotes(self, syms, finnhub_for=frozenset()): return {s: self.quote(s) for s in syms}
    def account(self): return self.equity
    def shares_outstanding(self, s): return self.shares
    def vwap(self, s): return self.vwap_val
    def intraday(self, s): return self.vwap_val, self.day_high

    def limit(self, sym, qty, side, price, extended):
        oid = f"o{len(self.placed)}"
        self.placed.append((sym, qty, side, price, extended))
        if self.fill_mode == "full":
            self.orders[oid] = ("filled", qty, price)
        elif self.fill_mode == "partial":
            self.orders[oid] = ("partially_filled", qty / 2, price)
            self.fill_mode = "full"
        else:
            self.orders[oid] = ("new", 0, 0)
        return oid

    def market_sell(self, sym, qty): return self.limit(sym, qty, "sell", self.q.price, False)
    def order(self, oid): return self.orders[oid]

    def cancel(self, oid):
        st, f, p = self.orders[oid]
        self.orders[oid] = ("canceled", f, p)


class FakeBrain:
    def __init__(self, verdict):
        self.verdict, self.calls = verdict, 0

    async def judge(self, sym, text, ctx, timeout=None):
        self.calls += 1
        return self.verdict


class Sink:
    def __init__(self): self.sent = []
    def send(self, kind, title, msg="", *a): self.sent.append((kind, title))


def cfg(tmp_path, **kw):
    c = SCConfig()
    c.journal_path = str(tmp_path / "smallcap.csv")
    c.fill_timeout_sec = 1
    c.entry_mode = "immediate"
    # these tests cover the original behaviour; the December-review rules have their own tests
    c.earliest_entry, c.breakeven_at_pct, c.partial_at_pct, c.scratch_min = "", 0, 0, 0
    c.max_trades_per_day, c.max_losses_per_day = 6, 0
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def mover(price=4.0, prev=3.0, bid=None, ask=None, age=1.0):
    return Quote(price, prev, bid or price - 0.01, ask or price + 0.01, 3_000_000, 1_000_000, age_sec=age)


def ev(sym="ABCD", text="ABCD receives FDA approval for lead drug", source="news", form="", age=5):
    return Event(sym, text, source, datetime.now(timezone.utc) - timedelta(seconds=age), form)


STRONG = {"verdict": "strong", "confidence": 0.85, "reason": "FDA approval is material", "model": "fast"}


@pytest.fixture(autouse=True)
def regular_session(monkeypatch):
    monkeypatch.setattr(eng, "session", lambda *a, **k: "regular")


# ======================= instant triage =======================
def test_triage_rules():
    assert triage("XYZ announces $10M registered direct offering")[0] == "trap"
    assert triage("XYZ prices underwritten public offering of common stock")[0] == "trap"
    assert triage("XYZ announces 1-for-20 reverse stock split")[0] == "trap"
    assert triage("XYZ receives FDA approval for Drug A")[0] == "strong"
    assert triage("XYZ signs definitive merger agreement with BigCo")[0] == "strong"
    assert triage("XYZ to present at investor conference")[0] == "neutral"
    assert triage("XYZ wins $5M contract; announces at-the-market offering")[0] == "trap"
    assert triage_form("424B5") == "trap" and triage_form("8-K") == "neutral" and triage_form("10-Q") == "ignore"


# ======================= immediate mode =======================
def test_strong_news_on_mover_buys_with_risk_sizing(tmp_path):
    b, sink = FakeBroker(mover()), Sink()
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), sink)
    assert run(e.handle(ev())) == "bought"
    sym, qty, side, price, extended = b.placed[0]
    limit = round_price(4.01 * 1.01)
    stop = round_price(4.0 * 0.95)
    # $200 would buy 49 shares, but 1% risk ($10) / (4.05 - 3.80) caps it at 40
    assert side == "buy" and price == limit and not extended and qty == 40
    p = e.positions["ABCD"]
    assert p.stop == stop and p.target == round_price(limit + 2 * (limit - stop))
    assert "BUY ABCD" in sink.sent[-1][1]
    assert "ABCD" in Engine(cfg(tmp_path), b, FakeBrain(STRONG), sink).positions   # survives restart
    assert run(e.handle(ev())) == "dupe"
    assert run(e.handle(ev(text="ABCD FDA approval: more details"))) == "skip-sym"


def test_offering_blocks_later_good_news(tmp_path):
    b, brain = FakeBroker(mover()), FakeBrain(STRONG)
    e = Engine(cfg(tmp_path), b, brain, Sink())
    assert run(e.handle(ev(text="SEC 424B5: ABCD CORP", source="edgar", form="424B5"))) == "trap"
    assert run(e.handle(ev())) == "skip-sym"
    assert brain.calls == 0 and not b.placed


@pytest.mark.parametrize("q,expected", [
    (mover(price=3.1, prev=3.0), "filtered"),     # not moving
    (mover(price=180, prev=150), "skip-price"),   # not a small cap
    (mover(bid=3.8, ask=4.2), "filtered"),        # spread too wide
    (mover(age=600), "filtered"),                 # stale price data
])
def test_filters_before_ai(tmp_path, q, expected):
    brain = FakeBrain(STRONG)
    e = Engine(cfg(tmp_path), FakeBroker(q), brain, Sink())
    assert run(e.handle(ev())) == expected and brain.calls == 0


def test_share_count_filter(tmp_path):
    brain = FakeBrain(STRONG)
    e = Engine(cfg(tmp_path), FakeBroker(mover(), shares=400e6), brain, Sink())
    assert run(e.handle(ev())) == "filtered" and brain.calls == 0
    assert "400M shares" in open(tmp_path / "smallcap.csv").read()
    # unknown share count: allowed by default, blocked if required
    assert run(Engine(cfg(tmp_path), FakeBroker(mover(), shares=None), FakeBrain(STRONG), Sink()).handle(ev("UNKN"))) == "bought"
    assert run(Engine(cfg(tmp_path, require_share_data=True), FakeBroker(mover(), shares=None),
                      FakeBrain(STRONG), Sink()).handle(ev("UNKB"))) == "filtered"


def test_ai_silence_or_weak_means_no_trade(tmp_path):
    b = FakeBroker(mover())
    assert run(Engine(cfg(tmp_path), b, FakeBrain(None), Sink()).handle(ev())) == "pass"
    weak = {"verdict": "weak", "confidence": 0.7, "reason": "vague PR", "model": "x"}
    assert run(Engine(cfg(tmp_path), b, FakeBrain(weak), Sink()).handle(ev(sym="EFGH"))) == "pass"
    assert not b.placed


def test_stale_news_and_naive_timestamps(tmp_path):
    e = Engine(cfg(tmp_path), FakeBroker(mover()), FakeBrain(STRONG), Sink())
    assert run(e.handle(ev(age=600))) == "stale"
    naive = Event("NAIV", "NAIV receives FDA approval", "news", datetime.now(timezone.utc).replace(tzinfo=None))
    assert run(e.handle(naive)) == "bought"


def test_no_fill_cancels(tmp_path):
    b = FakeBroker(mover())
    b.fill_mode = "none"
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    assert run(e.handle(ev())) == "no-fill" and not e.positions and b.orders["o0"][0] == "canceled"


def test_limits_respected(tmp_path):
    e = Engine(cfg(tmp_path, max_positions=1), FakeBroker(mover()), FakeBrain(STRONG), Sink())
    assert run(e.handle(ev("AAAA", "AAAA receives FDA approval"))) == "bought"
    assert run(e.handle(ev("BBBB", "BBBB receives FDA approval"))) == "skip-limits"


def test_premarket_uses_extended_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "session", lambda *a, **k: "premarket")
    b = FakeBroker(mover())
    assert run(Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink()).handle(ev())) == "bought"
    assert b.placed[0][4] is True
    monkeypatch.setattr(eng, "session", lambda *a, **k: "closed")
    assert run(Engine(cfg(tmp_path), FakeBroker(mover()), FakeBrain(STRONG), Sink()).handle(ev("ZZZZ"))) == "skip-session"


def test_parallel_events_respect_position_limit(tmp_path):
    from bot.smallcap.main import worker

    class SlowBrain(FakeBrain):
        async def judge(self, *a, **kw):
            await asyncio.sleep(0.2)
            return STRONG

    e = Engine(cfg(tmp_path, max_positions=2), FakeBroker(mover()), SlowBrain(STRONG), Sink())

    async def go():
        q, stats = asyncio.Queue(), {}
        ws = [asyncio.create_task(worker(q, e, stats)) for _ in range(4)]
        for i in range(4):
            await q.put(ev("RUN" + "ABCD"[i], "RUN" + "ABCD"[i] + " receives FDA approval"))
        await q.join()
        for w in ws:
            w.cancel()
        return stats
    stats = run(go())
    assert len(e.positions) == 2 and stats["bought"] == 2 and stats["skip-limits"] == 2


# ======================= pullback mode =======================
PB = SimpleNamespace(pullback_min_pct=3.0, pullback_max_pct=15.0, bounce_pct=1.5)


def feed(w, prices):
    return [pullback_step(w, p, PB) for p in prices]


def test_pullback_state_machine():
    w = Watch("X", 0, high=4.00)
    # spike to 4.40, dip to 4.20 (-4.5% = pullback), low 4.15, then a bounce of +1.7% -> buy
    assert feed(w, [4.20, 4.40, 4.30, 4.20, 4.15, 4.18]) == ["wait"] * 6
    assert w.state == "pulling" and w.high == 4.40 and w.low == 4.15
    assert pullback_step(w, 4.22, PB) == "buy"
    w2 = Watch("Y", 0, high=4.00)                 # small wiggles never count as a pullback
    assert feed(w2, [4.05, 4.00, 3.95, 4.02]) == ["wait"] * 4 and w2.state == "spiking"
    w3 = Watch("Z", 0, high=5.00)                 # a collapse is abandoned, not bought
    assert feed(w3, [4.80, 4.50, 4.20]) == ["wait", "wait", "abandon"]


def _watching(tmp_path, vwap=None, **kw):
    b, sink = FakeBroker(mover(price=4.0), vwap=vwap), Sink()
    e = Engine(cfg(tmp_path, entry_mode="pullback", **kw), b, FakeBrain(STRONG), sink)
    assert run(e.handle(ev())) == "watching" and not b.placed
    return e, b, sink


def tick_prices(e, b, prices, age=1.0):
    for p in prices:
        b.q = mover(price=p, age=age)
        run(e.tick())


def test_pullback_buy_with_stop_under_the_low(tmp_path):
    e, b, sink = _watching(tmp_path, vwap=3.90)
    e.cfg.min_stop_pct = e.cfg.min_stop_cents = 0          # this test is about the dip-low rule on its own
    tick_prices(e, b, [4.40, 4.20, 4.10, 4.12])
    assert not b.placed and e.watching["ABCD"].low == 4.10
    tick_prices(e, b, [4.17])                     # +1.7% off the low, above VWAP -> buy
    p = e.positions["ABCD"]
    assert p.stop == round_price(4.10 * 0.99)     # just under the pullback low
    assert "ABCD" not in e.watching and "pullback bounce" in open(tmp_path / "smallcap.csv").read()
    assert any("BUY ABCD" in t for _, t in sink.sent)


def test_pullback_waits_while_below_vwap(tmp_path):
    e, b, sink = _watching(tmp_path, vwap=4.30)
    tick_prices(e, b, [4.40, 4.20, 4.10, 4.17])   # bounce, but still under VWAP 4.30
    assert not e.positions and "ABCD" in e.watching
    b.vwap_val = 4.00
    e.watching["ABCD"].vwap_at = 0                # force a VWAP refresh
    tick_prices(e, b, [4.18])
    assert "ABCD" in e.positions


def test_pullback_abandons_and_expires(tmp_path):
    e, b, sink = _watching(tmp_path)
    tick_prices(e, b, [4.40, 4.00, 3.70])          # -16% from the high: failed move
    assert not e.watching and not b.placed and "faded" in sink.sent[-1][1]
    (tmp_path / "x").mkdir()
    e2, b2, _ = _watching(tmp_path / "x", watch_min=0)
    tick_prices(e2, b2, [4.10])
    assert not e2.watching and "watch-expired" in open(tmp_path / "x" / "smallcap.csv").read()


def test_trap_news_drops_watched_stock(tmp_path):
    e, b, sink = _watching(tmp_path)
    assert run(e.handle(ev(text="ABCD announces $8M registered direct offering"))) == "trap"
    assert not e.watching


def test_ignores_stale_quotes_while_watching(tmp_path):
    e, b, sink = _watching(tmp_path)
    tick_prices(e, b, [4.40, 4.20, 4.10, 4.20], age=300)
    assert e.watching["ABCD"].state == "spiking" and not b.placed


def test_watchlist_cap(tmp_path):
    e, b, sink = _watching(tmp_path, max_watch=1)
    assert run(e.handle(ev("EFGH", "EFGH receives FDA approval"))) == "skip-watchlist-full"


# ======================= exits =======================
def _bought(tmp_path, **kw):
    b, sink = FakeBroker(mover()), Sink()
    e = Engine(cfg(tmp_path, **kw), b, FakeBrain(STRONG), sink)
    run(e.handle(ev()))
    return e, b, sink, e.positions["ABCD"]


def test_stop_loss_exit(tmp_path):
    e, b, sink, p = _bought(tmp_path)
    b.q = mover(price=p.stop - 0.05)
    run(e.tick())
    assert "ABCD" not in e.positions and b.placed[-1][2] == "sell"
    assert "stop-loss" in sink.sent[-1][1] and "SOLD ABCD -$" in sink.sent[-1][1]


def test_trailing_stop_locks_profit(tmp_path):
    e, b, sink, p = _bought(tmp_path, reward_risk=10)    # far target so the trail does the work
    entry = p.entry
    b.q = mover(price=entry * 1.10)
    run(e.tick())
    assert e.positions["ABCD"].stop == round_price(entry * 1.10 * 0.96)
    b.q = mover(price=entry * 1.05)
    run(e.tick())
    assert "ABCD" not in e.positions and "trailing stop" in sink.sent[-1][1] and "+$" in sink.sent[-1][1]


def test_target_and_time_exits(tmp_path):
    e, b, sink, p = _bought(tmp_path)
    b.q = mover(price=p.target + 0.1)
    run(e.tick())
    assert "target" in sink.sent[-1][1]
    (tmp_path / "t2").mkdir()
    e, b, sink, p = _bought(tmp_path / "t2", max_hold_min=0)
    run(e.tick())
    assert "time limit" in sink.sent[-1][1]


def test_partial_exit_then_rest(tmp_path):
    e, b, sink, p = _bought(tmp_path)
    qty = p.qty
    b.fill_mode = "partial"
    b.q = mover(price=p.stop - 0.05)
    run(e.tick())
    sells = [o for o in b.placed if o[2] == "sell"]
    assert sells[0][1] == qty and sells[1][1] == qty / 2 and "ABCD" not in e.positions


def test_daily_loss_limit_sells_and_stops(tmp_path):
    e, b, sink, p = _bought(tmp_path)
    b.equity = (940.0, 1000.0)
    run(e.check_daily_loss())
    assert not e.positions and any("daily loss" in t for _, t in sink.sent)
    assert run(e.handle(ev("NEWW", "NEWW receives FDA approval"))) == "skip-halted-day"


# ======================= feeds =======================
ATOM = b"""<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>8-K - ACME BIO INC (0001234567) (Filer)</title>
<summary type="html">&lt;b&gt;Filed:&lt;/b&gt; 2026-11-03 Item 8.01 Other Events</summary>
<updated>2026-11-03T08:01:02-05:00</updated><category scheme="https://www.sec.gov/" label="form type" term="8-K"/></entry>
<entry><title>424B5 - DILUTE CORP (0007654321) (Filer)</title><updated>2026-11-03T08:02:00-05:00</updated>
<category term="424B5"/></entry>
<entry><title>10-Q - IGNORED CO (0001111111) (Filer)</title><updated>2026-11-03T08:03:00-05:00</updated>
<category term="10-Q"/></entry>
<entry><title>8-K - UNKNOWN CO (0009999999) (Filer)</title><updated>2026-11-03T08:03:00-05:00</updated>
<category term="8-K"/></entry>
</feed>"""


def test_edgar_parse():
    cik = load_cik_map(json.dumps({"0": {"cik_str": 1234567, "ticker": "acme", "title": "x"},
                                   "1": {"cik_str": 7654321, "ticker": "DLTE", "title": "y"},
                                   "2": {"cik_str": 1111111, "ticker": "IGN", "title": "z"}}).encode())
    evs = parse_edgar_atom(ATOM, cik)
    assert [(e.symbol, e.form) for e in evs] == [("ACME", "8-K"), ("DLTE", "424B5")]
    assert "Item 8.01" in evs[0].text and evs[0].at.tzinfo is not None


HALTS = b"""<?xml version="1.0"?><rss version="2.0" xmlns:ndaq="http://www.nasdaqtrader.com/"><channel>
<item><ndaq:HaltDate>11/03/2026</ndaq:HaltDate><ndaq:IssueSymbol>RUNR</ndaq:IssueSymbol>
<ndaq:ReasonCode>LUDP</ndaq:ReasonCode><ndaq:ResumptionTradeTime></ndaq:ResumptionTradeTime></item>
<item><ndaq:IssueSymbol>BACK</ndaq:IssueSymbol><ndaq:ResumptionTradeTime>10:05:00</ndaq:ResumptionTradeTime></item>
</channel></rss>"""


def test_halts_parse_and_block(tmp_path):
    assert parse_halts(HALTS) == {"RUNR"}

    class H: halted = {"ABCD"}
    e = Engine(cfg(tmp_path), FakeBroker(mover()), FakeBrain(STRONG), Sink(), halts=H())
    assert run(e.handle(ev())) == "skip-halted"


def test_session_windows():
    d = datetime(2026, 11, 3, tzinfo=NY)
    assert session(d.replace(hour=5), False) == "premarket"
    assert session(d.replace(hour=10), True) == "regular"
    assert session(d.replace(hour=15, minute=55), True) == "closing"
    assert session(d.replace(hour=20), False) == "closed"
    assert session(datetime(2026, 11, 7, 6, tzinfo=NY), False) == "closed"


def test_rate_limiter():
    rl = RateLimiter(3, per=60)
    assert [rl.allow() for _ in range(5)] == [True, True, True, False, False]


# ======================= real alpaca-py code vs a fake Alpaca server =======================
def iso(dt):
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class FakeAlpaca(BaseHTTPRequestHandler):
    """Speaks Alpaca's real JSON wire format, so AlpacaBroker runs its true parsing code."""
    posted = []
    trade_age = 3
    delayed_status, delayed_calls = 200, 0

    def _send(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a): pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        now = datetime.now(timezone.utc)
        today_bar = {"t": iso(datetime.now(NY).replace(hour=4, minute=0, second=0, microsecond=0)),
                     "o": 3.2, "h": 4.5, "l": 3.1, "c": 4.1, "v": 900000, "n": 5000, "vw": 3.9}
        prev_bar = {"t": iso(now - timedelta(days=1)), "o": 3.0, "h": 3.1, "l": 2.9, "c": 3.0,
                    "v": 300000, "n": 900, "vw": 3.0}
        snap = {"latestTrade": {"t": iso(now - timedelta(seconds=FakeAlpaca.trade_age)), "x": "V", "p": 4.12, "s": 100, "c": ["@"],
                                "i": 1, "z": "C"},
                "latestQuote": {"t": iso(now), "ax": "V", "ap": 4.14, "as": 3, "bx": "V", "bp": 4.10, "bs": 2,
                                "c": ["R"], "z": "C"},
                "minuteBar": today_bar, "dailyBar": today_bar, "prevDailyBar": prev_bar}
        if u.path == "/v2/stocks/snapshots":
            assert q.get("feed") in ("iex", "delayed_sip")
            if q["feed"] == "delayed_sip":
                FakeAlpaca.delayed_calls += 1
                if FakeAlpaca.delayed_status != 200:
                    return self._send({"message": "subscription does not permit querying recent SIP data"},
                                      FakeAlpaca.delayed_status)
                # the whole market: a 1-cent spread and 30x the volume IEX saw
                snap = {**snap, "latestQuote": {**snap["latestQuote"], "ap": 4.13, "bp": 4.12},
                        "dailyBar": {**today_bar, "v": 27_000_000}, "prevDailyBar": {**prev_bar, "v": 3_000_000}}
            syms = q["symbols"].split(",")
            return self._send({s: snap for s in syms if s != "NODATA"})
        if u.path == "/v2/stocks/bars":
            assert q["timeframe"] == "1Min" and q.get("feed") == "iex"
            bars = [{"t": iso(now - timedelta(minutes=2)), "o": 4, "h": 4, "l": 4, "c": 4, "v": 1000, "n": 1, "vw": 4.0},
                    {"t": iso(now - timedelta(minutes=1)), "o": 5, "h": 5, "l": 5, "c": 5, "v": 3000, "n": 1, "vw": 5.0}]
            return self._send({"bars": {q["symbols"]: bars}, "next_page_token": None})
        if u.path.startswith("/v2/assets/"):
            sym = u.path.rsplit("/", 1)[1]
            return self._send({"id": "9a1b2c3d-0000-0000-0000-000000000001", "class": "us_equity",
                               "exchange": "OTC" if sym == "OTCX" else "NASDAQ", "symbol": sym, "status": "active",
                               "tradable": True, "marginable": True, "shortable": True, "easy_to_borrow": True,
                               "fractionable": True})
        if u.path == "/v2/account":
            return self._send({"id": "9a1b2c3d-0000-0000-0000-000000000002", "account_number": "PA1",
                               "status": "ACTIVE", "equity": "650.25", "last_equity": "640.00"})
        if u.path == "/v2/clock":
            return self._send({"timestamp": iso(now), "is_open": True, "next_open": iso(now + timedelta(days=1)),
                               "next_close": iso(now + timedelta(hours=3))})
        if u.path.startswith("/v2/orders/"):
            return self._send(self._order("filled", "40", "4.15"))
        self._send({"message": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeAlpaca.posted.append(body)
        self._send(self._order("accepted", "0", None))

    def do_DELETE(self):
        self.send_response(204); self.end_headers()

    @staticmethod
    def _order(status, filled, avg):
        now = iso(datetime.now(timezone.utc))
        return {"id": "61e69015-8549-4bfd-b9c3-01e75843f47d", "client_order_id": "c1", "created_at": now,
                "updated_at": now, "submitted_at": now, "filled_at": None,
                "asset_id": "9a1b2c3d-0000-0000-0000-000000000001", "symbol": "ABCD", "asset_class": "us_equity",
                "qty": "40", "filled_qty": filled, "filled_avg_price": avg, "order_class": "simple",
                "order_type": "limit", "type": "limit", "side": "buy", "time_in_force": "day",
                "limit_price": "4.15", "status": status, "extended_hours": True}


@pytest.fixture
def alpaca(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeAlpaca)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"

    def fake_get(u, headers=None, timeout=5):
        if "profile2" in u:
            return {"ticker": "ABCD", "shareOutstanding": 12.5}
        if "finnhub.io/api/v1/quote" in u:
            return {"c": 4.20, "pc": 3.0, "t": int(time.time())}
        if "company_tickers" in u:
            assert headers and "User-Agent" in headers
            return {"0": {"cik_str": 1234567, "ticker": "ABCD", "title": "x"}}
        if "companyconcept/CIK0001234567/" in u:
            return {"units": {"shares": [{"end": "2026-06-30", "val": 9000000, "filed": "2026-08-01"},
                                         {"end": "2026-09-30", "val": 11000000, "filed": "2026-11-01"}]}}
        raise AssertionError(u)

    c = cfg(tmp_path)
    c.alpaca_key, c.alpaca_secret, c.finnhub_key, c.edgar_user_agent = "k", "s", "", ""
    yield AlpacaBroker(c, trading_url=url, data_url=url, http_get=fake_get), c
    srv.shutdown()


def test_real_client_quotes_and_vwap(alpaca, monkeypatch):
    import bot.smallcap.broker as br
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 1.0)   # as if at the close, any time of day
    broker, c = alpaca
    qs = broker.quotes(["ABCD", "NODATA"])
    q = qs["ABCD"]
    assert "NODATA" not in qs
    assert q.price == 4.12 and q.prev_close == 3.0 and round(q.gap_pct, 1) == 37.3
    assert q.bid == 4.10 and q.ask == 4.14 and q.rel_volume == 3.0 and 0 <= q.age_sec < 30
    assert broker.vwap("ABCD") == pytest.approx((4 * 1000 + 5 * 3000) / 4000)


def test_real_client_finnhub_and_shares(alpaca):
    broker, c = alpaca
    assert broker.quote("ABCD").price == 4.12                # no Finnhub key: Alpaca price
    c.finnhub_key = "fk"
    assert broker.quote("ABCD").source == "alpaca-iex"       # Alpaca price 3s old: Finnhub not needed
    FakeAlpaca.trade_age = 120                              # IEX hasn't printed for 2 min
    try:
        q = broker.quote("ABCD")
    finally:
        FakeAlpaca.trade_age = 3
    assert q.price == 4.20 and q.source == "finnhub"
    assert broker.shares_outstanding("ABCD") == 12_500_000   # Finnhub reports millions
    c.finnhub_key, c.edgar_user_agent = "", "test bot me@example.com"
    broker._shares.clear()
    assert broker.shares_outstanding("ABCD") == 11_000_000   # SEC: latest filing wins
    c.edgar_user_agent = ""
    broker._shares.clear()
    assert broker.shares_outstanding("ABCD") is None         # no sources configured


def test_real_client_orders_account_clock_assets(alpaca):
    broker, c = alpaca
    FakeAlpaca.posted.clear()
    oid = broker.limit("ABCD", 40, "buy", 4.1512, True)
    sent = FakeAlpaca.posted[-1]
    assert sent["symbol"] == "ABCD" and sent["side"] == "buy" and sent["type"] == "limit"
    assert float(sent["qty"]) == 40 and float(sent["limit_price"]) == 4.15
    assert sent["time_in_force"] == "day" and sent["extended_hours"] is True
    assert broker.order(oid) == ("filled", 40.0, 4.15)
    broker.cancel(oid)
    broker.market_sell("ABCD", 40)
    assert FakeAlpaca.posted[-1]["type"] == "market" and FakeAlpaca.posted[-1]["side"] == "sell"
    assert broker.account() == (650.25, 640.0)
    is_open, nxt_open, nxt_close, ts = broker.clock()
    assert is_open is True and nxt_close > ts
    assert broker.asset_ok("ABCD") is True and broker.asset_ok("OTCX") is False


def test_full_engine_on_real_client(alpaca):
    """Whole fast path through real alpaca-py parsing: headline -> checks -> AI -> limit buy -> fill."""
    broker, c = alpaca
    FakeAlpaca.posted.clear()
    e = Engine(c, broker, FakeBrain(STRONG), Sink())
    assert run(e.handle(ev())) == "bought"
    assert e.positions["ABCD"].entry == 4.15 and FakeAlpaca.posted[0]["side"] == "buy"


# ======================= AI race =======================
class RaceLLM(BaseHTTPRequestHandler):
    delays = {"slow": 3.0, "fast": 0.1}
    replies = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(self.delays.get(body["model"], 0))
        content = self.replies.get(body["model"]) or json.dumps(
            {"verdict": "strong", "confidence": 0.9, "reason": f"from {body['model']}"})
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": content}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a): pass


def test_ai_race_fastest_wins_garbage_skipped_timeout(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), RaceLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = cfg(tmp_path, llm_base_url=f"http://127.0.0.1:{srv.server_port}/v1", llm_api_key="k",
            llm_models=["slow", "fast"], llm_timeout_sec=2.0)
    t = time.time()
    out = run(Brain(c).judge("ABCD", "FDA approval", {}))
    assert out["model"] == "fast" and time.time() - t < 1.5
    # the fastest model answers nonsense -> the next valid answer is used
    RaceLLM.delays, RaceLLM.replies = {"junk": 0.05, "ok": 0.3}, {"junk": "I think it's good!"}
    c.llm_models = ["junk", "ok"]
    assert run(Brain(c).judge("ABCD", "FDA approval", {}))["model"] == "ok"
    RaceLLM.delays, RaceLLM.replies = {"slow": 3.0}, {}
    c.llm_models, c.llm_timeout_sec = ["slow"], 0.5
    t = time.time()
    assert run(Brain(c).judge("ABCD", "FDA approval", {})) is None and time.time() - t < 1.5
    srv.shutdown()


def test_ai_parse_defensive():
    assert parse('ok {"verdict":"STRONG","confidence":0.8,"reason":"x"}')["verdict"] == "strong"
    assert parse('```json\n{"verdict": "strong", "confidence": 0.8, "reason": "FDA appr')["verdict"] == "strong"
    assert parse('<think>long reasoning</think>```json{"verdict":"trap","confidence":1}```')["verdict"] == "trap"
    assert parse('{"verdict":"weak","confidence":"high"}')["confidence"] == 0.0
    with pytest.raises(ValueError):
        parse('{"verdict":"maybe"}')


def test_live_money_latched(monkeypatch):
    monkeypatch.setenv("SMALLCAP_ALPACA_API_KEY", "k"); monkeypatch.setenv("SMALLCAP_ALPACA_SECRET_KEY", "s")
    monkeypatch.setenv("SMALLCAP_PAPER", "false")
    with pytest.raises(SystemExit):
        SCConfig().validate()


def test_premarket_quote_uses_yesterdays_close():
    """Before the open there's no daily bar for today yet: gap must be vs yesterday's close."""
    from bot.smallcap.broker import snapshot_to_quote
    now = datetime.now(timezone.utc)
    yesterday = SimpleNamespace(timestamp=now - timedelta(days=1), close=3.0, volume=500000)
    two_days = SimpleNamespace(timestamp=now - timedelta(days=2), close=2.8, volume=400000)
    snap = SimpleNamespace(daily_bar=yesterday, previous_daily_bar=two_days,
                           latest_trade=SimpleNamespace(price=4.5, timestamp=now - timedelta(seconds=5)),
                           latest_quote=SimpleNamespace(bid_price=4.45, ask_price=4.55))
    q = snapshot_to_quote(snap)
    assert q.prev_close == 3.0 and round(q.gap_pct) == 50
    assert q.day_volume is None and q.rel_volume is None     # unknown, so the volume filter is skipped
    assert snapshot_to_quote(None) is None
    no_quote = SimpleNamespace(daily_bar=yesterday, previous_daily_bar=None, latest_trade=None, latest_quote=None)
    q2 = snapshot_to_quote(no_quote)
    assert q2.price == 3.0 and q2.bid == 0 and q2.spread_pct is None and q2.age_sec is None


def test_null_snapshot_from_alpaca(alpaca, monkeypatch):
    broker, c = alpaca
    orig = FakeAlpaca.do_GET

    def with_null(self):
        if self.path.startswith("/v2/stocks/snapshots") and "NULLX" in self.path:
            return self._send({"NULLX": None})
        return orig(self)
    monkeypatch.setattr(FakeAlpaca, "do_GET", with_null)
    assert broker.quotes(["NULLX"]) == {}


def test_burst_of_headlines_all_get_checked(tmp_path):
    """The bug from the first live night: 4 events at once with room for 3 positions made the
    4th skip with 'skip-limits' while nothing was held. Every event must now be evaluated."""
    from bot.smallcap.main import worker

    class SlowBroker(FakeBroker):
        def quote(self, s):
            time.sleep(0.3)                    # real API round trip
            return super().quote(s)

    b = SlowBroker(mover(price=180, prev=150))          # big caps: filtered on price
    b.per_symbol["RUNR"] = mover()                      # the one real small-cap mover
    e = Engine(cfg(tmp_path, max_positions=3), b, FakeBrain(STRONG), Sink())

    async def go():
        q, stats = asyncio.Queue(), {}
        ws = [asyncio.create_task(worker(q, e, stats)) for _ in range(4)]
        for s in ["BIGA", "BIGB", "BIGC", "BIGD", "BIGE", "RUNR"]:
            await q.put(ev(s, f"{s} receives FDA approval"))
        await q.join()
        for w in ws:
            w.cancel()
        return stats
    stats = run(go())
    assert stats.get("skip-limits", 0) == 0 and stats["skip-price"] == 5 and stats["bought"] == 1
    assert "RUNR" in e.positions and e.reserved == 0


def test_clock_is_cached(tmp_path):
    class CountingBroker(FakeBroker):
        calls = 0
        def clock(self):
            CountingBroker.calls += 1
            return super().clock()
    e = Engine(cfg(tmp_path), CountingBroker(mover(price=180, prev=150)), FakeBrain(STRONG), Sink())
    for i in range(5):
        run(e.handle(ev("BIG" + "ABCDE"[i], "BIG" + "ABCDE"[i] + " receives FDA approval")))
    assert CountingBroker.calls == 1


# ======================= gainers scanner =======================
class FakeScreenerAPI(BaseHTTPRequestHandler):
    """Alpaca screener + news endpoints in their real JSON format."""
    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a): pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        now = datetime.now(timezone.utc)
        if u.path.endswith("/screener/stocks/movers"):
            return self._send({"gainers": [
                {"symbol": "RUNR", "percent_change": 42.0, "change": 1.2, "price": 4.05},   # small cap jumping
                {"symbol": "QUIET", "percent_change": 25.0, "change": 0.5, "price": 2.50},
                {"symbol": "BIGCO", "percent_change": 12.0, "change": 20.0, "price": 190.0}, # not a small cap
                {"symbol": "SLOW", "percent_change": 3.0, "change": 0.1, "price": 5.00},     # not moving enough
                {"symbol": "ABCDW", "percent_change": 80.0, "change": 0.2, "price": 1.20},   # warrant
            ], "losers": [], "market_type": "stocks", "last_updated": iso(now)})
        if u.path.endswith("/news"):
            items = []
            if q.get("symbols") == "RUNR":
                items = [{"id": 1, "headline": "RUNR receives FDA approval for lead drug", "author": "x",
                          "created_at": iso(now - timedelta(minutes=95)), "updated_at": iso(now),
                          "summary": "Approval covers adults.", "content": "", "url": "https://x", "images": [],
                          "symbols": ["RUNR"], "source": "benzinga"}]
            return self._send({"news": items, "next_page_token": None})
        self.send_response(404); self.end_headers()


def test_movers_scanner_with_real_clients(tmp_path):
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.historical.screener import ScreenerClient
    from bot.smallcap.feeds import movers_scanner
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeScreenerAPI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    c = cfg(tmp_path, scan_sec=0.05)

    async def go():
        q, stop = asyncio.Queue(), asyncio.Event()
        task = asyncio.create_task(movers_scanner(q, c, stop, ScreenerClient("k", "s", url_override=url),
                                                  NewsClient("k", "s", url_override=url)))
        await asyncio.sleep(0.6)                 # several scan cycles
        stop.set(); task.cancel()
        out = []
        while not q.empty():
            out.append(q.get_nowait())
        return out
    evs = run(go())
    srv.shutdown()
    assert [e.symbol for e in evs] == ["RUNR", "QUIET"]          # once each, filters applied
    runr, nonews = evs
    assert runr.source == "scanner" and "FDA approval" in runr.text and "95 min ago" in runr.text
    assert "no news found" in nonews.text
    # scanner events are fresh even though the headline is old, and flow through the normal pipeline
    e = Engine(cfg(tmp_path), FakeBroker(mover()), FakeBrain(STRONG), Sink())
    assert run(e.handle(runr)) == "bought"
    weak = {"verdict": "weak", "confidence": 0.8, "reason": "no catalyst", "model": "x"}
    e2 = Engine(cfg(tmp_path), FakeBroker(mover(price=2.5, prev=2.0)), FakeBrain(weak), Sink())
    assert run(e2.handle(nonews)) == "pass"


def test_warrants_units_rights_rejected(tmp_path):
    from bot.smallcap.catalysts import is_common_stock_symbol
    assert is_common_stock_symbol("RUNR") and is_common_stock_symbol("AAPL") and is_common_stock_symbol("GOOGL")
    assert not any(is_common_stock_symbol(s) for s in ["ABCDW", "ABCDU", "ABCDR", "BRK.B", "AB1", ""])
    e = Engine(cfg(tmp_path), FakeBroker(mover()), FakeBrain(STRONG), Sink())
    assert run(e.handle(ev("ABCDW", "ABCDW receives FDA approval"))) == "skip-asset"



# ======================= v8: early close, day-high pullbacks, daily summary =======================
def test_early_close_day_uses_alpacas_clock():
    d = datetime(2026, 11, 27, 12, 55, tzinfo=NY)          # day after Thanksgiving: market shuts at 1pm
    assert session(d, True, mins_to_close=5) == "closing"
    assert session(d, True, mins_to_close=120) == "regular"
    assert session(d.replace(hour=15, minute=55), True) == "closing"   # no clock info: old rule still works


def test_engine_session_reads_next_close(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "session", session)            # the real one (autouse fixture faked it)
    class EarlyClose(FakeBroker):
        def clock(self):
            return True, None, datetime.now(timezone.utc) + timedelta(minutes=4), None
    e = Engine(cfg(tmp_path), EarlyClose(mover()), FakeBrain(STRONG), Sink())
    assert run(e._session()) == "closing"


def test_watch_starts_from_todays_high(tmp_path):
    b = FakeBroker(mover(price=4.40), vwap=4.0)
    b.day_high = 4.70                                        # spiked earlier, now 6% off the high
    e = Engine(cfg(tmp_path, entry_mode="pullback"), b, FakeBrain(STRONG), Sink())
    assert run(e.handle(ev())) == "watching"
    w = e.watching["ABCD"]
    assert w.high == 4.70 and w.state == "pulling" and w.low == 4.40
    tick_prices(e, b, [4.48])                               # +1.8% bounce above VWAP -> buy right away
    assert "ABCD" in e.positions


def test_already_faded_stock_not_watched(tmp_path):
    b = FakeBroker(mover(price=4.0))
    b.day_high = 5.50                                        # -27% from the high: the move is over
    e = Engine(cfg(tmp_path, entry_mode="pullback"), b, FakeBrain(STRONG), Sink())
    assert run(e.handle(ev())) == "faded" and not e.watching


def test_daily_summary_once_after_close(tmp_path, monkeypatch):
    class Closed(FakeBroker):
        def clock(self): return False, None, None, None
    sink = Sink()
    e = Engine(cfg(tmp_path), Closed(mover()), FakeBrain(STRONG), sink)
    e.day_stats = {"trades": 3, "wins": 2, "pnl": 12.5, "watched": 5}
    fake_now = datetime(2026, 11, 3, 16, 5, tzinfo=NY)       # Tuesday 4:05pm New York
    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None): return fake_now if tz else fake_now.replace(tzinfo=None)
    monkeypatch.setattr(eng, "datetime", FakeDT)
    monkeypatch.setattr(eng, "session", session)            # real session(): clock says closed
    run(e.maybe_daily_summary()); run(e.maybe_daily_summary())
    summaries = [t for _, t in sink.sent if t.startswith("Small-cap day")]
    assert summaries == ["Small-cap day: 2/3 wins, +$12.50"]


def test_exit_updates_day_stats(tmp_path):
    e, b, sink, p = _bought(tmp_path)
    b.q = mover(price=p.target + 0.1)
    run(e.tick())
    assert e.day_stats["trades"] == 1 and e.day_stats["wins"] == 1 and e.day_stats["pnl"] > 0


# ======================= performance report =======================
def test_report_round_trips_long_short_partial():
    from bot.report import round_trips, summarize
    t = lambda m: f"2026-11-03T14:{m:02d}:00Z"
    fills = [
        {"symbol": "AAPL", "side": "buy", "qty": "10", "price": "100", "transaction_time": t(1)},
        {"symbol": "AAPL", "side": "sell", "qty": "4", "price": "103", "transaction_time": t(2)},   # partial exit
        {"symbol": "AAPL", "side": "sell", "qty": "6", "price": "99", "transaction_time": t(3)},
        {"symbol": "TSLA", "side": "sell_short", "qty": "5", "price": "200", "transaction_time": t(4)},
        {"symbol": "TSLA", "side": "buy", "qty": "5", "price": "190", "transaction_time": t(5)},
        {"symbol": "BTC/USD", "side": "buy", "qty": "0.01", "price": "70000", "transaction_time": t(6)},  # still open
    ]
    trades = round_trips(fills)
    assert [(x["symbol"], x["side"], x["pnl"]) for x in trades] == [("AAPL", "long", 6.0), ("TSLA", "short", 50.0)]
    text = "\n".join(summarize(trades))
    assert "Trades: 2" in text and "Win rate: 100%" in text and "+$56.00" in text


def test_report_journal_sections(tmp_path):
    from bot.report import journal_lines
    main = tmp_path / "trades.csv"
    main.write_text("time,symbol,side,score,price,qty,stop,target,llm_decision,llm_reason,action,reasons\n"
                    "2026-11-03T15:00:00+00:00,NVDA,buy,4,180,5,177,186,approve,ok,ordered,x\n"
                    "2026-11-03T15:05:00+00:00,AMD,buy,3,150,5,147,156,veto,earnings tomorrow,skipped,x\n")
    out = "\n".join(journal_lines(str(main), "2026-11-03", "main"))
    assert "ordered 1" in out and "4/5: 1" in out and "earnings tomorrow" in out
    e = Engine(cfg(tmp_path), FakeBroker(mover(price=3.1, prev=3.0)), FakeBrain(STRONG), Sink())
    run(e.handle(ev()))
    out = "\n".join(journal_lines(str(tmp_path / "smallcap.csv"), "2000", "smallcap"))
    assert "filtered 1" in out and "only N%" in out


def test_report_account_block_handles_alpaca_down(tmp_path, monkeypatch):
    import bot.report as r
    def boom(*a):
        raise ConnectionError("no network")
    monkeypatch.setattr(r, "fetch_fills", boom)
    out = "\n".join(r.account_block("Main bot", "k", "s", True, 1, str(tmp_path / "none.csv"), "main"))
    assert "Couldn't reach Alpaca" in out and "no journal entries" in out


# ======================= v8.1: fixes from the first live night =======================
def test_report_ignores_sales_of_old_holdings():
    """Night 1: the 8 old positions sold at the open were mistaken for new shorts, hiding the real trades."""
    from bot.report import round_trips
    t = lambda m: f"2026-11-03T14:{m:02d}:00Z"
    fills = [
        {"symbol": "NVDA", "side": "sell", "qty": "19.366", "price": "180", "transaction_time": t(0)},  # old holding
        {"symbol": "XOM", "side": "sell", "qty": "0.00000057", "price": "110", "transaction_time": t(0)},
        {"symbol": "NVDA", "side": "buy", "qty": "5", "price": "181", "transaction_time": t(10)},       # bot's trade
        {"symbol": "NVDA", "side": "sell", "qty": "5", "price": "183", "transaction_time": t(20)},
        {"symbol": "AMD", "side": "buy", "qty": "10", "price": "150", "transaction_time": t(11)},
        {"symbol": "AMD", "side": "sell", "qty": "10", "price": "149", "transaction_time": t(30)},
    ]
    trades = round_trips(fills)
    assert sorted((x["symbol"], x["pnl"]) for x in trades) == [("AMD", -10.0), ("NVDA", 10.0)]


def test_report_order_outcomes():
    from bot.report import order_lines
    from types import SimpleNamespace as NS
    now = datetime.now(timezone.utc)
    o = lambda st, sym: NS(status=NS(value=st), side=NS(value="buy"), type=NS(value="market"), symbol=sym,
                           qty="5", notional=None, submitted_at=now, filled_avg_price=None, limit_price=None, stop_price=None)
    out = "\n".join(order_lines([o("filled", "NVDA"), o("rejected", "AMD"), o("canceled", "TSLA")], 2))
    assert "Orders: 3" in out and "rejected 1" in out and "Fills: 2" in out and "AMD x5 market -> rejected" in out


def test_volume_pace_adjusted():
    from bot.smallcap.broker import session_fraction
    d = datetime(2026, 11, 3, 10, 35, tzinfo=NY)          # 65 min into a 390-min session
    assert abs(session_fraction(d) - 65 / 390) < 1e-9
    assert session_fraction(d.replace(hour=9, minute=31)) == 0.05     # floor in the first minutes
    assert session_fraction(d.replace(hour=17)) == 1.0
    q = Quote(4.0, 3.0, 3.99, 4.01, day_volume=200_000, prev_volume=1_000_000)
    import bot.smallcap.broker as br
    orig = br.session_fraction
    br.session_fraction = lambda now=None: 65 / 390
    try:
        assert round(q.rel_volume, 2) == 1.2                  # 20% of yesterday by 10:35 = 1.2x normal pace
    finally:
        br.session_fraction = orig


def test_retry_once_on_dropped_connection():
    from bot.smallcap.broker import retry_once
    calls = []

    @retry_once
    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("('Connection aborted.', RemoteDisconnected('Remote end closed connection'))")
        return "ok"
    assert flaky() == "ok" and len(calls) == 2

    @retry_once
    def real_error():
        raise ValueError("bad symbol")
    with pytest.raises(ValueError):
        real_error()


def test_orders_are_never_retried():
    import inspect
    from bot.smallcap.broker import AlpacaBroker
    for name in ("limit", "market_sell"):
        assert not hasattr(getattr(AlpacaBroker, name), "__wrapped__"), f"{name} must not auto-retry"


def test_report_crypto_fee_residue_closes_trade():
    """Real fills: Alpaca kept 0.25% of the BTC as a fee, so each sell was smaller than its buy."""
    from bot.report import round_trips, summarize
    fills = [
        {"symbol": "BTC/USD", "side": "buy", "qty": "0.056812", "price": "78036.30", "transaction_time": "2026-11-03T14:36:00Z"},
        {"symbol": "BTC/USD", "side": "sell", "qty": "0.056669969", "price": "77617.15", "transaction_time": "2026-11-03T14:51:00Z"},
        {"symbol": "BTC/USD", "side": "buy", "qty": "0.056804", "price": "77912.36", "transaction_time": "2026-11-03T15:46:00Z"},
        {"symbol": "BTC/USD", "side": "sell", "qty": "0.056661988", "price": "77501.41", "transaction_time": "2026-11-03T15:55:00Z"},
    ]
    trades = round_trips(fills)
    assert len(trades) == 2
    expected = (77617.15 - 78036.30) * 0.056669969 - (0.056812 - 0.056669969) * 78036.30
    assert abs(trades[0]["pnl"] - round(expected, 2)) < 0.011
    assert trades[0]["fees"] > 10
    text = "\n".join(summarize(trades))
    assert "Trades: 2" in text and "Crypto fees" in text


def test_report_real_partial_close_not_treated_as_fee():
    """A genuine half sell (50% left) must stay open, not be written off as a fee."""
    from bot.report import round_trips
    fills = [
        {"symbol": "AAPL", "side": "buy", "qty": "10", "price": "100", "transaction_time": "2026-11-03T14:00:00Z"},
        {"symbol": "AAPL", "side": "sell", "qty": "5", "price": "101", "transaction_time": "2026-11-03T14:10:00Z"},
    ]
    assert round_trips(fills) == []


# ---------------- v8.3 ----------------
def test_llm_parse_thinking_out_loud_then_answer():
    """Night 2: a thinking model wrote notes (and echoed the schema) before the real answer."""
    from bot.llm import parse as main_parse
    reply = ('The user wants me to act as a cautious reviewer. The format is {"decision": "approve"|"veto", ...}. '
             'RSI is 62, trend up, no event risk. Final answer:\n{"decision": "veto", "confidence": 0.7, '
             '"reason": "volume fading"}')
    assert main_parse(reply)["decision"] == "veto"
    # the schema echo alone must NOT be read as an approval
    import pytest
    with pytest.raises(ValueError):
        main_parse('The user wants me to reply {"decision": "approve"|"veto", "confidence": 0.0-1.0 and I need to')
    assert main_parse('```json\n{"decision": "approve", "confidence": 0.8, "reason": "ok')["decision"] == "approve"
    assert parse('notes {"verdict":"strong"|"weak"|"trap"} then {"verdict":"trap","confidence":0.9,"reason":"ATM"}'
                 )["verdict"] == "trap"


def test_llm_json_mode_falls_back_when_router_rejects_it(monkeypatch):
    from openai import BadRequestError
    from bot.config import Config
    from bot.llm import Reviewer
    from bot.strategy import Signal
    from types import SimpleNamespace
    calls = []

    class FakeCompletions:
        def create(self, **kw):
            calls.append("response_format" in kw)
            if "response_format" in kw:
                raise BadRequestError.__new__(BadRequestError)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"decision": "approve", "confidence": 0.8, "reason": "fine"}'))])

    monkeypatch.setenv("LLM_API_KEY", "x")
    r = Reviewer(Config())
    r.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    assert r.review(Signal("NVDA", "buy", 4, 180.0, 1.0, []), {}, [])["decision"] == "approve"
    assert r.review(Signal("NVDA", "buy", 4, 180.0, 1.0, []), {}, [])["decision"] == "approve"
    assert calls == [True, False, False]          # tried JSON mode once, then stopped asking


def test_brain_says_unreadable_not_timeout(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), RaceLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    RaceLLM.delays, RaceLLM.replies = {}, {"junk": "The user wants me to judge this headline and I"}
    c = cfg(tmp_path, llm_base_url=f"http://127.0.0.1:{srv.server_port}/v1", llm_api_key="k",
            llm_models=["junk"], llm_timeout_sec=2.0)
    b = Brain(c)
    assert run(b.judge("ABCD", "FDA approval", {})) is None and b.last_fail == "unreadable"
    RaceLLM.delays, RaceLLM.replies = {"slow": 1.0}, {}
    c.llm_models = ["slow"]
    t = time.time()
    assert run(b.judge("ABCD", "x", {}, timeout=0.3)) is None and b.last_fail == "timeout"
    assert time.time() - t < 0.9
    RaceLLM.delays = {}
    srv.shutdown()


def test_report_groups_filter_reasons_and_formats_losses():
    from bot.report import filter_kind, money
    assert filter_kind("price data 237820s old") == filter_kind("price data 237829s old")
    assert filter_kind("only +3.1% (need +8%)") == filter_kind("only +5.0% (need +8%)")
    assert money(-22.08) == "-$22.08" and money(5) == "+$5.00"


# ---------------- v8.4 ----------------
class ClosingSoonBroker(FakeBroker):
    mins = 18

    def clock(self):
        return True, None, datetime.now(timezone.utc) + timedelta(minutes=self.mins), None


def test_no_smallcap_buy_late_in_the_day(tmp_path):
    """Night 3: SNES bought at 15:42, forced out at 15:50. Now: no new buys in the last 30 min."""
    b = ClosingSoonBroker(mover())
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    assert run(e.handle(ev())) == "skip-late" and not b.placed
    b2 = ClosingSoonBroker(mover())
    b2.mins = 120
    e2 = Engine(cfg(tmp_path / "x"), b2, FakeBrain(STRONG), Sink())
    assert run(e2.handle(ev())) == "bought"


def test_watch_dropped_near_close(tmp_path):
    from bot.smallcap.engine import Watch
    b = ClosingSoonBroker(mover())
    e = Engine(cfg(tmp_path, entry_mode="pullback"), b, FakeBrain(STRONG), Sink())
    e.watching["ABCD"] = Watch("ABCD", time.time(), 4.5, reason="x", text="x", base={"symbol": "ABCD"})
    run(e.tick())
    assert "ABCD" not in e.watching and not b.placed



def test_premarket_stale_reason_and_looser_age(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "session", lambda *a, **k: "premarket")
    e = Engine(cfg(tmp_path, park_premarket=False), FakeBroker(mover(age=200_000)), FakeBrain(STRONG), Sink())
    assert run(e.handle(ev())) == "filtered"
    assert "no pre-market trades yet" in open(e.cfg.journal_path).read()
    monkeypatch.setattr(eng, "session", lambda *a, **k: "regular")
    e2 = Engine(cfg(tmp_path / "b"), FakeBroker(mover(age=120)), FakeBrain(STRONG), Sink())
    assert run(e2.handle(ev())) == "bought"          # 2-min-old IEX print at the open is now usable


# ---------------- v8.7 momentum mode ----------------
WEAK = {"verdict": "weak", "confidence": 0.8, "reason": "No news found", "model": "fast"}
NO_NEWS = "[Scanner: ABCD up +30% today; no news found in the last 24 hours]"


def test_no_news_spike_passes_by_default(tmp_path):
    b = FakeBroker(mover())
    e = Engine(cfg(tmp_path), b, FakeBrain(WEAK), Sink())
    assert run(e.handle(ev(text=NO_NEWS, source="scanner"))) == "pass" and not b.placed


def test_momentum_mode_trades_half_size_only_when_volume_huge_and_float_small(tmp_path, monkeypatch):
    import bot.smallcap.broker as br
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 0.5)      # 3M vs 1M at half-day = 6x pace
    b = FakeBroker(mover())
    e = Engine(cfg(tmp_path, trade_no_news=True), b, FakeBrain(WEAK), Sink())
    assert run(e.handle(ev(text=NO_NEWS, source="scanner"))) == "bought"
    qty = b.placed[0][1]
    assert qty == 20                     # normal size here is 40 (see the first immediate-mode test)
    assert "momentum: volume" in open(e.cfg.journal_path).read()
    # too many shares -> no
    b2 = FakeBroker(mover(), shares=60e6)
    e2 = Engine(cfg(tmp_path / "b", trade_no_news=True, max_shares_m=100), b2, FakeBrain(WEAK), Sink())
    assert run(e2.handle(ev(text=NO_NEWS, source="scanner"))) == "pass"
    # volume not huge -> no
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 1.0)      # 3x
    b3 = FakeBroker(mover())
    e3 = Engine(cfg(tmp_path / "c", trade_no_news=True), b3, FakeBrain(WEAK), Sink())
    assert run(e3.handle(ev(text=NO_NEWS, source="scanner"))) == "pass"
    # AI says trap -> never
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 0.5)
    trap = {"verdict": "trap", "confidence": 0.9, "reason": "offering", "model": "fast"}
    b4 = FakeBroker(mover())
    e4 = Engine(cfg(tmp_path / "d", trade_no_news=True), b4, FakeBrain(trap), Sink())
    assert run(e4.handle(ev(text=NO_NEWS, source="scanner"))) != "bought" and not b4.placed


# ---------------- v9.1 ----------------
def test_funds_are_recognised_and_stocks_are_not():
    from bot.funds import looks_like_fund as f
    for n in ["Direxion Daily Semiconductor Bull 3X Shares", "iShares Semiconductor ETF", "Vanguard S&P 500 ETF",
              "T-Rex 2X Long NVIDIA Daily Target ETF", "Tradr 2X Long ASTS Daily ETF",
              "GraniteShares 2x Long ONDS Daily ETF", "SPDR S&P 500 ETF Trust", "ProShares UltraPro QQQ"]:
        assert f(n), n
    for n in ["Hims & Hers Health, Inc. Class A Common Stock", "Broadcom Inc. Common Stock",
              "Alibaba Group Holding Limited American Depositary Shares each representing eight Ordinary share",
              "Edesa Biotech, Inc. Common Shares", "Ultra Clean Holdings, Inc. Common Stock",
              "Daily Journal Corp. (S.C.) Common Stock", "Northern Trust Corporation Common Stock",
              "Bull Horn Holdings Corp. Ordinary Shares", "X Financial American Depositary Shares", "", None]:
        assert not f(n), n


def test_pass_reason_says_why_momentum_did_not_qualify(tmp_path, monkeypatch):
    import bot.smallcap.broker as br
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 1.0)          # 3x volume: under the 5x bar
    e = Engine(cfg(tmp_path, trade_no_news=True), FakeBroker(mover()), FakeBrain(WEAK), Sink())
    assert run(e.handle(ev(text=NO_NEWS, source="scanner"))) == "pass"
    assert "not a momentum trade: volume 3.0x, needs 5x" in open(e.cfg.journal_path).read()
    e2 = Engine(cfg(tmp_path / "b"), FakeBroker(mover()), FakeBrain(WEAK), Sink())
    run(e2.handle(ev(text=NO_NEWS, source="scanner")))
    assert "momentum mode is off" in open(e2.cfg.journal_path).read()


# ---------------- v9.2: pre-market news parked and re-checked at the open ----------------
def test_premarket_news_is_parked_then_bought_at_the_open(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "session", lambda *a, **k: "premarket")
    b = FakeBroker(mover(age=200_000))                       # no pre-market price on the free feed
    brain = FakeBrain(STRONG)
    e = Engine(cfg(tmp_path), b, brain, Sink())
    assert run(e.handle(ev())) == "parked" and "ABCD" in e.parked and brain.calls == 0 and not b.placed
    run(e.tick())                                            # still pre-market: nothing happens
    assert "ABCD" in e.parked and not b.placed
    # the open: one minute in is too early, three minutes in the stock has a fresh price
    monkeypatch.setattr(eng, "session", lambda *a, **k: "regular")
    monkeypatch.setattr(Engine, "_mins_since_open", lambda self: 1.0)
    run(e.recheck_parked(wait=True))
    assert "ABCD" in e.parked and not b.placed
    b.q = mover(age=5)
    monkeypatch.setattr(Engine, "_mins_since_open", lambda self: 3.0)
    run(e.recheck_parked(wait=True))
    assert "ABCD" not in e.parked and b.placed and b.placed[0][2] == "buy"
    assert brain.calls == 1 and not e.busy
    text = open(e.cfg.journal_path).read()
    assert "parked" in text and "Pre-market news" in text and "bought" in text


def test_parked_stock_gets_retries_then_one_final_logged_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "session", lambda *a, **k: "premarket")
    b = FakeBroker(mover(age=200_000))
    e = Engine(cfg(tmp_path, park_retry_sec=0), b, FakeBrain(STRONG), Sink())
    run(e.handle(ev()))
    monkeypatch.setattr(eng, "session", lambda *a, **k: "regular")
    b.q = mover(price=3.1, prev=3.0, age=5)                  # trading now, but only +3%: not a mover (yet)
    for mins in (3.0, 6.0, 9.0):
        monkeypatch.setattr(Engine, "_mins_since_open", lambda self, m=mins: m)
        run(e.recheck_parked(wait=True))
    assert "ABCD" in e.parked
    assert open(e.cfg.journal_path).read().count("filtered") == 0        # retries are silent
    monkeypatch.setattr(Engine, "_mins_since_open", lambda self: 21.0)   # window over: final answer, logged once
    run(e.recheck_parked(wait=True))
    assert "ABCD" not in e.parked and not b.placed
    text = open(e.cfg.journal_path).read()
    assert text.count("filtered") == 1 and "parked news, final check" in text


def test_trap_news_removes_a_parked_stock(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "session", lambda *a, **k: "premarket")
    e = Engine(cfg(tmp_path), FakeBroker(mover(age=200_000)), FakeBrain(STRONG), Sink())
    run(e.handle(ev()))
    assert "ABCD" in e.parked
    assert run(e.handle(ev(text="ABCD announces $10M registered direct offering"))) == "trap"
    assert "ABCD" not in e.parked


# ---------------- v9.3: momentum on any mover the AI calls weak ----------------
WEAK_NEWS = "[Scanner: ABCD up +30% today; this headline was published 2h ago] ABCD granted routine patent"


def test_momentum_covers_movers_with_a_weak_headline_but_needs_an_ai_answer(tmp_path, monkeypatch):
    import bot.smallcap.broker as br
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 0.5)       # 6x volume pace
    weak = {"verdict": "weak", "confidence": 0.8, "reason": "Routine patent", "model": "fast"}
    b = FakeBroker(mover())
    e = Engine(cfg(tmp_path, trade_no_news=True), b, FakeBrain(weak), Sink())
    assert run(e.handle(ev(text=WEAK_NEWS, source="scanner"))) == "bought" and b.placed[0][1] == 20   # half size
    assert "AI: Routine patent" in open(e.cfg.journal_path).read()
    # AI gave no answer: nobody ruled out an offering, so no momentum trade
    b2 = FakeBroker(mover())
    e2 = Engine(cfg(tmp_path / "b", trade_no_news=True), b2, FakeBrain(None), Sink())
    assert run(e2.handle(ev(text=WEAK_NEWS, source="scanner"))) == "pass" and not b2.placed
    # ordinary news feed item (not already a scanner mover): AI weak still means pass
    b3 = FakeBroker(mover())
    e3 = Engine(cfg(tmp_path / "c", trade_no_news=True), b3, FakeBrain(weak), Sink())
    assert run(e3.handle(ev(text="ABCD granted routine patent", source="news"))) == "pass" and not b3.placed


# ---------------- v9.4: whole-market (delayed) spread and volume ----------------
def test_spread_and_volume_come_from_the_whole_market_when_available(alpaca, monkeypatch):
    import bot.smallcap.broker as br
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 1.0)
    broker, c = alpaca
    FakeAlpaca.delayed_status = 200
    q = broker.quote("ABCD")
    assert q.price == 4.12                                   # live price: still IEX
    assert round(q.iex_spread_pct, 2) == 0.97                # IEX book: 4.10 / 4.14
    assert round(q.spread_pct, 2) == 0.24                    # real market: 4.12 / 4.13
    assert q.volume_source == "market-delayed" and q.rel_volume == 9.0     # 27M vs 3M, not IEX's 900k vs 300k


def test_delayed_feed_refused_falls_back_to_iex_and_stops_asking(alpaca, monkeypatch):
    import bot.smallcap.broker as br
    monkeypatch.setattr(br, "session_fraction", lambda now=None: 1.0)
    broker, c = alpaca
    FakeAlpaca.delayed_status, FakeAlpaca.delayed_calls = 403, 0
    try:
        q = broker.quote("ABCD")
        assert round(q.spread_pct, 2) == 0.97 and q.rel_volume == 3.0 and q.volume_source == "iex"
        assert broker.delayed_ok is False
        broker.quote("ABCD")
        assert FakeAlpaca.delayed_calls == 1                 # asked once, then never again
    finally:
        FakeAlpaca.delayed_status = 200


def test_wide_iex_ask_does_not_inflate_the_buy_limit(tmp_path):
    b = FakeBroker(mover(price=4.0, prev=3.0, bid=3.9, ask=4.6))     # IEX ask 15% above the last trade
    b.q.market_spread_pct = 0.3                                        # real market is tight
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    assert run(e.handle(ev())) == "bought"
    assert b.placed[0][3] == round_price(4.0 * 1.01 * 1.01)            # capped near the last price, not 4.6


# ---------------- v9.5: moomoo live prices ----------------
def _moomoo_row(**kw):
    from datetime import datetime as dt
    from bot.smallcap.moomoo_feed import NY as MNY
    row = {"code": "US.ABCD", "update_time": dt.now(MNY).strftime("%Y-%m-%d %H:%M:%S"), "last_price": 4.30,
           "prev_close_price": 3.0, "bid_price": 4.29, "ask_price": 4.31, "pre_price": 0.0, "suspension": False,
           "outstanding_shares": 12_000_000}
    row.update(kw)
    return row


def test_moomoo_row_rules():
    from datetime import datetime as dt, timedelta as td
    from bot.smallcap.moomoo_feed import NY as MNY, row_to_tick
    noon = dt.now(MNY).replace(hour=12, minute=0, second=0, microsecond=0)
    stamp = lambda t: t.strftime("%Y-%m-%d %H:%M:%S")
    t = row_to_tick(_moomoo_row(update_time=stamp(noon - td(seconds=5))), now=noon)
    assert t["price"] == 4.30 and t["age_sec"] == 5 and t["shares"] == 12_000_000 and not t["premarket"]
    assert row_to_tick(_moomoo_row(update_time=stamp(noon - td(hours=20))), now=noon)["age_sec"] == 72000   # stale shows as stale
    assert row_to_tick(_moomoo_row(update_time=stamp(noon + td(hours=13))), now=noon) is None   # wrong time zone: untrusted
    assert row_to_tick(_moomoo_row(update_time="N/A"), now=noon) is None
    assert row_to_tick(_moomoo_row(update_time=stamp(noon), suspension=True), now=noon) is None
    assert row_to_tick(_moomoo_row(update_time=stamp(noon), last_price=float("nan")), now=noon) is None
    early = noon.replace(hour=8)
    pm = row_to_tick(_moomoo_row(update_time=stamp(early), pre_price=4.80), now=early)
    assert pm["price"] == 4.80 and pm["premarket"]                    # before the open: the pre-market price


def test_moomoo_feed_reads_snapshot_and_backs_off_when_down():
    import pandas as pd
    from bot.smallcap.moomoo_feed import MoomooFeed
    calls = []

    class Ctx:
        fail = False
        def get_market_snapshot(self, codes):
            calls.append(codes)
            if Ctx.fail:
                return -1, "disconnected"
            return 0, pd.DataFrame([_moomoo_row()])

    f = MoomooFeed(ctx_factory=Ctx)
    assert f.snapshot(["ABCD"])["ABCD"]["price"] == 4.30 and calls[0] == ["US.ABCD"]
    Ctx.fail = True
    assert f.snapshot(["ABCD"]) == {}
    n = len(calls)
    assert f.snapshot(["ABCD"]) == {} and len(calls) == n            # backed off: didn't even ask


def test_broker_prefers_fresh_moomoo_price_over_stale_iex(alpaca, monkeypatch):
    broker, c = alpaca

    class Feed:
        def snapshot(self, syms):
            return {"ABCD": {"price": 4.30, "prev_close": 3.0, "bid": 4.29, "ask": 4.31, "age_sec": 4.0,
                             "shares": 12e6, "premarket": False}}

    broker.moomoo = Feed()
    FakeAlpaca.trade_age = 600                               # IEX hasn't seen a trade for 10 minutes
    try:
        q = broker.quotes(["ABCD"])["ABCD"]
    finally:
        FakeAlpaca.trade_age = 3
    assert q.source == "moomoo" and q.price == 4.30 and q.age_sec == 4.0 and (q.bid, q.ask) == (4.29, 4.31)
    assert broker.shares_outstanding("ABCD") == 12e6        # share count comes along for free
    q2 = broker.quotes(["ABCD"])["ABCD"]                     # IEX is 3 s old now: fresher, keep it
    assert q2.source == "alpaca-iex" and q2.price == 4.12


# ---------------- v9.10: the bot's positions must follow Alpaca's ----------------
class HoldingBroker(FakeBroker):
    """FakeBroker that tracks real shares and refuses to sell what isn't held, like Alpaca."""
    def __init__(self, q):
        super().__init__(q)
        self.held, self.sell_calls = {}, 0

    def position_qty(self, s):
        return self.held.get(s, 0.0)

    def limit(self, sym, qty, side, price, extended):
        if side == "sell":
            self.sell_calls += 1
            if qty > self.held.get(sym, 0) + 1e-9:
                raise RuntimeError('{"code":40310000,"message":"account is not allowed to short"}')
        oid = super().limit(sym, qty, side, price, extended)
        st, f, p = self.orders[oid]
        self.held[sym] = self.held.get(sym, 0) + (f if side == "buy" else -f)
        return oid


def _hold(e, b, sym="ABCD", qty=40, entry=4.0, stop=3.8):
    from bot.smallcap.engine import Position
    e.positions[sym] = Position(sym, qty, entry, stop, 5.0, entry, time.time() - 600, "x")
    b.held[sym] = qty


def test_sell_that_filled_unseen_is_cleaned_up_not_retried_forever(tmp_path):
    """20 Nov: YMAT's sell filled but the bot missed it, then tried to sell again every 3 s all night."""
    b = HoldingBroker(mover(price=3.5))                      # below the stop: the bot wants out
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    _hold(e, b)
    b.held["ABCD"] = 0                                        # ...but the shares are already gone
    run(e.manage_exits({"ABCD": b.q}, "regular"))
    assert "ABCD" not in e.positions and b.sell_calls == 0    # checked first, never sent a doomed sell
    assert "already closed at the broker" in open(e.cfg.journal_path).read()
    run(e.manage_exits({"ABCD": b.q}, "regular"))             # and nothing keeps happening afterwards
    assert b.sell_calls == 0


def test_refused_sell_mid_exit_asks_the_broker_instead_of_crashing(tmp_path):
    b = HoldingBroker(mover(price=3.5))
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    _hold(e, b)
    real_limit = b.limit

    def sell_fills_then_vanishes(sym, qty, side, price, extended):
        b.held[sym] = 0                                       # the earlier order filled a split second ago
        return real_limit(sym, qty, side, price, extended)
    b.limit = sell_fills_then_vanishes
    run(e.manage_exits({"ABCD": b.q}, "regular"))             # must not raise
    assert "ABCD" not in e.positions


def test_normal_exit_still_sells_and_records_the_price(tmp_path):
    b = HoldingBroker(mover(price=3.5))
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    _hold(e, b)
    run(e.manage_exits({"ABCD": b.q}, "regular"))
    assert "ABCD" not in e.positions and b.held["ABCD"] == 0 and b.sell_calls == 1
    text = open(e.cfg.journal_path).read()
    assert "stop-loss" in text and "already closed" not in text


def test_minute_check_drops_positions_alpaca_no_longer_has(tmp_path):
    b = HoldingBroker(mover(price=4.2))                       # between stop and target: no exit reason
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    _hold(e, b, "GONE")
    _hold(e, b, "KEEP")
    _hold(e, b, "LESS", qty=40)
    b.held["GONE"], b.held["LESS"] = 0, 25
    run(e.reconcile(every=0))
    assert "GONE" not in e.positions and "KEEP" in e.positions and e.positions["LESS"].qty == 25
    from bot.smallcap.engine import Position
    e.positions["NEW"] = Position("NEW", 10, 4.0, 3.8, 5.0, 4.0, time.time(), "x")     # bought just now
    run(e.reconcile(every=0))
    assert "NEW" in e.positions                               # broker may lag a fresh fill: leave it


def test_unknown_broker_state_never_drops_a_position(tmp_path):
    b = HoldingBroker(mover(price=4.2))
    e = Engine(cfg(tmp_path), b, FakeBrain(STRONG), Sink())
    _hold(e, b)
    b.position_qty = lambda s: None                           # API trouble: we don't know
    run(e.reconcile(every=0))
    assert "ABCD" in e.positions


# ---------------- v9.11: stops outside the noise; report shows stop slippage ----------------
def test_pullback_stop_is_never_inside_the_noise(tmp_path):
    """21 Nov: MSS at $1.00 had its stop 3 cents below; the exit filled 6 cents below. Stop now >= 4% / 4 cents."""
    from bot.smallcap.engine import Watch
    b = FakeBroker(mover(price=1.00, prev=0.66, bid=0.99, ask=1.00))
    e = Engine(cfg(tmp_path, entry_mode="pullback", require_above_vwap=False), b, FakeBrain(STRONG), Sink())
    w = Watch("ABCD", time.time(), 1.03, reason="x", text="x", base={"symbol": "ABCD"})
    w.state, w.low = "pulling", 0.98
    e.watching["ABCD"] = w
    b.q = mover(price=1.00, prev=0.66, bid=0.99, ask=1.00)
    run(e.manage_watch({"ABCD": b.q}, "regular"))
    p = e.positions["ABCD"]
    assert p.stop <= 0.96                                     # old rule: 0.97 (1% under the 0.98 low)
    # same dollars at risk: fewer shares than a 3-cent stop would have bought
    assert b.placed[0][1] <= int(1000 * 0.01 / (b.placed[0][3] - 0.96)) + 1


def test_report_shows_how_far_stops_slipped():
    from bot.report import stop_lines
    rows = [{"action": "sold", "reason": "stop-loss", "entry": "1.00", "stop": "0.97", "exit": "0.94"},
            {"action": "sold", "reason": "stop-loss", "entry": "2.04", "stop": "1.98", "exit": "1.96"},
            {"action": "sold", "reason": "target", "entry": "1.00", "stop": "0.97", "exit": "1.05"},
            {"action": "sold", "reason": "trailing stop", "entry": "2.04", "stop": "2.10", "exit": "2.09"}]
    line = stop_lines(rows)[0]
    assert "Stop-outs: 2" in line and "planned loss 3.0%" in line and "actual 5.0%" in line and "1.7x planned" in line


# ---------------- report: news vs momentum ----------------
def test_report_splits_news_and_momentum_trades():
    from bot.report import split_lines
    trades = [{"symbol": "CNSY", "pnl": 3.01, "opened": "2026-11-13T15:21:02.1Z"},
              {"symbol": "MSS", "pnl": -4.02, "opened": "2026-11-20T15:29:00Z"},
              {"symbol": "TREO", "pnl": -4.76, "opened": "2026-11-16T14:41:00Z"},
              {"symbol": "OLD", "pnl": 1.00, "opened": "2026-11-01T14:41:00Z"}]
    journal = [{"time": "2026-11-13T15:21:05+00:00", "symbol": "CNSY", "action": "bought", "rule": "momentum"},
               {"time": "2026-11-20T15:29:03+00:00", "symbol": "MSS", "action": "bought", "rule": "momentum"},
               {"time": "2026-11-16T14:41:04+00:00", "symbol": "TREO", "action": "bought", "rule": "strong"},
               {"time": "2026-11-16T14:41:04+00:00", "symbol": "TREO", "action": "sold", "rule": ""},
               {"time": "2026-11-02T14:41:04+00:00", "symbol": "OLD", "action": "bought", "rule": "strong"}]
    text = "\n".join(split_lines(trades, journal))
    assert "News trades: 1 trades, 0 wins (0%), total -$4.76" in text
    assert "Momentum trades (no news): 2 trades, 1 wins (50%), total -$1.01" in text
    assert "Unlabelled: 1 trades" in text            # OLD's buy row is a day off: not matched, not guessed


# ---------------- v9.16: stop-losses held at Alpaca ----------------
class StopBroker(HoldingBroker):
    """Like Alpaca: a resting stop locks its shares (the bot can't sell them), it sells them when it fires,
    and a cancel that arrives after it fired changes nothing."""
    def __init__(self, q, fail_stop=False):
        super().__init__(q)
        self.stops, self.fail_stop, self.n, self.replaced = {}, fail_stop, 0, 0

    def stop_sell(self, sym, qty, stop):
        if self.fail_stop:
            raise RuntimeError("stop price must be below the current price")
        self.n += 1
        oid = f"stop{self.n}"
        self.stops[oid] = {"sym": sym, "qty": qty, "stop": stop}
        self.orders[oid] = ("new", 0, 0)
        return oid

    def replace_stop(self, oid, stop):
        st = self.stops.pop(oid)
        self.orders[oid] = ("replaced", 0, 0)
        self.replaced += 1
        return self.stop_sell(st["sym"], st["qty"], stop)

    def fire(self, oid, px):
        st = self.stops.pop(oid)
        self.orders[oid] = ("filled", st["qty"], px)
        self.held[st["sym"]] -= st["qty"]

    def cancel(self, oid):
        if self.orders.get(oid, ("",))[0] == "filled":
            return                                           # too late: it already sold
        self.stops.pop(oid, None)
        super().cancel(oid)

    def limit(self, sym, qty, side, price, extended):
        locked = sum(s["qty"] for s in self.stops.values() if s["sym"] == sym)
        if side == "sell" and qty > self.held.get(sym, 0) - locked + 1e-9:
            raise RuntimeError('{"code":40310000,"message":"insufficient qty available for order"}')
        return super().limit(sym, qty, side, price, extended)


def _stop_engine(tmp_path, b, **kw):
    return Engine(cfg(tmp_path, stop_check_sec=0, **kw), b, FakeBrain(STRONG), Sink())


def test_buy_puts_the_stop_at_alpaca(tmp_path):
    b = StopBroker(mover())
    e = _stop_engine(tmp_path, b)
    assert run(e.handle(ev())) == "bought"
    p = e.positions["ABCD"]
    assert p.stop_oid and b.stops[p.stop_oid]["stop"] == p.stop and b.stops[p.stop_oid]["qty"] == p.qty


def test_price_through_the_stop_leaves_it_to_alpaca_then_books_the_fill(tmp_path):
    b = StopBroker(mover())
    e = _stop_engine(tmp_path, b)
    run(e.handle(ev()))
    p = e.positions["ABCD"]
    sells_before = sum(1 for o in b.placed if o[2] == "sell")
    low = mover(price=p.stop - 0.10)
    run(e.manage_exits({"ABCD": low}, "regular"))            # the bot does NOT send its own sell
    assert sum(1 for o in b.placed if o[2] == "sell") == sells_before and "ABCD" in e.positions
    b.fire(p.stop_oid, p.stop - 0.02)                        # Alpaca's stop fires
    run(e.sync_stops("regular"))
    assert "ABCD" not in e.positions
    text = open(e.cfg.journal_path).read()
    assert "stop-loss (at Alpaca)" in text and f"{p.stop - 0.02:.2f}" in text


def test_target_lifts_the_stop_first_then_sells(tmp_path):
    b = StopBroker(mover())
    e = _stop_engine(tmp_path, b)
    run(e.handle(ev()))
    p = e.positions["ABCD"]
    oid = p.stop_oid
    run(e.manage_exits({"ABCD": mover(price=p.target + 0.05)}, "regular"))
    assert "ABCD" not in e.positions and b.held["ABCD"] == 0  # sold, no "insufficient qty" error
    assert not b.stops                                        # no stop left open at Alpaca
    assert all(b.orders[k][0] in ("canceled", "replaced") for k in b.orders if k.startswith("stop"))
    assert "target" in open(e.cfg.journal_path).read()


def test_stop_that_fires_while_being_cancelled_is_counted_once(tmp_path):
    b = StopBroker(mover())
    e = _stop_engine(tmp_path, b)
    run(e.handle(ev()))
    p = e.positions["ABCD"]
    b.fire(p.stop_oid, 3.70)                                  # fires a split second before the bot's cancel
    sells_before = sum(1 for o in b.placed if o[2] == "sell")
    run(e._exit(p, mover(price=3.70), "time limit 30m", "regular"))
    assert "ABCD" not in e.positions
    assert sum(1 for o in b.placed if o[2] == "sell") == sells_before      # didn't try to sell again
    text = open(e.cfg.journal_path).read()
    assert text.count("stop-loss (at Alpaca)") == 1 and "time limit" not in text


def test_trailing_stop_moves_the_order_at_alpaca(tmp_path):
    b = StopBroker(mover())
    e = _stop_engine(tmp_path, b)
    run(e.handle(ev()))
    p = e.positions["ABCD"]
    first = p.stop_oid
    run(e.manage_exits({"ABCD": mover(price=p.entry * 1.08)}, "regular"))   # up 8%: trail arms
    assert p.stop > p.entry * 1.03 and p.stop_oid != first and b.replaced == 1
    assert b.stops[p.stop_oid]["stop"] == p.stop


def test_premarket_buy_gets_its_alpaca_stop_at_the_open(tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "session", lambda *a, **k: "premarket")
    b = StopBroker(mover())
    e = _stop_engine(tmp_path, b)
    run(e.handle(ev()))
    p = e.positions["ABCD"]
    assert p.stop_oid is None                                 # Alpaca won't hold stops pre-market
    run(e.sync_stops("premarket"))
    assert p.stop_oid is None
    run(e.sync_stops("regular"))
    assert p.stop_oid and b.stops[p.stop_oid]["stop"] == p.stop


def test_if_alpaca_refuses_the_stop_the_bot_still_guards_it(tmp_path):
    b = StopBroker(mover(), fail_stop=True)
    e = _stop_engine(tmp_path, b)
    run(e.handle(ev()))
    p = e.positions["ABCD"]
    assert p.stop_oid is None
    run(e.manage_exits({"ABCD": mover(price=p.stop - 0.10)}, "regular"))
    assert "ABCD" not in e.positions and "stop-loss" in open(e.cfg.journal_path).read()


def test_stop_that_expired_unfilled_is_replaced(tmp_path):
    b = StopBroker(mover())
    e = _stop_engine(tmp_path, b)
    run(e.handle(ev()))
    p = e.positions["ABCD"]
    old = p.stop_oid
    b.stops.pop(old)
    b.orders[old] = ("expired", 0, 0)
    run(e.sync_stops("regular"))                              # notices it's gone
    run(e.sync_stops("regular"))                              # puts a new one in
    assert p.stop_oid and p.stop_oid != old and "ABCD" in e.positions


def test_positions_saved_before_this_version_still_load(tmp_path):
    import json
    path = tmp_path / "smallcap_positions.json"
    path.write_text(json.dumps({"ABCD": {"symbol": "ABCD", "qty": 10, "entry": 4.0, "stop": 3.8, "target": 4.4,
                                         "high": 4.0, "opened": 1.0, "text": ""}}))
    e = Engine(cfg(tmp_path), FakeBroker(mover()), FakeBrain(STRONG), Sink())
    assert e.positions["ABCD"].stop_oid is None
