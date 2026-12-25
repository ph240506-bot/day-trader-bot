"""Franking alerts (page parsing, estimate, alert timing, ledger) and the watchlist's delisting paper short."""
from datetime import date, datetime, timedelta, timezone

import pytest

from bot.watchlist import franking as F
from bot.watchlist import report
from bot.watchlist.engine import DELIST_FEE, Engine

MEL = F.MEL
PAGE = """<table><tr><th>#</th><th>Stock</th><th>Type</th><th>Company</th><th>Ex Date</th><th>Payment</th>
<th>Yield</th><th>Amount</th><th>Franking</th></tr>
<tr><td>1</td><td><a href="/x">CBA</a></td><td>Interim</td><td>Commonwealth Bank</td>
<td data-order="2027-02-18">18 Feb 2027</td><td>27 Mar 2027</td><td>&mdash;</td><td>$2.250</td><td>100%</td></tr>
<tr><td>2</td><td>GMG</td><td>Interim</td><td>Goodman</td><td data-order="1798000000"></td><td></td><td>-</td>
<td>$0.150</td><td>0%</td></tr>
<tr><td>3</td><td>ANZ</td><td>Final</td><td>ANZ Group</td><td></td><td></td><td>-</td><td>$0.830</td><td>70%</td></tr>
</table>"""


def test_parse_table_text_and_attribute_dates():
    rows = F.parse_table(PAGE, date(2026, 12, 26))
    got = {r["code"]: r for r in rows}
    assert got["CBA"] == {"code": "CBA", "ex": "2027-02-18", "amount": 2.25, "franking": 1.0}
    assert got["GMG"]["ex"] == datetime.fromtimestamp(1798000000, MEL).date().isoformat()
    assert "ANZ" not in got                                   # no ex-date anywhere in the row: skipped
    assert F._date("30/12/2026", date(2026, 12, 1)) == date(2026, 12, 30)
    assert F._date("5 Jan", date(2026, 12, 26)) == date(2027, 1, 5)


def test_estimate_and_cum_day(monkeypatch):
    monkeypatch.setenv("FRANK_POSITION", "5000")
    monkeypatch.setenv("FRANK_BROKERAGE", "5")
    s = F.settings()
    e = F.estimate({"amount": 2.25, "franking": 1.0}, 150.0, 0.002, s)
    assert e["shares"] == 33 and e["credit"] == pytest.approx(33 * 2.25 * 0.3 / 0.7)
    assert e["profit"] == pytest.approx(e["credit"] - 33 * 150 * 0.002 - 10)
    assert F.cum_day(date(2027, 2, 22)) == date(2027, 2, 19)          # Monday ex -> buy Friday


def test_alerts_fire_on_time_and_once(tmp_path, monkeypatch):
    monkeypatch.setenv("FRANK_MIN_PROFIT", "10")
    sent = []
    manual = tmp_path / "m.csv"
    manual.write_text("code,ex_date,amount,franking\nWBC,2027-02-23,3.00,100\n")
    f = F.Franking(str(tmp_path / "s.json"), lambda k, t, m: sent.append((k, t, m)), log=lambda s: None,
                   page=lambda: PAGE, hist=lambda code: (150.0, 0.001), manual=str(manual))

    def at(d, hh, mm=0):
        return datetime(d.year, d.month, d.day, hh, mm, tzinfo=MEL)
    f.tick(at(date(2027, 2, 17), 10, 30))
    assert not sent                                          # before 11am on CBA's buy day
    f.tick(at(date(2027, 2, 17), 11, 5))
    f.tick(at(date(2027, 2, 17), 12, 0))
    buys = [x for x in sent if "buy CBA" in x[1]]
    assert len(buys) == 1 and buys[0][0] == "alert" and "franktook CBA" in buys[0][2]
    f.tick(at(date(2027, 2, 18), 9, 50))
    assert any("sell CBA" in x[1] for x in sent)
    assert {d["code"] for d in f.state["upcoming"]} >= {"CBA", "WBC"}   # manual rows merged in
    f.tick(at(date(2027, 2, 22), 11, 30))                    # WBC buy day (manual row)
    assert any("buy WBC" in x[1] for x in sent)


def test_unprofitable_dividend_is_not_alerted(tmp_path):
    sent = []
    f = F.Franking(str(tmp_path / "s.json"), lambda k, t, m: sent.append(t), log=lambda s: None,
                   page=lambda: PAGE, hist=lambda code: (150.0, 0.02), manual=str(tmp_path / "none.csv"))
    f.tick(datetime(2027, 2, 17, 11, 30, tzinfo=MEL))
    assert not sent                                          # a 2% usual extra drop eats the credit


def test_ledger(tmp_path):
    st = tmp_path / "s.json"
    st.write_text('{"upcoming": [{"code": "CBA", "ex": "2027-02-18", "amount": 2.25, "franking": 1.0}]}')
    led = tmp_path / "l.csv"
    c, total = F.took("CBA", 33, str(st), str(led), today=date(2027, 2, 17))
    assert c == pytest.approx(33 * 2.25 * 0.3 / 0.7) and total == pytest.approx(c, abs=0.01)
    assert F.credit_total(str(led), today=date(2027, 7, 2)) == 0.0          # new tax year
    with pytest.raises(SystemExit):
        F.took("BHP", 10, str(st), str(led), today=date(2027, 2, 17))


class DelistFake:
    def __init__(self):
        self.ann = [(1000, 20260101, ["OLD"])]
        self.mids = {"ABC": 2.0, "BTC": 90000.0}
        self.funding = []

    def binance_delistings(self):
        return self.ann

    def hl_mids(self):
        return dict(self.mids)

    def hl_mid(self, coin):
        return self.mids[coin]

    def hl_funding(self, coin, start):
        return [x for x in self.funding if x[0] >= start]


def test_delisting_paper_short(tmp_path):
    f = DelistFake()
    e = Engine(f, str(tmp_path / "w.json"), log=lambda s: None)
    t0 = datetime(2027, 3, 1, 0, 0, tzinfo=timezone.utc)
    e.delist(t0)
    assert e.state["delist"]["seen"] and not e.state["delist"]["open"]      # old announcements never traded
    ms = int(t0.timestamp() * 1000)
    f.ann = [(ms + 1, 20270305, ["ABC", "NOPE"])] + f.ann
    e.delist(t0 + timedelta(hours=1, minutes=1))
    st = e.state["delist"]
    assert [p["coin"] for p in st["open"]] == ["ABC"] and st["skipped"] == ["NOPE"]
    f.mids["ABC"] = 1.5
    f.funding = [(ms + 3 * 3_600_000, 0.0001)] * 10
    e.delist(datetime(2027, 3, 5, 0, 5, tzinfo=timezone.utc))
    tr = st["trades"][0]
    assert tr["net"] == pytest.approx(0.25 + 0.001 - 2 * DELIST_FEE) and not st["open"]
    e.save()
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report.main(str(tmp_path / "w.json"))
    assert "BINANCE DELISTING SHORTS" in buf.getvalue() and "1 trades" in buf.getvalue()
