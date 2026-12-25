# Day Trader Bot (free stack)

A paper-trading day-trading bot for US stocks and crypto. Every minute it pulls fresh
5-minute candles from Alpaca, looks for trend-turn setups on the chart, asks a free LLM
(via your own [freellmapi](https://github.com/tashfeenahmed/freellmapi) router) to
approve or veto each setup after reading the latest headlines, then places the trade
with a stop-loss and profit target already attached.

Everything here costs $0: Alpaca paper account, Alpaca market data (IEX feed), free
LLM tiers through freellmapi, and GitHub Actions for hosting.

## What it watches

Your fixed list (`STOCK_SYMBOLS`, default 8 big names) **plus today's top 10 % movers**,
refreshed every 15 minutes from Alpaca's free screener, plus BTC and ETH. Movers are
filtered: no stocks under $5, no warrants/units, no untradable or barely-traded names,
and the bot only shorts a mover if Alpaca says it's easy to borrow.

## How it decides (plain English)

1. **Trend turn.** A fast moving average (last ~9 candles) crosses a slow one (~21 candles).
   Crossing up = possible long, crossing down = possible short (stocks only; crypto is long-only).
2. **Confirmations**, one point each:
   - price is on the right side of **VWAP** (the day's volume-weighted average price, the
     "fair price" big traders watch),
   - **MACD** momentum agrees,
   - **RSI** isn't already stretched (not overbought for a long / oversold for a short),
   - **volume** is at least 1.5x normal.
   It needs 3+ points out of 5 (`MIN_SIGNAL_SCORE`).
3. **LLM check.** The setup, the chart numbers and the last 24h of headlines go to the LLM,
   which can only say approve or veto. If the LLM is down the trade is skipped (`LLM_REQUIRED=true`).
4. **Sizing.** The stop sits 1.5 x ATR away (ATR = how far price typically moves per candle).
   Size is set so hitting the stop loses 0.5% of the account, capped at 10% of the account per position.
   Target = 2x the stop distance.
5. **Guardrails.** Max 4 positions. If the account is down 2% on the day, it closes everything and stops.
   All stock positions are closed 5 minutes before the close, so nothing is held overnight.
6. Every decision (including skipped ones and why) goes into `journal/trades.csv`.

## Setup on GitHub Actions (~15 minutes)

1. **Alpaca:** sign up at alpaca.markets, open the **Paper** account, generate API keys.
2. **Free LLM keys** (get at least two so the router can fail over):
   Groq (console.groq.com), Google Gemini (aistudio.google.com), Cerebras, Mistral, OpenRouter.
3. Create a **public** GitHub repo and push this folder. (Public repos get unlimited Actions
   minutes; a private repo's 2,000 free minutes/month runs out in about a week of trading.
   Your keys stay hidden either way because they live in Secrets, not the code.)
4. Repo → Settings → Secrets and variables → Actions → add:
   `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and any of `GROQ_API_KEY`, `GEMINI_API_KEY`,
   `CEREBRAS_API_KEY`, `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`.
5. Actions tab → **day-trader** → *Run workflow* with **dry run** ticked to check it end to end.
   After that it runs itself every weekday.

Each run starts a throwaway freellmapi container, loads your provider keys into it,
grabs its unified key automatically, then runs the bot against it. Results show on the
run's summary page and as a downloadable journal.

To change symbols or risk, edit the `env:` block of the *Run the bot* step
(all options are listed in `.env.example`).

## Always-on alternative (Oracle Cloud Always Free / Raspberry Pi)

GitHub Actions has trade-offs: scheduled runs often start 5-15 minutes late, a job is
capped at 6 hours (so the day is covered by back-to-back runs), crypto only trades while
a run is going, and GitHub's terms are aimed at building and testing software, so using
Actions as a 24/7 bot host is a grey area that could get the workflow disabled.

For a box that just stays on, use Oracle Cloud's Always Free ARM VM (needs a card for
sign-up, not charged) or any spare machine with Docker:

```bash
cp .env.example .env            # fill in Alpaca keys, FREELLMAPI_ENCRYPTION_KEY=$(openssl rand -hex 32)
docker compose up -d freellmapi
ssh -L 3001:localhost:3001 <vm>  # then open http://localhost:3001, add provider keys, copy the unified key
# put the unified key in .env as LLM_API_KEY
docker compose up -d bot
```

## Financial data MCP (for you + Claude)

The free MCP is **Alpaca's official MCP server** (`alpaca-mcp-server`): live and historical
stock/crypto bars, quotes, news and your paper account, using the same free keys.
`mcp/claude_desktop_config.json` sets it up read-only (no order tools) plus a no-key
Yahoo Finance MCP for fundamentals. Use it in Claude Desktop to ask things like
"why did the bot short TSLA at 11:05?" with live data in hand.

The bot itself calls Alpaca's API directly rather than going through the MCP. MCP tools
return text meant for a chat model; parsing that every minute is slower and breaks if the
format changes. Same data source, same free keys, fewer moving parts in the trading loop.

## Run locally

```bash
pip install -r requirements.txt pytest
python -m pytest -q                       # offline tests, no keys needed
DRY_RUN=true python -m bot.main           # needs .env values exported
```

## Things to know before trusting it

- **This is a starting strategy, not a proven edge.** Run it on paper for weeks and read the
  journal before drawing conclusions. Most simple intraday strategies lose money after costs.
- **Pattern day trader rule:** US accounts under US$25k are limited to 3 day trades in 5 business
  days. Alpaca's paper account enforces this too, so set the paper balance realistically.
- **IEX data** is the free real-time feed but covers only a slice of total US volume, so its
  volume numbers are lower than the full market's. Fine for signals, not a perfect picture.
- Live trading is blocked unless you set `ALPACA_PAPER=false` **and**
  `LIVE_TRADING_ACK="I accept I can lose real money"`.


## Edge search (research, v9.17)

`botedge` tests every day-trading idea we can get free data for, under one fixed set of rules, and
`botedgeresult` shows the verdict. 63 ideas: market intraday momentum (Gao et al. 2018; Baltussen et al.
2021; Zarattini, Aziz & Barbon 2024), opening-range breakouts (Zarattini & Aziz 2023), gaps, 21 chart
markers at textbook settings, calendar effects (FOMC, holidays, turn of month, options expiry), volatility
regimes, large-cap cross-section ideas (end-of-day reversal, overnight reversal, stocks in play) and
crypto time-of-day ideas.

The rules, fixed before any result was seen:
- Each idea's settings come from its source. Nothing is tuned.
- Scored on 2016-2021 after costs. Only ideas with t >= 2 move on.
- Judged ONCE on 2022-today: Holm-corrected across everything that moved on, both halves positive,
  still positive at double costs.
- Fills lean against the strategy (stop orders slip 0.5 bp, profit targets must trade through by 1 bp).
- Checked on synthetic data: a planted edge is found; across 10 pure-noise worlds nothing was called an edge.

Data: Alpaca whole-market (SIP) history, cached in `journal/edge_cache` (about 1-2 GB). Delisted stocks
are missing, so long-only stock ideas are scored against the average stock.

Round 1 (63 ideas): nothing qualified. `botedge2` runs round 2 under the same rules: 20 event and
relationship ideas (gaps with vs without an overnight SEC 8-K, earnings day and day after from 8-K item
2.02, yesterday's losers/winners, 1-year highs, the overnight hold, sector-vs-SPY snap-back, short
volatility via SVXY). Alpaca's news API returned nothing before 2026 on this account, so events come
from SEC EDGAR (needs SEC_CONTACT_EMAIL in .env).

Round 2 (18 ideas): nothing qualified. `botedge3` runs round 3 on niches too small for big funds:
crypto new listings (Binance public data incl. delisted coins), altcoins day to day (top 50), and US
micro-caps ($1-20, $0.5-10M a day). No exchange account needed for the research.

## New-listing short paper bot (v9.22)

The one idea that survived the edge search and its reality check: short new Binance listings on days
2-7 (listing + 24h to + 168h), only where Hyperliquid lists a perp; 10% of equity each, max 10 open,
stop at +25%. Service `listings` paper-trades it on Hyperliquid's real order books and funding (its
testnet prices are fake), and scores each trade against the backtest's model. `lsreport` shows how it's
doing. Judge it after ~30 closed shorts. It never places a real order.

## Small-cap catalyst mode (experimental, paper only)

A second, separate engine (`bot/smallcap/`) that reacts to news within about a second:

1. **Events arrive** from three free sources: the Alpaca news websocket (Benzinga headlines, pushed
   live), SEC EDGAR filings (8-K news plus offering forms, polled every 15s) and the Nasdaq halt feed.
2. **Instant rule check** (microseconds): offerings, ATM programs, warrants, reverse splits, delisting
   notices are rejected on the spot. If a stock files an offering today, later "good news" on it is ignored.
3. **Price check**: $1-20, already up 8%+, volume above yesterday's, buy/sell gap under 2%, not halted.
4. **AI race**: several free models (via freellmapi) get the headline at once; the first valid answer
   wins. No answer within 4s = no trade.
5. **Share count**: skips companies with more than 50M shares (Finnhub or SEC data).
6. **Watch for the first pullback** (the classic small-cap day-trader entry): track the spike high,
   wait for a 3-15% dip, buy when it bounces 1.5% off the low while above VWAP. Gives up after 20 minutes.
7. **Limit buy** (never a market order), sized so a stop-out loses at most 1% of the account, max $200.
8. **Managed exit**: stop just under the pullback low, 2x-risk target, trailing stop once up 6%,
   30-minute time limit, flat before the close.

Turn it on by entering a second Alpaca paper account's keys in `scripts/pi_setup.sh`. It journals
every decision to `journal/smallcap.csv` with the time it took, and phone alerts show buys, sells and passes.

**Limits to keep in mind:** the free price feed (IEX) sees only a small slice of small-cap trading, so
quotes can be stale or missing; paper fills on thin stocks are far kinder than real ones; halts can
skip straight past a stop.

## flashlab (Ethereum flash-loan research, runs on your Mac)

`flashlab/` measures whether price gaps between Ethereum exchanges stay open long enough for a slow bot,
using a month of real history plus exact replays on a copy of Ethereum (Foundry). It is research only and
never trades. See `flashlab/README.md`. Quick start: `cd flashlab && ./setup.sh`, add your free Alchemy URL
to `flashlab/.env`, then `./run.sh`.

### Round 4 addition: family S (liquidity sweeps / ICT)
S1-S6 test the "stop hunt then reverse" setups popular on Instagram (incl. the @algo.jan reel): sweeps of
yesterday's high/low (2R and the reel's 0.4R shape), failed opening-range breaks, intraday Turtle Soup, and ICT
fair value gaps / Silver Bullet, on SPY/QQQ/IWM/DIA 5-min bars with the usual pessimistic fills.

### Round 4b
`botedge4b`: the four @italian_founder reel strategies (IBS, Turnaround Tuesday, 12-month momentum, USD/JPY
range breakout with free Dukascopy data), scored against simply holding the ETF, plus the funding family re-run
after fixing its download (round 4 only received recent funding records).

### Round 5 (`botedge5`)
17 ideas with free data: soil temperature / cold snaps / heat vs corn and natural gas (Open-Meteo), CME bitcoin
gap fill, Coinbase premium, the hour before funding settles, month-end pension rebalancing, the Treasury auction
cycle, the earnings-announcement premium, S&P 500 additions/deletions (Wikipedia), Gatev pairs trading, FINRA
short volume, Wikipedia attention spikes, and walk-forward ridge regression on SPY. Any family whose data source
is unreachable is skipped with a note.

## Watchlist forward test (`wlreport`)
A paper bot (docker service `watchlist`) that trades the edge search's best candidates on live data:
cash-and-carry on Hyperliquid's real hourly funding (always-on and positive-funding-only), IBS on
SPY/QQQ/IWM/DIA at 15:55 NY, the earnings-announcement premium on round 5's 150 big stocks (needs `botedge5`
to have run once, and SEC_CONTACT_EMAIL), and the Coinbase premium on BTC. No accounts, no orders. Judge after
6-12 months; only what keeps working on data that didn't exist when it was designed counts.

## flashlab round 2 (`flashlab/run2.sh`)
Aave V3 liquidation timing on Ethereum, Base and Arbitrum, and the DEX-gap scan on Base incl. Aerodrome.
See `flashlab/README.md`.

### Round 6 (`botedge6`): places big funds can't or won't go
Reverse-split round-up arbitrage and odd-lot tender offers (SEC full-text search + filing text), cross-exchange
funding gaps (Hyperliquid vs Binance), spin-offs (Form 10 registrations), federal contract awards
(USAspending.gov, matched to listed companies), and the Australian end-of-financial-year tax-loss effect
(ASX list + Yahoo prices). Round-ups and odd lots only pay if your broker passes them through.

### Betfair racing (`botbetfair`): the favourite-longshot bias
Downloads Betfair's free daily Starting Price files (UK, Ireland, Australia win markets, 2016 on) and checks
how often each price range really wins versus what the price implies, then tests four fixed back/lay rules at
BSP after 5% commission, with the usual 2016-2021 / 2022-now split.

### Round 7 (`botedge7`): betting markets the trading world ignores
Horse racing (Betfair SP files, UK + Ireland): place-market prices checked against the chance of placing
implied by the win market (Harville formula), and horses whose price moved a lot from the morning to the off.
Football (football-data.co.uk, ~20 leagues since 2013): bet365 and best-available odds checked against
Pinnacle's margin-free odds, plus heavy favourites and draws in even games.

### Monthly review (`botreview`)
Pulls 5-minute price history around every trade and every signal from the last 30 days: how much of each
move was captured, what holding to the close would have done, whether AI vetoes and filters blocked winners,
and the accounts vs simply holding SPY/QQQ. Listings and watchlist reports are appended. Output: journal/review.txt.

### Small-cap rules from the December review (v9.34)
No buys before 10:00 New York (`SC_EARLIEST_ENTRY`), stop to breakeven at +2% (`SC_BREAKEVEN_AT_PCT`), sell half at +3%
(`SC_PARTIAL_AT_PCT`, `SC_PARTIAL_FRACTION`), sell if not up after 20 minutes (`SC_SCRATCH_MIN`), at most 2 buys a day
(`SC_MAX_TRADES_PER_DAY`) and done for the day after 2 losses (`SC_MAX_LOSSES_PER_DAY`). Set any to 0 (or the time to empty)
to switch it off. `botreplay` replays the last 30 days with old rules vs each new rule.

### Round 8 (`botedge8`): local, small and awkward niches
Franking-credit dividend capture on fully franked ASX payers, ASIC short positions (most-shorted ASX stocks vs the
rest), stablecoin dips on Binance, shorting coins Binance announces it will delist, leveraged-ETF rebalancing into the
close (SPY/QQQ/IWM), bond month-end (TLT/IEF), and AFL/NRL closing-odds biases. Share purchase plans are a manual
how-to (see the edges guide), not a backtest.

### Franking alerts (`frankcheck`, `franktook`, `frankreport`)
Round 8's K1 passed every test: buy a franked ASX payer at the close before ex-dividend, sell at the ex-day open, and
claim the franking credit at tax time. The watchlist service now sends a phone alert around 11am Melbourne time on the
buy day (with shares, credit, usual extra price drop, brokerage and estimated profit) and a sell reminder at 9:45am.
It never trades. Record trades with `franktook CODE SHARES`; `frankreport` tracks credits against the $5,000
small-shareholder limit. Settings: FRANK_POSITION, FRANK_BROKERAGE, FRANK_MIN_PROFIT, FRANK_CODES. If the dividends
page can't be read, add rows to journal/franking_manual.csv: `CBA,2027-02-18,2.25,100`.

The watchlist also paper-shorts new Binance delistings on Hyperliquid (round 8's D2) as a forward test.

