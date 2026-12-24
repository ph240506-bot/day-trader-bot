# flashlab: is there room for a small flash-loan bot?

A research tool, not a money-maker. It answers one question with real data: **how often do price gaps between
Ethereum exchanges stay open long enough for a slow bot to take them?**

Nothing here ever risks money. The contract can only be *replayed* on a copy of Ethereum, and it
deliberately throws away every result: it has no owner, no withdraw function and keeps no profit.

## What it does

1. **`scan.py`** reads a month of real Ethereum history and rebuilds the prices of the main pools
   (Uniswap V2, Uniswap V3, SushiSwap) for WETH, USDC, USDT, DAI and WBTC at the end of every block, about
   216,000 blocks. For each pair it finds the best "borrow, buy here, sell there, repay" trade and takes off
   gas at that moment's real fee. It then records how many blocks each gap stayed open.
   - **Gone after 1 block:** someone closed it in the very next block, so you'd have had to win the race.
   - **Lasted 2+ blocks:** nobody wanted it for 12+ seconds, so a slow bot could have had it.
2. **`verify.py`** replays the biggest gaps on an exact copy of Ethereum at that block (a Foundry
   "fork"). The replay uses a real flash loan from Morpho (free) or Aave (0.05%), real swaps and real gas
   use, so you can see what each gap *really* paid.

3. **`who.py`** looks at the block where each gap closed: which transaction closed it, where it sat in
   the block, whether it was an arbitrage bot, and how much it paid the block builder to be there. That
   share of the gap is "the price of winning", the number that decides whether there's room for you.

## Setup (once, on your Mac)

1. Get a free Ethereum data key: go to **dashboard.alchemy.com** and sign in with Google. Create an app,
   choose **Ethereum** then **Mainnet**, and copy the **HTTPS** URL. It looks like
   `https://eth-mainnet.g.alchemy.com/v2/abc123...`.
2. In Terminal:
   ```
   cd ~/day-trader-bot/flashlab && ./setup.sh
   ```
   This installs Foundry, the Ethereum dev tools, if you don't have them, and runs the contract's tests.
3. Open `flashlab/.env` (`open -e .env`) and paste your URL after `RPC_URL=`. The key stays on your Mac;
   `.env` is never uploaded to GitHub.

## Run

```
cd ~/day-trader-bot/flashlab && ./run.sh
```

- The scan takes **about an hour** on Alchemy's free plan, which only returns 10 blocks of history per
  request; the tool adjusts automatically. If it stops halfway, run it again and it picks up where it left off.
- The replay takes **10-20 minutes**; the who-took-it check a few more.
- The reports are saved in `flashlab/out/flash_report.txt`, `verify_report.txt` and `who_report.txt`. Paste them to Claude.

## How to read the result

| What the report shows | What it means |
|---|---|
| Lasting gaps are rare, small or fake when replayed | No room for a slow bot. Expected answer. |
| One-block gaps are real and add up | There is money, but only for whoever reaches the next block first, which is the professionals' game. |
| Lasting gaps are real after replay and add up to something meaningful | Genuinely interesting. Then we'd look at whether they repeat. |

## Limits (honest list)

- Only gaps between **two pools** in five big tokens. Pros also do three-hop loops, hundreds of tokens,
  Uniswap V4, Curve, Balancer and gaps *inside* a block (back-running trades). So this undercounts what
  the pros earn. It still fairly measures what a simple, slow bot could get.
- For Uniswap V3, the scan's quick maths assumes a trade stays in the current price range. Large trades
  can be overestimated, which is exactly why verify.py replays them exactly.
- "Real after gas" ignores the bribe pros pay block builders to go first, often 80-95% of the profit.
  The race numbers are an upper bound.

## Round 2: liquidations and Base (`./run2.sh`)

1. **`liq.py`: liquidation timing** on Aave V3 (Ethereum 30 days, Base 3 days, Arbitrum half a day by default;
   change with `LIQ_DAYS`). For every liquidation it measures how many blocks after the last price update it
   happened, what the collateral bonus was worth, and the liquidator's real gas, then splits the money into
   "same block" (a pro race) vs "sat 2+ blocks" (room for a slower bot). It also shows how many different
   liquidators there are.
2. **Base DEX gaps:** the same scan, replay and who-took-it as round 1, on Base: Uniswap V2/V3 plus
   **Aerodrome** (Base's biggest exchange) for WETH, USDC, USDbC and cbBTC. Not covered: Uniswap V4 and
   Aerodrome's concentrated pools (Slipstream).

**Before running:** in the Alchemy dashboard, open your app and make sure **Base** and **Arbitrum** (mainnet)
are enabled. The same key then works for all three networks; the tools switch automatically. Expect about
3-4 hours in total, because the free plan returns only 10 blocks of history per request, and Arbitrum makes a
block every quarter-second.

Reports: `out/liq/liq_ethereum.txt`, `liq_base.txt`, `liq_arbitrum.txt`, and `out/base/flash_report.txt`,
`verify_report.txt`, `who_report.txt`.

## Liquidation re-check (`liq_check.py`)
For the most valuable liquidations that looked slow, asks Aave for the borrower health factor block by block to find
when the loan really became liquidatable. `CHAIN=ethereum python3 liq_check.py`. `run2b.sh` re-runs round 2 for Base
and Arbitrum (enable both networks in your Alchemy app first).
