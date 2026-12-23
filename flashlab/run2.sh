#!/usr/bin/env bash
# flashlab round 2: liquidation timing on Ethereum, Arbitrum and Base, then a DEX gap scan on Base.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.foundry/bin:$PATH"
for c in ethereum base arbitrum; do
  echo "=== liquidations: $c"
  CHAIN=$c python3 liq.py || echo "(liquidations on $c failed - see above)"
  echo
done
echo "=== Base: two-pool gaps (Uniswap V2/V3 + Aerodrome)"
CHAIN=base python3 scan.py && CHAIN=base python3 verify.py && CHAIN=base python3 who.py
echo
echo "Reports: flashlab/out/liq/liq_*.txt and flashlab/out/base/*.txt"
