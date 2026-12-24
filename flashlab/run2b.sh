#!/usr/bin/env bash
# The parts of round 2 that need Base and Arbitrum switched on in your Alchemy app (Networks tab).
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.foundry/bin:$PATH"
for c in base arbitrum; do
  echo "=== liquidations: $c"
  CHAIN=$c python3 liq.py && CHAIN=$c python3 liq_check.py || echo "(liquidations on $c failed - see above)"
  echo
done
echo "=== Base: two-pool gaps (Uniswap V2/V3 + Aerodrome)"
CHAIN=base python3 scan.py && CHAIN=base python3 verify.py && CHAIN=base python3 who.py
echo
echo "Reports: flashlab/out/liq/*.txt and flashlab/out/base/*.txt"
