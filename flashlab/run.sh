#!/usr/bin/env bash
# Scan a month of Ethereum for flash-loan gaps, then replay the biggest ones on a copy of Ethereum.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.foundry/bin:$PATH"
python3 scan.py
echo
python3 verify.py
echo
python3 who.py
echo
echo "Reports saved in flashlab/out/: flash_report.txt, verify_report.txt and who_report.txt"
