#!/usr/bin/env bash
# One-time setup for flashlab (Mac or Linux/Pi). Safe to re-run.
set -e
cd "$(dirname "$0")"
if ! command -v forge >/dev/null 2>&1 && [ ! -x "$HOME/.foundry/bin/forge" ]; then
  echo "Installing Foundry (Ethereum dev tools)..."
  curl -L https://foundry.paradigm.xyz | bash
  "$HOME/.foundry/bin/foundryup"
fi
export PATH="$HOME/.foundry/bin:$PATH"
if [ ! -d contracts/lib/forge-std ]; then
  git clone -q --depth 1 https://github.com/foundry-rs/forge-std contracts/lib/forge-std
fi
(cd contracts && forge test)
if [ ! -f .env ]; then cp .env.example .env; fi
echo
if grep -q "YOUR-KEY" .env; then
  echo "Setup done. Now put your Alchemy URL in flashlab/.env (see README.md), then run: ./run.sh"
else
  echo "Setup done. Run: ./run.sh"
fi
