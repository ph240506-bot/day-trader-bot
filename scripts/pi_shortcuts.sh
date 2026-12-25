# ===== trading bot shortcuts =====
BOTDIR=~/day-trader-bot

# --- checking ---
alias botcheck='cd $BOTDIR && docker compose ps --format "{{.Service}}: {{.Status}}" && echo && docker compose logs --tail 2 bot && docker compose logs --tail 2 smallcap 2>/dev/null; echo; vcgencmd measure_temp; vcgencmd get_throttled; df -h / | tail -1 | awk "{print \"disk used: \" \$5}"'
alias botlog='cd $BOTDIR && docker compose logs -f --tail 30 bot'
alias sclog='cd $BOTDIR && docker compose logs -f --tail 30 smallcap'
alias bottrades='tail -20 $BOTDIR/journal/trades.csv'
alias sctrades='tail -20 $BOTDIR/journal/smallcap.csv'
alias boterrors='cd $BOTDIR && docker compose logs --since 24h bot smallcap 2>/dev/null | grep -iE "error|failed|halt|loss limit" | tail -30'
alias bottemp='watch -n 2 vcgencmd measure_temp'

# --- control ---
alias botrestart='cd $BOTDIR && docker compose up -d --force-recreate bot'   # re-reads .env
alias screstart='cd $BOTDIR && docker compose up -d --force-recreate smallcap'   # re-reads .env
alias botupdate='cd $BOTDIR && git pull && docker compose up -d --build && echo && echo "Now running version $(cat VERSION 2>/dev/null || echo unknown)"'
alias botversion='cat $BOTDIR/VERSION 2>/dev/null || echo unknown'
botreview() {
  cd $BOTDIR && echo "Building the ${DAYS:-30}-day review (pulls price history, takes a few minutes) ..."
  docker compose exec -T -e DAYS="${DAYS:-30}" bot python -m bot.review > /dev/null
  { echo; echo "=== Listings paper bot (Hyperliquid) ==="; docker compose exec -T listings python -m bot.listings.report 2>&1
    echo; echo "=== Watchlist forward test ==="; docker compose exec -T watchlist python -m bot.watchlist.report 2>&1
  } | docker compose exec -T bot sh -c 'cat >> journal/review.txt'
  echo "Done ($(wc -l < journal/review.txt) lines). Show it with: cat ~/day-trader-bot/journal/review.txt"
}
botreplay() {
  cd $BOTDIR && echo "Replaying the small-cap bot's last ${DAYS:-30} days with old vs new rules (a few minutes) ..."
  docker compose exec -T -e DAYS="${DAYS:-30}" bot python -m bot.smallcap.replay
}
botreport() { cd $BOTDIR && docker compose exec -T -e DAYS="${DAYS:-1}" bot python -m bot.report; }
botbacktest() { cd $BOTDIR && docker compose exec -T -e DAYS="${DAYS:-90}" bot python -m bot.backtest; }
# --- moomoo live prices (optional; set up with: bash ~/day-trader-bot/scripts/moomoo_setup.sh) ---
alias moomoolog='cd $BOTDIR && docker compose logs -f --tail 40 opend'
moomoocode() { cd $BOTDIR && docker compose exec -T opend /usr/local/bin/send.sh input_phone_verify_code -code="$1"; }
moomoopic()  { cd $BOTDIR && docker compose exec -T opend /usr/local/bin/send.sh input_pic_verify_code -code="$1"; }
moomootest() { cd $BOTDIR && docker compose exec -T -e SC_MOOMOO=true smallcap python -m bot.smallcap.moomoo_test "$@"; }
moomooon()  { cd $BOTDIR && sed -i '/^SC_MOOMOO=/d' .env && echo "SC_MOOMOO=true" >> .env && docker compose up -d --force-recreate smallcap && echo "moomoo prices ON"; }
moomoooff() { cd $BOTDIR && sed -i '/^SC_MOOMOO=/d' .env && echo "SC_MOOMOO=false" >> .env && docker compose up -d --force-recreate smallcap && echo "moomoo prices OFF"; }
# --- research ---
botstudy() {
  cd $BOTDIR && rm -f journal/study_report.txt
  docker compose exec -d -e DAYS="${DAYS:-120}" bot sh -c 'python -m bot.study > journal/study_progress.txt 2>&1' \
    && echo "Early-mover study started in the background (about 20-40 min). Check on it with: botstudyresult"
}
botnewstest() {
  cd $BOTDIR && rm -f journal/news_backtest_report.txt
  docker compose exec -d -e DAYS="${DAYS:-120}" bot sh -c 'python -m bot.newsbt > journal/news_backtest_progress.txt 2>&1' \
    && echo "News-strategy backtest started in the background (about 20-60 min). Check on it with: botnewsresult"
}
botnewsresult() {
  if [ -f $BOTDIR/journal/news_backtest_report.txt ]; then cat $BOTDIR/journal/news_backtest_report.txt
  else echo "Still running. Latest progress:"; tail -4 $BOTDIR/journal/news_backtest_progress.txt 2>/dev/null; fi
}
botcombo() { cd $BOTDIR && docker compose exec -T bot python -m bot.combo; }
botedge() {
  cd $BOTDIR && rm -f journal/edge_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge > journal/edge_progress.txt 2>&1' \
    && echo "Edge search started in the background. First run about 1 hour (it downloads 10 years of data);" \
    && echo "reruns about 10 min. Don't run botupdate until it's done. Check on it with: botedgeresult"
}
botedge4() {
  cd $BOTDIR && rm -f journal/edge4_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round4 > journal/edge4_progress.txt 2>&1' \
    && echo "Edge search ROUND 4 started: perp launches, delistings, funding, BTC lead, liquidity sweeps/ICT, insiders, 13D," \
    && echo "earnings drift, the reels' strategies and Google's TimesFM. First run 3-4 hours (TimesFM is slow on a Pi)." \
    && echo "Results appear in stages. Don't run botupdate until it's done. Check: botedge4result"
}
botedge4result() {
  R=$BOTDIR/journal/edge4_report.txt; P=$BOTDIR/journal/edge4_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 4 crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else
    [ -f $R ] && cat $R && echo
    echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
botedge4b() {
  cd $BOTDIR && rm -f journal/edge4b_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round4b > journal/edge4b_progress.txt 2>&1' \
    && echo "Edge search ROUND 4b started: the @italian_founder reel (IBS, Turnaround Tuesday, 12-month momentum," \
    && echo "USD/JPY breakout) + funding ideas on fixed data. ~20-40 min. Check: botedge4bresult"
}
botedge4bresult() {
  R=$BOTDIR/journal/edge4b_report.txt; P=$BOTDIR/journal/edge4b_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 4b crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else
    [ -f $R ] && cat $R && echo
    echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
botedge5() {
  cd $BOTDIR && rm -f journal/edge5_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round5 > journal/edge5_progress.txt 2>&1' \
    && echo "Edge search ROUND 5 started: weather (soil temp!) vs corn & gas, CME gaps, Coinbase premium, funding hour," \
    && echo "month-end flows, Treasury auctions, earnings premium, S&P changes, pairs, short volume, Wikipedia, ML." \
    && echo "First run 2-4 hours (lots of downloads). Results appear in stages. Check: botedge5result"
}
botedge5result() {
  R=$BOTDIR/journal/edge5_report.txt; P=$BOTDIR/journal/edge5_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 5 crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else
    [ -f $R ] && cat $R && echo
    echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
wlreport() { cd $BOTDIR && docker compose exec -T watchlist python -m bot.watchlist.report; }
wllog() { cd $BOTDIR && docker compose logs --tail ${1:-40} watchlist; }
wlrestart() { cd $BOTDIR && docker compose up -d --force-recreate watchlist && echo "Watchlist paper bot restarted."; }
botedge6() {
  cd $BOTDIR && rm -f journal/edge6_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round6 > journal/edge6_progress.txt 2>&1' \
    && echo "Edge search ROUND 6 started: reverse-split round-ups, odd-lot tenders, cross-exchange funding," \
    && echo "spin-offs, federal contracts, Australian tax-year effect. First run 2-4 hours. Check: botedge6result"
}
botedge6result() {
  R=$BOTDIR/journal/edge6_report.txt; P=$BOTDIR/journal/edge6_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 6 crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else
    [ -f $R ] && cat $R && echo
    echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
frankcheck() { cd $BOTDIR && docker compose exec -T watchlist python -m bot.watchlist.franking check; }
franktook() {
  [ -z "$2" ] && { echo "Usage: franktook CODE SHARES   e.g. franktook CBA 33"; return 1; }
  cd $BOTDIR && docker compose exec -T watchlist python -m bot.watchlist.franking took "$1" "$2"
}
frankreport() { cd $BOTDIR && docker compose exec -T watchlist python -m bot.watchlist.franking report; }
botedge8() {
  cd $BOTDIR && rm -f journal/edge8_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round8 > journal/edge8_progress.txt 2>&1' \
    && echo "Edge search ROUND 8 started: franking, ASIC shorts, stablecoins, delistings, ETF close, bonds, AFL/NRL." \
    && echo "First run downloads a lot: 2-4 hours. Check: botedge8result"
}
botedge8result() {
  R=$BOTDIR/journal/edge8_report.txt; P=$BOTDIR/journal/edge8_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 8 crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
botbetfair() {
  cd $BOTDIR && rm -f journal/edge_betfair_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.betfair > journal/edge_betfair_progress.txt 2>&1' \
    && echo "Betfair racing test started (favourite-longshot bias at Starting Price)." \
    && echo "First run downloads ~10 years of daily files: 1-2 hours. Check: botbetfairresult"
}
botbetfairresult() {
  R=$BOTDIR/journal/edge_betfair_report.txt; P=$BOTDIR/journal/edge_betfair_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Betfair test crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ]; then cat $R
  else echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
botedge7() {
  cd $BOTDIR && rm -f journal/edge7_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round7 > journal/edge7_progress.txt 2>&1' \
    && echo "Edge search ROUND 7 started: horse place-vs-win market, morning price moves, football soft books" \
    && echo "vs Pinnacle. First run downloads ~10 years of files: 2-3 hours. Check: botedge7result"
}
botedge7result() {
  R=$BOTDIR/journal/edge7_report.txt; P=$BOTDIR/journal/edge7_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 7 crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ]; then cat $R
  else echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
lsreport() { cd $BOTDIR && docker compose exec -T listings python -m bot.listings.report; }
lslog() { cd $BOTDIR && docker compose logs --tail ${1:-40} listings; }
lsrestart() { cd $BOTDIR && docker compose up -d --force-recreate listings && echo "Listing paper bot restarted."; }
botshortcheck() {
  cd $BOTDIR && rm -f journal/shortcheck_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.shortcheck > journal/shortcheck_progress.txt 2>&1' \
    && echo "Reality check started: shorting new listings with real perps, funding, stops and sizing." \
    && echo "About 15-25 min the first time. Check: botshortresult"
}
botshortresult() {
  R=$BOTDIR/journal/shortcheck_report.txt; P=$BOTDIR/journal/shortcheck_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "The reality check crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ]; then cat $R
  else echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null; fi
}
botedge3() {
  cd $BOTDIR && rm -f journal/edge3_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round3 > journal/edge3_progress.txt 2>&1' \
    && echo "Edge search ROUND 3 started (crypto new listings, altcoins, US micro-caps)." \
    && echo "First run about 30-40 min (Binance + micro-cap downloads). Don't run botupdate until done. Check: botedge3result"
}
botedge3result() {
  R=$BOTDIR/journal/edge3_report.txt; P=$BOTDIR/journal/edge3_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 3 crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else
    [ -f $R ] && cat $R && echo
    echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
botedge2() {
  cd $BOTDIR && rm -f journal/edge2_report.txt
  docker compose exec -d bot sh -c 'python -m bot.edge.round2 > journal/edge2_progress.txt 2>&1' \
    && echo "Edge search ROUND 2 started (SEC 8-K news + earnings, overnight, sector pairs, volatility)." \
    && echo "About 15-20 min (downloads SEC filing lists once). Don't run botupdate until it's done. Check: botedge2result"
}
botedge2result() {
  R=$BOTDIR/journal/edge2_report.txt; P=$BOTDIR/journal/edge2_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "Round 2 crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else
    [ -f $R ] && cat $R && echo
    echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
botedgeresult() {
  R=$BOTDIR/journal/edge_report.txt; P=$BOTDIR/journal/edge_progress.txt
  if grep -q "^FAILED" $P 2>/dev/null; then echo "The edge search crashed. Send Claude this:"; tail -25 $P
  elif [ -f $R ] && ! grep -q "STILL RUNNING" $R; then cat $R
  else
    [ -f $R ] && cat $R && echo
    echo "Still running. Latest progress:"; tail -3 $P 2>/dev/null
  fi
}
botstudyresult() {
  if [ -f $BOTDIR/journal/study_report.txt ]; then cat $BOTDIR/journal/study_report.txt
  else echo "Still running. Latest progress:"; tail -4 $BOTDIR/journal/study_progress.txt 2>/dev/null; fi
}
alias botexport='cd $BOTDIR && docker compose exec -T bot python - < scripts/export_fills.py'

# --- safety ---
botpanic() {
  # EMERGENCY: stop both bots and close every position in both paper accounts.
  read -r -p "Stop both bots and close ALL their positions? Type YES: " a
  [ "$a" = "YES" ] || { echo "Cancelled."; return; }
  cd $BOTDIR || return
  mkdir -p ~/.pi_watchdog && touch ~/.pi_watchdog/paused
  docker compose stop bot smallcap 2>/dev/null
  docker compose run --rm --no-deps -T bot python -c "from bot.config import Config; from alpaca.trading.client import TradingClient as T; c=Config(); print(len(T(c.alpaca_key, c.alpaca_secret, paper=c.paper).close_all_positions(cancel_orders=True)), 'main-bot positions closing')"
  if grep -q '^COMPOSE_PROFILES=smallcap' .env; then
    docker compose run --rm --no-deps -T smallcap python -c "from bot.smallcap.config import SCConfig; from alpaca.trading.client import TradingClient as T; c=SCConfig(); print(len(T(c.alpaca_key, c.alpaca_secret, paper=c.paper).close_all_positions(cancel_orders=True)), 'small-cap positions closing')"
  fi
  docker compose run --rm --no-deps -T bot sh -c "rm -f journal/crypto_exits.json journal/smallcap_positions.json"
  echo "Done. Both bots stopped. Stocks sell at the next open if the market is shut. Run 'botresume' to start again."
}
botresume() {
  cd $BOTDIR && docker compose up -d && rm -f ~/.pi_watchdog/paused && echo "Bots running again."
}

bothelp() {
  cat <<'H'
botcheck    health check: services, latest status, temp, disk
botlog      main bot live log        sclog      small-cap live log
bottrades   main bot trade log       sctrades   small-cap trade log
boterrors   problems in the last 24h
bottemp     live temperature (Ctrl+C to stop)
botrestart  restart main bot         screstart  restart small-cap bot
botupdate   install an update (after pushing from your Mac)
botreport   performance report (DAYS=30 botreport for a month) - paste it to Claude
  botreview   30-day review vs what prices allowed + SPY/QQQ, all bots in one file (journal/review.txt)
  botreplay   small-cap: last 30 days replayed with old rules vs each new rule (journal/replay.txt)
  botedge4 / botedge4result  edge search ROUND 4: everything left incl. Google TimesFM (3-4 h first run)
  botedge4b / botedge4bresult  ROUND 4b: Instagram reel strategies + funding re-run (~30 min)
  botedge5 / botedge5result  ROUND 5: every remaining likely edge (17 ideas, 2-4 h)
  wlreport                  WATCHLIST forward test: carry, IBS, earnings premium, Coinbase premium (wllog, wlrestart)
  botedge6 / botedge6result  ROUND 6: overlooked niches (round-ups, odd lots, funding gap, ASX, contracts, spin-offs)
  botbetfair / botbetfairresult  Horse racing: do longshots win less than their Betfair Starting Price says?
  frankcheck  upcoming franked dividends the alert sees, with estimated profit per trade
  franktook CBA 33   record a franking trade you placed (credits ledger)   frankreport  this tax year's credits
  botedge8 / botedge8result  ROUND 8: franking, ASIC shorts, stablecoins, delistings, ETF close, bonds, AFL/NRL
  botedge7 / botedge7result  ROUND 7: place vs win market, steamers/drifters, football soft books vs Pinnacle
  lsreport                  NEW-LISTING SHORT paper bot: results vs the backtest (lslog = its log, lsrestart)
  botshortcheck / botshortresult  reality check: shorting new crypto listings (perps, funding, stops)
  botedge3 / botedge3result  edge search ROUND 3 (niches): crypto new listings, altcoins, US micro-caps
  botedge2 / botedge2result  edge search ROUND 2: SEC 8-K news, earnings, overnight, sector pairs, SVXY
  botedge / botedgeresult   THE EDGE SEARCH: 63 strategies + chart markers, 2016-now, strict test (1h first run)
  botnewstest / botnewsresult   replay the small-cap NEWS strategy over months of real headlines
  botcombo    test combinations of the study's markers (choose on first half, judge on second)
  botstudy / botstudyresult   test chart markers for catching small-cap movers early (runs in background)
  moomoolog / moomoocode 123456 / moomootest / moomooon / moomoooff   moomoo live prices
  botbacktest compare ORB vs EMA on 90 days of real data, net of costs (~10 min; DAYS=180 botbacktest)
botexport   export all fills from Alpaca (for the monthly review)
botpanic    EMERGENCY: stop both bots + close every position
botresume   start the bots again after botpanic
H
}
# ===== end trading bot shortcuts =====
