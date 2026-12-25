"""Run the watchlist forward-test paper bot forever (docker service 'watchlist')."""
import logging
import os
import time

from ..config import Config
from ..notify import Notifier
from .engine import Engine
from .feeds import LiveData
from .franking import Franking


def sec_fetcher():
    """SEC 8-K lookups through the edge search's cached fetcher (needs SEC_CONTACT_EMAIL in .env)."""
    from ..edge.fetch import Fetcher
    cfg = Config()
    ua = os.getenv("SEC_USER_AGENT", "") or (f"day-trader-bot {os.getenv('SEC_CONTACT_EMAIL', '')}"
                                             if os.getenv("SEC_CONTACT_EMAIL") else "")
    if not ua:
        return None
    fx = Fetcher(cfg.alpaca_key, cfg.alpaca_secret, "journal/edge_cache", lambda s: None, paper=cfg.paper)
    return lambda symbols: fx.sec_8k(symbols, ua)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    log = logging.getLogger("watchlist")
    try:
        notifier = Notifier(Config())
        notify = lambda kind, title, msg: notifier.send(kind, title, msg)      # noqa: E731
    except Exception:
        notify = None
    os.makedirs("journal", exist_ok=True)
    eng = Engine(LiveData(), "journal/watchlist_state.json", notify, sec=sec_fetcher(), log=log.info)
    frank = Franking("journal/franking_state.json", notify, log=log.info)
    log.info("watchlist forward-test paper bot started (+ franking alerts)")
    while True:
        eng.tick()
        try:
            frank.tick()
        except Exception as e:                 # alerts failing never stop the paper tests
            log.info(f"franking alerts: {e}")
        time.sleep(int(os.getenv("WL_POLL_SEC", "300")))


if __name__ == "__main__":
    main()
