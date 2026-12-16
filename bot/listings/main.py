"""Run the new-listing short paper bot forever (docker service 'listings')."""
import logging
import os
import time

from ..config import Config
from ..notify import Notifier
from .apis import MarketData
from .engine import Engine, Settings


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    log = logging.getLogger("listings")
    try:
        notifier = Notifier(Config())
        notify = lambda kind, title, msg: notifier.send(kind, title, msg)
    except Exception:
        notify = None
    os.makedirs("journal", exist_ok=True)
    eng = Engine(MarketData(), Settings(), "journal/listings_state.json", notify)
    poll = int(os.getenv("LS_POLL_SEC", "60"))
    log.info("new-listing short paper bot started: paper equity $%.2f, %d open", eng.state["equity"], len(eng.state["open"]))
    while True:
        eng.tick()
        time.sleep(poll)


if __name__ == "__main__":
    main()
