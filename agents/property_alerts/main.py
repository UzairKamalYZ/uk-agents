"""
agents/property_alerts/main.py — entry point for the property alert monitor.

Run from the project root:
    python -m agents.property_alerts.main           # keeps watching
    python -m agents.property_alerts.main --once    # one check, then exit
    python -m agents.property_alerts.main --report  # how today's listings fare against the filter

Runs on the project's existing .env: PINECONE_API_KEY, PINECONE_INDEX_NAME and
TELEGRAM_BOT_TOKEN. Alerts go to the Telegram chat that last talked to the bot (from
SESSION_DB_FILE); every PROPERTY_ALERT_* setting is an optional override.
"""
import logging
import sys
import threading

from logging_config import setup_logging

setup_logging()

from core.src.utils import run_service
from core.src.messaging.telegram_producer import TelegramProducer
from .chat import alert_sender
from .monitor import PropertyAlertMonitor

logger = logging.getLogger(__name__)


class _Idle:
    """Stands in for the monitor when it is not configured: waits for stop() instead of
    exiting, so deploy.sh doesn't restart it every minute (the error is logged once)."""

    def __init__(self):
        self._stopped = threading.Event()

    def start(self) -> None:
        self._stopped.wait()

    def stop(self) -> None:
        self._stopped.set()


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    try:
        producer = TelegramProducer()
        monitor = PropertyAlertMonitor(send=alert_sender(producer))
    except ValueError as exc:
        if "--once" in argv or "--report" in argv:
            sys.exit(f"[property_alerts] configuration error: {exc}")
        logger.error("[property_alerts] not configured, staying idle until stopped: %s", exc)
        run_service(_Idle(), "property_alerts")
        return
    try:
        if "--report" in argv:
            print(monitor.report())
        elif "--once" in argv:
            monitor.check()
        else:
            run_service(monitor, "property_alerts")
    finally:
        monitor.close()
        producer.close()


if __name__ == "__main__":
    main()
