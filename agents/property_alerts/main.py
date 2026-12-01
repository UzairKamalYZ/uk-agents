"""
agents/property_alerts/main.py — entry point for the property alert monitor.

Run from the project root:
    python -m agents.property_alerts.main           # keeps watching
    python -m agents.property_alerts.main --once    # one check, then exit

Needs PINECONE_API_KEY, PINECONE_INDEX_NAME, TELEGRAM_BOT_TOKEN and
PROPERTY_ALERT_TELEGRAM_CHAT_ID in .env; the PROPERTY_ALERT_* filter settings are optional.
"""
import sys

from logging_config import setup_logging

setup_logging()

from core.src.utils import run_service
from .monitor import PropertyAlertMonitor
from .telegram_producer import TelegramProducer


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    try:
        producer = TelegramProducer()
        monitor = PropertyAlertMonitor(send=producer.send)
    except ValueError as exc:
        sys.exit(f"[property_alerts] configuration error: {exc}")
    try:
        if "--once" in argv:
            monitor.check()
        else:
            run_service(monitor, "property_alerts")
    finally:
        monitor.close()
        producer.close()


if __name__ == "__main__":
    main()
