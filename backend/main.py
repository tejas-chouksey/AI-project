"""Main entry point for the Indian Union Budget 2026-27 RAG CLI."""

import sys
from pathlib import Path

# Ensure `backend/` is on sys.path whether executed from repo root or `backend/`.
BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.cli.interface import BudgetCLI
from app.config.logging_config import setup_logging
from app.config.settings import get_settings


def main() -> int:
    """Initialize configuration, logging, and start the interactive CLI."""
    settings = get_settings()
    logger = setup_logging(log_dir=settings.log_dir, log_level=settings.log_level)
    logger.info("Application initialized in %s mode.", settings.app_env)

    cli = BudgetCLI(settings=settings)
    cli.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
