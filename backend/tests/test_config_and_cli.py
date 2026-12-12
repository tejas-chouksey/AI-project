"""Unit tests for Phase 1 configuration, logging, and CLI behavior."""

from io import StringIO
from pathlib import Path

from rich.console import Console

from app.cli.interface import BudgetCLI
from app.config.logging_config import setup_logging
from app.config.settings import Settings


def test_settings_paths_resolve_under_backend(tmp_path: Path) -> None:
    """Settings storage properties should resolve inside backend_dir and create dirs."""
    settings = Settings(backend_dir=tmp_path)
    settings.ensure_directories()

    assert settings.raw_data_dir == tmp_path / "data" / "raw"
    assert settings.processed_data_dir == tmp_path / "data" / "processed"
    assert settings.chroma_persist_dir == tmp_path / "chroma_db"
    assert settings.log_dir == tmp_path / "logs"
    assert settings.raw_data_dir.is_dir()
    assert settings.chroma_persist_dir.is_dir()


def test_setup_logging_creates_log_file(tmp_path: Path) -> None:
    """Logging setup should write log records to app.log inside log_dir."""
    logger = setup_logging(log_dir=tmp_path, log_level="INFO")
    logger.info("Phase 1 test log entry")

    for handler in logger.root.handlers:
        handler.flush()

    log_file = tmp_path / "app.log"
    assert log_file.exists()
    assert "Phase 1 test log entry" in log_file.read_text(encoding="utf-8")


def test_cli_handles_commands_without_crashing(tmp_path: Path) -> None:
    """CLI commands should respond cleanly and exit on quit/exit."""
    settings = Settings(backend_dir=tmp_path)
    settings.ensure_directories()
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=100)
    cli = BudgetCLI(settings=settings, console=console)

    assert cli.handle_input("") is True
    assert cli.handle_input("help") is True
    assert cli.handle_input("status") is True
    assert cli.handle_input("What is the fiscal deficit?") is True
    assert cli.handle_input("exit") is False

    output = buffer.getvalue()
    assert "Available Commands" in output
    assert "System Status" in output
    assert "Phases 3-5" in output
    assert "Closing session." in output
