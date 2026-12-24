"""SQLite connection management with WAL mode, foreign keys, and read-only URI safety."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

from config import DB_PATH, SCHEMA_SQL_PATH
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

BUSY_TIMEOUT_MS = 5_000


def get_connection(db_path: Path = DB_PATH, readonly: bool = False) -> sqlite3.Connection:
    """Open a configured SQLite connection (write or strict read-only URI mode).

    Uses isolation_level=None (autocommit) so repository code controls explicit
    BEGIN IMMEDIATE / COMMIT / ROLLBACK boundaries deterministically.
    """
    resolved = Path(db_path).resolve()

    if readonly:
        if not resolved.exists():
            raise FileNotFoundError(f"SQLite database not found: {resolved}")
        encoded = quote(str(resolved), safe="/")
        uri = f"file:{encoded}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
        return conn

    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
    return conn


@contextmanager
def managed_connection(db_path: Path = DB_PATH, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """Context manager that always closes the SQLite connection and rolls back open writes on error."""
    conn = get_connection(db_path=db_path, readonly=readonly)
    try:
        yield conn
    except Exception:
        if not readonly and conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


def initialize_database(db_path: Path = DB_PATH, schema_path: Path = SCHEMA_SQL_PATH) -> None:
    """Create database tables, indexes, and analytical views idempotently."""
    schema_file = Path(schema_path)
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema SQL file not found: {schema_file}")

    ddl_sql = schema_file.read_text(encoding="utf-8")
    with managed_connection(db_path=db_path, readonly=False) as conn:
        conn.executescript(ddl_sql)
        # Re-apply connection pragmas (executescript may reset transaction state)
        conn.execute("PRAGMA foreign_keys = ON;")
    logger.info("Initialized SQLite schema at %s", Path(db_path).resolve())
