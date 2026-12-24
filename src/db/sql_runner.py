"""Read-only SQLite analytics workbench engine with six-layer defense-in-depth safety.

Security layers:
  1. Comment/string-aware lexical validator: enforces <= 20,000 UTF-8 bytes, single statement,
     only SELECT / non-recursive WITH / VALUES, blocks WITH RECURSIVE and mutating/admin keywords.
  2. Truly read-only SQLite URI connection (?mode=ro + PRAGMA query_only=ON, no executescript).
  3. Connection-level resource limits via Connection.setlimit() verified with getlimit()
     (gracefully records unsupported or mismatched limits without claiming enforcement).
  4. Default-deny SQLite authorizer allowlisting only the 6 approved tables & 4 approved views,
     blocking sqlite_master/sqlite_schema/temp objects, writes, DDL, PRAGMA, ATTACH/DETACH,
     transactions, WITH RECURSIVE (action 33), and dangerous functions.
  5. Execution timeout via set_progress_handler() and row cap via fetchmany(row_limit + 1).
  6. Column deduplication, safe error sanitization (no paths/tracebacks), and explicit MemoryError
     handling around both execution and fetching.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from config import (
    ANALYTICAL_QUERIES_PATH,
    DB_PATH,
    DEFAULT_SQL_ROW_LIMIT,
    MAX_SQL_ROW_LIMIT,
    SQL_TIMEOUT_SECONDS,
)
from src.db.connection import managed_connection

# ---------------------------------------------------------------------------
# Policy & Resource Limit Constants
# ---------------------------------------------------------------------------
MAX_SQL_BYTES = 20_000  # UTF-8 encoded byte length (matches SQLITE_LIMIT_SQL_LENGTH)
PROGRESS_HANDLER_INTERVAL = 10_000
MAX_EXCEL_METADATA_SQL_CHARS = 1_000

APPROVED_TABLES: tuple[str, ...] = (
    "ingestion_batches",
    "customers",
    "products",
    "transactions",
    "excluded_transactions",
    "customer_rfm",
)
APPROVED_VIEWS: tuple[str, ...] = (
    "v_monthly_revenue",
    "v_country_revenue",
    "v_product_performance",
    "v_customer_summary",
)
ALLOWED_READ_OBJECTS: frozenset[str] = frozenset(APPROVED_TABLES + APPROVED_VIEWS)

DENIED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "load_extension",
        "readfile",
        "writefile",
        "edit",
        "fts3_tokenizer",
        "sqlite_compileoption_get",
        "sqlite_compileoption_used",
        "sqlite_source_id",
        "sqlite_offset",
        "sqlite_version",
    }
)

# Requested connection-level resource limits verified via getlimit()
SQL_RESOURCE_LIMITS: dict[str, int] = {
    "SQLITE_LIMIT_LENGTH": 1_048_576,            # 1 MiB (1,048,576 bytes) max single value
    "SQLITE_LIMIT_SQL_LENGTH": MAX_SQL_BYTES,    # 20,000 UTF-8 bytes max SQL statement
    "SQLITE_LIMIT_COLUMN": 100,                  # max 100 result/table columns
    "SQLITE_LIMIT_ATTACHED": 0,                  # 0 attached databases allowed
    "SQLITE_LIMIT_EXPR_DEPTH": 64,               # max expression nesting depth
    "SQLITE_LIMIT_COMPOUND_SELECT": 10,          # max UNION/INTERSECT/EXCEPT terms
    "SQLITE_LIMIT_VDBE_OP": 25_000,              # max VM bytecode ops (may raise MemoryError)
    "SQLITE_LIMIT_LIKE_PATTERN_LENGTH": 1_000,   # max LIKE/GLOB pattern length
}

_ALLOWED_START_KEYWORDS: frozenset[str] = frozenset({"SELECT", "WITH", "VALUES"})
_FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "REPLACE",
        "DROP",
        "ALTER",
        "CREATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "TRIGGER",
        "LOAD_EXTENSION",
    }
)

# SQLite authorizer action code for recursive CTEs (Python exposes sqlite3.SQLITE_RECURSIVE = 33)
_SQLITE_RECURSIVE_ACTION = getattr(sqlite3, "SQLITE_RECURSIVE", 33)

_UNIX_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")

ExecutionStatus = Literal["succeeded", "blocked", "error", "timeout"]


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StarterQuery:
    """Parsed metadata and SQL text for a curated starter query."""

    query_id: str
    title: str
    category: str
    concepts: tuple[str, ...]
    description: str
    sql: str


@dataclass(frozen=True)
class QueryValidationResult:
    """Result from Layer 1 comment/string-aware lexical validation."""

    is_valid: bool
    cleaned_sql: str
    error_message: str | None
    statement_type: str | None


@dataclass(frozen=True)
class ResourceLimitStatus:
    """Transparent record of which SQLite resource limits were verified active."""

    applied: dict[str, int]
    unsupported: tuple[str, ...]
    mismatched: dict[str, tuple[int, int]]  # name -> (requested, actual)

    @property
    def all_enforced(self) -> bool:
        return not self.unsupported and not self.mismatched

    @property
    def not_fully_enforced(self) -> tuple[str, ...]:
        items = list(self.unsupported) + [
            f"{name} (requested {req}, active {act})"
            for name, (req, act) in self.mismatched.items()
        ]
        return tuple(items)


@dataclass(frozen=True)
class QueryExecutionResult:
    """Complete outcome returned by execute_readonly_sql()."""

    status: ExecutionStatus
    dataframe: pd.DataFrame
    columns: tuple[str, ...]
    row_count: int
    row_limit: int
    is_truncated: bool
    execution_ms: float
    error_message: str | None
    statement_type: str | None
    resource_limits: ResourceLimitStatus | None


@dataclass(frozen=True)
class SchemaObjectInfo:
    """Trusted metadata for an approved table or view displayed in Schema Explorer."""

    object_name: str
    object_type: Literal["table", "view"]
    row_count: int
    columns: tuple[tuple[str, str, bool], ...]  # (col_name, col_type, is_pk)


# ---------------------------------------------------------------------------
# Layer 1 — Comment/String-Aware SQL Lexer & Pre-Validator
# ---------------------------------------------------------------------------
def _tokenize_sql(sql: str) -> tuple[list[tuple[str, str]], str | None]:
    """Tokenize SQL into (kind, value) pairs while stripping comments cleanly.

    Kinds emitted: 'WORD', 'STRING', 'QUOTED_IDENT', 'SEMICOLON', 'OTHER'.
    Returns (tokens, error_message) where error_message is set on unclosed literals/comments.
    """
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]

        # Skip whitespace
        if ch.isspace():
            i += 1
            continue

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline_pos = sql.find("\n", i + 2)
            i = n if newline_pos == -1 else newline_pos + 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end_pos = sql.find("*/", i + 2)
            if end_pos == -1:
                return [], "Query contains an unclosed block comment (/* ... */)."
            i = end_pos + 2
            continue

        # Single-quoted string literal (handles '' escapes)
        if ch == "'":
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                return [], "Query contains an unclosed single-quoted string literal."
            tokens.append(("STRING", sql[i:j]))
            i = j
            continue

        # Double-quoted identifier (handles "" escapes)
        if ch == '"':
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == '"':
                    if j + 1 < n and sql[j + 1] == '"':
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                return [], "Query contains an unclosed double-quoted identifier."
            tokens.append(("QUOTED_IDENT", sql[i:j]))
            i = j
            continue

        # Backtick-quoted identifier
        if ch == "`":
            j = i + 1
            closed = False
            while j < n:
                if sql[j] == "`":
                    if j + 1 < n and sql[j + 1] == "`":
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                return [], "Query contains an unclosed backtick-quoted identifier."
            tokens.append(("QUOTED_IDENT", sql[i:j]))
            i = j
            continue

        # Bracket-quoted identifier [name]
        if ch == "[":
            end_pos = sql.find("]", i + 1)
            if end_pos == -1:
                return [], "Query contains an unclosed bracket-quoted identifier."
            tokens.append(("QUOTED_IDENT", sql[i : end_pos + 1]))
            i = end_pos + 1
            continue

        # Statement terminator
        if ch == ";":
            tokens.append(("SEMICOLON", ";"))
            i += 1
            continue

        # Identifier / keyword word
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] in ("_", "$")):
                j += 1
            tokens.append(("WORD", sql[i:j].upper()))
            i = j
            continue

        tokens.append(("OTHER", ch))
        i += 1

    return tokens, None


def _strip_single_trailing_semicolon(sql: str) -> str:
    """Remove at most one trailing semicolon outside comments/literals (preserves formatting)."""
    # Find last semicolon not followed by non-comment code by scanning from left cleanly
    last_semi_idx = -1
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                break
            i = end + 2
            continue
        if ch in ("'", '"', "`"):
            q = ch
            j = i + 1
            while j < n:
                if sql[j] == q:
                    if j + 1 < n and sql[j + 1] == q:
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            i = j
            continue
        if ch == "[":
            end = sql.find("]", i + 1)
            i = n if end == -1 else end + 1
            continue
        if ch == ";":
            last_semi_idx = i
        i += 1
    if last_semi_idx == -1:
        return sql.strip()
    return (sql[:last_semi_idx] + sql[last_semi_idx + 1 :]).strip()


def validate_readonly_sql(sql: str) -> QueryValidationResult:
    """Validate that user SQL is a single safe, non-recursive read-only query <= 20,000 UTF-8 bytes."""
    if not isinstance(sql, str) or not sql.strip():
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message="Please enter a read-only SQL query (SELECT, WITH, or VALUES).",
            statement_type=None,
        )

    if "\x00" in sql:
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message="Query rejected: NUL characters are not permitted.",
            statement_type=None,
        )

    utf8_len = len(sql.encode("utf-8"))
    if utf8_len > MAX_SQL_BYTES:
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message=(
                f"Query rejected: statement size ({utf8_len:,} UTF-8 bytes) exceeds the "
                f"maximum limit of {MAX_SQL_BYTES:,} UTF-8 bytes."
            ),
            statement_type=None,
        )

    tokens, lex_err = _tokenize_sql(sql)
    if lex_err is not None:
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message=f"Syntax validation error: {lex_err}",
            statement_type=None,
        )

    if not tokens:
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message="Query contains only whitespace or comments. Enter a SELECT, WITH, or VALUES query.",
            statement_type=None,
        )

    # Reject multiple statements (allow only a single optional trailing semicolon)
    semi_positions = [idx for idx, (kind, _) in enumerate(tokens) if kind == "SEMICOLON"]
    if len(semi_positions) > 1 or (semi_positions and semi_positions[0] != len(tokens) - 1):
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message="Only a single read-only SQL statement is permitted per execution.",
            statement_type=None,
        )

    if semi_positions:
        tokens = tokens[:-1]

    if not tokens:
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message="Please enter a SELECT, WITH, or VALUES query before the semicolon.",
            statement_type=None,
        )

    first_kind, first_val = tokens[0]
    if first_kind != "WORD" or first_val not in _ALLOWED_START_KEYWORDS:
        return QueryValidationResult(
            is_valid=False,
            cleaned_sql="",
            error_message=(
                "Only read-only SELECT, non-recursive WITH (CTE), and VALUES queries are allowed."
            ),
            statement_type=None,
        )

    # Check non-literal keyword tokens for forbidden writes/DDL/admin or recursive CTEs
    for kind, val in tokens:
        if kind != "WORD":
            continue
        if val == "RECURSIVE":
            return QueryValidationResult(
                is_valid=False,
                cleaned_sql="",
                error_message="Recursive CTEs (WITH RECURSIVE) are blocked in this read-only workbench.",
                statement_type=None,
            )
        if val in _FORBIDDEN_KEYWORDS:
            return QueryValidationResult(
                is_valid=False,
                cleaned_sql="",
                error_message=f"Blocked SQL keyword '{val}'. Only read-only queries are permitted.",
                statement_type=None,
            )

    cleaned_sql = _strip_single_trailing_semicolon(sql)
    return QueryValidationResult(
        is_valid=True,
        cleaned_sql=cleaned_sql,
        error_message=None,
        statement_type=first_val,
    )


# ---------------------------------------------------------------------------
# Layer 3 & Layer 4 — Resource Limits & Default-Deny Authorizer
# ---------------------------------------------------------------------------
def apply_sqlite_resource_limits(
    conn: sqlite3.Connection,
    limits: Mapping[str, int] | None = None,
) -> ResourceLimitStatus:
    """Apply SQLite connection-level resource limits and verify every active value via getlimit().

    Any missing API, missing constant, exception, or active value differing from requested
    is transparently recorded rather than claimed as fully enforced.
    """
    requested_limits = dict(SQL_RESOURCE_LIMITS if limits is None else limits)
    applied: dict[str, int] = {}
    unsupported: list[str] = []
    mismatched: dict[str, tuple[int, int]] = {}

    if not hasattr(conn, "setlimit"):
        return ResourceLimitStatus(
            applied={},
            unsupported=tuple(requested_limits.keys()),
            mismatched={},
        )

    has_getlimit = hasattr(conn, "getlimit")
    for name, req_val in requested_limits.items():
        const = getattr(sqlite3, name, None)
        if const is None:
            unsupported.append(name)
            continue
        try:
            conn.setlimit(const, int(req_val))
            if not has_getlimit:
                # Cannot verify enforcement without getlimit()
                unsupported.append(name)
                continue
            active_val = int(conn.getlimit(const))
            if active_val == int(req_val):
                applied[name] = active_val
            else:
                mismatched[name] = (int(req_val), active_val)
        except (AttributeError, ValueError, TypeError, sqlite3.Error):
            unsupported.append(name)

    return ResourceLimitStatus(
        applied=applied,
        unsupported=tuple(unsupported),
        mismatched=mismatched,
    )


def _install_readonly_authorizer(conn: sqlite3.Connection) -> None:
    """Install a default-deny SQLite authorizer allowing reads only on approved app tables/views."""

    def _authorize(
        action: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        _trigger: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK

        if action == sqlite3.SQLITE_READ:
            # SQLite 3.45 passes db_name=None for COUNT(*) on base tables; keep allowlist exact.
            if db_name in ("main", None) and arg1 and arg1.lower() in ALLOWED_READ_OBJECTS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION:
            if arg2 and arg2.lower() in DENIED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        # Explicit default-deny (covers writes, DDL, PRAGMA, ATTACH/DETACH, transactions,
        # savepoints, and SQLITE_RECURSIVE = 33).
        if action == _SQLITE_RECURSIVE_ACTION:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(_authorize)


# ---------------------------------------------------------------------------
# Output Formatting & Error Sanitization
# ---------------------------------------------------------------------------
def _deduplicate_columns(raw_names: list[str]) -> tuple[str, ...]:
    """Ensure unique result column names so DataFrame/Excel exports never crash on self-joins."""
    seen: dict[str, int] = {}
    unique: list[str] = []
    for raw in raw_names:
        base = str(raw).strip() or "col"
        count = seen.get(base, 0) + 1
        seen[base] = count
        if count == 1:
            unique.append(base)
        else:
            candidate = f"{base}_{count}"
            while candidate in seen:
                count += 1
                candidate = f"{base}_{count}"
            seen[candidate] = 1
            unique.append(candidate)
    return tuple(unique)


def _normalize_blob_cells(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Convert raw bytes values into readable BLOB tags so DataFrame and Excel exports stay safe."""
    if not rows:
        return rows
    has_bytes = any(isinstance(val, (bytes, bytearray, memoryview)) for row in rows for val in row)
    if not has_bytes:
        return rows
    cleaned: list[tuple[Any, ...]] = []
    for row in rows:
        cleaned.append(
            tuple(
                f"<BLOB {len(val)} bytes>" if isinstance(val, (bytes, bytearray, memoryview)) else val
                for val in row
            )
        )
    return cleaned


def _strip_sensitive_paths(message: str, db_path: Path | None = None) -> str:
    """Remove absolute filesystem paths and raw database path references from error messages."""
    text = str(message)
    if db_path is not None:
        resolved = Path(db_path).resolve()
        text = text.replace(str(resolved), "<database>")
        text = text.replace(str(resolved.parent), "<path>")
        text = text.replace(resolved.name, "<database>")
    text = _WIN_PATH_RE.sub("<path>", text)
    text = _UNIX_PATH_RE.sub("<path>", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _sanitize_execution_error(
    exc: BaseException,
    db_path: Path,
    timed_out: bool = False,
    timeout_seconds: float = SQL_TIMEOUT_SECONDS,
) -> tuple[ExecutionStatus, str]:
    """Map database, memory, and timeout exceptions to clean user-friendly messages."""
    if timed_out:
        return (
            "timeout",
            f"Query exceeded the {timeout_seconds:.1f}-second execution timeout and was cancelled safely. "
            "Add WHERE filters, aggregate with GROUP BY, or reduce joins.",
        )

    if isinstance(exc, MemoryError):
        return (
            "error",
            "Query exceeded the allowed SQLite complexity/bytecode or memory limit and was stopped safely. "
            "Simplify expressions, reduce joins, or lower the row limit.",
        )

    if isinstance(exc, FileNotFoundError):
        return (
            "error",
            "The active analytics database is currently unavailable. Please provision a dataset first.",
        )

    raw_lower = str(exc).lower()
    if "string or blob too big" in raw_lower:
        return (
            "error",
            "Query exceeded the maximum single-value size limit (1 MiB / 1,048,576 bytes).",
        )
    if "query string is too large" in raw_lower:
        return (
            "error",
            f"Query exceeded the maximum SQL statement length ({MAX_SQL_BYTES:,} UTF-8 bytes).",
        )
    if "too many columns" in raw_lower:
        return (
            "error",
            "Query exceeded the maximum result-column limit (100 columns).",
        )
    if "too many attached databases" in raw_lower:
        return (
            "blocked",
            "Attaching external or additional databases is disabled (limit: 0).",
        )
    if "parser stack overflow" in raw_lower:
        return (
            "error",
            "Query exceeded the maximum expression nesting depth (64 levels).",
        )
    if "too many terms in compound select" in raw_lower:
        return (
            "error",
            "Query exceeded the maximum number of compound SELECT terms (10).",
        )
    if "like or glob pattern too complex" in raw_lower:
        return (
            "error",
            "Query exceeded the maximum LIKE/GLOB pattern length (1,000 bytes).",
        )
    if "not authorized" in raw_lower or "prohibited" in raw_lower:
        return (
            "blocked",
            "Query blocked by the read-only SQLite security policy. Only approved tables, views, "
            "and safe non-recursive read operations are permitted.",
        )
    if "interrupted" in raw_lower:
        return (
            "timeout",
            f"Query was interrupted after exceeding the {timeout_seconds:.1f}-second execution limit.",
        )

    sanitized = _strip_sensitive_paths(str(exc), db_path=db_path)
    if not sanitized:
        sanitized = "Query failed to execute."
    return ("error", f"SQL error: {sanitized}")


# ---------------------------------------------------------------------------
# Safe Query Executor
# ---------------------------------------------------------------------------
def execute_readonly_sql(
    sql: str,
    db_path: Path = DB_PATH,
    row_limit: int = DEFAULT_SQL_ROW_LIMIT,
    timeout_seconds: float = SQL_TIMEOUT_SECONDS,
    _limits_override: Mapping[str, int] | None = None,
) -> QueryExecutionResult:
    """Execute a single read-only SQL query through all 6 defense-in-depth layers."""
    effective_limit = max(1, min(int(row_limit), MAX_SQL_ROW_LIMIT))
    effective_timeout = max(0.01, float(timeout_seconds))

    validation = validate_readonly_sql(sql)
    if not validation.is_valid:
        return QueryExecutionResult(
            status="blocked",
            dataframe=pd.DataFrame(),
            columns=(),
            row_count=0,
            row_limit=effective_limit,
            is_truncated=False,
            execution_ms=0.0,
            error_message=validation.error_message,
            statement_type=None,
            resource_limits=None,
        )

    t0 = time.perf_counter()
    timed_out = False
    limit_status: ResourceLimitStatus | None = None

    try:
        with managed_connection(db_path=db_path, readonly=True) as conn:
            try:
                limit_status = apply_sqlite_resource_limits(conn, limits=_limits_override)
                _install_readonly_authorizer(conn)

                deadline = time.monotonic() + effective_timeout

                def _progress_check() -> int:
                    nonlocal timed_out
                    if time.monotonic() > deadline:
                        timed_out = True
                        return 1
                    return 0

                conn.set_progress_handler(_progress_check, PROGRESS_HANDLER_INTERVAL)

                # Guard BOTH execution and result fetching against SQLite MemoryError / VM limits
                cursor = conn.execute(validation.cleaned_sql)
                fetched_rows = cursor.fetchmany(effective_limit + 1)
                description = cursor.description
            finally:
                # Always clear handlers cleanly before closing connection
                try:
                    conn.set_progress_handler(None, 0)
                except Exception:
                    pass
                try:
                    conn.set_authorizer(None)
                except Exception:
                    pass

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        is_truncated = len(fetched_rows) > effective_limit
        rows = fetched_rows[:effective_limit]
        raw_col_names = [desc[0] for desc in description] if description else []
        unique_cols = _deduplicate_columns(raw_col_names)

        normalized_rows = _normalize_blob_cells([tuple(r) for r in rows])
        df = pd.DataFrame(normalized_rows, columns=unique_cols)

        return QueryExecutionResult(
            status="succeeded",
            dataframe=df,
            columns=unique_cols,
            row_count=len(df),
            row_limit=effective_limit,
            is_truncated=is_truncated,
            execution_ms=elapsed_ms,
            error_message=None,
            statement_type=validation.statement_type,
            resource_limits=limit_status,
        )
    except (MemoryError, sqlite3.Error, FileNotFoundError, Exception) as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status, friendly_msg = _sanitize_execution_error(
            exc=exc,
            db_path=db_path,
            timed_out=timed_out,
            timeout_seconds=effective_timeout,
        )
        return QueryExecutionResult(
            status=status,
            dataframe=pd.DataFrame(),
            columns=(),
            row_count=0,
            row_limit=effective_limit,
            is_truncated=False,
            execution_ms=elapsed_ms,
            error_message=friendly_msg,
            statement_type=validation.statement_type,
            resource_limits=limit_status,
        )


def build_sql_metadata_snippet(sql: str, max_chars: int = MAX_EXCEL_METADATA_SQL_CHARS) -> str:
    """Format a compact, safe SQL snippet for Excel 'Methodology & Notes' metadata."""
    compact = sql.strip()
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars] + f"\n... [truncated for Excel notes; original {len(compact):,} chars]"


# ---------------------------------------------------------------------------
# Starter Query Parser & Trusted Schema Explorer Metadata
# ---------------------------------------------------------------------------
def parse_starter_queries(sql_path: Path = ANALYTICAL_QUERIES_PATH) -> list[StarterQuery]:
    """Parse curated '-- @id:' query blocks from sql/analytical_queries.sql."""
    path = Path(sql_path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?=^-- @id:\s*)", text, flags=re.MULTILINE)
    queries: list[StarterQuery] = []

    for raw_block in blocks:
        block = raw_block.strip()
        if not block.startswith("-- @id:"):
            continue
        meta: dict[str, str] = {}
        sql_lines: list[str] = []
        for line in block.splitlines():
            match = re.match(r"^--\s*@([a-z_]+):\s*(.*)$", line)
            if match:
                meta[match.group(1).strip()] = match.group(2).strip()
            else:
                sql_lines.append(line)
        sql_body = "\n".join(sql_lines).strip()
        if not sql_body:
            continue
        concepts = tuple(c.strip() for c in meta.get("concepts", "").split(",") if c.strip())
        queries.append(
            StarterQuery(
                query_id=meta.get("id", f"query_{len(queries) + 1}"),
                title=meta.get("title", meta.get("id", "Starter Query")),
                category=meta.get("category", "General"),
                concepts=concepts,
                description=meta.get("description", ""),
                sql=sql_body,
            )
        )
    return queries


def get_schema_catalog(db_path: Path = DB_PATH) -> list[SchemaObjectInfo]:
    """Return trusted column and row-count metadata strictly for the 6 tables and 4 views.

    Runs internally via read-only connection so user SQL never needs sqlite_master or PRAGMA access.
    """
    resolved = Path(db_path)
    if not resolved.exists():
        return []

    catalog: list[SchemaObjectInfo] = []
    targets: list[tuple[str, Literal["table", "view"]]] = [
        *((t, "table") for t in APPROVED_TABLES),
        *((v, "view") for v in APPROVED_VIEWS),
    ]
    with managed_connection(db_path=resolved, readonly=True) as conn:
        for obj_name, obj_type in targets:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = ? AND name = ? LIMIT 1",
                (obj_type, obj_name),
            ).fetchone()
            if exists is None:
                continue
            col_rows = conn.execute(f'PRAGMA table_info("{obj_name}")').fetchall()
            cols = tuple(
                (str(r["name"]), str(r["type"] or "TEXT"), bool(int(r["pk"] or 0)))
                for r in col_rows
            )
            row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{obj_name}"').fetchone()[0])
            catalog.append(
                SchemaObjectInfo(
                    object_name=obj_name,
                    object_type=obj_type,
                    row_count=row_count,
                    columns=cols,
                )
            )
    return catalog
