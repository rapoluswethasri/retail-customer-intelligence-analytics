"""Comprehensive security, resource-limit, starter-SQL, and export tests for M7 SQL Workbench."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from openpyxl import load_workbook

from config import ANALYTICAL_QUERIES_PATH, DB_PATH, MAX_EXCEL_EXPORT_ROWS
from src.data.cleaner import clean_retail_dataframe
from src.db import connection, repository
from src.db.sql_runner import (
    ALLOWED_READ_OBJECTS,
    MAX_SQL_BYTES,
    SQL_RESOURCE_LIMITS,
    _install_readonly_authorizer,
    _strip_sensitive_paths,
    apply_sqlite_resource_limits,
    build_sql_metadata_snippet,
    execute_readonly_sql,
    get_schema_catalog,
    parse_starter_queries,
    validate_readonly_sql,
)
from src.utils.exports import build_excel_workbook, dataframe_to_csv_bytes

_EXPECTED_COHORT_SQL_BYTES = 1575
_EXPECTED_COHORT_SQL_SHA256 = "455da3f0a3a18984d020a7d086dd394e335d1ca2052487dc3a870cedad18543d"


@pytest.fixture()
def temp_sql_db(tmp_path: Path, sample_raw_retail_df: pd.DataFrame) -> Path:
    db_path = tmp_path / "workbench_test.db"
    cleaned = clean_retail_dataframe(sample_raw_retail_df)
    repository.ingest_cleaned_dataset(
        cleaned=cleaned,
        source_filename="sample.csv",
        file_sha256="a" * 64,
        db_path=db_path,
    )
    return db_path


# ---------------------------------------------------------------------------
# Layer 1 — Lexical Validator & Statement Policy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   \n\t  ",
        "-- only a comment\n/* block comment */",
        "INSERT INTO products VALUES ('X', 'Y', 0, '2011-01-01')",
        "UPDATE transactions SET quantity = 1",
        "DELETE FROM transactions",
        "REPLACE INTO products VALUES ('X', 'Y', 0, '2011-01-01')",
        "DROP TABLE transactions",
        "ALTER TABLE products ADD COLUMN extra TEXT",
        "CREATE TABLE evil (id INT)",
        "CREATE VIEW v_evil AS SELECT 1",
        "ATTACH DATABASE ':memory:' AS ext",
        "DETACH DATABASE ext",
        "PRAGMA table_info(transactions)",
        "PRAGMA journal_mode = OFF",
        "VACUUM",
        "REINDEX",
        "ANALYZE",
        "BEGIN IMMEDIATE",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT sp1",
        "SELECT 1; DROP TABLE transactions;",
        "SELECT 1; SELECT 2",
        "SELECT 1;;",
        "/* stealth */ DELETE FROM transactions",
        "-- stealth\ndRoP TABLE transactions",
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n < 5) SELECT * FROM r",
        "SELECT * FROM (WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT * FROM r)",
        "SELECT load_extension('evil.so')",
        "SELECT 1\x00SELECT 2",
        "SELECT 'unclosed",
        "SELECT 1 /* unclosed",
        "SELECT 1 AS replace",
        "SELECT 1; REPLACE INTO products VALUES ('X', 'Y', 0, '2011-01-01')",
    ],
)
def test_validate_blocks_unsafe_statements_and_recursive_ctes(bad_sql: str) -> None:
    res = validate_readonly_sql(bad_sql)
    assert res.is_valid is False
    assert res.error_message


def test_validate_allows_select_cte_values_and_ignores_keywords_in_literals() -> None:
    allowed_cases = [
        ("SELECT 1 AS a", "SELECT"),
        ("SELECT 1 AS a; -- trailing comment", "SELECT"),
        ("SELECT * FROM products WHERE description LIKE '%DROP TABLE%'", "SELECT"),
        ("SELECT 'a;b' AS semicolon_literal, 'WITH RECURSIVE' AS text_val", "SELECT"),
        ("SELECT REPLACE(description, 'A', 'B') FROM products", "SELECT"),
        ("SELECT REPLACE (description, 'A', 'B') FROM products", "SELECT"),
        ("WITH c AS (SELECT 1 AS n) SELECT * FROM c", "WITH"),
        ("WITH c1 AS (SELECT 1 AS x), c2 AS (SELECT x + 1 AS y FROM c1) SELECT * FROM c2;", "WITH"),
        ("VALUES (1, 'a'), (2, 'b')", "VALUES"),
    ]
    for sql, expected_type in allowed_cases:
        res = validate_readonly_sql(sql)
        assert res.is_valid is True, f"Unexpectedly rejected: {sql} -> {res.error_message}"
        assert res.statement_type == expected_type


def test_validate_enforces_20000_utf8_byte_sql_limit_including_multibyte() -> None:
    # 12,000 '£' chars = 12,000 Python chars (< 20,000), but 24,000 UTF-8 bytes (> 20,000)
    multibyte_sql = "SELECT '" + ("£" * 12_000) + "'"
    assert len(multibyte_sql) < MAX_SQL_BYTES
    assert len(multibyte_sql.encode("utf-8")) > MAX_SQL_BYTES
    res = validate_readonly_sql(multibyte_sql)
    assert res.is_valid is False
    assert "UTF-8 bytes" in (res.error_message or "")


# ---------------------------------------------------------------------------
# Layer 4 — Independent SQLite Authorizer Allowlist (bypasses validator!)
# ---------------------------------------------------------------------------
def test_authorizer_independently_enforces_allowlist_and_blocks_all_abuse(temp_sql_db: Path) -> None:
    with connection.managed_connection(temp_sql_db, readonly=True) as conn:
        _install_readonly_authorizer(conn)

        # All 6 approved tables & 4 approved views allow COUNT(*) and reads
        for obj in sorted(ALLOWED_READ_OBJECTS):
            cnt = conn.execute(f"SELECT COUNT(*) FROM {obj}").fetchone()[0]
            assert cnt >= 0

        # Non-recursive WITH CTE, VALUES, and approved analytical functions work cleanly
        assert conn.execute("WITH c AS (SELECT 1 AS v) SELECT v FROM c").fetchall()[0][0] == 1
        assert conn.execute("VALUES (10, 'ok')").fetchall()[0][0] == 10
        assert conn.execute("SELECT REPLACE('abc', 'b', 'x')").fetchone()[0] == "axc"
        assert conn.execute("SELECT 'abc' LIKE 'a%'").fetchone()[0] == 1
        assert conn.execute("SELECT 'abc' GLOB 'a*'").fetchone()[0] == 1
        assert conn.execute("SELECT strftime('%Y', '2011-01-05')").fetchone()[0] == "2011"
        assert conn.execute("SELECT LOWER('ABC'), UPPER('abc')").fetchone()[:] == ("abc", "ABC")
        assert conn.execute(
            "SELECT stock_code, DENSE_RANK() OVER (ORDER BY stock_code), LEAD(stock_code) OVER (ORDER BY stock_code) FROM products LIMIT 1"
        ).fetchone() is not None

        # Bypass validator completely and prove authorizer still blocks every unsafe action & unapproved function
        blocked_direct = [
            "SELECT * FROM sqlite_master",
            "SELECT * FROM sqlite_schema",
            "SELECT * FROM sqlite_temp_master",
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n < 3) SELECT * FROM r",
            "PRAGMA table_info(transactions)",
            "ATTACH DATABASE ':memory:' AS extra",
            "DETACH DATABASE main",
            "INSERT INTO products VALUES ('X', 'Y', 0, '2011-01-01')",
            "UPDATE products SET description = 'HACK'",
            "DELETE FROM transactions",
            "DROP TABLE transactions",
            "ALTER TABLE products ADD COLUMN evil TEXT",
            "CREATE TABLE temp_evil (id INT)",
            "BEGIN IMMEDIATE",
            "SAVEPOINT sp1",
            "SELECT load_extension('x')",
            "SELECT readfile('/etc/passwd')",
            "SELECT writefile('/tmp/x', 'bad')",
            "SELECT sqlite_version()",
            "SELECT sqlite_source_id()",
            "SELECT zeroblob(100)",
            "SELECT randomblob(100)",
            "SELECT printf('%s', 'hi')",
            "SELECT format('%s', 'hi')",
            "SELECT hex('abc')",
            "SELECT char(65)",
            "SELECT group_concat(stock_code) FROM products",
        ]
        for sql in blocked_direct:
            with pytest.raises(sqlite3.Error):
                conn.execute(sql).fetchall()

        # Verify write-path DB row counts are completely intact
        conn.set_authorizer(None)
        tx_count = int(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])
        assert tx_count > 0


# ---------------------------------------------------------------------------
# Layer 3 — Resource Limits, Verification & Graceful Degradation
# ---------------------------------------------------------------------------
def test_resource_limits_applied_and_verified_via_getlimit(temp_sql_db: Path) -> None:
    with connection.managed_connection(temp_sql_db, readonly=True) as conn:
        status = apply_sqlite_resource_limits(conn)
        assert status.all_enforced is True
        assert status.unsupported == ()
        assert status.mismatched == {}
        for name, expected_val in SQL_RESOURCE_LIMITS.items():
            assert status.applied[name] == expected_val
            assert conn.getlimit(getattr(sqlite3, name)) == expected_val


def test_resource_limits_detect_unsupported_and_mismatched_values() -> None:
    class _NoSetLimitConn:
        pass

    no_api = apply_sqlite_resource_limits(_NoSetLimitConn())  # type: ignore[arg-type]
    assert no_api.all_enforced is False
    assert no_api.applied == {}
    assert set(no_api.unsupported) == set(SQL_RESOURCE_LIMITS.keys())

    class _MismatchConn:
        def setlimit(self, _const: int, _val: int) -> None:
            return None

        def getlimit(self, _const: int) -> int:
            return 999_999

    mis = apply_sqlite_resource_limits(
        _MismatchConn(),  # type: ignore[arg-type]
        limits={"SQLITE_LIMIT_COLUMN": 100, "SQLITE_LIMIT_NONEXISTENT": 5},
    )
    assert mis.all_enforced is False
    assert "SQLITE_LIMIT_COLUMN" not in mis.applied
    assert mis.mismatched["SQLITE_LIMIT_COLUMN"] == (100, 999_999)
    assert "SQLITE_LIMIT_NONEXISTENT" in mis.unsupported


def test_resource_limits_block_oversized_values_columns_attach_and_complexity(temp_sql_db: Path) -> None:
    # Under Layer 4 explicit allowlist, zeroblob/hex/printf are blocked before execution
    for fn_sql in (
        "SELECT zeroblob(2097152)",
        "SELECT hex(zeroblob(600000))",
        "SELECT printf('%*s', 1500000, '') AS val",
    ):
        fn_res = execute_readonly_sql(fn_sql, db_path=temp_sql_db)
        assert fn_res.status == "blocked"
        assert "security policy" in (fn_res.error_message or "").lower()

    # Independently verify Layer 3 SQLITE_LIMIT_LENGTH = 1 MiB (without authorizer)
    with connection.managed_connection(temp_sql_db, readonly=True) as conn:
        apply_sqlite_resource_limits(conn)
        with pytest.raises(sqlite3.DataError, match="string or blob too big"):
            conn.execute("SELECT zeroblob(2097152)").fetchall()
        with pytest.raises(sqlite3.DataError, match="string or blob too big"):
            conn.execute("SELECT hex(zeroblob(600000))").fetchall()
        assert conn.execute("SELECT printf('%*s', 1500000, '')").fetchone()[0] is None

    # Excessive columns (SQLITE_LIMIT_COLUMN = 100)
    res_cols = execute_readonly_sql(
        "SELECT " + ", ".join(str(i) for i in range(101)),
        db_path=temp_sql_db,
    )
    assert res_cols.status == "error"
    assert "100 columns" in (res_cols.error_message or "")

    # Expression nesting depth (SQLITE_LIMIT_EXPR_DEPTH = 64)
    res_depth = execute_readonly_sql(
        "SELECT " + ("ABS(" * 70) + "1" + (")" * 70),
        db_path=temp_sql_db,
    )
    assert res_depth.status == "error"
    assert "depth" in (res_depth.error_message or "").lower()

    # Compound SELECT terms (SQLITE_LIMIT_COMPOUND_SELECT = 10)
    res_comp = execute_readonly_sql(
        " UNION ALL ".join(["SELECT 1"] * 12),
        db_path=temp_sql_db,
    )
    assert res_comp.status == "error"
    assert "compound" in (res_comp.error_message or "").lower()

    # Tightened LIKE pattern length (SQLITE_LIMIT_LIKE_PATTERN_LENGTH = 200)
    res_like = execute_readonly_sql(
        "SELECT 'a' LIKE '" + ("%" * 250) + "'",
        db_path=temp_sql_db,
    )
    assert res_like.status == "error"
    assert "200 bytes" in (res_like.error_message or "").lower()

    # VDBE bytecode op limit (SQLITE_LIMIT_VDBE_OP raises MemoryError in SQLite 3.45!)
    res_vdbe = execute_readonly_sql(
        "SELECT " + ", ".join(f"ABS({i}) + {i}" for i in range(40)),
        db_path=temp_sql_db,
        _limits_override={**SQL_RESOURCE_LIMITS, "SQLITE_LIMIT_VDBE_OP": 50},
    )
    assert res_vdbe.status == "error"
    assert "complexity" in (res_vdbe.error_message or "").lower()

    # Independent SQLITE_LIMIT_ATTACHED = 0 test (without authorizer)
    with connection.managed_connection(temp_sql_db, readonly=True) as conn:
        apply_sqlite_resource_limits(conn)
        with pytest.raises(sqlite3.OperationalError, match="attached databases"):
            conn.execute("ATTACH DATABASE ':memory:' AS extra")

    # Independent SQLITE_LIMIT_SQL_LENGTH = 20,000 bytes test (without validator)
    with connection.managed_connection(temp_sql_db, readonly=True) as conn:
        apply_sqlite_resource_limits(conn)
        oversized_sql = "SELECT " + " + ".join(["1"] * 5_500)
        with pytest.raises(sqlite3.DataError, match="too large"):
            conn.execute(oversized_sql)


def test_incremental_fetch_enforces_aggregate_byte_limit_and_frees_early(temp_sql_db: Path) -> None:
    from contextlib import contextmanager
    from config import MAX_SQL_FETCH_BATCH_SIZE, SQL_FETCH_BATCH_SIZE
    from src.db.sql_runner import _AggregateMemoryLimitExceeded, _fetch_rows_bounded

    assert SQL_FETCH_BATCH_SIZE == 1
    assert 1 <= MAX_SQL_FETCH_BATCH_SIZE <= 10

    total_rows = [("x" * 200,) for _ in range(50)]

    class _SpyCursor:
        description = [("payload",)]

        def __init__(self, log: list[tuple[str, int]], closed: dict[str, bool]) -> None:
            self._pos = 0
            self._log = log
            self._closed = closed

        def fetchone(self) -> tuple[str] | None:
            self._log.append(("fetchone", 1))
            if self._pos >= len(total_rows):
                return None
            row = total_rows[self._pos]
            self._pos += 1
            return row

        def fetchmany(self, size: int) -> list[tuple[str]]:
            self._log.append(("fetchmany", size))
            chunk = total_rows[self._pos : self._pos + size]
            self._pos += len(chunk)
            return chunk

        def close(self) -> None:
            self._closed["closed"] = True

    def _make_spy_managed(log: list[tuple[str, int]], closed: dict[str, bool]):
        class _SpyConn:
            def __init__(self) -> None:
                self._limits: dict[int, int] = {}

            def setlimit(self, const: int, val: int) -> None:
                self._limits[const] = val

            def getlimit(self, const: int) -> int:
                return self._limits[const]

            def set_authorizer(self, _cb: object) -> None:
                pass

            def set_progress_handler(self, _cb: object, _n: int) -> None:
                pass

            def execute(self, _sql: str) -> _SpyCursor:
                return _SpyCursor(log, closed)

            def close(self) -> None:
                pass

        @contextmanager
        def _ctx(**_kwargs: object):
            yield _SpyConn()

        return _ctx

    # 1. Default streaming uses single-row fetchone() and stops at row 5 (5 * 216 = 1,080 > 1,000)
    default_log: list[tuple[str, int]] = []
    default_closed = {"closed": False}
    with patch("src.db.sql_runner.managed_connection", _make_spy_managed(default_log, default_closed)):
        res_default = execute_readonly_sql(
            "SELECT 'x' AS payload",
            db_path=temp_sql_db,
            row_limit=50,
            max_result_bytes=1_000,
        )
    assert res_default.status == "error"
    assert "estimated result-set size limit" in (res_default.error_message or "").lower()
    assert res_default.dataframe.empty
    assert default_closed["closed"] is True
    assert default_log == [("fetchone", 1)] * 5

    # 2. Oversized caller batch_size=5000 CANNOT bypass clamping (hard-capped at MAX_SQL_FETCH_BATCH_SIZE=10)
    big_log: list[tuple[str, int]] = []
    big_closed = {"closed": False}
    with patch("src.db.sql_runner.managed_connection", _make_spy_managed(big_log, big_closed)):
        res_big = execute_readonly_sql(
            "SELECT 'x' AS payload",
            db_path=temp_sql_db,
            row_limit=50,
            max_result_bytes=1_000,
            fetch_batch_size=5_000,
        )
    assert res_big.status == "error"
    assert "estimated result-set size limit" in (res_big.error_message or "").lower()
    assert big_closed["closed"] is True
    assert all(kind == "fetchmany" and size <= MAX_SQL_FETCH_BATCH_SIZE for kind, size in big_log)
    assert big_log == [("fetchmany", MAX_SQL_FETCH_BATCH_SIZE)]

    # 3. Direct call to _fetch_rows_bounded() with batch_size=999 also enforces <= 10 clamp
    direct_log: list[tuple[str, int]] = []
    direct_closed = {"closed": False}
    with pytest.raises(_AggregateMemoryLimitExceeded):
        _fetch_rows_bounded(
            cursor=_SpyCursor(direct_log, direct_closed),
            row_limit=50,
            max_result_bytes=1_000,
            batch_size=999,
        )
    assert direct_log == [("fetchmany", MAX_SQL_FETCH_BATCH_SIZE)]

    # 4. Real SQLite query: raw BLOB literal bytes count against max_result_bytes before normalization
    res_blob_cap = execute_readonly_sql(
        "SELECT X'" + ("AB" * 200) + "' AS raw_bytes FROM transactions",
        db_path=temp_sql_db,
        row_limit=10,
        max_result_bytes=500,  # 2 rows * (200 + 16) = 432 <= 500; 3 rows = 648 > 500
    )
    assert res_blob_cap.status == "error"
    assert "estimated result-set size limit" in (res_blob_cap.error_message or "").lower()

    # 5. Real REPLACE(...) string function executes cleanly end-to-end
    res_rep = execute_readonly_sql(
        "SELECT stock_code, REPLACE(description, ' ', '_') AS desc_slug FROM products LIMIT 2",
        db_path=temp_sql_db,
    )
    assert res_rep.status == "succeeded"
    assert res_rep.row_count == 2


def test_memory_error_during_fetchmany_is_caught_safely(temp_sql_db: Path) -> None:
    class _FakeCursor:
        description = [("x",)]

        def fetchone(self) -> tuple[int]:
            raise MemoryError("Simulated fetch OOM")

        def fetchmany(self, _n: int) -> list[tuple[int]]:
            raise MemoryError("Simulated fetch OOM")

        def close(self) -> None:
            pass

    class _FakeConn:
        def setlimit(self, const: int, val: int) -> None:
            self._limits = getattr(self, "_limits", {})
            self._limits[const] = val

        def getlimit(self, const: int) -> int:
            return getattr(self, "_limits", {})[const]

        def set_authorizer(self, _cb: object) -> None:
            pass

        def set_progress_handler(self, _cb: object, _n: int) -> None:
            pass

        def execute(self, _sql: str) -> _FakeCursor:
            return _FakeCursor()

        def close(self) -> None:
            pass

    from contextlib import contextmanager

    @contextmanager
    def _fake_managed(**_kwargs: object):
        yield _FakeConn()

    with patch("src.db.sql_runner.managed_connection", _fake_managed):
        res = execute_readonly_sql("SELECT 1 AS x", db_path=temp_sql_db)

    assert res.status == "error"
    assert "complexity" in (res.error_message or "").lower() or "memory" in (res.error_message or "").lower()


# ---------------------------------------------------------------------------
# Execution Semantics, Deduplication, Timeout, Error Sanitization & Exports
# ---------------------------------------------------------------------------
def test_execution_row_limit_empty_results_dedup_and_exports(temp_sql_db: Path) -> None:
    # Truncation detection
    res_trunc = execute_readonly_sql(
        "SELECT transaction_id, invoice_no FROM transactions ORDER BY transaction_id",
        db_path=temp_sql_db,
        row_limit=2,
    )
    assert res_trunc.status == "succeeded"
    assert res_trunc.row_count == 2
    assert res_trunc.is_truncated is True

    # 0-row valid query keeps column headers
    res_empty = execute_readonly_sql(
        "SELECT stock_code, description FROM products WHERE stock_code = '__DOES_NOT_EXIST__'",
        db_path=temp_sql_db,
    )
    assert res_empty.status == "succeeded"
    assert res_empty.row_count == 0
    assert res_empty.is_truncated is False
    assert res_empty.columns == ("stock_code", "description")

    # Duplicate column names deduplicated & safe for CSV + Excel exports
    res_dup = execute_readonly_sql(
        "SELECT p1.stock_code, p2.stock_code, '=SUM(1,2)' AS formula_str, -42.5 AS neg_num "
        "FROM products p1 JOIN products p2 ON p1.stock_code = p2.stock_code LIMIT 2",
        db_path=temp_sql_db,
    )
    assert res_dup.status == "succeeded"
    assert res_dup.columns == ("stock_code", "stock_code_2", "formula_str", "neg_num")

    csv_text = dataframe_to_csv_bytes(res_dup.dataframe).decode("utf-8-sig")
    assert "'=SUM(1,2)" in csv_text
    assert "-42.5" in csv_text
    assert "'-42.5" not in csv_text

    # Excel workbook with 'Methodology & Notes' metadata & formula-safe SQL note
    meta = {
        "SQL Query": build_sql_metadata_snippet("=SELECT 1"),
        "Returned Rows": res_dup.row_count,
    }
    xlsx_bytes = build_excel_workbook(
        sheets={"SQL Results": res_dup.dataframe},
        metadata=meta,
        max_data_rows=MAX_EXCEL_EXPORT_ROWS,
    )
    import io

    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert "SQL Results" in wb.sheetnames
    assert "Methodology & Notes" in wb.sheetnames
    assert wb["Methodology & Notes"]["B2"].value == "'=SELECT 1"

    # BLOB output safely normalized inline using pure SQL hex BLOB literal (no zeroblob needed)
    res_blob_small = execute_readonly_sql("SELECT X'0102030405060708' AS raw_bytes", db_path=temp_sql_db)
    assert res_blob_small.status == "succeeded"
    assert res_blob_small.dataframe.loc[0, "raw_bytes"] == "<BLOB 8 bytes>"


def test_execution_timeout_and_path_sanitization(
    temp_sql_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deterministic timeout test: force real SQLite progress handler to invoke on instruction 1
    # and advance monotonic() past deadline on the very first callback (independent of CPU speed).
    ticks = iter([100.0, 101.0, 102.0])
    monkeypatch.setattr("src.db.sql_runner.PROGRESS_HANDLER_INTERVAL", 1)
    monkeypatch.setattr(
        "src.db.sql_runner.time.monotonic",
        lambda: next(ticks, 102.0),
    )

    res_to = execute_readonly_sql(
        "SELECT COUNT(*) FROM transactions",
        db_path=temp_sql_db,
        timeout_seconds=0.5,
    )
    assert res_to.status == "timeout"
    assert "0.5-second" in (res_to.error_message or "")
    assert "timeout" in (res_to.error_message or "").lower()
    assert res_to.row_count == 0
    assert res_to.dataframe.empty

    # Verify DB and runner recover cleanly after timeout (no leaked handler or lock)
    monkeypatch.undo()
    res_after = execute_readonly_sql("SELECT COUNT(*) AS n FROM transactions", db_path=temp_sql_db)
    assert res_after.status == "succeeded"
    assert int(res_after.dataframe.loc[0, "n"]) > 0

    # Path sanitization removes filesystem paths and DB names
    leaked = f"sqlite3 error opening {temp_sql_db.resolve()} or /home/secret/file.db"
    cleaned = _strip_sensitive_paths(leaked, db_path=temp_sql_db)
    assert str(temp_sql_db.resolve()) not in cleaned
    assert temp_sql_db.name not in cleaned
    assert "/home/secret/file.db" not in cleaned


def test_schema_catalog_lists_only_approved_objects(temp_sql_db: Path) -> None:
    catalog = get_schema_catalog(temp_sql_db)
    names = {obj.object_name for obj in catalog}
    assert names == ALLOWED_READ_OBJECTS
    assert all(obj.row_count >= 0 and len(obj.columns) > 0 for obj in catalog)


# ---------------------------------------------------------------------------
# Starter Library, Monthly SQL Completeness & Byte-for-Byte Cohort Guard
# ---------------------------------------------------------------------------
def test_cohort_sql_block_is_byte_for_byte_unchanged() -> None:
    raw = ANALYTICAL_QUERIES_PATH.read_text(encoding="utf-8")
    marker = "-- @id: sql_cohort_retention"
    assert marker in raw
    block = raw.split(marker, 1)[1]
    cohort_block = marker + block.split("\n-- @id:", 1)[0]
    encoded = cohort_block.encode("utf-8")
    assert len(encoded) == _EXPECTED_COHORT_SQL_BYTES
    assert hashlib.sha256(encoded).hexdigest() == _EXPECTED_COHORT_SQL_SHA256


def test_monthly_revenue_sql_masks_incomplete_and_non_consecutive_months(tmp_path: Path) -> None:
    db_path = tmp_path / "monthly_rules.db"
    connection.initialize_database(db_path)
    # 5 synthetic months:
    # 2011-01 complete, 2011-02 complete, 2011-03 complete (valid MoM & 3m rolling),
    # 2011-04 partial (MoM NULL, rolling NULL),
    # 2011-05 complete (prev partial -> MoM NULL, prev partial -> rolling NULL),
    # 2011-06 complete (prev complete, prev2 partial -> MoM valid, rolling NULL),
    # 2011-08 complete after gap (prev non-consecutive -> MoM NULL, rolling NULL)
    with connection.managed_connection(db_path, readonly=False) as conn:
        conn.execute(
            "INSERT INTO ingestion_batches VALUES (1,'t.csv','h1','2026-01-01',7,7,0,0,0,'2011-01-05','2011-08-10',NULL,1)"
        )
        conn.execute("INSERT INTO products VALUES ('P1','Item',0,'2011-01-05')")
        conn.execute("INSERT INTO customers VALUES ('C1','UK','2011-01-05','2011-08-10','2011-01')")
        rows = [
            (1, 1, "I1", "P1", "C1", "UK", "2011-01-05 10:00:00", "2011-01", 2, 10, 1, 100.0, 100.0, 0, 0, 0),
            (2, 1, "I2", "P1", "C1", "UK", "2011-02-05 10:00:00", "2011-02", 5, 10, 1, 200.0, 200.0, 0, 0, 0),
            (3, 1, "I3", "P1", "C1", "UK", "2011-03-05 10:00:00", "2011-03", 5, 10, 1, 300.0, 300.0, 0, 0, 0),
            (4, 1, "I4", "P1", "C1", "UK", "2011-04-05 10:00:00", "2011-04", 1, 10, 1, 50.0, 50.0, 0, 0, 1),
            (5, 1, "I5", "P1", "C1", "UK", "2011-05-05 10:00:00", "2011-05", 3, 10, 1, 100.0, 100.0, 0, 0, 0),
            (6, 1, "I6", "P1", "C1", "UK", "2011-06-05 10:00:00", "2011-06", 6, 10, 1, 150.0, 150.0, 0, 0, 0),
            (7, 1, "I7", "P1", "C1", "UK", "2011-08-05 10:00:00", "2011-08", 4, 10, 1, 250.0, 250.0, 0, 0, 0),
        ]
        conn.executemany(
            "INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )

    monthly_q = next(q for q in parse_starter_queries() if q.query_id == "monthly_revenue_trend")
    res = execute_readonly_sql(monthly_q.sql, db_path=db_path)
    assert res.status == "succeeded"
    df = res.dataframe.set_index("invoice_month")

    assert pd.isna(df.loc["2011-01", "mom_growth_pct"])
    assert pd.isna(df.loc["2011-01", "rolling_3m_avg_revenue"])
    assert df.loc["2011-02", "mom_growth_pct"] == pytest.approx(100.0)
    assert pd.isna(df.loc["2011-02", "rolling_3m_avg_revenue"])
    assert df.loc["2011-03", "mom_growth_pct"] == pytest.approx(50.0)
    assert df.loc["2011-03", "rolling_3m_avg_revenue"] == pytest.approx(200.0)
    assert pd.isna(df.loc["2011-04", "mom_growth_pct"])
    assert pd.isna(df.loc["2011-04", "rolling_3m_avg_revenue"])
    assert pd.isna(df.loc["2011-05", "mom_growth_pct"])
    assert pd.isna(df.loc["2011-05", "rolling_3m_avg_revenue"])
    assert df.loc["2011-06", "mom_growth_pct"] == pytest.approx(50.0)
    assert pd.isna(df.loc["2011-06", "rolling_3m_avg_revenue"])
    assert pd.isna(df.loc["2011-08", "mom_growth_pct"])
    assert pd.isna(df.loc["2011-08", "rolling_3m_avg_revenue"])


def test_all_starter_queries_pass_full_pipeline_on_real_uci_db() -> None:
    if not repository.is_database_ready(DB_PATH):
        pytest.skip("Real UCI SQLite DB not initialized.")

    starters = parse_starter_queries(ANALYTICAL_QUERIES_PATH)
    assert len(starters) == 11
    by_id = {q.query_id: q for q in starters}

    for q in starters:
        res = execute_readonly_sql(q.sql, db_path=DB_PATH)
        assert res.status == "succeeded", f"Starter {q.query_id} failed: {res.error_message}"
        assert res.row_count > 0, f"Starter {q.query_id} returned 0 rows"
        assert res.resource_limits is not None and res.resource_limits.all_enforced is True

    # v2 column checks & 2011-12 partial-month masking
    monthly_df = execute_readonly_sql(by_id["monthly_revenue_trend"].sql, db_path=DB_PATH).dataframe
    dec = monthly_df.loc[monthly_df["invoice_month"] == "2011-12"].iloc[0]
    assert int(dec["is_partial_month"]) == 1
    assert pd.isna(dec["mom_growth_pct"])
    assert pd.isna(dec["rolling_3m_avg_revenue"])

    top_cust_cols = execute_readonly_sql(by_id["top_customer_per_country"].sql, db_path=DB_PATH).columns
    assert "historical_revenue" in top_cust_cols
    assert "lifetime_revenue" not in top_cust_cols

    rep_cols = execute_readonly_sql(by_id["repeat_vs_onetime"].sql, db_path=DB_PATH).columns
    assert "avg_historical_revenue" in rep_cols
    assert "avg_ltv" not in rep_cols

    canc_cols = execute_readonly_sql(by_id["cancellations_and_returns"].sql, db_path=DB_PATH).columns
    assert "cancelled_value_share_pct" in canc_cols
    assert "value_cancellation_rate_pct" not in canc_cols


def test_cancellations_sql_excludes_non_product_and_reconciles_with_m4_metrics(tmp_path: Path) -> None:
    from src.analytics import metrics

    # 1. Synthetic test: verify non-product cancellation is excluded while product & unmatched cancellations stay
    db_path = tmp_path / "cancel_scope.db"
    connection.initialize_database(db_path)
    with connection.managed_connection(db_path, readonly=False) as conn:
        conn.execute(
            "INSERT INTO ingestion_batches VALUES (1,'t.csv','h2','2026-01-01',5,2,3,0,1,'2011-01-05','2011-01-06',NULL,1)"
        )
        conn.execute("INSERT INTO products VALUES ('P1','Product A',0,'2011-01-05')")
        conn.execute("INSERT INTO products VALUES ('AMAZONFEE','Amazon Fee',1,'2011-01-05')")
        conn.execute("INSERT INTO customers VALUES ('C1','UK','2011-01-05','2011-01-06','2011-01')")
        conn.execute(
            "INSERT INTO transactions VALUES (1,1,'I1','P1','C1','UK','2011-01-05 10:00:00','2011-01',2,10,1,900.0,900.0,0,0,0)"
        )
        conn.execute(
            "INSERT INTO transactions VALUES (2,1,'I2','AMAZONFEE','C1','UK','2011-01-05 11:00:00','2011-01',2,11,1,500.0,500.0,0,1,0)"
        )
        conn.executemany(
            "INSERT INTO excluded_transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (1, 1, "C100", "P1", "Product A", -1, "2011-01-06 10:00:00", 100.0, "C1", "UK", 100.0, "cancelled_invoice"),
                (2, 1, "C200", "AMAZONFEE", "Amazon Fee", -1, "2011-01-06 11:00:00", 400.0, "C1", "UK", 400.0, "cancelled_invoice"),
                (3, 1, "C300", "MISSING_SKU", "Unmatched", -1, "2011-01-06 12:00:00", 50.0, "C1", "UK", 50.0, "cancelled_invoice"),
            ],
        )

    canc_q = next(q for q in parse_starter_queries(ANALYTICAL_QUERIES_PATH) if q.query_id == "cancellations_and_returns")
    syn_res = execute_readonly_sql(canc_q.sql, db_path=db_path)
    assert syn_res.status == "succeeded"
    assert len(syn_res.dataframe) == 1
    row = syn_res.dataframe.iloc[0]
    assert int(row["cancelled_invoices"]) == 2
    assert float(row["cancelled_value"]) == pytest.approx(150.0)
    assert float(row["cancelled_value_share_pct"]) == pytest.approx(100.0 * 150.0 / (900.0 + 150.0), abs=0.01)

    # 2. Real UCI reconciliation against M4 metrics (include_non_product=False)
    if not repository.is_database_ready(DB_PATH):
        pytest.skip("Real UCI SQLite DB not initialized.")

    sql_res = execute_readonly_sql(canc_q.sql, db_path=DB_PATH)
    assert sql_res.status == "succeeded"
    sql_df = sql_res.dataframe

    tx_df = repository.load_transactions(DB_PATH, include_non_product=False)
    excl_df = repository.load_excluded_transactions(DB_PATH, include_non_product=False)
    valid_rev = float(tx_df["line_revenue"].sum())
    audit = metrics.compute_exclusion_audit_summary(excl_df, valid_revenue=valid_rev)
    kpis = metrics.compute_executive_kpis(
        tx_df,
        cancelled_value=audit["cancelled_value"],
        cancelled_invoice_count=audit["cancelled_invoice_count"],
    )

    sql_total_cancelled_value = float(sql_df["cancelled_value"].sum())
    sql_total_cancelled_invoices = int(sql_df["cancelled_invoices"].sum())
    sql_overall_share_pct = round(
        100.0 * sql_total_cancelled_value / (valid_rev + sql_total_cancelled_value), 2
    )

    assert sql_total_cancelled_value == pytest.approx(audit["cancelled_value"], abs=0.05)
    assert sql_total_cancelled_invoices == kpis.cancelled_invoice_count
    assert sql_overall_share_pct == pytest.approx(kpis.cancelled_value_share_pct, abs=0.01)

    # Reconcile UK row directly against M4 UK-scoped metrics
    uk_tx = repository.load_transactions(DB_PATH, countries=["United Kingdom"], include_non_product=False)
    uk_excl = repository.load_excluded_transactions(DB_PATH, countries=["United Kingdom"], include_non_product=False)
    uk_rev = float(uk_tx["line_revenue"].sum())
    uk_audit = metrics.compute_exclusion_audit_summary(uk_excl, valid_revenue=uk_rev)
    uk_kpis = metrics.compute_executive_kpis(
        uk_tx,
        cancelled_value=uk_audit["cancelled_value"],
        cancelled_invoice_count=uk_audit["cancelled_invoice_count"],
    )
    uk_row = sql_df.loc[sql_df["country"] == "United Kingdom"].iloc[0]
    assert float(uk_row["cancelled_value"]) == pytest.approx(uk_audit["cancelled_value"], abs=0.05)
    assert int(uk_row["cancelled_invoices"]) == uk_kpis.cancelled_invoice_count
    assert float(uk_row["cancelled_value_share_pct"]) == pytest.approx(uk_kpis.cancelled_value_share_pct, abs=0.01)


# ---------------------------------------------------------------------------
# M7-R4 — Security Cleanup Spies & Exhaustive Duplicate-Column Handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scenario,sql,max_bytes,expected_status",
    [
        ("success", "SELECT 1 AS a", 10_000, "succeeded"),
        ("authorizer_block", "SELECT zeroblob(8)", 10_000, "blocked"),
        ("sql_error", "SELECT nonexistent_col FROM products", 10_000, "error"),
        ("execute_memory_error", "SELECT 1 AS a", 10_000, "error"),
        ("fetch_memory_error", "SELECT 1 AS a", 10_000, "error"),
        ("size_limit_exceeded", "SELECT 1 AS a", 10, "error"),
        ("timeout", "SELECT 1 AS a", 10_000, "timeout"),
    ],
)
def test_security_cleanup_on_all_exit_paths(
    temp_sql_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    sql: str,
    max_bytes: int,
    expected_status: str,
) -> None:
    from contextlib import contextmanager

    events: dict[str, list[object]] = {
        "progress_calls": [],
        "authorizer_calls": [],
        "cursor_closed": [],
        "conn_closed": [],
    }

    class _CleanupSpyCursor:
        description = [("payload",)]

        def fetchone(self) -> tuple[str] | None:
            if scenario == "fetch_memory_error":
                raise MemoryError("Simulated fetch OOM")
            if scenario == "size_limit_exceeded":
                return ("x" * 100,)
            if scenario == "timeout":
                raise sqlite3.OperationalError("interrupted")
            return None

        def fetchmany(self, _n: int) -> list[tuple[str]]:
            return []

        def close(self) -> None:
            events["cursor_closed"].append(True)

    class _CleanupSpyConn:
        def __init__(self) -> None:
            self._limits: dict[int, int] = {}
            self._progress_cb: object | None = None

        def setlimit(self, const: int, val: int) -> None:
            self._limits[const] = val

        def getlimit(self, const: int) -> int:
            return self._limits[const]

        def set_authorizer(self, cb: object) -> None:
            events["authorizer_calls"].append(cb is not None)

        def set_progress_handler(self, cb: object, interval: int) -> None:
            self._progress_cb = cb
            events["progress_calls"].append((cb is not None, interval))

        def execute(self, _sql: str) -> _CleanupSpyCursor:
            if scenario == "authorizer_block":
                raise sqlite3.DatabaseError("not authorized to use function: zeroblob")
            if scenario == "sql_error":
                raise sqlite3.OperationalError("no such column: nonexistent_col")
            if scenario == "execute_memory_error":
                raise MemoryError("Simulated execute OOM")
            if scenario == "timeout" and callable(self._progress_cb):
                # Trigger the real progress-handler callback to verify timed_out flag + cleanup
                self._progress_cb()
                raise sqlite3.OperationalError("interrupted")
            return _CleanupSpyCursor()

        def close(self) -> None:
            events["conn_closed"].append(True)

    if scenario == "timeout":
        ticks = iter([10.0, 20.0, 30.0])
        monkeypatch.setattr("src.db.sql_runner.time.monotonic", lambda: next(ticks, 30.0))

    @contextmanager
    def _spy_managed(**_kwargs: object):
        conn = _CleanupSpyConn()
        try:
            yield conn
        finally:
            conn.close()

    with patch("src.db.sql_runner.managed_connection", _spy_managed):
        res = execute_readonly_sql(
            sql,
            db_path=temp_sql_db,
            timeout_seconds=0.5,
            max_result_bytes=max_bytes,
        )

    assert res.status == expected_status
    # Progress handler MUST be installed and then cleared with (None, 0)
    assert events["progress_calls"][0][0] is True
    assert events["progress_calls"][-1] == (False, 0)
    # Authorizer MUST be installed and then cleared with None
    assert events["authorizer_calls"] == [True, False]
    # Connection MUST always be closed
    assert events["conn_closed"] == [True]
    # Cursor MUST be closed whenever execute() returned one
    if scenario in {"success", "fetch_memory_error", "size_limit_exceeded"}:
        assert events["cursor_closed"] == [True]


def test_layer1_block_never_opens_database_connection(temp_sql_db: Path) -> None:
    called = {"opened": False}

    def _fail_if_called(**_kwargs: object) -> None:
        called["opened"] = True
        raise AssertionError("Database connection should not be opened for Layer 1 blocked SQL.")

    with patch("src.db.sql_runner.managed_connection", _fail_if_called):
        res = execute_readonly_sql("DROP TABLE transactions;", db_path=temp_sql_db)

    assert res.status == "blocked"
    assert called["opened"] is False
    assert res.resource_limits is None


def test_deduplicate_columns_case_insensitive_and_suffix_collisions(temp_sql_db: Path) -> None:
    from src.db.sql_runner import _deduplicate_columns

    # 3+ identical names
    assert _deduplicate_columns(["x", "x", "x", "x"]) == ("x", "x_2", "x_3", "x_4")
    # Case-insensitive collisions preserve original casing while remaining lowercase-unique
    case_res = _deduplicate_columns(["Revenue", "revenue", "REVENUE"])
    assert case_res == ("Revenue", "revenue_2", "REVENUE_3")
    assert len({c.lower() for c in case_res}) == len(case_res)
    # Generated-suffix collisions in both orders
    assert _deduplicate_columns(["a", "a_2", "a"]) == ("a", "a_2", "a_3")
    assert _deduplicate_columns(["a", "a", "a_2"]) == ("a", "a_2", "a_2_2")
    assert _deduplicate_columns(["A", "a_2", "a", "A_2"]) == ("A", "a_2", "a_3", "A_2_2")
    # Blank/whitespace names
    assert _deduplicate_columns(["", "   ", "col", "COL"]) == ("col", "col_2", "col_3", "COL_4")
    # Existing unique names remain untouched
    assert _deduplicate_columns(["invoice_month", "revenue", "orders"]) == (
        "invoice_month",
        "revenue",
        "orders",
    )

    # Real SQLite query with 3 duplicates, case-variant, and explicit suffix collision
    res = execute_readonly_sql(
        "SELECT 1 AS a, 2 AS a, 3 AS A, 4 AS a_2, 5 AS a",
        db_path=temp_sql_db,
    )
    assert res.status == "succeeded"
    assert len(res.columns) == 5
    assert len({c.lower() for c in res.columns}) == 5
    assert list(res.dataframe.iloc[0].tolist()) == [1, 2, 3, 4, 5]


