"""Repository layer for atomic dataset persistence and parameterized SQLite queries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from config import DB_PATH
from src.data.cleaner import CleanedDataset
from src.db.connection import initialize_database, managed_connection
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

INSERT_CHUNK_SIZE = 10_000

IngestionStatus = Literal["ingested", "already_active", "replaced_active", "reactivated"]

_PRODUCT_COLS = ("stock_code", "description", "is_non_product", "first_seen_date")
_CUSTOMER_COLS = ("customer_id", "primary_country", "first_purchase_date", "last_purchase_date", "cohort_month")
_TRANSACTION_COLS = (
    "invoice_no",
    "stock_code",
    "customer_id",
    "country",
    "invoice_date",
    "invoice_month",
    "day_of_week",
    "hour_of_day",
    "quantity",
    "unit_price",
    "line_revenue",
    "is_guest",
    "is_non_product",
    "is_partial_month",
)
_EXCLUDED_COLS = (
    "invoice_no",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
    "abs_line_value",
    "exclusion_reason",
)
_RFM_COLS = (
    "customer_id",
    "snapshot_date",
    "recency_days",
    "frequency_orders",
    "monetary_value",
    "r_score",
    "f_score",
    "m_score",
    "rfm_code",
    "segment",
    "is_repeat_customer",
)


@dataclass(frozen=True)
class IngestionResult:
    """Result metadata returned by ingest_cleaned_dataset()."""

    batch_id: int
    status: IngestionStatus
    source_filename: str
    file_sha256: str
    raw_row_count: int
    valid_row_count: int
    excluded_row_count: int
    is_active: bool


@dataclass(frozen=True)
class FilterOptions:
    """Dataset bounds and facet values used to populate global UI filters."""

    min_date: str | None
    max_date: str | None
    countries: tuple[str, ...]
    partial_final_month: str | None
    total_valid_rows: int
    guest_rows: int
    non_product_rows: int


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _df_to_records(
    df: pd.DataFrame,
    columns: Sequence[str],
    prepend: tuple[Any, ...] = (),
) -> list[tuple[Any, ...]]:
    """Convert selected DataFrame columns to Python scalar tuples with pd.NA/NaN mapped to None."""
    if df.empty:
        return []
    col_lists = [df[col].astype(object).where(pd.notna(df[col]), None).tolist() for col in columns]
    if prepend:
        prefix_cols = [[val] * len(df) for val in prepend]
        return list(zip(*prefix_cols, *col_lists))
    return list(zip(*col_lists))


def _executemany_chunked(
    conn: Any,
    sql: str,
    records: Sequence[tuple[Any, ...]],
    chunk_size: int = INSERT_CHUNK_SIZE,
) -> None:
    if not records:
        return
    for start in range(0, len(records), chunk_size):
        conn.executemany(sql, records[start : start + chunk_size])


def _parse_iso_date(value: str | date | datetime | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    return date.fromisoformat(raw[:10])


def _insert_rfm_rows(conn: Any, rfm_df: pd.DataFrame) -> int:
    if rfm_df.empty:
        return 0
    missing = [c for c in _RFM_COLS if c not in rfm_df.columns]
    if missing:
        raise ValueError(f"rfm_df is missing required column(s): {', '.join(missing)}")
    records = _df_to_records(rfm_df, _RFM_COLS)
    placeholders = ", ".join("?" for _ in _RFM_COLS)
    cols_sql = ", ".join(_RFM_COLS)
    _executemany_chunked(
        conn,
        f"INSERT INTO customer_rfm ({cols_sql}) VALUES ({placeholders})",
        records,
    )
    return len(records)


def _clear_active_data_tables(conn: Any) -> None:
    """Delete active rows in FK-safe dependency order."""
    conn.execute("DELETE FROM customer_rfm;")
    conn.execute("DELETE FROM transactions;")
    conn.execute("DELETE FROM excluded_transactions;")
    conn.execute("DELETE FROM customers;")
    conn.execute("DELETE FROM products;")


def is_database_ready(db_path: Path = DB_PATH) -> bool:
    """Return True if the SQLite database exists, has required tables, and an active dataset."""
    resolved = Path(db_path)
    if not resolved.exists():
        return False
    try:
        with managed_connection(db_path=resolved, readonly=True) as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM ingestion_batches
                WHERE is_active = 1 AND valid_row_count > 0
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return False
            tx_row = conn.execute("SELECT 1 FROM transactions LIMIT 1").fetchone()
            return tx_row is not None
    except Exception:
        return False


def get_active_batch(db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Return metadata for the currently active ingestion batch, or None if unavailable."""
    resolved = Path(db_path)
    if not resolved.exists():
        return None
    with managed_connection(db_path=resolved, readonly=True) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM ingestion_batches
            WHERE is_active = 1
            ORDER BY batch_id DESC
            LIMIT 1
            """
        ).fetchone()
        return dict(row) if row is not None else None


def list_ingestion_batches(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return full ingestion history ordered newest first."""
    resolved = Path(db_path)
    if not resolved.exists():
        return pd.DataFrame()
    with managed_connection(db_path=resolved, readonly=True) as conn:
        return pd.read_sql_query(
            """
            SELECT *
            FROM ingestion_batches
            ORDER BY is_active DESC, ingested_at DESC, batch_id DESC
            """,
            conn,
        )


def ingest_cleaned_dataset(
    cleaned: CleanedDataset,
    source_filename: str,
    file_sha256: str,
    db_path: Path = DB_PATH,
    rfm_df: pd.DataFrame | None = None,
    force_replace: bool = False,
) -> IngestionResult:
    """Atomically persist a CleanedDataset into SQLite with SHA-256 idempotency.

    Duplicate / replacement behavior (single BEGIN IMMEDIATE transaction):
      - Same file_sha256 already active & force_replace=False -> idempotent no-op ("already_active").
      - Same file_sha256 already active & force_replace=True  -> replace active rows ("replaced_active").
      - Same file_sha256 previously ingested but inactive     -> reactivate & reload ("reactivated").
      - New file_sha256                                       -> replace active rows & keep old batch history ("ingested").
    """
    if not file_sha256 or not file_sha256.strip():
        raise ValueError("file_sha256 must be a non-empty hex digest.")

    summary = cleaned.summary
    initialize_database(db_path=db_path)

    ingested_at = _utc_now_iso()
    prod_records = _df_to_records(cleaned.products, _PRODUCT_COLS)
    cust_records = _df_to_records(cleaned.customers, _CUSTOMER_COLS)
    excl_records_no_batch = _df_to_records(cleaned.excluded_transactions, _EXCLUDED_COLS)
    tx_records_no_batch = _df_to_records(cleaned.transactions, _TRANSACTION_COLS)

    with managed_connection(db_path=db_path, readonly=False) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        existing = conn.execute(
            """
            SELECT batch_id, is_active, raw_row_count, valid_row_count, excluded_row_count, source_filename
            FROM ingestion_batches
            WHERE file_sha256 = ?
            """,
            (file_sha256,),
        ).fetchone()

        if existing is not None and int(existing["is_active"]) == 1 and not force_replace:
            conn.execute("COMMIT;")
            logger.info(
                "Skipping re-ingestion; SHA-256 %s is already active (batch_id=%d).",
                file_sha256[:12],
                int(existing["batch_id"]),
            )
            return IngestionResult(
                batch_id=int(existing["batch_id"]),
                status="already_active",
                source_filename=str(existing["source_filename"]),
                file_sha256=file_sha256,
                raw_row_count=int(existing["raw_row_count"]),
                valid_row_count=int(existing["valid_row_count"]),
                excluded_row_count=int(existing["excluded_row_count"]),
                is_active=True,
            )

        # Clear active data rows and deactivate all prior batches before reloading
        _clear_active_data_tables(conn)
        conn.execute("UPDATE ingestion_batches SET is_active = 0;")

        if existing is not None:
            batch_id = int(existing["batch_id"])
            status: IngestionStatus = "replaced_active" if int(existing["is_active"]) == 1 else "reactivated"
            conn.execute(
                """
                UPDATE ingestion_batches
                SET source_filename = ?,
                    ingested_at = ?,
                    raw_row_count = ?,
                    valid_row_count = ?,
                    excluded_row_count = ?,
                    guest_valid_count = ?,
                    non_product_count = ?,
                    min_invoice_date = ?,
                    max_invoice_date = ?,
                    partial_final_month = ?,
                    is_active = 1
                WHERE batch_id = ?
                """,
                (
                    source_filename,
                    ingested_at,
                    summary.raw_row_count,
                    summary.valid_row_count,
                    summary.excluded_row_count,
                    summary.guest_valid_row_count,
                    summary.non_product_valid_row_count,
                    summary.min_invoice_date,
                    summary.max_invoice_date,
                    summary.partial_final_month,
                    batch_id,
                ),
            )
        else:
            status = "ingested"
            cursor = conn.execute(
                """
                INSERT INTO ingestion_batches (
                    source_filename, file_sha256, ingested_at,
                    raw_row_count, valid_row_count, excluded_row_count,
                    guest_valid_count, non_product_count,
                    min_invoice_date, max_invoice_date, partial_final_month,
                    is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    source_filename,
                    file_sha256,
                    ingested_at,
                    summary.raw_row_count,
                    summary.valid_row_count,
                    summary.excluded_row_count,
                    summary.guest_valid_row_count,
                    summary.non_product_valid_row_count,
                    summary.min_invoice_date,
                    summary.max_invoice_date,
                    summary.partial_final_month,
                ),
            )
            batch_id = int(cursor.lastrowid)

        _executemany_chunked(
            conn,
            "INSERT INTO products (stock_code, description, is_non_product, first_seen_date) VALUES (?, ?, ?, ?)",
            prod_records,
        )
        _executemany_chunked(
            conn,
            """
            INSERT INTO customers (customer_id, primary_country, first_purchase_date, last_purchase_date, cohort_month)
            VALUES (?, ?, ?, ?, ?)
            """,
            cust_records,
        )

        tx_records = [(batch_id, *row) for row in tx_records_no_batch]
        _executemany_chunked(
            conn,
            """
            INSERT INTO transactions (
                batch_id, invoice_no, stock_code, customer_id, country,
                invoice_date, invoice_month, day_of_week, hour_of_day,
                quantity, unit_price, line_revenue,
                is_guest, is_non_product, is_partial_month
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tx_records,
        )

        excl_records = [(batch_id, *row) for row in excl_records_no_batch]
        _executemany_chunked(
            conn,
            """
            INSERT INTO excluded_transactions (
                batch_id, invoice_no, stock_code, description, quantity,
                invoice_date, unit_price, customer_id, country,
                abs_line_value, exclusion_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            excl_records,
        )

        if rfm_df is not None and not rfm_df.empty:
            _insert_rfm_rows(conn, rfm_df)

        conn.execute("COMMIT;")

    logger.info(
        "SQLite %s: batch_id=%d | file=%s | valid=%d | excluded=%d",
        status,
        batch_id,
        source_filename,
        summary.valid_row_count,
        summary.excluded_row_count,
    )
    return IngestionResult(
        batch_id=batch_id,
        status=status,
        source_filename=source_filename,
        file_sha256=file_sha256,
        raw_row_count=summary.raw_row_count,
        valid_row_count=summary.valid_row_count,
        excluded_row_count=summary.excluded_row_count,
        is_active=True,
    )


def save_customer_rfm(
    rfm_df: pd.DataFrame,
    db_path: Path = DB_PATH,
    overwrite: bool = False,
) -> int:
    """Persist the materialized customer_rfm snapshot atomically without silent overwrites."""
    if rfm_df.empty:
        raise ValueError("Refusing to overwrite customer_rfm with an empty DataFrame.")
    missing = [c for c in _RFM_COLS if c not in rfm_df.columns]
    if missing:
        raise ValueError(f"rfm_df is missing required column(s): {', '.join(missing)}")

    with managed_connection(db_path=db_path, readonly=False) as conn:
        conn.execute("BEGIN IMMEDIATE;")
        existing_count = int(conn.execute("SELECT COUNT(*) FROM customer_rfm").fetchone()[0])
        if existing_count > 0 and not overwrite:
            conn.execute("ROLLBACK;")
            raise FileExistsError(
                f"customer_rfm already contains {existing_count:,} row(s). "
                "Pass overwrite=True explicitly to replace the snapshot."
            )
        conn.execute("DELETE FROM customer_rfm;")
        inserted = _insert_rfm_rows(conn, rfm_df)
        conn.execute("COMMIT;")
    return inserted


def get_filter_options(db_path: Path = DB_PATH) -> FilterOptions:
    """Return global filter bounds and row counts from the active database."""
    with managed_connection(db_path=db_path, readonly=True) as conn:
        batch = conn.execute(
            """
            SELECT min_invoice_date, max_invoice_date, partial_final_month,
                   valid_row_count, guest_valid_count, non_product_count
            FROM ingestion_batches
            WHERE is_active = 1
            ORDER BY batch_id DESC
            LIMIT 1
            """
        ).fetchone()
        countries = [
            str(r["country"])
            for r in conn.execute("SELECT DISTINCT country FROM transactions ORDER BY country ASC").fetchall()
        ]
    if batch is None:
        return FilterOptions(
            min_date=None,
            max_date=None,
            countries=tuple(countries),
            partial_final_month=None,
            total_valid_rows=0,
            guest_rows=0,
            non_product_rows=0,
        )
    min_d = str(batch["min_invoice_date"])[:10] if batch["min_invoice_date"] else None
    max_d = str(batch["max_invoice_date"])[:10] if batch["max_invoice_date"] else None
    return FilterOptions(
        min_date=min_d,
        max_date=max_d,
        countries=tuple(countries),
        partial_final_month=batch["partial_final_month"],
        total_valid_rows=int(batch["valid_row_count"]),
        guest_rows=int(batch["guest_valid_count"]),
        non_product_rows=int(batch["non_product_count"]),
    )


def load_transactions(
    db_path: Path = DB_PATH,
    start_date: str | date | datetime | None = None,
    end_date: str | date | datetime | None = None,
    countries: Sequence[str] | None = None,
    include_non_product: bool = False,
    identified_only: bool = False,
) -> pd.DataFrame:
    """Load filtered valid transactions using parameterized SQL and half-open date bounds.

    Date range uses [start_date 00:00:00, (end_date + 1 day) 00:00:00) so records throughout
    the entire selected end date (including fractional-second timestamps) are always included.
    """
    start_d = _parse_iso_date(start_date)
    end_d = _parse_iso_date(end_date)
    if start_d is not None and end_d is not None and start_d > end_d:
        raise ValueError(f"start_date ({start_d}) cannot be after end_date ({end_d}).")

    clauses: list[str] = []
    params: list[Any] = []

    if start_d is not None:
        clauses.append("t.invoice_date >= ?")
        params.append(f"{start_d.isoformat()} 00:00:00")
    if end_d is not None:
        next_day = end_d + timedelta(days=1)
        clauses.append("t.invoice_date < ?")
        params.append(f"{next_day.isoformat()} 00:00:00")
    if countries is not None:
        country_list = [str(c) for c in countries]
        if not country_list:
            # Explicit empty selection returns an empty DataFrame with canonical columns
            clauses.append("1 = 0")
        else:
            placeholders = ", ".join("?" for _ in country_list)
            clauses.append(f"t.country IN ({placeholders})")
            params.extend(country_list)
    if not include_non_product:
        clauses.append("t.is_non_product = 0")
    if identified_only:
        clauses.append("t.is_guest = 0")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            t.transaction_id,
            t.batch_id,
            t.invoice_no,
            t.stock_code,
            p.description,
            t.customer_id,
            t.country,
            t.invoice_date,
            t.invoice_month,
            t.day_of_week,
            t.hour_of_day,
            t.quantity,
            t.unit_price,
            t.line_revenue,
            t.is_guest,
            t.is_non_product,
            t.is_partial_month
        FROM transactions t
        JOIN products p ON t.stock_code = p.stock_code
        {where_sql}
        ORDER BY t.invoice_date ASC, t.transaction_id ASC
    """
    with managed_connection(db_path=db_path, readonly=True) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def load_excluded_transactions(
    db_path: Path = DB_PATH,
    reason: str | None = None,
    limit: int | None = None,
    start_date: str | date | datetime | None = None,
    end_date: str | date | datetime | None = None,
    countries: Sequence[str] | None = None,
    include_non_product: bool = True,
) -> pd.DataFrame:
    """Load quarantined audit rows, optionally scoped to the active transaction filter.

    Date range uses the same half-open [start_date 00:00:00, (end_date + 1 day) 00:00:00)
    interval as `load_transactions()`.
    """
    start_d = _parse_iso_date(start_date)
    end_d = _parse_iso_date(end_date)
    if start_d is not None and end_d is not None and start_d > end_d:
        raise ValueError(f"start_date ({start_d}) cannot be after end_date ({end_d}).")

    clauses: list[str] = []
    params: list[Any] = []
    if reason:
        clauses.append("e.exclusion_reason = ?")
        params.append(reason)
    if start_d is not None:
        clauses.append("e.invoice_date >= ?")
        params.append(f"{start_d.isoformat()} 00:00:00")
    if end_d is not None:
        next_day = end_d + timedelta(days=1)
        clauses.append("e.invoice_date < ?")
        params.append(f"{next_day.isoformat()} 00:00:00")
    if countries is not None:
        country_list = [str(c) for c in countries]
        if not country_list:
            clauses.append("1 = 0")
        else:
            placeholders = ", ".join("?" for _ in country_list)
            clauses.append(f"e.country IN ({placeholders})")
            params.extend(country_list)
    if not include_non_product:
        clauses.append("COALESCE(p.is_non_product, 0) = 0")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = ""
    if limit is not None:
        if int(limit) < 0:
            raise ValueError("limit must be non-negative.")
        limit_sql = "LIMIT ?"
        params.append(int(limit))

    sql = f"""
        SELECT
            e.excluded_id, e.batch_id, e.invoice_no, e.stock_code, e.description,
            e.quantity, e.invoice_date, e.unit_price, e.customer_id, e.country,
            e.abs_line_value, e.exclusion_reason
        FROM excluded_transactions e
        LEFT JOIN products p ON e.stock_code = p.stock_code
        {where_sql}
        ORDER BY e.excluded_id ASC
        {limit_sql}
    """
    with managed_connection(db_path=db_path, readonly=True) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def load_customers(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load identified customer dimension table."""
    with managed_connection(db_path=db_path, readonly=True) as conn:
        return pd.read_sql_query(
            "SELECT * FROM customers ORDER BY customer_id ASC",
            conn,
        )


def load_products(db_path: Path = DB_PATH, include_non_product: bool = True) -> pd.DataFrame:
    """Load products dimension table."""
    where_sql = "" if include_non_product else "WHERE is_non_product = 0"
    with managed_connection(db_path=db_path, readonly=True) as conn:
        return pd.read_sql_query(
            f"SELECT * FROM products {where_sql} ORDER BY stock_code ASC",
            conn,
        )


def load_customer_rfm(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load materialized customer_rfm snapshot joined with primary country."""
    with managed_connection(db_path=db_path, readonly=True) as conn:
        return pd.read_sql_query(
            """
            SELECT r.*, c.primary_country, c.cohort_month
            FROM customer_rfm r
            JOIN customers c ON r.customer_id = c.customer_id
            ORDER BY r.monetary_value DESC, r.customer_id ASC
            """,
            conn,
        )


def get_exclusion_summary(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Summarize quarantined audit records grouped by exclusion_reason."""
    with managed_connection(db_path=db_path, readonly=True) as conn:
        return pd.read_sql_query(
            """
            SELECT
                exclusion_reason,
                COUNT(*) AS row_count,
                COUNT(DISTINCT invoice_no) AS distinct_invoices,
                SUM(ABS(quantity)) AS abs_units,
                ROUND(SUM(abs_line_value), 2) AS abs_value
            FROM excluded_transactions
            GROUP BY exclusion_reason
            ORDER BY row_count DESC
            """,
            conn,
        )


def get_dataset_summary_counts(db_path: Path = DB_PATH) -> dict[str, int]:
    """Return reconciliation row counts queried directly from SQLite tables."""
    with managed_connection(db_path=db_path, readonly=True) as conn:
        batch = conn.execute(
            "SELECT raw_row_count, valid_row_count, excluded_row_count FROM ingestion_batches WHERE is_active = 1"
        ).fetchone()
        tx_total = int(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])
        tx_guest = int(conn.execute("SELECT COUNT(*) FROM transactions WHERE is_guest = 1").fetchone()[0])
        tx_non_prod = int(
            conn.execute("SELECT COUNT(*) FROM transactions WHERE is_non_product = 1").fetchone()[0]
        )
        excl_total = int(conn.execute("SELECT COUNT(*) FROM excluded_transactions").fetchone()[0])
        cust_total = int(conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0])
        prod_total = int(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0])
        rfm_total = int(conn.execute("SELECT COUNT(*) FROM customer_rfm").fetchone()[0])
    return {
        "batch_raw_rows": int(batch["raw_row_count"]) if batch else 0,
        "batch_valid_rows": int(batch["valid_row_count"]) if batch else 0,
        "batch_excluded_rows": int(batch["excluded_row_count"]) if batch else 0,
        "transactions": tx_total,
        "guest_transactions": tx_guest,
        "identified_transactions": tx_total - tx_guest,
        "non_product_transactions": tx_non_prod,
        "product_transactions": tx_total - tx_non_prod,
        "excluded_transactions": excl_total,
        "customers": cust_total,
        "products": prod_total,
        "customer_rfm": rfm_total,
    }
