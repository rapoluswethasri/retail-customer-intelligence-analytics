"""Unit and integration tests for SQLite schema, connection safety, and repository layer."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.data.cleaner import clean_retail_dataframe
from src.db import connection, repository


def _make_dataset_b() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("600001", "99999", "NEW GADGET", 4, "2011-12-09 00:00:00", 10.0, "20001", "Germany"),
            ("600002", "99999", "NEW GADGET", 1, "2011-12-09 23:59:59", 10.0, "20001", "Germany"),
            ("600003", "99999", "NEW GADGET", 2, "2011-12-09 23:59:59.750", 10.0, None, "Germany"),
            ("600004", "99999", "NEW GADGET", 3, "2011-12-10 00:00:00", 10.0, "20001", "Germany"),
        ],
        columns=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "CustomerID",
            "Country",
        ],
    )


def test_initialize_database_creates_schema_objects_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "test_schema.db"
    connection.initialize_database(db_path)
    # Calling twice must succeed cleanly
    connection.initialize_database(db_path)

    with connection.managed_connection(db_path, readonly=True) as conn:
        objs = conn.execute(
            "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
        tables = {r["name"] for r in objs if r["type"] == "table"}
        views = {r["name"] for r in objs if r["type"] == "view"}
        indexes = {r["name"] for r in objs if r["type"] == "index"}

        assert tables == {
            "ingestion_batches",
            "customers",
            "products",
            "transactions",
            "excluded_transactions",
            "customer_rfm",
        }
        assert views == {
            "v_monthly_revenue",
            "v_country_revenue",
            "v_product_performance",
            "v_customer_summary",
        }
        assert len(indexes) == 12

        # v_customer_summary must expose historical_revenue, NOT lifetime_revenue
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(v_customer_summary)").fetchall()]
        assert "historical_revenue" in cols
        assert "lifetime_revenue" not in cols


def test_readonly_connection_blocks_writes_and_checks_existence(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.db"
    with pytest.raises(FileNotFoundError):
        connection.get_connection(missing_db, readonly=True)

    db_path = tmp_path / "ro_test.db"
    connection.initialize_database(db_path)
    with connection.managed_connection(db_path, readonly=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM transactions")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DROP TABLE transactions")


def test_schema_check_and_foreign_key_constraints_enforced(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "constraints.db"
    cleaned = clean_retail_dataframe(sample_raw_retail_df)
    res = repository.ingest_cleaned_dataset(cleaned, "a.csv", "sha_a", db_path=db_path)

    with connection.managed_connection(db_path, readonly=False) as conn:
        # Guest flag / customer_id mismatch rejected
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO transactions (
                    batch_id, invoice_no, stock_code, customer_id, country,
                    invoice_date, invoice_month, day_of_week, hour_of_day,
                    quantity, unit_price, line_revenue, is_guest, is_non_product, is_partial_month
                ) VALUES (?, '900001', '85123A', '17850', 'UK', '2011-11-01 10:00:00', '2011-11', 1, 10, 1, 2.0, 2.0, 1, 0, 0)
                """,
                (res.batch_id,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO transactions (
                    batch_id, invoice_no, stock_code, customer_id, country,
                    invoice_date, invoice_month, day_of_week, hour_of_day,
                    quantity, unit_price, line_revenue, is_guest, is_non_product, is_partial_month
                ) VALUES (?, '900002', '85123A', NULL, 'UK', '2011-11-01 10:00:00', '2011-11', 1, 10, 1, 2.0, 2.0, 0, 0, 0)
                """,
                (res.batch_id,),
            )
        # Invalid exclusion_reason rejected
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO excluded_transactions (batch_id, exclusion_reason) VALUES (?, 'non_positive_quantity')",
                (res.batch_id,),
            )
        # Orphaned stock_code FK rejected
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO transactions (
                    batch_id, invoice_no, stock_code, customer_id, country,
                    invoice_date, invoice_month, day_of_week, hour_of_day,
                    quantity, unit_price, line_revenue, is_guest, is_non_product, is_partial_month
                ) VALUES (?, '900003', 'NO_SUCH_SKU', NULL, 'UK', '2011-11-01 10:00:00', '2011-11', 1, 10, 1, 2.0, 2.0, 1, 0, 0)
                """,
                (res.batch_id,),
            )
        # Invalid RFM segment / score rejected
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO customer_rfm (
                    customer_id, snapshot_date, recency_days, frequency_orders, monetary_value,
                    r_score, f_score, m_score, rfm_code, segment, is_repeat_customer
                ) VALUES ('17850', '2011-12-10', 5, 2, 10.0, 5, 2, 3, '523', 'InvalidSegment', 1)
                """
            )


def test_ingest_persistence_and_reconciliation_counts(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "persist.db"
    assert not repository.is_database_ready(db_path)

    cleaned = clean_retail_dataframe(sample_raw_retail_df)
    res = repository.ingest_cleaned_dataset(cleaned, "sample.csv", "sha_sample", db_path=db_path)
    assert res.status == "ingested"
    assert res.is_active is True
    assert repository.is_database_ready(db_path)

    # Re-open from disk and check every reconciliation count
    counts = repository.get_dataset_summary_counts(db_path)
    assert counts["batch_raw_rows"] == 19
    assert counts["batch_valid_rows"] == 7
    assert counts["batch_excluded_rows"] == 12
    assert counts["transactions"] == 7
    assert counts["guest_transactions"] == 1
    assert counts["identified_transactions"] == 6
    assert counts["non_product_transactions"] == 1
    assert counts["product_transactions"] == 6
    assert counts["excluded_transactions"] == 12
    assert counts["customers"] == 3
    assert counts["products"] == 4

    # Exclusion summary separates 'C' cancellations from non-'C' negative adjustments
    excl_summary = repository.get_exclusion_summary(db_path).set_index("exclusion_reason")
    assert int(excl_summary.loc["cancelled_invoice", "row_count"]) == 2
    assert int(excl_summary.loc["negative_quantity_adjustment", "row_count"]) == 1
    assert int(excl_summary.loc["zero_quantity_anomaly", "row_count"]) == 1


def test_duplicate_prevention_force_replace_and_reactivation_matrix(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "lifecycle.db"
    ds_a = clean_retail_dataframe(sample_raw_retail_df)
    ds_b = clean_retail_dataframe(_make_dataset_b())

    # Case 3: new A
    r1 = repository.ingest_cleaned_dataset(ds_a, "dataset_a.csv", "sha_a", db_path=db_path)
    assert r1.status == "ingested"

    # Case 1a: same active SHA with force_replace=False -> idempotent no-op
    r2 = repository.ingest_cleaned_dataset(ds_a, "dataset_a.csv", "sha_a", db_path=db_path, force_replace=False)
    assert r2.status == "already_active"
    assert r2.batch_id == r1.batch_id
    assert repository.get_dataset_summary_counts(db_path)["transactions"] == 7

    # Case 1b: same active SHA with force_replace=True -> replaced_active
    r3 = repository.ingest_cleaned_dataset(ds_a, "dataset_a_reupload.csv", "sha_a", db_path=db_path, force_replace=True)
    assert r3.status == "replaced_active"
    assert r3.batch_id == r1.batch_id
    assert repository.get_dataset_summary_counts(db_path)["transactions"] == 7
    assert repository.get_active_batch(db_path)["source_filename"] == "dataset_a_reupload.csv"

    # Case 3: genuinely new B replaces A while keeping A history inactive
    r4 = repository.ingest_cleaned_dataset(ds_b, "dataset_b.csv", "sha_b", db_path=db_path)
    assert r4.status == "ingested"
    assert r4.batch_id != r1.batch_id
    assert repository.get_dataset_summary_counts(db_path)["transactions"] == 4
    batches = repository.list_ingestion_batches(db_path)
    assert len(batches) == 2
    assert int(batches.loc[batches["batch_id"] == r1.batch_id, "is_active"].iloc[0]) == 0
    assert int(batches.loc[batches["batch_id"] == r4.batch_id, "is_active"].iloc[0]) == 1

    # Case 2: previously ingested inactive A uploaded again -> reactivated (no UNIQUE collision!)
    r5 = repository.ingest_cleaned_dataset(ds_a, "dataset_a_restored.csv", "sha_a", db_path=db_path)
    assert r5.status == "reactivated"
    assert r5.batch_id == r1.batch_id
    assert repository.get_dataset_summary_counts(db_path)["transactions"] == 7
    batches_after = repository.list_ingestion_batches(db_path)
    assert len(batches_after) == 2
    assert int(batches_after.loc[batches_after["batch_id"] == r1.batch_id, "is_active"].iloc[0]) == 1
    assert int(batches_after.loc[batches_after["batch_id"] == r4.batch_id, "is_active"].iloc[0]) == 0


def test_atomic_rollback_preserves_previous_active_dataset(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "rollback.db"
    ds_a = clean_retail_dataframe(sample_raw_retail_df)
    r_a = repository.ingest_cleaned_dataset(ds_a, "good_a.csv", "sha_good_a", db_path=db_path)

    # Construct a corrupted dataset whose transaction references a missing SKU (violates FK mid-write)
    ds_bad = clean_retail_dataframe(_make_dataset_b())
    bad_tx = ds_bad.transactions.copy()
    bad_tx.loc[bad_tx.index[0], "stock_code"] = "BROKEN_FK_SKU"
    from src.data.cleaner import CleanedDataset

    corrupted = CleanedDataset(
        transactions=bad_tx,
        excluded_transactions=ds_bad.excluded_transactions,
        customers=ds_bad.customers,
        products=ds_bad.products,
        summary=ds_bad.summary,
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.ingest_cleaned_dataset(corrupted, "bad_b.csv", "sha_bad_b", db_path=db_path)

    # Dataset A must remain completely intact and active
    active = repository.get_active_batch(db_path)
    assert active is not None
    assert int(active["batch_id"]) == r_a.batch_id
    assert active["file_sha256"] == "sha_good_a"
    counts = repository.get_dataset_summary_counts(db_path)
    assert counts["transactions"] == 7
    assert counts["excluded_transactions"] == 12
    assert len(repository.list_ingestion_batches(db_path)) == 1


def test_half_open_date_filter_includes_fractional_seconds_and_excludes_next_midnight(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "dates.db"
    df = _make_dataset_b()
    # Preserve fractional-second string explicitly through cleaner -> SQLite
    cleaned = clean_retail_dataframe(df)
    tx_frac = cleaned.transactions.copy()
    tx_frac.loc[tx_frac["invoice_no"] == "600003", "invoice_date"] = "2011-12-09 23:59:59.750"
    from src.data.cleaner import CleanedDataset

    ds = CleanedDataset(
        transactions=tx_frac,
        excluded_transactions=cleaned.excluded_transactions,
        customers=cleaned.customers,
        products=cleaned.products,
        summary=cleaned.summary,
    )
    repository.ingest_cleaned_dataset(ds, "frac.csv", "sha_frac", db_path=db_path)

    selected = repository.load_transactions(
        db_path=db_path,
        start_date="2011-12-09",
        end_date="2011-12-09",
    )
    assert set(selected["invoice_no"].tolist()) == {"600001", "600002", "600003"}
    assert "600004" not in set(selected["invoice_no"].tolist())

    with pytest.raises(ValueError, match="start_date"):
        repository.load_transactions(db_path=db_path, start_date="2011-12-10", end_date="2011-12-09")


def test_repository_filters_and_parameterized_safety(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "filters.db"
    cleaned = clean_retail_dataframe(sample_raw_retail_df)
    repository.ingest_cleaned_dataset(cleaned, "sample.csv", "sha_f", db_path=db_path)

    opts = repository.get_filter_options(db_path)
    assert opts.min_date == "2011-11-01"
    assert opts.max_date == "2011-12-09"
    assert opts.countries == ("France", "United Kingdom")
    assert opts.partial_final_month == "2011-12"
    assert opts.guest_rows == 1
    assert opts.non_product_rows == 1

    # Default excludes non-product codes (POST) and includes guest row
    tx_default = repository.load_transactions(db_path)
    assert len(tx_default) == 6
    assert "POST" not in set(tx_default["stock_code"].tolist())
    assert int(tx_default["is_guest"].sum()) == 1

    # Toggle non-product ON
    tx_all = repository.load_transactions(db_path, include_non_product=True)
    assert len(tx_all) == 7
    assert "POST" in set(tx_all["stock_code"].tolist())

    # Identified only excludes guest rows
    tx_ident = repository.load_transactions(db_path, include_non_product=False, identified_only=True)
    assert len(tx_ident) == 5
    assert tx_ident["customer_id"].notna().all()

    # SQL-injection-like country value handled safely via bound parameter
    tx_inj = repository.load_transactions(db_path, countries=["France' OR '1'='1"])
    assert tx_inj.empty

    # Empty country selection returns empty DataFrame cleanly
    assert repository.load_transactions(db_path, countries=[]).empty

    # Audit exclusion filtering
    cancels = repository.load_excluded_transactions(db_path, reason="cancelled_invoice")
    assert len(cancels) == 2
    assert len(repository.load_excluded_transactions(db_path, limit=3)) == 3

    # Customers, products & RFM snapshot round-trip
    assert len(repository.load_customers(db_path)) == 3
    assert len(repository.load_products(db_path, include_non_product=False)) == 3
    rfm_sample = pd.DataFrame(
        [
            ("17850", "2011-12-10", 34, 2, 20.4, 4, 2, 4, "424", "Potential Loyalists", 1),
        ],
        columns=[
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
        ],
    )
    assert repository.save_customer_rfm(rfm_sample, db_path=db_path) == 1
    loaded_rfm = repository.load_customer_rfm(db_path)
    assert len(loaded_rfm) == 1
    assert loaded_rfm.iloc[0]["segment"] == "Potential Loyalists"

    # Empty DataFrame rejected without wiping existing snapshot
    with pytest.raises(ValueError, match="empty"):
        repository.save_customer_rfm(rfm_sample.iloc[0:0], db_path=db_path, overwrite=True)
    assert len(repository.load_customer_rfm(db_path)) == 1

    # Silent overwrite rejected when overwrite=False (existing row intact)
    with pytest.raises(FileExistsError, match="already contains"):
        repository.save_customer_rfm(rfm_sample, db_path=db_path, overwrite=False)
    assert len(repository.load_customer_rfm(db_path)) == 1

    # Explicit overwrite=True replaces atomically
    rfm_updated = rfm_sample.copy()
    rfm_updated.loc[0, "segment"] = "Loyal Customers"
    assert repository.save_customer_rfm(rfm_updated, db_path=db_path, overwrite=True) == 1
    assert repository.load_customer_rfm(db_path).iloc[0]["segment"] == "Loyal Customers"

    # Scoped exclusion filtering matches active country/date filter
    fr_cancels = repository.load_excluded_transactions(
        db_path,
        reason="cancelled_invoice",
        countries=["France"],
        start_date="2011-11-12",
        end_date="2011-11-12",
        include_non_product=False,
    )
    assert fr_cancels["invoice_no"].tolist() == ["C536379"]
