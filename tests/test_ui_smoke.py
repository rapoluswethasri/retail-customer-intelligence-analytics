"""Smoke and onboarding-safety tests for M5 Streamlit UI layer."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from config import DB_PATH
from src.db import repository
from src.ui.state import run_safe_onboarding_pipeline


def test_safe_onboarding_blocks_invalid_schema_and_unconfirmed_replace(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "onboard.db"
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"InvoiceNo": ["536365"]}).to_csv(bad_csv, index=False)

    cache_calls = 0

    def _clear() -> None:
        nonlocal cache_calls
        cache_calls += 1

    bad_outcome = run_safe_onboarding_pipeline(bad_csv, db_path=db_path, clear_cache_fn=_clear)
    assert not bad_outcome.validation_report.is_valid
    assert not bad_outcome.ingestion_succeeded
    assert not bad_outcome.cache_invalidated
    assert cache_calls == 0

    # Valid initial onboarding succeeds end-to-end
    good_csv = tmp_path / "good.csv"
    sample_raw_retail_df.to_csv(good_csv, index=False)
    ok_outcome = run_safe_onboarding_pipeline(good_csv, db_path=db_path, clear_cache_fn=_clear)
    assert ok_outcome.ingestion_succeeded
    assert ok_outcome.cache_invalidated
    assert ok_outcome.rfm_succeeded
    assert ok_outcome.rfm_rows_saved == 3
    assert cache_calls == 1

    # Attempting to replace active DB without explicit confirmation is refused
    refused = run_safe_onboarding_pipeline(
        good_csv, db_path=db_path, confirm_replace=False, clear_cache_fn=_clear
    )
    assert not refused.ingestion_succeeded
    assert "confirmation" in (refused.ingestion_error or "").lower()
    assert cache_calls == 1


def test_safe_onboarding_reports_split_status_when_rfm_persistence_fails(
    tmp_path: Path, sample_raw_retail_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "split.db"
    good_csv = tmp_path / "good.csv"
    sample_raw_retail_df.to_csv(good_csv, index=False)

    cleared = []
    with patch("src.ui.state.repository.save_customer_rfm", side_effect=RuntimeError("Simulated RFM failure")):
        outcome = run_safe_onboarding_pipeline(
            good_csv,
            db_path=db_path,
            clear_cache_fn=lambda: cleared.append(True),
        )

    # Ingestion succeeded and cache cleared; RFM failed independently
    assert outcome.ingestion_succeeded is True
    assert outcome.ingestion_result is not None
    assert outcome.cache_invalidated is True
    assert len(cleared) == 1
    assert outcome.rfm_succeeded is False
    assert "Simulated RFM failure" in (outcome.rfm_error or "")
    assert repository.is_database_ready(db_path=db_path) is True


def test_streamlit_apptest_loads_all_three_mvp_pages_with_real_uci_db() -> None:
    from config import BASE_DIR

    if not repository.is_database_ready(DB_PATH):
        return

    # Page 1 via full app.py entrypoint (also checks onboarding guard, CSS, sidebar, navigation)
    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=90)
    at.run()
    assert len(at.exception) == 0, f"Unexpected exceptions on Page 1: {at.exception}"
    assert len(at.error) == 0, f"Unexpected errors on Page 1: {at.error}"

    # Verify Page 2 (Customer Intelligence) and Page 3 (Product Performance) render cleanly
    def _run_page_2() -> None:
        from config import DB_PATH as _DB
        from src.db import repository as _repo
        from src.pages import customer_intelligence as _p2
        from src.ui.state import ActiveFilters as _AF

        batch = _repo.get_active_batch(_DB)
        opts = _repo.get_filter_options(_DB)
        flt = _AF(
            batch_id=int(batch["batch_id"]),
            start_date=opts.min_date,
            end_date=opts.max_date,
            market_mode="All Markets",
            countries=None,
            include_non_product=False,
        )
        _p2.render(flt, _DB)

    def _run_page_3() -> None:
        from config import DB_PATH as _DB
        from src.db import repository as _repo
        from src.pages import product_performance as _p3
        from src.ui.state import ActiveFilters as _AF

        batch = _repo.get_active_batch(_DB)
        opts = _repo.get_filter_options(_DB)
        flt = _AF(
            batch_id=int(batch["batch_id"]),
            start_date=opts.min_date,
            end_date=opts.max_date,
            market_mode="All Markets",
            countries=None,
            include_non_product=False,
        )
        _p3.render(flt, _DB)

    at2 = AppTest.from_function(_run_page_2, default_timeout=90)
    at2.run()
    assert len(at2.exception) == 0, f"Unexpected exceptions on Page 2: {at2.exception}"
    assert len(at2.error) == 0, f"Unexpected errors on Page 2: {at2.error}"

    at3 = AppTest.from_function(_run_page_3, default_timeout=90)
    at3.run()
    assert len(at3.exception) == 0, f"Unexpected exceptions on Page 3: {at3.exception}"
    assert len(at3.error) == 0, f"Unexpected errors on Page 3: {at3.error}"

    def _run_page_4() -> None:
        from config import DB_PATH as _DB
        from src.db import repository as _repo
        from src.pages import cohort_retention as _p4
        from src.ui.state import ActiveFilters as _AF

        batch = _repo.get_active_batch(_DB)
        opts = _repo.get_filter_options(_DB)
        flt = _AF(
            batch_id=int(batch["batch_id"]),
            start_date=opts.min_date,
            end_date=opts.max_date,
            market_mode="All Markets",
            countries=None,
            include_non_product=False,
        )
        _p4.render(flt, _DB)

    at4 = AppTest.from_function(_run_page_4, default_timeout=90)
    at4.run()
    assert len(at4.exception) == 0, f"Unexpected exceptions on Page 4: {at4.exception}"
    assert len(at4.error) == 0, f"Unexpected errors on Page 4: {at4.error}"


def test_streamlit_apptest_page_5_sql_workbench_security_and_history() -> None:
    if not repository.is_database_ready(DB_PATH):
        return

    def _run_page_5() -> None:
        from config import DB_PATH as _DB
        from src.db import repository as _repo
        from src.pages import sql_explorer as _p5
        from src.ui.state import ActiveFilters as _AF

        batch = _repo.get_active_batch(_DB)
        opts = _repo.get_filter_options(_DB)
        flt = _AF(
            batch_id=int(batch["batch_id"]),
            start_date=opts.min_date,
            end_date=opts.max_date,
            market_mode="All Markets",
            countries=None,
            include_non_product=False,
        )
        _p5.render(flt, _DB)

    at5 = AppTest.from_function(_run_page_5, default_timeout=90)
    at5.run()
    assert len(at5.exception) == 0, f"Unexpected exceptions on Page 5: {at5.exception}"
    assert len(at5.error) == 0, f"Unexpected errors on Page 5: {at5.error}"

    # 1. Default loaded starter query header matches starter SQL
    assert at5.session_state["sql_active_starter_id"] is not None
    # Execute starter query loaded by default
    at5.button(key="sql_run_btn").click().run()
    assert len(at5.exception) == 0
    assert at5.session_state["sql_last_result"].status == "succeeded"
    assert len(at5.session_state["sql_history"]) == 1

    # 2. Submit blocked write query — must clear starter caption, show safe banner, never crash
    at5.text_area(key="sql_editor_text").set_value("DROP TABLE transactions;").run()
    assert at5.session_state["sql_active_starter_id"] is None
    assert all("Monthly Revenue" not in m.value for m in at5.markdown)
    at5.button(key="sql_run_btn").click().run()
    assert len(at5.exception) == 0
    assert at5.session_state["sql_last_result"].status == "blocked"
    assert len(at5.session_state["sql_history"]) == 2

    # 3. Submit oversized single value — hits SQLITE_LIMIT_LENGTH cleanly
    at5.text_area(key="sql_editor_text").set_value("SELECT zeroblob(2097152);").run()
    at5.button(key="sql_run_btn").click().run()
    assert len(at5.exception) == 0
    assert at5.session_state["sql_last_result"].status == "error"
    assert "1 MiB" in (at5.session_state["sql_last_result"].error_message or "")

    # 4. Submit 101 columns — hits SQLITE_LIMIT_COLUMN cleanly
    col101 = "SELECT " + ", ".join(str(i) for i in range(101))
    at5.text_area(key="sql_editor_text").set_value(col101).run()
    at5.button(key="sql_run_btn").click().run()
    assert len(at5.exception) == 0
    assert at5.session_state["sql_last_result"].status == "error"
    assert "100 columns" in (at5.session_state["sql_last_result"].error_message or "")
    assert len(at5.session_state["sql_history"]) == 4


def test_page_5_editor_header_and_column_config_helpers() -> None:
    from src.db.sql_runner import StarterQuery
    from src.pages.sql_explorer import _build_results_column_config, _resolve_editor_header

    starter = StarterQuery(
        query_id="monthly_rev",
        title="Monthly Revenue Trend",
        category="Revenue & Trends",
        concepts=("CTE", "LAG"),
        description="Complete-month revenue trend.",
        sql="SELECT invoice_month, revenue\nFROM v_monthly_revenue;",
    )
    by_id = {starter.query_id: starter}

    # Exact match (ignoring CRLF/whitespace) keeps starter title & concepts
    title, sub, concepts, is_active = _resolve_editor_header(
        "  SELECT invoice_month, revenue\r\nFROM v_monthly_revenue;  ",
        "monthly_rev",
        by_id,
    )
    assert is_active is True
    assert title == "Monthly Revenue Trend"
    assert "Revenue & Trends" in sub
    assert concepts == "Concepts: CTE · LAG"

    # Any manual edit clears starter title/concepts immediately
    title_ed, sub_ed, concepts_ed, is_active_ed = _resolve_editor_header(
        "SELECT invoice_month, revenue FROM v_monthly_revenue LIMIT 5;",
        "monthly_rev",
        by_id,
    )
    assert is_active_ed is False
    assert title_ed == "SQL Query Editor"
    assert "Custom SQL" in sub_ed
    assert concepts_ed is None

    # Column config preserves every single column name without hiding or truncating data
    sample_df = pd.DataFrame(
        {
            "invoice_month": ["2011-01"],
            "revenue": [123456.78],
            "orders": [1081],
            "identified_customers": [739],
            "is_partial_month": [0],
        }
    )
    cfg, est_px = _build_results_column_config(sample_df)
    assert set(cfg.keys()) == set(sample_df.columns)
    assert est_px > 0
    assert cfg["revenue"]["label"] == "revenue"


