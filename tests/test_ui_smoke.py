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

    # 3. Submit disallowed zeroblob() — blocked by Layer 4 explicit analytical function allowlist
    at5.text_area(key="sql_editor_text").set_value("SELECT zeroblob(2097152);").run()
    at5.button(key="sql_run_btn").click().run()
    assert len(at5.exception) == 0
    assert at5.session_state["sql_last_result"].status == "blocked"
    assert "security policy" in (at5.session_state["sql_last_result"].error_message or "").lower()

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


def test_page_5_all_ui_states_history_cap_schema_and_exports() -> None:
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

    at = AppTest.from_function(_run_page_5, default_timeout=90)
    at.run()
    assert len(at.exception) == 0

    # 1. Zero-row result state + export buttons present
    at.text_area(key="sql_editor_text").set_value(
        "SELECT stock_code, description FROM products WHERE stock_code = '__NO_MATCH__';"
    ).run()
    at.button(key="sql_run_btn").click().run()
    assert len(at.exception) == 0
    zero_res = at.session_state["sql_last_result"]
    assert zero_res.status == "succeeded" and zero_res.row_count == 0
    assert zero_res.columns == ("stock_code", "description")
    assert any(b.key == "sql_export_csv" for b in at.get("download_button"))
    assert any(b.key == "sql_export_xlsx" for b in at.get("download_button"))

    # 2. Truncated result state (row_limit=100 on 524,878-row transactions table)
    at.selectbox(key="sql_row_limit").select(100).run()
    at.text_area(key="sql_editor_text").set_value(
        "SELECT transaction_id, invoice_no FROM transactions"
    ).run()
    at.button(key="sql_run_btn").click().run()
    assert len(at.exception) == 0
    trunc_res = at.session_state["sql_last_result"]
    assert trunc_res.status == "succeeded"
    assert trunc_res.row_count == 100
    assert trunc_res.is_truncated is True
    assert any("truncated" in m.value.lower() for m in at.markdown)

    # 3. Generic SQL error state
    at.text_area(key="sql_editor_text").set_value("SELECT FROM products").run()
    at.button(key="sql_run_btn").click().run()
    assert len(at.exception) == 0
    err_res = at.session_state["sql_last_result"]
    assert err_res.status == "error"
    assert err_res.error_message

    # 4. Timeout state (patched cleanly without changing production code)
    from src.db.sql_runner import QueryExecutionResult, ResourceLimitStatus

    timeout_stub = QueryExecutionResult(
        status="timeout",
        dataframe=pd.DataFrame(),
        columns=(),
        row_count=0,
        row_limit=100,
        is_truncated=False,
        execution_ms=10_005.0,
        error_message="Query exceeded the 10.0-second execution timeout and was cancelled safely.",
        statement_type="SELECT",
        resource_limits=ResourceLimitStatus(
            applied={},
            unsupported=("SQLITE_LIMIT_LENGTH",),
            mismatched={"SQLITE_LIMIT_COLUMN": (100, 2000)},
        ),
    )
    with patch("src.pages.sql_explorer.execute_readonly_sql", return_value=timeout_stub):
        at.text_area(key="sql_editor_text").set_value("SELECT 1 AS a").run()
        at.button(key="sql_run_btn").click().run()
    assert len(at.exception) == 0
    assert at.session_state["sql_last_result"].status == "timeout"
    # Unverified / mismatched resource-limit notice surfaced transparently
    md_blob = "\n".join(m.value for m in at.markdown)
    assert "SQLITE_LIMIT_LENGTH" in md_blob
    assert "SQLITE_LIMIT_COLUMN" in md_blob
    assert "timeout" in md_blob.lower()

    # 5. Schema Explorer interaction: switch object and insert preview SELECT
    at.selectbox(key="sql_schema_select").select_index(1).run()
    schema_btn = next(b for b in at.button if b.key and b.key.startswith("schema_preview_"))
    selected_obj_name = schema_btn.key.replace("schema_preview_", "", 1)
    schema_btn.click().run()
    assert len(at.exception) == 0
    assert f"FROM {selected_obj_name}" in at.session_state["sql_editor_text"]
    assert at.session_state["sql_active_starter_id"] is None

    # 6. Starter Queries filter + Load Query into Editor + Clear Editor
    at.selectbox(key="sql_starter_cat").select("Customers").run()
    load_btn = next(b for b in at.button if b.key and b.key.startswith("load_starter_"))
    expected_starter_id = load_btn.key.replace("load_starter_", "", 1)
    load_btn.click().run()
    assert len(at.exception) == 0
    assert at.session_state["sql_active_starter_id"] == expected_starter_id

    at.button(key="sql_clear_btn").click().run()
    assert at.session_state["sql_editor_text"] == ""
    assert at.session_state["sql_active_starter_id"] is None

    # 7. Query history 25-entry cap (newest first, oldest evicted) & Clear History
    at.text_area(key="sql_editor_text").set_value("SELECT 1 AS ping").run()
    for i in range(27):
        at.text_area(key="sql_editor_text").set_value(f"SELECT {i} AS seq").run()
        at.button(key="sql_run_btn").click().run()
    assert len(at.exception) == 0
    hist = at.session_state["sql_history"]
    assert len(hist) == 25
    assert "SELECT 26 AS seq" in hist[0]["sql"]
    assert all("SELECT 0 AS seq" not in item["sql"] for item in hist)

    at.button(key="sql_clear_hist").click().run()
    assert len(at.exception) == 0
    assert at.session_state["sql_history"] == []


def test_app_py_registers_all_six_pages_including_business_insights() -> None:
    from config import BASE_DIR

    app_text = (BASE_DIR / "app.py").read_text(encoding="utf-8")
    for expected_title, expected_path in (
        ("Executive Overview", "overview"),
        ("Customer Intelligence", "customers"),
        ("Product Performance", "products"),
        ("Cohort Retention", "cohorts"),
        ("SQL Analytics & Data Explorer", "sql-workbench"),
        ("Business Insights & Recommendations", "insights"),
    ):
        assert expected_title in app_text
        assert f'url_path="{expected_path}"' in app_text


def test_streamlit_apptest_page_6_business_insights_controls_and_states() -> None:
    if not repository.is_database_ready(DB_PATH):
        return

    from config import DEFAULT_INSIGHT_THRESHOLDS

    def _run_page_6(
        start_override: str | None = None,
        countries_override: tuple[str, ...] | None = None,
        include_non_product: bool = False,
    ) -> None:
        from config import DB_PATH as _DB
        from src.db import repository as _repo
        from src.pages import business_insights as _p6
        from src.ui.state import ActiveFilters as _AF

        batch = _repo.get_active_batch(_DB)
        opts = _repo.get_filter_options(_DB)
        flt = _AF(
            batch_id=int(batch["batch_id"]),
            start_date=start_override or opts.min_date,
            end_date=opts.max_date,
            market_mode="All Markets" if countries_override is None else "Custom",
            countries=countries_override,
            include_non_product=include_non_product,
        )
        _p6.render(flt, _DB)

    # 1. Baseline real-UCI load
    at = AppTest.from_function(_run_page_6, default_timeout=90)
    at.run()
    assert len(at.exception) == 0, f"Unexpected exceptions on Page 6: {at.exception}"
    assert len(at.error) == 0, f"Unexpected errors on Page 6: {at.error}"

    # Verify strictly 7 editable threshold inputs initialized from DEFAULT_INSIGHT_THRESHOLDS
    th_keys = [f"p6_th_{k}" for k in DEFAULT_INSIGHT_THRESHOLDS]
    assert len(th_keys) == 7
    for k, default_val in DEFAULT_INSIGHT_THRESHOLDS.items():
        assert at.session_state[f"p6_th_{k}"] == float(default_val)

    # Verify both download buttons exist
    dl_keys = {b.key for b in at.get("download_button")}
    assert "p6_export_csv" in dl_keys
    assert "p6_export_xlsx" in dl_keys

    # Verify all 4 KPI labels and baseline disclosure banners appear
    md_text = "\n".join(m.value for m in at.markdown)
    for expected_label in (
        "Rules Evaluated",
        "Warning",
        "Info",
        "Healthy / Skipped",
        "Observed Fact (Evidence)",
        "Recommended Action",
        "R01_GEO_CONCENTRATION",
        "R14_CANCELLATION_OUTLIER_CONC",
    ):
        assert expected_label in md_text, f"Missing '{expected_label}' on Page 6"

    # Regression check: no blank/indented lines inside insight-card HTML (prevents raw <pre><code> blocks)
    card_blocks = [m.value for m in at.markdown if 'class="rip-insight-card"' in m.value]
    assert len(card_blocks) == 16
    assert all("\n" not in blk for blk in card_blocks)

    # 2. Adjusting a threshold updates rendered warning status dynamically (R01: 85.14% < 95.0% -> Healthy)
    at.number_input(key="p6_th_country_concentration_pct").set_value(95.0).run()
    assert len(at.exception) == 0
    assert at.session_state["p6_th_country_concentration_pct"] == 95.0
    md_after = "\n".join(m.value for m in at.markdown)
    assert "85.14% of revenue (&lt; 95.0% threshold)" in md_after or "85.14% of revenue (< 95.0% threshold)" in md_after

    # 3. Reset button restores all 7 thresholds cleanly
    at.button(key="p6_reset_thresholds").click().run()
    assert len(at.exception) == 0
    for k, default_val in DEFAULT_INSIGHT_THRESHOLDS.items():
        assert at.session_state[f"p6_th_{k}"] == float(default_val)

    # 4. Local filters narrow displayed cards without hiding top KPI strip
    at.multiselect(key="p6_filter_statuses").set_value(["Warning"]).run()
    assert len(at.exception) == 0
    md_warn = "\n".join(m.value for m in at.markdown)
    assert "Showing 4 of 16 rules" in md_warn
    assert "R01_GEO_CONCENTRATION" in md_warn
    assert "R10_TOP_PRODUCT_CONCENTRATION" not in md_warn
    assert "Rules Evaluated" in md_warn

    # 5. Positive-only + Category filter -> R06 only
    at.multiselect(key="p6_filter_statuses").set_value(["Info"]).run()
    at.multiselect(key="p6_filter_categories").set_value(["Customers & Retention"]).run()
    at.toggle(key="p6_positive_only").set_value(True).run()
    assert len(at.exception) == 0
    md_pos = "\n".join(m.value for m in at.markdown)
    assert "Showing 1 of 16 rules" in md_pos
    assert "R06_REPEAT_ENGINE" in md_pos

    # 6. Local filter matching zero rules renders clean empty state
    at.text_input(key="p6_keyword").set_value("__NO_SUCH_RULE__").run()
    assert len(at.exception) == 0
    assert any("No Insights Match Local Filters" in m.value for m in at.markdown)

    # 7. Global empty-country scope renders clean empty state without errors
    def _run_page_6_empty() -> None:
        from config import DB_PATH as _DB
        from src.db import repository as _repo
        from src.pages import business_insights as _p6
        from src.ui.state import ActiveFilters as _AF

        batch = _repo.get_active_batch(_DB)
        opts = _repo.get_filter_options(_DB)
        flt = _AF(
            batch_id=int(batch["batch_id"]),
            start_date=opts.min_date,
            end_date=opts.max_date,
            market_mode="Custom",
            countries=(),
            include_non_product=False,
        )
        _p6.render(flt, _DB)

    at_empty = AppTest.from_function(_run_page_6_empty, default_timeout=90)
    at_empty.run()
    assert len(at_empty.exception) == 0
    assert any("No Transactions Match Active Filters" in m.value for m in at_empty.markdown)

    # 8. Truncated start date + include_non_product=True surface both amber banners
    def _run_page_6_caveats() -> None:
        from config import DB_PATH as _DB
        from src.db import repository as _repo
        from src.pages import business_insights as _p6
        from src.ui.state import ActiveFilters as _AF

        batch = _repo.get_active_batch(_DB)
        opts = _repo.get_filter_options(_DB)
        flt = _AF(
            batch_id=int(batch["batch_id"]),
            start_date="2011-06-01",
            end_date=opts.max_date,
            market_mode="All Markets",
            countries=None,
            include_non_product=True,
        )
        _p6.render(flt, _DB)

    at_cav = AppTest.from_function(_run_page_6_caveats, default_timeout=90)
    at_cav.run()
    assert len(at_cav.exception) == 0
    md_cav = "\n".join(m.value for m in at_cav.markdown)
    assert "Window-scoped cohorts" in md_cav
    assert "Non-product codes included" in md_cav
