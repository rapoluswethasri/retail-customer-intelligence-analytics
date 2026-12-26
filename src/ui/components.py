"""Reusable Streamlit UI components for the white-and-green SaaS layout."""

from __future__ import annotations

import html
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    DB_PATH,
    EXCLUSION_CANCELLATION_DISCLOSURE,
    MAX_EXCEL_EXPORT_ROWS,
    RAW_DATA_DIR,
    UCI_DATASET_URL,
)
from src.data.loader import download_uci_dataset, list_raw_files, save_uploaded_file
from src.db import repository
from src.ui.state import (
    ActiveFilters,
    OnboardingOutcome,
    cached_active_batch,
    cached_filter_options,
    clear_all_data_caches,
    init_filter_defaults,
    reset_global_filters,
    run_safe_onboarding_pipeline,
)
from src.utils.exports import (
    build_excel_workbook,
    check_excel_row_limits,
    dataframe_to_csv_bytes,
)
from src.utils.formatting import format_int, format_pct

PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent top page title and active-scope subtitle."""
    st.markdown(
        f"""
        <div class="rip-page-header">
            <h1 class="rip-page-title">{html.escape(title)}</h1>
            <p class="rip-page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str = "") -> None:
    """Render a compact section heading with optional muted caption."""
    cap_html = f'<p class="rip-section-caption">{html.escape(caption)}</p>' if caption else ""
    st.markdown(
        f'<div class="rip-section-title">{html.escape(title)}</div>{cap_html}',
        unsafe_allow_html=True,
    )


def _build_kpi_card_html(
    label: str,
    value: str,
    sublabel: str = "",
    variant: str = "default",
    help_text: str | None = None,
) -> str:
    """Return single-line HTML for a KPI card (safe from CommonMark blank-line exits)."""
    cls = "rip-kpi-card"
    if variant in {"compact", "warning", "danger"}:
        cls += f" {variant}"
    sub_html = f'<div class="rip-kpi-sub">{html.escape(sublabel)}</div>' if sublabel else ""
    title_attr = f' title="{html.escape(help_text)}"' if help_text else ""
    return (
        f'<div class="{cls}"{title_attr}>'
        f'<div class="rip-kpi-label">{html.escape(label)}</div>'
        f'<div class="rip-kpi-value">{html.escape(value)}</div>'
        f'{sub_html}'
        f'</div>'
    )


def render_kpi_card(
    label: str,
    value: str,
    sublabel: str = "",
    variant: str = "default",
    help_text: str | None = None,
) -> None:
    """Render a styled white-and-green SaaS KPI card."""
    st.markdown(
        _build_kpi_card_html(label, value, sublabel=sublabel, variant=variant, help_text=help_text),
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[dict[str, Any]], compact_row: bool = False) -> None:
    """Render a responsive equal-height grid row of KPI cards."""
    if not cards:
        return
    cols = len(cards)
    grid_cls = "rip-kpi-grid compact-row" if compact_row else "rip-kpi-grid"
    cards_html = "".join(
        _build_kpi_card_html(
            label=str(card["label"]),
            value=str(card["value"]),
            sublabel=str(card.get("sublabel", "")),
            variant=str(card.get("variant", "default")),
            help_text=card.get("help_text"),
        )
        for card in cards
    )
    st.markdown(
        f'<div class="{grid_cls}" style="--rip-kpi-cols:{cols};">{cards_html}</div>',
        unsafe_allow_html=True,
    )


def render_disclosure_banner(text: str, tone: str = "info") -> None:
    """Render a left-accented disclosure/callout banner ('info' or 'amber')."""
    cls = "rip-banner amber" if tone == "amber" else "rip-banner info"
    st.markdown(f'<div class="{cls}">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_banner_pair(
    left_text: str,
    right_text: str,
    left_tone: str = "info",
    right_tone: str = "info",
) -> None:
    """Render two side-by-side equal-height disclosure banners (stacks cleanly on narrow screens)."""
    left_cls = "rip-banner amber" if left_tone == "amber" else "rip-banner info"
    right_cls = "rip-banner amber" if right_tone == "amber" else "rip-banner info"
    st.markdown(
        f'<div class="rip-banner-grid">'
        f'<div class="{left_cls}">{html.escape(left_text)}</div>'
        f'<div class="{right_cls}">{html.escape(right_text)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_partial_month_notice(partial_months: tuple[str, ...]) -> None:
    """Highlight incomplete final month(s) when present inside the active filter range."""
    if not partial_months:
        return
    months_str = ", ".join(partial_months)
    render_disclosure_banner(
        f"Incomplete period notice: {months_str} does not contain a full calendar month of data. "
        "It is highlighted in amber on the trend chart and excluded from MoM growth comparisons, "
        "3-month rolling averages, and peak/trough complete-month rankings.",
        tone="amber",
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a clean empty-state card when active filters return no rows."""
    st.markdown(
        f"""
        <div class="rip-empty-state">
            <div class="rip-empty-title">{html.escape(title)}</div>
            <div class="rip-empty-text">{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_filter_count_badge(text: str) -> None:
    """Display a subtle pill badge showing active row/customer counts."""
    st.markdown(f'<div class="rip-filter-count">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_export_toolbar(
    csv_df: pd.DataFrame,
    csv_filename: str,
    excel_sheets: Mapping[str, pd.DataFrame],
    excel_filename: str,
    metadata: Mapping[str, Any] | None = None,
    currency_cols: tuple[str, ...] = (),
    pct_cols: tuple[str, ...] = (),
    int_cols: tuple[str, ...] = (),
    key_prefix: str = "export",
) -> None:
    """Render CSV and styled Excel download buttons with explicit 50K data-row-per-sheet guard."""
    oversized = check_excel_row_limits(excel_sheets, max_data_rows=MAX_EXCEL_EXPORT_ROWS)
    col_csv, col_xlsx = st.columns(2)

    with col_csv:
        csv_bytes = dataframe_to_csv_bytes(csv_df)
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name=csv_filename,
            mime="text/csv",
            key=f"{key_prefix}_csv",
            width="stretch",
        )

    with col_xlsx:
        if oversized:
            st.button(
                label="Excel Limit Exceeded",
                disabled=True,
                key=f"{key_prefix}_xlsx_disabled",
                width="stretch",
                help=(
                    f"Excel export supports up to {MAX_EXCEL_EXPORT_ROWS:,} data rows per worksheet "
                    "(excluding the 1 header row). Use CSV for complete exports."
                ),
            )
        else:
            try:
                xlsx_bytes = build_excel_workbook(
                    sheets=excel_sheets,
                    metadata=metadata,
                    currency_cols=currency_cols,
                    pct_cols=pct_cols,
                    int_cols=int_cols,
                )
                st.download_button(
                    label="Download Excel (.xlsx)",
                    data=xlsx_bytes,
                    file_name=excel_filename,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"{key_prefix}_xlsx",
                    width="stretch",
                )
            except Exception as exc:
                st.warning(f"Excel export unavailable: {exc}")

    if oversized:
        details = ", ".join(f"'{name}' ({rows:,} data rows)" for name, rows in oversized)
        st.warning(
            f"Excel export disabled to prevent truncation: {details} exceeds the limit of "
            f"{MAX_EXCEL_EXPORT_ROWS:,} data rows per worksheet (excluding 1 header row). "
            "Please use **Download CSV** for the full dataset."
        )


def render_onboarding_outcome(outcome: OnboardingOutcome) -> None:
    """Display transparent split statuses for validation, ingestion, and baseline RFM."""
    report = outcome.validation_report
    if not report.is_valid:
        st.error(f"Validation failed: {'; '.join(report.errors)}")
        return

    if outcome.cleaning_summary is not None:
        s = outcome.cleaning_summary
        st.caption(
            f"Validated & cleaned: {s.raw_row_count:,} raw → {s.valid_row_count:,} valid sales "
            f"+ {s.excluded_row_count:,} excluded audit rows."
        )

    if not outcome.ingestion_succeeded:
        st.error(f"Dataset Ingestion: Failed — {outcome.ingestion_error}")
        return

    res = outcome.ingestion_result
    assert res is not None
    st.success(
        f"Dataset Ingestion: Succeeded ({res.status}) — batch #{res.batch_id}, "
        f"{res.source_filename} ({res.valid_row_count:,} valid, {res.excluded_row_count:,} excluded)."
    )
    if outcome.cache_invalidated:
        st.caption("Application data caches were invalidated after ingestion.")

    if outcome.rfm_succeeded:
        st.success(
            f"Baseline RFM Snapshot: Succeeded — persisted {outcome.rfm_rows_saved:,} identified customers."
        )
    else:
        st.warning(
            f"Baseline RFM Snapshot: Failed — {outcome.rfm_error}. "
            "The dataset ingestion itself succeeded and the database remains valid; "
            "Page 2 (Customer Intelligence) still computes RFM dynamically from transactions."
        )


def render_onboarding_screen(db_path: Path = DB_PATH) -> None:
    """Render first-run setup UI with One-Click UCI Download and Manual CSV/XLSX Upload."""
    render_page_header(
        APP_TITLE,
        "No active SQLite dataset detected. Provision the UCI Online Retail dataset to begin.",
    )
    render_disclosure_banner(EXCLUSION_CANCELLATION_DISCLOSURE, tone="info")

    already_ready = repository.is_database_ready(db_path=db_path)
    confirm_replace = False
    if already_ready:
        active = repository.get_active_batch(db_path=db_path)
        st.warning(
            f"An active dataset is already loaded ({active['source_filename'] if active else 'unknown'}). "
            "Confirm explicitly below before replacing it."
        )
        confirm_replace = st.checkbox(
            "I confirm replacing the currently active dataset.",
            value=False,
            key="onboard_confirm_replace",
        )

    col_uci, col_upload = st.columns(2, gap="large")
    with col_uci:
        render_section_header(
            "Option 1 — One-Click UCI Download",
            f"Downloads the official Online Retail dataset (ID 352) from {UCI_DATASET_URL}.",
        )
        if st.button("Download & Ingest UCI Dataset", type="primary", width="stretch"):
            if already_ready and not confirm_replace:
                st.error("Please tick the confirmation checkbox before replacing the active dataset.")
            else:
                with st.spinner("Downloading, validating, cleaning, and persisting into SQLite..."):
                    try:
                        raw_path = download_uci_dataset(dest_dir=RAW_DATA_DIR)
                        outcome = run_safe_onboarding_pipeline(
                            raw_file_path=raw_path,
                            db_path=db_path,
                            confirm_replace=confirm_replace,
                            clear_cache_fn=clear_all_data_caches,
                        )
                        render_onboarding_outcome(outcome)
                        if outcome.ingestion_succeeded and outcome.rfm_succeeded:
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Automatic download failed: {exc}")

    with col_upload:
        render_section_header(
            "Option 2 — Manual CSV / XLSX Upload",
            "Offline fallback: upload Online Retail.xlsx or a matching 8-column CSV (max 200 MB).",
        )
        uploaded = st.file_uploader(
            "Choose a .csv or .xlsx file",
            type=["csv", "xlsx"],
            key="onboard_file_uploader",
        )
        if uploaded is not None and st.button("Validate & Ingest Uploaded File", width="stretch"):
            if already_ready and not confirm_replace:
                st.error("Please tick the confirmation checkbox before replacing the active dataset.")
            else:
                with st.spinner("Saving, validating, cleaning, and persisting into SQLite..."):
                    try:
                        raw_path = save_uploaded_file(
                            uploaded_name=uploaded.name,
                            data=uploaded.getvalue(),
                            dest_dir=RAW_DATA_DIR,
                        )
                        outcome = run_safe_onboarding_pipeline(
                            raw_file_path=raw_path,
                            db_path=db_path,
                            confirm_replace=confirm_replace,
                            clear_cache_fn=clear_all_data_caches,
                        )
                        render_onboarding_outcome(outcome)
                        if outcome.ingestion_succeeded and outcome.rfm_succeeded:
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Upload ingestion failed: {exc}")

    local_files = list_raw_files(RAW_DATA_DIR)
    if local_files:
        st.divider()
        render_section_header(
            "Detected Local Raw File(s)",
            "Found existing file(s) inside data/raw/ ready to ingest without re-downloading.",
        )
        selected = st.selectbox(
            "Select raw file",
            options=local_files,
            format_func=lambda p: f"{p.name} ({p.stat().st_size / (1024 * 1024):.1f} MB)",
            key="onboard_local_select",
        )
        if st.button("Validate & Ingest Selected Local File", width="stretch"):
            if already_ready and not confirm_replace:
                st.error("Please tick the confirmation checkbox before replacing the active dataset.")
            else:
                with st.spinner(f"Loading, validating, cleaning, and persisting {selected.name}..."):
                    outcome = run_safe_onboarding_pipeline(
                        raw_file_path=selected,
                        db_path=db_path,
                        confirm_replace=confirm_replace,
                        clear_cache_fn=clear_all_data_caches,
                    )
                    render_onboarding_outcome(outcome)
                    if outcome.ingestion_succeeded and outcome.rfm_succeeded:
                        st.rerun()


def render_global_sidebar(db_path: Path = DB_PATH) -> ActiveFilters | None:
    """Render brand header, persistent global filters, and dataset freshness summary."""
    db_path_str = str(Path(db_path).resolve())
    batch = cached_active_batch(db_path_str)
    if batch is None:
        return None

    batch_id = int(batch["batch_id"])
    options = cached_filter_options(batch_id, db_path_str)
    init_filter_defaults(options)

    with st.sidebar:
        st.markdown(
            f"""
            <div class="rip-brand">
                <p class="rip-brand-title">{html.escape(APP_TITLE)}</p>
                <p class="rip-brand-sub">{html.escape(APP_SUBTITLE)}</p>
                <span class="rip-badge">SQLite Active · {format_int(options.total_valid_rows)} rows</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Global Filters**")
        min_d = date.fromisoformat(options.min_date) if options.min_date else date(2010, 12, 1)
        max_d = date.fromisoformat(options.max_date) if options.max_date else date(2011, 12, 9)

        date_val = st.date_input(
            "Date Range",
            min_value=min_d,
            max_value=max_d,
            key="flt_date_range",
            help="Inclusive start and end dates (uses half-open upper bound at next-day midnight).",
        )
        if isinstance(date_val, tuple) and len(date_val) == 2:
            start_d, end_d = date_val
        elif isinstance(date_val, tuple) and len(date_val) == 1:
            start_d = end_d = date_val[0]
        else:
            start_d = end_d = date_val

        market_mode = st.radio(
            "Market Scope",
            options=["All Markets", "United Kingdom Only", "International (Ex-UK)", "Custom"],
            key="flt_market_mode",
        )

        if market_mode == "All Markets":
            countries_tuple: tuple[str, ...] | None = None
        elif market_mode == "United Kingdom Only":
            countries_tuple = ("United Kingdom",)
        elif market_mode == "International (Ex-UK)":
            countries_tuple = tuple(c for c in options.countries if c != "United Kingdom")
        else:
            selected_countries = st.multiselect(
                "Select Countries",
                options=list(options.countries),
                key="flt_countries",
            )
            countries_tuple = tuple(selected_countries)

        include_non_product = st.toggle(
            "Include Non-Product Codes",
            key="flt_include_non_product",
            help="Includes POST, DOT, M, D, BANK CHARGES, etc. Excluded by default for clean KPIs.",
        )

        st.button(
            "Reset Global Filters",
            on_click=reset_global_filters,
            args=(options,),
            width="stretch",
        )

        guest_pct = (
            100.0 * options.guest_rows / options.total_valid_rows
            if options.total_valid_rows > 0
            else 0.0
        )
        st.divider()
        st.caption(
            f"**Dataset:** {batch['source_filename']}  \n"
            f"**Window:** {options.min_date} → {options.max_date}  \n"
            f"**Guest rows in DB:** {format_int(options.guest_rows)} ({format_pct(guest_pct)})  \n"
            f"**Non-product rows:** {format_int(options.non_product_rows)}  \n"
            f"**Ingested (UTC):** {batch['ingested_at']}"
        )

    return ActiveFilters(
        batch_id=batch_id,
        start_date=start_d.isoformat(),
        end_date=end_d.isoformat(),
        market_mode=market_mode,
        countries=countries_tuple,
        include_non_product=bool(include_non_product),
    )


def format_scope_subtitle(filters: ActiveFilters) -> str:
    """Build a crisp subtitle describing the currently active global filters."""
    if filters.countries is None:
        market_label = "All Markets"
    elif len(filters.countries) == 0:
        market_label = "No Countries Selected"
    elif len(filters.countries) <= 2:
        market_label = ", ".join(filters.countries)
    else:
        market_label = f"{len(filters.countries)} Selected Countries"
    np_label = "Incl. Non-Product Codes" if filters.include_non_product else "Product Sales Only"
    return f"Scope: {filters.start_date} to {filters.end_date} · {market_label} · {np_label}"
