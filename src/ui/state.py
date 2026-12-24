"""Global filter state, cached M3/M4 data loaders, and safe onboarding pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import DB_PATH
from src.analytics import cohort, metrics, rfm
from src.data.cleaner import CleaningSummary, clean_retail_dataframe
from src.data.loader import compute_file_sha256, load_raw_dataframe
from src.data.validator import ValidationReport, validate_raw_dataframe
from src.db import repository


@dataclass(frozen=True)
class ActiveFilters:
    """Immutable snapshot of the user's global sidebar filters."""

    batch_id: int
    start_date: str
    end_date: str
    market_mode: str
    countries: tuple[str, ...] | None  # None means all countries (no SQL IN filter needed)
    include_non_product: bool


@dataclass(frozen=True)
class MetricsBundle:
    """Cached bundle of store-level and product-level M4 analytics."""

    kpis: metrics.ExecutiveKPIs
    monthly: pd.DataFrame
    peak_month: dict[str, Any] | None
    trough_month: dict[str, Any] | None
    country: pd.DataFrame
    uk_split: pd.DataFrame
    products: pd.DataFrame
    demand_heatmap: pd.DataFrame
    exclusion_audit: dict[str, Any]
    top_cancelled_skus: pd.DataFrame


@dataclass(frozen=True)
class OnboardingOutcome:
    """Explicit split status for dataset ingestion vs. baseline RFM snapshot persistence."""

    validation_report: ValidationReport
    cleaning_summary: CleaningSummary | None
    ingestion_succeeded: bool
    ingestion_result: repository.IngestionResult | None
    ingestion_error: str | None
    cache_invalidated: bool
    rfm_succeeded: bool
    rfm_rows_saved: int
    rfm_error: str | None


def run_safe_onboarding_pipeline(
    raw_file_path: Path,
    db_path: Path = DB_PATH,
    confirm_replace: bool = False,
    force_replace: bool = False,
    clear_cache_fn: Any | None = None,
) -> OnboardingOutcome:
    """Validate, clean, safely ingest, invalidate caches, and persist baseline RFM independently.

    Guarantees:
      - Invalid raw datasets stop before cleaning or ingestion.
      - Existing active databases are never replaced unless confirm_replace=True.
      - Ingestion status and baseline RFM status are reported independently if RFM fails
        after ingestion succeeds.
    """
    raw_df = load_raw_dataframe(raw_file_path)
    report = validate_raw_dataframe(raw_df)
    if not report.is_valid:
        return OnboardingOutcome(
            validation_report=report,
            cleaning_summary=None,
            ingestion_succeeded=False,
            ingestion_result=None,
            ingestion_error="; ".join(report.errors),
            cache_invalidated=False,
            rfm_succeeded=False,
            rfm_rows_saved=0,
            rfm_error=None,
        )

    cleaned = clean_retail_dataframe(raw_df)

    if repository.is_database_ready(db_path=db_path) and not confirm_replace:
        return OnboardingOutcome(
            validation_report=report,
            cleaning_summary=cleaned.summary,
            ingestion_succeeded=False,
            ingestion_result=None,
            ingestion_error=(
                "An active dataset already exists. Explicit confirmation is required to replace it."
            ),
            cache_invalidated=False,
            rfm_succeeded=False,
            rfm_rows_saved=0,
            rfm_error=None,
        )

    sha256 = compute_file_sha256(raw_file_path)
    try:
        ingest_res = repository.ingest_cleaned_dataset(
            cleaned=cleaned,
            source_filename=raw_file_path.name,
            file_sha256=sha256,
            db_path=db_path,
            force_replace=force_replace,
        )
    except Exception as exc:
        return OnboardingOutcome(
            validation_report=report,
            cleaning_summary=cleaned.summary,
            ingestion_succeeded=False,
            ingestion_result=None,
            ingestion_error=str(exc),
            cache_invalidated=False,
            rfm_succeeded=False,
            rfm_rows_saved=0,
            rfm_error=None,
        )

    cache_cleared = False
    if clear_cache_fn is not None:
        clear_cache_fn()
        cache_cleared = True

    # Compute & persist baseline RFM independently (overwrite=False per M5 safety spec)
    try:
        baseline_tx = repository.load_transactions(db_path=db_path, include_non_product=False)
        rfm_res = rfm.compute_rfm_analysis(baseline_tx)
        if rfm_res.rfm_table.empty:
            raise ValueError("No identified valid transactions available to compute baseline RFM.")
        saved_rows = repository.save_customer_rfm(
            rfm_res.rfm_table,
            db_path=db_path,
            overwrite=False,
        )
        return OnboardingOutcome(
            validation_report=report,
            cleaning_summary=cleaned.summary,
            ingestion_succeeded=True,
            ingestion_result=ingest_res,
            ingestion_error=None,
            cache_invalidated=cache_cleared,
            rfm_succeeded=True,
            rfm_rows_saved=saved_rows,
            rfm_error=None,
        )
    except Exception as exc:
        return OnboardingOutcome(
            validation_report=report,
            cleaning_summary=cleaned.summary,
            ingestion_succeeded=True,
            ingestion_result=ingest_res,
            ingestion_error=None,
            cache_invalidated=cache_cleared,
            rfm_succeeded=False,
            rfm_rows_saved=0,
            rfm_error=str(exc),
        )


def clear_all_data_caches() -> None:
    """Clear Streamlit data caches immediately after a successful dataset change."""
    st.cache_data.clear()


@st.cache_data(show_spinner=False)
def cached_active_batch(db_path_str: str) -> dict[str, Any] | None:
    return repository.get_active_batch(Path(db_path_str))


@st.cache_data(show_spinner=False)
def cached_filter_options(batch_id: int, db_path_str: str) -> repository.FilterOptions:
    _ = batch_id
    return repository.get_filter_options(Path(db_path_str))


@st.cache_data(show_spinner=False)
def cached_transactions(
    batch_id: int,
    db_path_str: str,
    start_date: str,
    end_date: str,
    countries_tuple: tuple[str, ...] | None,
    include_non_product: bool,
) -> pd.DataFrame:
    _ = batch_id
    countries_arg = list(countries_tuple) if countries_tuple is not None else None
    return repository.load_transactions(
        db_path=Path(db_path_str),
        start_date=start_date,
        end_date=end_date,
        countries=countries_arg,
        include_non_product=include_non_product,
    )


@st.cache_data(show_spinner=False)
def cached_scoped_exclusions(
    batch_id: int,
    db_path_str: str,
    start_date: str,
    end_date: str,
    countries_tuple: tuple[str, ...] | None,
    include_non_product: bool,
) -> pd.DataFrame:
    _ = batch_id
    countries_arg = list(countries_tuple) if countries_tuple is not None else None
    return repository.load_excluded_transactions(
        db_path=Path(db_path_str),
        start_date=start_date,
        end_date=end_date,
        countries=countries_arg,
        include_non_product=include_non_product,
    )


@st.cache_data(show_spinner=False)
def cached_exclusion_summary(batch_id: int, db_path_str: str) -> pd.DataFrame:
    _ = batch_id
    return repository.get_exclusion_summary(Path(db_path_str))


@st.cache_data(show_spinner=False)
def cached_metrics_bundle(
    batch_id: int,
    db_path_str: str,
    start_date: str,
    end_date: str,
    countries_tuple: tuple[str, ...] | None,
    include_non_product: bool,
) -> MetricsBundle:
    tx_df = cached_transactions(
        batch_id, db_path_str, start_date, end_date, countries_tuple, include_non_product
    )
    excl_df = cached_scoped_exclusions(
        batch_id, db_path_str, start_date, end_date, countries_tuple, include_non_product
    )
    total_rev = float(tx_df["line_revenue"].sum()) if not tx_df.empty else 0.0
    audit = metrics.compute_exclusion_audit_summary(excl_df, valid_revenue=total_rev)
    kpis = metrics.compute_executive_kpis(
        tx_df,
        cancelled_value=audit["cancelled_value"],
        cancelled_invoice_count=audit["cancelled_invoice_count"],
    )
    monthly = metrics.compute_monthly_trends(tx_df)
    peak_m, trough_m = metrics.get_peak_and_trough_complete_months(monthly)
    return MetricsBundle(
        kpis=kpis,
        monthly=monthly,
        peak_month=peak_m,
        trough_month=trough_m,
        country=metrics.compute_country_performance(tx_df),
        uk_split=metrics.compute_uk_vs_international(tx_df),
        products=metrics.compute_product_performance(tx_df),
        demand_heatmap=metrics.compute_demand_heatmap(tx_df),
        exclusion_audit=audit,
        top_cancelled_skus=metrics.compute_top_cancelled_skus(excl_df, top_n=10),
    )


@st.cache_data(show_spinner=False)
def cached_rfm_result(
    batch_id: int,
    db_path_str: str,
    start_date: str,
    end_date: str,
    countries_tuple: tuple[str, ...] | None,
    include_non_product: bool,
) -> rfm.RFMResult:
    tx_df = cached_transactions(
        batch_id, db_path_str, start_date, end_date, countries_tuple, include_non_product
    )
    return rfm.compute_rfm_analysis(tx_df)


@st.cache_data(show_spinner=False)
def cached_cohort_result(
    batch_id: int,
    db_path_str: str,
    start_date: str,
    end_date: str,
    countries_tuple: tuple[str, ...] | None,
    include_non_product: bool,
    dataset_min_date: str | None,
    dataset_max_date: str | None,
) -> cohort.CohortAnalysisResult:
    tx_df = cached_transactions(
        batch_id, db_path_str, start_date, end_date, countries_tuple, include_non_product
    )
    return cohort.compute_cohort_analysis(
        tx_df=tx_df,
        start_date=start_date,
        end_date=end_date,
        dataset_min_date=dataset_min_date,
        dataset_max_date=dataset_max_date,
    )


def init_filter_defaults(options: repository.FilterOptions) -> None:
    """Initialize global sidebar filter keys in st.session_state once."""
    if options.min_date and options.max_date:
        min_d = date.fromisoformat(options.min_date)
        max_d = date.fromisoformat(options.max_date)
        if "flt_date_range" not in st.session_state:
            st.session_state["flt_date_range"] = (min_d, max_d)
    if "flt_market_mode" not in st.session_state:
        st.session_state["flt_market_mode"] = "All Markets"
    if "flt_countries" not in st.session_state:
        st.session_state["flt_countries"] = list(options.countries)
    if "flt_include_non_product" not in st.session_state:
        st.session_state["flt_include_non_product"] = False


def reset_global_filters(options: repository.FilterOptions) -> None:
    """Reset all global sidebar filters back to clean dataset defaults."""
    if options.min_date and options.max_date:
        st.session_state["flt_date_range"] = (
            date.fromisoformat(options.min_date),
            date.fromisoformat(options.max_date),
        )
    st.session_state["flt_market_mode"] = "All Markets"
    st.session_state["flt_countries"] = list(options.countries)
    st.session_state["flt_include_non_product"] = False
