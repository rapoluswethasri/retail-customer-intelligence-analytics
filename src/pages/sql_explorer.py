"""Page 5: SQL Analytics & Data Explorer (Read-Only Workbench)."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import (
    ANALYTICAL_QUERIES_PATH,
    COLORS,
    DB_PATH,
    DEFAULT_SQL_ROW_LIMIT,
    MAX_SQL_ROW_LIMIT,
    SQL_TIMEOUT_SECONDS,
)
from src.db.sql_runner import (
    MAX_SQL_BYTES,
    QueryExecutionResult,
    SchemaObjectInfo,
    StarterQuery,
    build_sql_metadata_snippet,
    execute_readonly_sql,
    get_schema_catalog,
    parse_starter_queries,
)
from src.ui.components import (
    render_disclosure_banner,
    render_empty_state,
    render_export_toolbar,
    render_filter_count_badge,
    render_page_header,
    render_section_header,
)
from src.ui.state import ActiveFilters
from src.utils.formatting import format_int

_MAX_HISTORY_ITEMS = 25
_ROW_LIMIT_OPTIONS = (100, 500, 1_000, 5_000, MAX_SQL_ROW_LIMIT)
_DEFAULT_SQL = (
    "SELECT\n"
    "    invoice_month,\n"
    "    revenue,\n"
    "    orders,\n"
    "    identified_customers,\n"
    "    avg_order_value,\n"
    "    guest_revenue_pct,\n"
    "    is_partial_month\n"
    "FROM v_monthly_revenue\n"
    "ORDER BY invoice_month;"
)

# Scoped to Page 5 only (does not alter global styles.py or Pages 1-4)
_PAGE5_SCOPED_CSS = f"""
<style>
    .block-container {{
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        max-width: 1520px;
    }}
    .rip-sql-banner-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        align-items: stretch;
        margin-bottom: 0.9rem;
    }}
    .rip-sql-banner-grid .rip-banner {{
        margin-bottom: 0;
        height: 100%;
        min-height: 76px;
    }}
    .rip-sql-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        align-items: stretch;
        margin-bottom: 0.85rem;
    }}
    .rip-sql-kpi-grid .rip-kpi-card {{
        height: 100%;
        min-height: 92px;
        padding: 0.7rem 0.9rem;
        border-top: 3px solid {COLORS["teal"]};
        background-color: {COLORS["surface"]};
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .rip-sql-kpi-grid .rip-kpi-card.warning {{
        border-top-color: {COLORS["amber"]};
        background-color: #FFFBEB;
    }}
    .rip-sql-kpi-grid .rip-kpi-card.danger {{
        border-top-color: {COLORS["coral"]};
        background-color: #FEF2F2;
    }}
    .rip-sql-kpi-grid .rip-kpi-value {{
        font-size: 1.24rem;
        line-height: 1.2;
        margin: 0.1rem 0;
    }}
    @media (max-width: 900px) {{
        .rip-sql-banner-grid {{
            grid-template-columns: 1fr;
        }}
        .rip-sql-kpi-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
</style>
"""


@st.cache_data(show_spinner=False)
def _cached_starter_queries(sql_path_str: str) -> list[StarterQuery]:
    return parse_starter_queries(Path(sql_path_str))


@st.cache_data(show_spinner=False)
def _cached_schema_catalog(batch_id: int, db_path_str: str) -> list[SchemaObjectInfo]:
    _ = batch_id
    return get_schema_catalog(Path(db_path_str))


def _normalize_sql_for_compare(sql_text: str) -> str:
    return sql_text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _resolve_editor_header(
    current_sql: str,
    active_starter_id: str | None,
    starter_by_id: dict[str, StarterQuery],
) -> tuple[str, str, str | None, bool]:
    """Return (title, subtitle, concepts_caption, is_starter_active) matching current SQL text.

    Never shows a starter query's title or description if the editor SQL has been edited
    or cleared away from that starter's SQL.
    """
    active_starter = starter_by_id.get(active_starter_id) if active_starter_id else None
    if active_starter is not None and _normalize_sql_for_compare(current_sql) == _normalize_sql_for_compare(
        active_starter.sql
    ):
        concepts = "Concepts: " + " · ".join(active_starter.concepts) if active_starter.concepts else None
        return (
            active_starter.title,
            f"{active_starter.category} · {active_starter.description}",
            concepts,
            True,
        )
    return (
        "SQL Query Editor",
        "Custom SQL — write a single read-only SELECT, non-recursive WITH, or VALUES query.",
        None,
        False,
    )


def _render_equal_banners(left_text: str, right_text: str) -> None:
    """Render two equal-height responsive disclosure banners side by side."""
    st.markdown(
        f"""
        <div class="rip-sql-banner-grid">
            <div class="rip-banner info">{html.escape(left_text)}</div>
            <div class="rip-banner info">{html.escape(right_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_status_kpi_row(cards: list[tuple[str, str, str, str]]) -> None:
    """Render 4 execution-status KPI cards in a single CSS Grid for identical heights across states."""
    parts: list[str] = ['<div class="rip-sql-kpi-grid">']
    for label, value, sublabel, variant in cards:
        cls = "rip-kpi-card"
        if variant in {"compact", "warning", "danger"}:
            cls += f" {variant}"
        parts.append(
            f'<div class="{cls}">'
            f'<div class="rip-kpi-label">{html.escape(label)}</div>'
            f'<div class="rip-kpi-value">{html.escape(value)}</div>'
            f'<div class="rip-kpi-sub">{html.escape(sublabel)}</div>'
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _build_results_column_config(df: pd.DataFrame) -> tuple[dict[str, Any], int]:
    """Compute compact non-truncating column widths preserving every column name and data value.

    Returns (column_config, estimated_total_px).
    """
    config: dict[str, Any] = {}
    total_px = 0
    sample = df.head(200)
    for col in df.columns:
        col_name = str(col)
        header_px = int(len(col_name) * 6.8 + 18)
        if not sample.empty:
            max_val_len = int(sample[col].astype(str).str.len().max())
        else:
            max_val_len = 0
        data_px = int(max_val_len * 7.2 + 18)
        width_px = min(max(header_px, data_px, 60), 260)
        config[col_name] = st.column_config.Column(label=col_name, width=width_px)
        total_px += width_px
    return config, total_px


def _init_workbench_state(starters: list[StarterQuery]) -> None:
    if "sql_editor_text" not in st.session_state:
        if starters:
            st.session_state["sql_editor_text"] = starters[0].sql
            st.session_state["sql_active_starter_id"] = starters[0].query_id
        else:
            st.session_state["sql_editor_text"] = _DEFAULT_SQL
            st.session_state["sql_active_starter_id"] = None
    if "sql_row_limit" not in st.session_state:
        st.session_state["sql_row_limit"] = DEFAULT_SQL_ROW_LIMIT
    if "sql_last_result" not in st.session_state:
        st.session_state["sql_last_result"] = None
    if "sql_last_executed_sql" not in st.session_state:
        st.session_state["sql_last_executed_sql"] = None
    if "sql_last_executed_at" not in st.session_state:
        st.session_state["sql_last_executed_at"] = None
    if "sql_history" not in st.session_state:
        st.session_state["sql_history"] = []


def _load_sql_into_editor(sql_text: str, starter_id: str | None = None) -> None:
    st.session_state["sql_editor_text"] = sql_text
    st.session_state["sql_active_starter_id"] = starter_id


def _clear_editor() -> None:
    st.session_state["sql_editor_text"] = ""
    st.session_state["sql_active_starter_id"] = None


def _clear_history() -> None:
    st.session_state["sql_history"] = []


def _record_history(sql_text: str, result: QueryExecutionResult, executed_at: str) -> None:
    preview = " ".join(sql_text.strip().split())
    if len(preview) > 140:
        preview = preview[:140] + "…"
    entry: dict[str, Any] = {
        "executed_at": executed_at,
        "status": result.status,
        "row_count": result.row_count,
        "execution_ms": round(result.execution_ms, 1),
        "is_truncated": result.is_truncated,
        "preview": preview,
        "sql": sql_text,
        "error_message": result.error_message,
    }
    history: list[dict[str, Any]] = list(st.session_state.get("sql_history", []))
    history.insert(0, entry)
    st.session_state["sql_history"] = history[:_MAX_HISTORY_ITEMS]


def _status_label(status: str) -> str:
    return {
        "succeeded": "Succeeded",
        "blocked": "Blocked",
        "timeout": "Timed Out",
        "error": "Error",
    }.get(status, status.title())


def _status_variant(status: str) -> str:
    if status == "succeeded":
        return "compact"
    if status in {"blocked", "timeout"}:
        return "warning"
    return "danger"


def _format_duration(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    return f"{ms:.1f} ms"


def _run_and_store(sql_text: str, db_path: Path, row_limit: int) -> None:
    executed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with st.spinner("Executing read-only SQL query..."):
        result = execute_readonly_sql(
            sql=sql_text,
            db_path=db_path,
            row_limit=row_limit,
            timeout_seconds=SQL_TIMEOUT_SECONDS,
        )
    st.session_state["sql_last_result"] = result
    st.session_state["sql_last_executed_sql"] = sql_text
    st.session_state["sql_last_executed_at"] = executed_at
    _record_history(sql_text, result, executed_at)


def render(filters: ActiveFilters, db_path: Path = DB_PATH) -> None:
    """Render the read-only SQL Analytics Workbench against the active SQLite database."""
    st.markdown(_PAGE5_SCOPED_CSS, unsafe_allow_html=True)

    db_path_str = str(Path(db_path).resolve())
    starters = _cached_starter_queries(str(ANALYTICAL_QUERIES_PATH.resolve()))
    catalog = _cached_schema_catalog(filters.batch_id, db_path_str)
    _init_workbench_state(starters)

    table_count = sum(1 for obj in catalog if obj.object_type == "table")
    view_count = sum(1 for obj in catalog if obj.object_type == "view")
    render_page_header(
        "SQL Analytics & Data Explorer",
        f"Direct read-only SQLite workbench · {table_count} approved tables · {view_count} analytical views",
    )

    # ---------------- Equal-Height Scope & Read-Only Safety Disclosures ----------------
    _render_equal_banners(
        "Direct database scope: SQL queries run against the full active SQLite database. "
        "Global sidebar filters do not automatically rewrite or filter your SQL statements.",
        "Six-layer read-only protection: permits only single SELECT, non-recursive WITH (CTE), "
        f"and VALUES queries (<= {MAX_SQL_BYTES:,} UTF-8 bytes, {SQL_TIMEOUT_SECONDS:.0f}s timeout, "
        f"max {MAX_SQL_ROW_LIMIT:,} rows). Writes, DDL, PRAGMA, ATTACH, WITH RECURSIVE, and system "
        "catalog reads are blocked.",
    )

    # ---------------- Top Workbench: Editor (Left) + Library & Schema (Right) ----------------
    col_editor, col_side = st.columns([1.35, 1.25], gap="medium")

    starter_by_id = {q.query_id: q for q in starters}
    with col_editor:
        current_editor_sql = str(st.session_state.get("sql_editor_text", ""))
        active_id = st.session_state.get("sql_active_starter_id")
        hdr_title, hdr_sub, hdr_concepts, is_starter_active = _resolve_editor_header(
            current_sql=current_editor_sql,
            active_starter_id=active_id,
            starter_by_id=starter_by_id,
        )
        if not is_starter_active and active_id is not None:
            st.session_state["sql_active_starter_id"] = None

        render_section_header(hdr_title, hdr_sub)
        if hdr_concepts:
            st.caption(hdr_concepts)

        sql_input = st.text_area(
            "SQL Statement",
            key="sql_editor_text",
            height=265,
            label_visibility="collapsed",
            placeholder="SELECT * FROM v_monthly_revenue ORDER BY invoice_month;",
        )

        ctrl_run, ctrl_lim, ctrl_clear = st.columns([1.4, 1.1, 0.9], gap="small")
        with ctrl_run:
            run_clicked = st.button("Run Query", type="primary", width="stretch", key="sql_run_btn")
        with ctrl_lim:
            selected_limit = st.selectbox(
                "Row Limit",
                options=list(_ROW_LIMIT_OPTIONS),
                key="sql_row_limit",
                label_visibility="collapsed",
                format_func=lambda n: f"Limit: {n:,} rows",
            )
        with ctrl_clear:
            st.button("Clear Editor", on_click=_clear_editor, width="stretch", key="sql_clear_btn")

        with st.expander("Preview Formatted SQL", expanded=False):
            if sql_input.strip():
                st.code(sql_input, language="sql")
            else:
                st.caption("Editor is currently empty.")

    with col_side:
        tab_lib, tab_schema = st.tabs(["Starter Queries", "Schema Explorer"])

        with tab_lib:
            if not starters:
                st.caption("No starter queries found in sql/analytical_queries.sql.")
            else:
                categories = sorted({q.category for q in starters})
                cat_choice = st.selectbox(
                    "Category",
                    options=["All Categories", *categories],
                    key="sql_starter_cat",
                )
                filtered_starters = (
                    starters
                    if cat_choice == "All Categories"
                    else [q for q in starters if q.category == cat_choice]
                )
                selected_starter = st.selectbox(
                    "Choose Starter Query",
                    options=filtered_starters,
                    format_func=lambda q: q.title,
                    key="sql_starter_select",
                )
                if selected_starter is not None:
                    st.caption(f"**{selected_starter.category}** · {', '.join(selected_starter.concepts)}")
                    st.caption(selected_starter.description)
                    st.button(
                        "Load Query into Editor",
                        key=f"load_starter_{selected_starter.query_id}",
                        on_click=_load_sql_into_editor,
                        args=(selected_starter.sql, selected_starter.query_id),
                        type="secondary",
                        width="stretch",
                    )
                    with st.expander("Inspect Starter SQL", expanded=False):
                        st.code(selected_starter.sql, language="sql")

        with tab_schema:
            if not catalog:
                st.caption("Schema metadata unavailable.")
            else:
                selected_obj = st.selectbox(
                    "Table or View",
                    options=catalog,
                    format_func=lambda o: (
                        f"{o.object_name} ({'VIEW' if o.object_type == 'view' else 'TABLE'} · "
                        f"{format_int(o.row_count)} rows)"
                    ),
                    key="sql_schema_select",
                )
                if selected_obj is not None:
                    preview_sql = f"SELECT *\nFROM {selected_obj.object_name}\nLIMIT 100;"
                    st.button(
                        "Insert Preview SELECT",
                        key=f"schema_preview_{selected_obj.object_name}",
                        on_click=_load_sql_into_editor,
                        args=(preview_sql, None),
                        width="stretch",
                    )
                    schema_df = pd.DataFrame(
                        [
                            {
                                "Column": col_name,
                                "Type": col_type,
                                "Key": "PK" if is_pk else "",
                            }
                            for col_name, col_type, is_pk in selected_obj.columns
                        ]
                    )
                    st.dataframe(schema_df, width="stretch", hide_index=True, height=220)

    if run_clicked:
        _run_and_store(sql_text=sql_input, db_path=db_path, row_limit=int(selected_limit))

    # ---------------- Results Section ----------------
    st.divider()
    result: QueryExecutionResult | None = st.session_state.get("sql_last_result")
    last_sql: str | None = st.session_state.get("sql_last_executed_sql")
    last_at: str | None = st.session_state.get("sql_last_executed_at")

    if result is None:
        render_empty_state(
            "No Query Executed Yet",
            "Select a curated query from Starter Queries or enter a read-only SQL statement above, "
            "then click Run Query.",
        )
    else:
        # 4 Uniform-Height Execution Status KPI Cards (consistent across Succeeded/Blocked/Error)
        row_sub = (
            f"Capped at {result.row_limit:,} rows (truncated)"
            if result.is_truncated
            else f"Limit: {result.row_limit:,} rows"
        )
        _render_status_kpi_row(
            [
                (
                    "Execution Status",
                    _status_label(result.status),
                    f"Type: {result.statement_type or 'Rejected'}",
                    _status_variant(result.status),
                ),
                (
                    "Returned Rows",
                    format_int(result.row_count),
                    row_sub,
                    "warning" if result.is_truncated else "compact",
                ),
                (
                    "Columns",
                    format_int(len(result.columns)),
                    "Unique column labels enforced",
                    "compact",
                ),
                (
                    "Execution Time",
                    _format_duration(result.execution_ms),
                    f"Timeout: {SQL_TIMEOUT_SECONDS:.0f} s max",
                    "compact",
                ),
            ]
        )

        # Transparently report any SQLite resource limits not verified enforced
        if result.resource_limits is not None and not result.resource_limits.all_enforced:
            unenforced = ", ".join(result.resource_limits.not_fully_enforced)
            render_disclosure_banner(
                f"Resource limit notice: the following SQLite limit(s) could not be fully verified "
                f"on this runtime: {unenforced}.",
                tone="amber",
            )

        if result.status != "succeeded":
            render_disclosure_banner(
                result.error_message or "Query could not be executed.",
                tone="amber",
            )
        else:
            if result.is_truncated:
                render_disclosure_banner(
                    f"Result truncated: displaying the first {result.row_limit:,} rows to keep "
                    "the browser responsive. Add WHERE filters, GROUP BY aggregations, or an explicit "
                    "LIMIT/OFFSET clause to inspect targeted slices.",
                    tone="amber",
                )

            if result.row_count == 0:
                col_list = ", ".join(f"`{c}`" for c in result.columns) if result.columns else "none"
                render_empty_state(
                    "Query Returned 0 Rows",
                    f"The query succeeded with no matching records. Columns returned: {col_list}.",
                )
            else:
                render_section_header(
                    "Query Results",
                    f"Executed at {last_at} UTC · Interactive sortable table (click headers to sort).",
                )
                col_cfg, est_width_px = _build_results_column_config(result.dataframe)
                badge_text = (
                    f"Showing all {format_int(result.row_count)} row(s) × {format_int(len(result.columns))} column(s)"
                    + (" · Truncated at row limit" if result.is_truncated else "")
                )
                if est_width_px > 960:
                    badge_text += " · Scroll horizontally to view all columns (or collapse sidebar)"
                render_filter_count_badge(badge_text)
                st.dataframe(
                    result.dataframe,
                    width="stretch",
                    hide_index=True,
                    height=390,
                    column_config=col_cfg,
                )

            metadata: dict[str, Any] = {
                "Executed At (UTC)": last_at or "",
                "Statement Type": result.statement_type or "",
                "Execution Time": _format_duration(result.execution_ms),
                "Returned Rows": result.row_count,
                "Row Limit Applied": result.row_limit,
                "Truncated": "Yes" if result.is_truncated else "No",
                "Scope": "Full active SQLite database (global sidebar filters not applied)",
                "SQL Query": build_sql_metadata_snippet(last_sql or ""),
            }
            if result.resource_limits is not None:
                metadata["Enforced SQLite Limits"] = ", ".join(
                    f"{k}={v}" for k, v in result.resource_limits.applied.items()
                ) or "None verified"
                if result.resource_limits.not_fully_enforced:
                    metadata["Unverified SQLite Limits"] = ", ".join(
                        result.resource_limits.not_fully_enforced
                    )

            render_export_toolbar(
                csv_df=result.dataframe,
                csv_filename="sql_workbench_results.csv",
                excel_sheets={"SQL Results": result.dataframe},
                excel_filename="sql_workbench_results.xlsx",
                metadata=metadata,
                key_prefix="sql_export",
            )

    # ---------------- Session Query History ----------------
    st.divider()
    history: list[dict[str, Any]] = st.session_state.get("sql_history", [])
    hdr_col, clr_col = st.columns([4.0, 1.0], gap="small")
    with hdr_col:
        render_section_header(
            f"Session Query History ({len(history)}/{_MAX_HISTORY_ITEMS})",
            "Stored in memory for this browser session only. Click Load to reuse any previous query.",
        )
    with clr_col:
        if history:
            st.button("Clear History", on_click=_clear_history, width="stretch", key="sql_clear_hist")

    if not history:
        st.caption("No queries recorded in this session yet.")
    else:
        for idx, item in enumerate(history):
            status_txt = _status_label(item["status"])
            trunc_txt = " · Truncated" if item.get("is_truncated") else ""
            row_label = (
                f"{item['executed_at']} UTC · {status_txt} · "
                f"{format_int(item['row_count'])} rows · {_format_duration(item['execution_ms'])}{trunc_txt}"
            )
            with st.expander(f"{row_label} — {item['preview']}", expanded=False):
                st.code(item["sql"], language="sql")
                if item.get("error_message"):
                    st.caption(f"Details: {item['error_message']}")
                st.button(
                    "Load into Editor",
                    key=f"hist_load_{idx}",
                    on_click=_load_sql_into_editor,
                    args=(item["sql"], None),
                )
