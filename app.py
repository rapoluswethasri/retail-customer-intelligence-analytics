"""Entrypoint for the Retail Customer Intelligence & Business Performance Analytics Platform."""

from __future__ import annotations

import streamlit as st

from config import APP_TITLE, DB_PATH
from src.db import repository
from src.pages import (
    business_insights,
    cohort_retention,
    customer_intelligence,
    executive_overview,
    product_performance,
    sql_explorer,
)
from src.ui.components import render_global_sidebar, render_onboarding_screen
from src.ui.styles import CUSTOM_CSS


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if not repository.is_database_ready(DB_PATH):
        render_onboarding_screen(DB_PATH)
        return

    filters = render_global_sidebar(DB_PATH)
    if filters is None:
        render_onboarding_screen(DB_PATH)
        return

    def _page_executive() -> None:
        executive_overview.render(filters, DB_PATH)

    def _page_customers() -> None:
        customer_intelligence.render(filters, DB_PATH)

    def _page_products() -> None:
        product_performance.render(filters, DB_PATH)

    def _page_cohorts() -> None:
        cohort_retention.render(filters, DB_PATH)

    def _page_sql_explorer() -> None:
        sql_explorer.render(filters, DB_PATH)

    def _page_insights() -> None:
        business_insights.render(filters, DB_PATH)

    nav = st.navigation(
        {
            "Core Dashboards": [
                st.Page(_page_executive, title="Executive Overview", icon="📈", url_path="overview", default=True),
                st.Page(_page_customers, title="Customer Intelligence", icon="👥", url_path="customers"),
                st.Page(_page_products, title="Product Performance", icon="📦", url_path="products"),
            ],
            "Advanced Analytics": [
                st.Page(_page_cohorts, title="Cohort Retention", icon="🔁", url_path="cohorts"),
                st.Page(
                    _page_sql_explorer,
                    title="SQL Analytics & Data Explorer",
                    icon="🗄️",
                    url_path="sql-workbench",
                ),
                st.Page(
                    _page_insights,
                    title="Business Insights & Recommendations",
                    icon="💡",
                    url_path="insights",
                ),
            ],
        }
    )
    nav.run()


if __name__ == "__main__":
    main()
