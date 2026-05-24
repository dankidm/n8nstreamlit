import re
from io import StringIO
from urllib.parse import quote

import pandas as pd
import plotly.express as px
import streamlit as st


# -----------------------------
# Basic Streamlit configuration
# -----------------------------
st.set_page_config(
    page_title="AI Agent Monitoring Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Agent Monitoring Dashboard")
st.caption(
    "Dashboard for monitoring an n8n AI agent that collects, scores, "
    "routes, and approves event recommendations."
)


# -----------------------------
# Configuration
# -----------------------------
DEFAULT_GOOGLE_SHEETS_URL = ""

SHEET_NAMES = {
    "metrics": "Agent Metrics",
    "shortlist": "Short List",
    "manual_review": "Manual Review",
    "rejected": "Rejected",
    "errors": "Errors",
    "approval": "Approval Decisions",
    "run_log": "Run Log",
}

METRIC_COLUMNS = [
    "total_events_collected",
    "total_after_dedup",
    "duplicates_removed",
    "shortlisted_events",
    "manual_review_events",
    "rejected_events",
    "errors_count",
    "gmail_events",
    "external_html_events",
    "backup_events",
    "configurable_source_events",
    "approval_draft_events",
    "approved_events",
    "changes_requested",
    "rejected_by_user",
    "useful_events_rate",
    "error_rate",
    "duplicate_rate",
    "approval_rate",
    "avg_final_score",
    "top_event_score",
]


# -----------------------------
# Helper functions
# -----------------------------
def extract_spreadsheet_id(url_or_id: str) -> str | None:
    """Extract Google Spreadsheet ID from full URL or return raw ID."""
    if not url_or_id:
        return None

    url_or_id = url_or_id.strip()

    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url_or_id)
    if match:
        return match.group(1)

    if re.match(r"^[a-zA-Z0-9-_]{20,}$", url_or_id):
        return url_or_id

    return None


def build_public_csv_url(spreadsheet_id: str, sheet_name: str) -> str:
    """Build Google Visualization CSV export URL by sheet name."""
    return (
        f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/gviz/tq"
        f"?tqx=out:csv&sheet={quote(sheet_name)}"
    )


@st.cache_data(ttl=300)
def load_sheet(spreadsheet_id: str, sheet_name: str) -> pd.DataFrame:
    """Load one sheet from a public Google Sheet.

    If the sheet is absent or unavailable, return an empty DataFrame.
    """
    if not spreadsheet_id:
        return pd.DataFrame()

    csv_url = build_public_csv_url(spreadsheet_id, sheet_name)

    try:
        df = pd.read_csv(csv_url)
        df.columns = [str(col).strip() for col in df.columns]
        return df
    except Exception:
        return pd.DataFrame()


def to_numeric_safe(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Convert selected columns to numeric values when present."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def to_datetime_safe(df: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    """Convert timestamp column to datetime when present."""
    df = df.copy()
    if column in df.columns:
        df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


def percent_value(value: float) -> str:
    """Format decimal or percentage-like value as percentage."""
    if pd.isna(value):
        return "0%"

    value = float(value)
    if value <= 1:
        value *= 100

    return f"{value:.1f}%"


def latest_value(df: pd.DataFrame, column: str, default=0):
    """Return latest non-empty value for a column."""
    if df.empty or column not in df.columns:
        return default

    values = df[column].dropna()
    if values.empty:
        return default

    return values.iloc[-1]


def dataframe_to_csv(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to downloadable CSV bytes."""
    return df.to_csv(index=False).encode("utf-8-sig")


def apply_metric_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply sidebar filters to Agent Metrics dataframe."""
    if df.empty:
        return df

    filtered = df.copy()

    if "timestamp" in filtered.columns:
        valid_dates = filtered["timestamp"].dropna()
        if not valid_dates.empty:
            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()

            date_range = st.sidebar.date_input(
                "Period",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )

            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_date, end_date = date_range
                filtered = filtered[
                    (filtered["timestamp"].dt.date >= start_date)
                    & (filtered["timestamp"].dt.date <= end_date)
                ]

    if "run_type" in filtered.columns:
        run_types = sorted(filtered["run_type"].dropna().astype(str).unique())
        selected_run_types = st.sidebar.multiselect(
            "Run type",
            options=run_types,
            default=run_types,
        )
        if selected_run_types:
            filtered = filtered[filtered["run_type"].astype(str).isin(selected_run_types)]

    if "status" in filtered.columns:
        statuses = sorted(filtered["status"].dropna().astype(str).unique())
        selected_statuses = st.sidebar.multiselect(
            "Status",
            options=statuses,
            default=statuses,
        )
        if selected_statuses:
            filtered = filtered[filtered["status"].astype(str).isin(selected_statuses)]

    return filtered


def show_missing_sheet_warning(name: str, df: pd.DataFrame):
    """Show soft warning for missing sheets."""
    if df.empty:
        st.info(f"Sheet '{name}' is empty or unavailable. The dashboard continues to work.")


def highlight_risky_rows(row):
    """Highlight rows with high error_rate."""
    error_rate = row.get("error_rate", 0)
    try:
        error_rate = float(error_rate)
        if error_rate > 1:
            error_rate = error_rate / 100
    except Exception:
        error_rate = 0

    if error_rate > 0.2:
        return ["background-color: #fff3cd"] * len(row)

    return [""] * len(row)


# -----------------------------
# Sidebar: data source
# -----------------------------
st.sidebar.header("Data source")

google_sheets_url = st.sidebar.text_input(
    "Google Sheets URL or Spreadsheet ID",
    value=DEFAULT_GOOGLE_SHEETS_URL,
    placeholder="Paste public Google Sheets URL here",
)

spreadsheet_id = extract_spreadsheet_id(google_sheets_url)

if not spreadsheet_id:
    st.warning(
        "Paste a public Google Sheets URL or Spreadsheet ID in the sidebar. "
        "The app will load data automatically after that."
    )
    st.stop()

st.sidebar.success("Spreadsheet ID detected")

if st.sidebar.button("Refresh data"):
    st.cache_data.clear()
    st.rerun()


# -----------------------------
# Load sheets
# -----------------------------
metrics_df = load_sheet(spreadsheet_id, SHEET_NAMES["metrics"])
shortlist_df = load_sheet(spreadsheet_id, SHEET_NAMES["shortlist"])
manual_review_df = load_sheet(spreadsheet_id, SHEET_NAMES["manual_review"])
rejected_df = load_sheet(spreadsheet_id, SHEET_NAMES["rejected"])
errors_df = load_sheet(spreadsheet_id, SHEET_NAMES["errors"])
approval_df = load_sheet(spreadsheet_id, SHEET_NAMES["approval"])
run_log_df = load_sheet(spreadsheet_id, SHEET_NAMES["run_log"])

metrics_df = to_numeric_safe(metrics_df, METRIC_COLUMNS)
metrics_df = to_datetime_safe(metrics_df, "timestamp")
metrics_df = metrics_df.sort_values("timestamp") if "timestamp" in metrics_df.columns else metrics_df

filtered_metrics = apply_metric_filters(metrics_df)


# -----------------------------
# KPI block
# -----------------------------
st.subheader("Key performance indicators")

latest_total = latest_value(filtered_metrics, "total_events_collected")
latest_useful_rate = latest_value(filtered_metrics, "useful_events_rate")
latest_error_rate = latest_value(filtered_metrics, "error_rate")
latest_duplicate_rate = latest_value(filtered_metrics, "duplicate_rate")
latest_approval_rate = latest_value(filtered_metrics, "approval_rate")

kpi_1, kpi_2, kpi_3, kpi_4, kpi_5 = st.columns(5)

kpi_1.metric("Total events collected", int(latest_total or 0))
kpi_2.metric("Useful events rate", percent_value(latest_useful_rate))
kpi_3.metric("Error rate", percent_value(latest_error_rate))
kpi_4.metric("Duplicate rate", percent_value(latest_duplicate_rate))
kpi_5.metric("Approval rate", percent_value(latest_approval_rate))


# -----------------------------
# Automatic conclusions
# -----------------------------
st.subheader("Automatic monitoring notes")

notes = []

error_rate = float(latest_error_rate or 0)
duplicate_rate = float(latest_duplicate_rate or 0)
approval_rate = float(latest_approval_rate or 0)

if error_rate > 1:
    error_rate /= 100
if duplicate_rate > 1:
    duplicate_rate /= 100
if approval_rate > 1:
    approval_rate /= 100

if error_rate > 0.2:
    notes.append("⚠️ Error rate is above 20%. Check source stability, Gmail access, parsers, or OpenRouter limits.")

if duplicate_rate > 0.3:
    notes.append("⚠️ Duplicate rate is above 30%. Improve deduplication rules or source overlap handling.")

if approval_rate < 0.3:
    notes.append("⚠️ Approval rate is below 30%. Review scoring criteria and event relevance thresholds.")

if not notes:
    notes.append("✅ No critical monitoring alerts detected in the latest run.")

for note in notes:
    st.write(note)


# -----------------------------
# Charts
# -----------------------------
st.subheader("Dynamics and source breakdown")

if filtered_metrics.empty:
    st.info("No Agent Metrics data available yet.")
else:
    col_left, col_right = st.columns(2)

    with col_left:
        if {"timestamp", "total_events_collected"}.issubset(filtered_metrics.columns):
            fig = px.line(
                filtered_metrics,
                x="timestamp",
                y="total_events_collected",
                markers=True,
                title="Total events collected over time",
            )
            st.plotly_chart(fig, use_container_width=True)

        if {"timestamp", "useful_events_rate"}.issubset(filtered_metrics.columns):
            fig = px.line(
                filtered_metrics,
                x="timestamp",
                y="useful_events_rate",
                markers=True,
                title="Useful events rate over time",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        if {"timestamp", "error_rate"}.issubset(filtered_metrics.columns):
            fig = px.line(
                filtered_metrics,
                x="timestamp",
                y="error_rate",
                markers=True,
                title="Error rate over time",
            )
            st.plotly_chart(fig, use_container_width=True)

        source_cols = [
            "gmail_events",
            "external_html_events",
            "backup_events",
            "configurable_source_events",
        ]
        available_source_cols = [col for col in source_cols if col in filtered_metrics.columns]

        if available_source_cols:
            latest_row = filtered_metrics.iloc[-1]
            source_df = pd.DataFrame({
                "source": available_source_cols,
                "events": [latest_row.get(col, 0) for col in available_source_cols],
            })

            fig = px.bar(
                source_df,
                x="source",
                y="events",
                title="Events by source in latest run",
            )
            st.plotly_chart(fig, use_container_width=True)

    funnel_cols = [
        "total_events_collected",
        "total_after_dedup",
        "shortlisted_events",
        "manual_review_events",
        "approved_events",
    ]
    available_funnel_cols = [col for col in funnel_cols if col in filtered_metrics.columns]

    if available_funnel_cols:
        latest_row = filtered_metrics.iloc[-1]
        funnel_df = pd.DataFrame({
            "stage": available_funnel_cols,
            "count": [latest_row.get(col, 0) for col in available_funnel_cols],
        })

        fig = px.bar(
            funnel_df,
            x="stage",
            y="count",
            title="Processing funnel in latest run",
        )
        st.plotly_chart(fig, use_container_width=True)


# -----------------------------
# Tables
# -----------------------------
st.subheader("Data tables")

tab_metrics, tab_shortlist, tab_review, tab_errors, tab_approval, tab_rejected = st.tabs(
    [
        "Agent Metrics",
        "Short List",
        "Manual Review",
        "Errors",
        "Approval Decisions",
        "Rejected",
    ]
)

with tab_metrics:
    show_missing_sheet_warning(SHEET_NAMES["metrics"], filtered_metrics)
    if not filtered_metrics.empty:
        st.dataframe(
            filtered_metrics.style.apply(highlight_risky_rows, axis=1),
            use_container_width=True,
            height=420,
        )
        st.download_button(
            "Download Agent Metrics CSV",
            dataframe_to_csv(filtered_metrics),
            file_name="agent_metrics_filtered.csv",
            mime="text/csv",
        )

with tab_shortlist:
    show_missing_sheet_warning(SHEET_NAMES["shortlist"], shortlist_df)
    if not shortlist_df.empty:
        st.dataframe(shortlist_df, use_container_width=True, height=420)
        st.download_button(
            "Download Short List CSV",
            dataframe_to_csv(shortlist_df),
            file_name="short_list.csv",
            mime="text/csv",
        )

with tab_review:
    show_missing_sheet_warning(SHEET_NAMES["manual_review"], manual_review_df)
    if not manual_review_df.empty:
        st.dataframe(manual_review_df, use_container_width=True, height=420)
        st.download_button(
            "Download Manual Review CSV",
            dataframe_to_csv(manual_review_df),
            file_name="manual_review.csv",
            mime="text/csv",
        )

with tab_errors:
    show_missing_sheet_warning(SHEET_NAMES["errors"], errors_df)
    if not errors_df.empty:
        st.dataframe(errors_df, use_container_width=True, height=420)

        if "error_type" in errors_df.columns:
            error_counts = (
                errors_df["error_type"]
                .fillna("Unknown")
                .value_counts()
                .reset_index()
            )
            error_counts.columns = ["error_type", "count"]

            fig = px.bar(
                error_counts,
                x="error_type",
                y="count",
                title="Errors by type",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Errors CSV",
            dataframe_to_csv(errors_df),
            file_name="errors.csv",
            mime="text/csv",
        )

with tab_approval:
    show_missing_sheet_warning(SHEET_NAMES["approval"], approval_df)
    if not approval_df.empty:
        st.dataframe(approval_df, use_container_width=True, height=420)

        if "decision" in approval_df.columns:
            decision_counts = (
                approval_df["decision"]
                .fillna("Unknown")
                .value_counts()
                .reset_index()
            )
            decision_counts.columns = ["decision", "count"]

            fig = px.pie(
                decision_counts,
                names="decision",
                values="count",
                title="Approval decisions",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Approval Decisions CSV",
            dataframe_to_csv(approval_df),
            file_name="approval_decisions.csv",
            mime="text/csv",
        )

with tab_rejected:
    show_missing_sheet_warning(SHEET_NAMES["rejected"], rejected_df)
    if not rejected_df.empty:
        st.dataframe(rejected_df, use_container_width=True, height=420)
        st.download_button(
            "Download Rejected CSV",
            dataframe_to_csv(rejected_df),
            file_name="rejected.csv",
            mime="text/csv",
        )


# -----------------------------
# Raw run log
# -----------------------------
with st.expander("Run Log"):
    show_missing_sheet_warning(SHEET_NAMES["run_log"], run_log_df)
    if not run_log_df.empty:
        st.dataframe(run_log_df, use_container_width=True, height=320)


# -----------------------------
# Help section
# -----------------------------
with st.expander("How to connect Google Sheets"):
    st.markdown(
        """
        1. Open your Google Sheets file.
        2. Click **Share**.
        3. Set access to **Anyone with the link** and **Viewer**.
        4. Copy the full spreadsheet link.
        5. Paste it into the sidebar field.
        6. Make sure the sheet names match:
           - Agent Metrics
           - Short List
           - Manual Review
           - Rejected
           - Errors
           - Approval Decisions
           - Run Log
        """
    )
