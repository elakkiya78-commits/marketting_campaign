import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Marketing Campaign Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Marketing Campaign Analytics")
st.caption("Campaign performance | Revenue prediction | Profit/Loss prediction")

BASE_DIR = Path(__file__).resolve().parent

# Expected files from the machine-learning notebook
DATA_FILE = BASE_DIR / "cleaned_marketing_campaign_dataset.csv"

ARTIFACTS = {
    "Revenue model": "best_revenue_model.pkl",
    "Profit model without SMOTENC": "best_profit_model_Without_SMOTENC.pkl",
    "Profit model with SMOTENC": "best_profit_model_With_SMOTENC.pkl",
    "Regression comparison": "regression_model_comparison.csv",
    "Classification comparison without SMOTENC": "classification_model_comparison_Without_SMOTENC.csv",
    "Classification comparison with SMOTENC": "classification_model_comparison_With_SMOTENC.csv",
}


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

def money(value):
    if pd.isna(value):
        return "—"
    return f"₹{value:,.2f}"

def safe_sum(data, column):
    return float(data[column].fillna(0).sum()) if column in data.columns else 0.0

def get_model_feature_names(model):
    """Return the original input columns expected by the saved pipeline."""
    try:
        return list(model.named_steps["preprocessor"].feature_names_in_)
    except Exception:
        try:
            return list(model.named_steps["preprocessor"].transformers_[0][2]) + \
                   list(model.named_steps["preprocessor"].transformers_[1][2])
        except Exception:
            return None

def make_prediction_inputs(model, reference_df, excluded_columns, key_prefix):
    feature_names = get_model_feature_names(model)

    if not feature_names:
        feature_names = [
            c for c in reference_df.columns
            if c not in excluded_columns
        ]

    inputs = {}
    left, right = st.columns(2)

    for i, col in enumerate(feature_names):
        container = left if i % 2 == 0 else right

        with container:
            if col not in reference_df.columns:
                st.warning(f"Column '{col}' is required by the model but is not in the dataset.")
                continue

            series = reference_df[col]
            if pd.api.types.is_numeric_dtype(series):
                median_value = pd.to_numeric(series, errors="coerce").median()
                if pd.isna(median_value):
                    median_value = 0.0
                min_value = float(pd.to_numeric(series, errors="coerce").min())
                max_value = float(pd.to_numeric(series, errors="coerce").max())
                if not np.isfinite(min_value):
                    min_value = 0.0
                if not np.isfinite(max_value) or max_value < min_value:
                    max_value = min_value + 1.0
                default_value = float(median_value)
                value = st.number_input(
                    col.replace("_", " "),
                    min_value=float(min_value),
                    max_value=float(max_value),
                    value=min(max(default_value, min_value), max_value),
                    key=f"{key_prefix}_{col}"
                )
            else:
                choices = sorted(series.dropna().astype(str).unique().tolist())
                if not choices:
                    choices = ["Unknown"]
                value = st.selectbox(
                    col.replace("_", " "),
                    choices,
                    key=f"{key_prefix}_{col}"
                )
            inputs[col] = value

    return inputs, feature_names


# Sidebar: dataset selection
st.sidebar.header("⚙️ Data settings")
uploaded_data = st.sidebar.file_uploader(
    "Upload cleaned campaign CSV (optional)",
    type=["csv"]
)

try:
    if uploaded_data is not None:
        df = pd.read_csv(uploaded_data)
        st.sidebar.success("Uploaded dataset loaded.")
    elif DATA_FILE.exists():
        df = load_csv(DATA_FILE)
        st.sidebar.success("Cleaned dataset loaded.")
    else:
        df = None
        st.sidebar.error("Cleaned CSV not found. Put cleaned_marketing_campaign_dataset.csv beside app.py or upload it.")
except Exception as exc:
    df = None
    st.sidebar.error(f"Could not read dataset: {exc}")

if df is None:
    st.info(
        "Upload your cleaned dataset in the sidebar to use the dashboard. "
        "For predictions, keep the saved .pkl model files in the same folder as app.py."
    )
    st.stop()

df.columns = df.columns.astype(str).str.strip()

# Prepare common derived columns for analysis only
if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

if "Total_Cost" not in df.columns and {"Acquisition_Cost", "Conversions"}.issubset(df.columns):
    df["Total_Cost"] = df["Acquisition_Cost"] * df["Conversions"]

if "Profit_Flag" not in df.columns and "ROI" in df.columns:
    df["Profit_Flag"] = np.where(df["ROI"].notna(), (df["ROI"] > 0).astype(int), np.nan)

# ---------------------------------------------------------
# NAVIGATION
# ---------------------------------------------------------
page = st.sidebar.radio(
    "Navigate",
    [
        "Dashboard",
        "Data Visualisation",
        "Revenue Prediction",
        "Profit/Loss Prediction",
        "Model Comparison",
        "Dataset Explorer"
    ]
)

# Shared filters for analytical pages
filtered_df = df.copy()
if page in ["Dashboard", "Data Visualisation"]:
    st.sidebar.subheader("🔎 Dashboard filters")
    if "Brand" in filtered_df.columns:
        brands = sorted(filtered_df["Brand"].dropna().astype(str).unique())
        selected_brands = st.sidebar.multiselect("Brand", brands, default=brands)
        filtered_df = filtered_df[filtered_df["Brand"].astype(str).isin(selected_brands)]
    if "Campaign_Type" in filtered_df.columns:
        campaign_types = sorted(filtered_df["Campaign_Type"].dropna().astype(str).unique())
        selected_types = st.sidebar.multiselect(
            "Campaign type", campaign_types, default=campaign_types
        )
        filtered_df = filtered_df[
            filtered_df["Campaign_Type"].astype(str).isin(selected_types)
        ]


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":
    st.header("Campaign Performance Dashboard")

    total_campaigns = len(filtered_df)
    total_revenue = safe_sum(filtered_df, "Revenue")
    total_cost = safe_sum(filtered_df, "Total_Cost")
    total_conversions = safe_sum(filtered_df, "Conversions")
    avg_roi = (
        pd.to_numeric(filtered_df["ROI"], errors="coerce").mean()
        if "ROI" in filtered_df.columns else np.nan
    )
    estimated_profit = total_revenue - total_cost

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total campaigns", f"{total_campaigns:,}")
    c2.metric("Total revenue", money(total_revenue))
    c3.metric("Total campaign cost", money(total_cost))
    c4.metric("Estimated profit", money(estimated_profit))
    c5.metric("Average ROI", f"{avg_roi:.2%}" if pd.notna(avg_roi) else "—")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Revenue by brand")
        if {"Brand", "Revenue"}.issubset(filtered_df.columns):
            chart_data = filtered_df.groupby("Brand", as_index=False)["Revenue"].sum()
            fig = px.bar(
                chart_data, x="Brand", y="Revenue", color="Brand",
                text_auto=".2s", title="Total revenue by brand"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Brand and Revenue columns are required for this chart.")

    with col2:
        st.subheader("Campaign cost by brand")
        if {"Brand", "Total_Cost"}.issubset(filtered_df.columns):
            chart_data = filtered_df.groupby("Brand", as_index=False)["Total_Cost"].sum()
            fig = px.pie(
                chart_data, names="Brand", values="Total_Cost",
                hole=0.45, title="Share of total campaign cost"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Brand and Total_Cost columns are required for this chart.")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Conversions by campaign type")
        if {"Campaign_Type", "Conversions"}.issubset(filtered_df.columns):
            chart_data = filtered_df.groupby("Campaign_Type", as_index=False)["Conversions"].sum()
            fig = px.bar(
                chart_data, x="Campaign_Type", y="Conversions",
                color="Campaign_Type", title="Conversions by campaign type"
            )
            fig.update_layout(xaxis_title="", yaxis_title="Conversions")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Campaign_Type and Conversions columns are required.")

    with col4:
        st.subheader("Campaigns by channel")
        if "Channel_Used" in filtered_df.columns:
            chart_data = filtered_df["Channel_Used"].value_counts().reset_index()
            chart_data.columns = ["Channel_Used", "Campaign_Count"]
            fig = px.pie(
                chart_data, names="Channel_Used", values="Campaign_Count",
                hole=0.4, title="Campaign distribution by channel"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Channel_Used column is required.")

    col5, col6 = st.columns(2)
    with col5:
        st.subheader("Monthly revenue trend")
        if {"Date", "Revenue"}.issubset(filtered_df.columns):
            trend = filtered_df.dropna(subset=["Date"]).copy()
            if not trend.empty:
                trend["Month"] = trend["Date"].dt.to_period("M").astype(str)
                trend = trend.groupby("Month", as_index=False)["Revenue"].sum()
                fig = px.line(
                    trend, x="Month", y="Revenue", markers=True,
                    title="Revenue over time"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No valid dates are available.")
        else:
            st.info("Date and Revenue columns are required.")

    with col6:
        st.subheader("Profit and loss distribution")
        if "Profit_Flag" in filtered_df.columns:
            flag = pd.to_numeric(filtered_df["Profit_Flag"], errors="coerce").map(
                {1: "Profit", 0: "Loss"}
            ).dropna()
            if not flag.empty:
                counts = flag.value_counts().rename_axis("Result").reset_index(name="Campaign_Count")
                fig = px.pie(
                    counts, names="Result", values="Campaign_Count",
                    hole=0.4, title="Campaigns classified as profit or loss"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Profit_Flag has no usable values.")
        else:
            st.info("Profit_Flag column is required.")


# ---------------------------------------------------------
# DATA VISUALISATION - SEVEN SECTIONS
# ---------------------------------------------------------
elif page == "Data Visualisation":
    st.header("📈 Data Visualisation")
    st.write("Explore brand, campaign, channel, audience and time-based performance.")

    # Use a selector instead of st.tabs(). Only the selected analysis runs,
    # which helps prevent the page from freezing on larger datasets.
    analysis_section = st.radio(
        "Choose an analysis section",
        [
            "1. Brand Analysis",
            "2. Campaign Analysis",
            "3. Channel Analysis",
            "4. Audience Analysis",
            "5. Time Analysis",
            "6. Correlation & Custom Chart",
            "7. Advanced Analysis"
        ],
        horizontal=False,
        key="visualisation_section"
    )

    # Numeric conversion helper for the analysis page.
    analysis_df = filtered_df.copy()
    analysis_numeric = [
        "Revenue", "Total_Cost", "ROI", "Conversions", "Clicks",
        "Impressions", "Acquisition_Cost"
    ]
    for column in analysis_numeric:
        if column in analysis_df.columns:
            analysis_df[column] = pd.to_numeric(analysis_df[column], errors="coerce")

    def show_chart_or_message(required_columns, message):
        if not set(required_columns).issubset(analysis_df.columns):
            st.info(message)
            return False
        if analysis_df.empty:
            st.info("No rows are available for the selected filters.")
            return False
        return True

    # 1. BRAND ANALYSIS
    if analysis_section == "1. Brand Analysis":
        st.subheader("Brand Performance Analysis")
        if show_chart_or_message(
            ["Brand"], "The Brand column is required for brand analysis."
        ):
            available_metrics = [
                c for c in ["Revenue", "Total_Cost", "ROI", "Conversions",
                            "Clicks", "Impressions", "Acquisition_Cost"]
                if c in analysis_df.columns
            ]
            if available_metrics:
                selected_metric = st.selectbox(
                    "Select a metric", available_metrics, key="brand_metric"
                )
                if selected_metric == "ROI":
                    brand_summary = analysis_df.groupby("Brand", as_index=False)[selected_metric].mean()
                    aggregation_label = "Average"
                else:
                    brand_summary = analysis_df.groupby("Brand", as_index=False)[selected_metric].sum()
                    aggregation_label = "Total"
                fig = px.bar(
                    brand_summary, x="Brand", y=selected_metric, color="Brand",
                    text_auto=".2s", title=f"{aggregation_label} {selected_metric} by Brand"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(brand_summary, use_container_width=True)

                if {"Brand", "Revenue", "Total_Cost"}.issubset(analysis_df.columns):
                    profit_summary = analysis_df.groupby("Brand", as_index=False).agg(
                        Revenue=("Revenue", "sum"), Total_Cost=("Total_Cost", "sum")
                    )
                    profit_summary["Estimated_Profit"] = (
                        profit_summary["Revenue"] - profit_summary["Total_Cost"]
                    )
                    fig = px.bar(
                        profit_summary, x="Brand", y="Estimated_Profit", color="Brand",
                        title="Estimated Profit by Brand"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No supported numeric performance columns were found.")

    # 2. CAMPAIGN ANALYSIS
    elif analysis_section == "2. Campaign Analysis":
        st.subheader("Campaign Type and Campaign-Level Analysis")
        if show_chart_or_message(
            ["Campaign_Type"], "The Campaign_Type column is required for campaign analysis."
        ):
            metrics = [c for c in ["Revenue", "Total_Cost", "ROI", "Conversions", "Clicks"]
                       if c in analysis_df.columns]
            if metrics:
                metric = st.selectbox("Choose campaign metric", metrics, key="campaign_metric")
                grouped = analysis_df.groupby("Campaign_Type", as_index=False)[metric].agg(
                    "mean" if metric == "ROI" else "sum"
                )
                fig = px.bar(
                    grouped, x="Campaign_Type", y=metric, color="Campaign_Type",
                    title=f"{'Average' if metric == 'ROI' else 'Total'} {metric} by Campaign Type"
                )
                st.plotly_chart(fig, use_container_width=True)

                plot_df = analysis_df[["Campaign_Type", metric]].dropna()
                if len(plot_df) > 5000:
                    plot_df = plot_df.sample(5000, random_state=42)
                fig = px.box(
                    plot_df, x="Campaign_Type", y=metric,
                    title=f"Distribution of {metric} by Campaign Type"
                )
                st.plotly_chart(fig, use_container_width=True)

            if {"Campaign_ID", "Revenue"}.issubset(analysis_df.columns):
                st.markdown("**Top 10 campaigns by revenue**")
                ranking = analysis_df.groupby("Campaign_ID", as_index=False)["Revenue"].sum()
                ranking = ranking.sort_values("Revenue", ascending=False).head(10)
                fig = px.bar(
                    ranking, x="Campaign_ID", y="Revenue", color="Revenue",
                    title="Top 10 Campaign IDs by Revenue"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(ranking, use_container_width=True)

    # 3. CHANNEL ANALYSIS
    elif analysis_section == "3. Channel Analysis":
        st.subheader("Marketing Channel Performance")
        if show_chart_or_message(
            ["Channel_Used"], "The Channel_Used column is required for channel analysis."
        ):
            channel_summary = analysis_df.groupby("Channel_Used", as_index=False).size()
            channel_summary = channel_summary.rename(columns={"size": "Campaign_Count"})
            for col in ["Revenue", "Total_Cost", "Conversions", "Clicks", "Impressions"]:
                if col in analysis_df.columns:
                    values = analysis_df.groupby("Channel_Used", as_index=False)[col].sum()
                    channel_summary = channel_summary.merge(values, on="Channel_Used", how="left")

            if {"Clicks", "Impressions"}.issubset(analysis_df.columns):
                channel_summary["CTR (%)"] = np.where(
                    channel_summary["Impressions"] > 0,
                    channel_summary["Clicks"] / channel_summary["Impressions"] * 100,
                    np.nan
                )
            if {"Total_Cost", "Clicks"}.issubset(channel_summary.columns):
                channel_summary["CPC"] = np.where(
                    channel_summary["Clicks"] > 0,
                    channel_summary["Total_Cost"] / channel_summary["Clicks"],
                    np.nan
                )
            if {"Conversions", "Clicks"}.issubset(channel_summary.columns):
                channel_summary["Conversion Rate (%)"] = np.where(
                    channel_summary["Clicks"] > 0,
                    channel_summary["Conversions"] / channel_summary["Clicks"] * 100,
                    np.nan
                )

            channel_metric_options = [c for c in [
                "Revenue", "Total_Cost", "Conversions", "Clicks", "Impressions",
                "Campaign_Count", "CTR (%)", "CPC", "Conversion Rate (%)"
            ] if c in channel_summary.columns]
            if channel_metric_options:
                metric = st.selectbox("Select channel metric", channel_metric_options, key="channel_metric")
                fig = px.bar(
                    channel_summary.sort_values(metric, ascending=False),
                    x="Channel_Used", y=metric, color="Channel_Used",
                    title=f"{metric} by Marketing Channel"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(channel_summary, use_container_width=True)
            else:
                st.info("No suitable metrics are available for channel analysis.")
            st.caption("CTR, CPC and conversion rate are calculated from the available aggregate columns. Interpret them only if the dataset's clicks, impressions and conversions use consistent definitions.")

    # 4. AUDIENCE ANALYSIS
    elif analysis_section == "4. Audience Analysis":
        st.subheader("Target Audience Performance")
        if show_chart_or_message(
            ["Target_Audience"], "The Target_Audience column is required for audience analysis."
        ):
            audience_metrics = [c for c in ["Revenue", "Total_Cost", "ROI", "Conversions", "Clicks"]
                                if c in analysis_df.columns]
            if audience_metrics:
                metric = st.selectbox("Choose audience metric", audience_metrics, key="audience_metric")
                agg = "mean" if metric == "ROI" else "sum"
                audience_summary = analysis_df.groupby("Target_Audience", as_index=False)[metric].agg(agg)
                fig = px.bar(
                    audience_summary, x="Target_Audience", y=metric,
                    color="Target_Audience", title=f"{'Average' if agg == 'mean' else 'Total'} {metric} by Target Audience"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(audience_summary, use_container_width=True)
            else:
                st.info("No numeric audience performance metrics were found.")

    # 5. TIME ANALYSIS
    elif analysis_section == "5. Time Analysis":
        st.subheader("Monthly Campaign Trends")
        if show_chart_or_message(
            ["Date"], "The Date column is required for time analysis."
        ):
            time_df = analysis_df.copy()
            time_df["Date"] = pd.to_datetime(time_df["Date"], errors="coerce")
            time_df = time_df.dropna(subset=["Date"])
            if time_df.empty:
                st.info("No valid dates were found in the Date column.")
            else:
                time_df["Month"] = time_df["Date"].dt.to_period("M").astype(str)
                time_metrics = [c for c in ["Revenue", "Total_Cost", "Conversions", "Clicks"]
                                if c in time_df.columns]
                if time_metrics:
                    metric = st.selectbox("Choose monthly metric", time_metrics, key="time_metric")
                    monthly = time_df.groupby("Month", as_index=False)[metric].sum()
                    fig = px.line(
                        monthly, x="Month", y=metric, markers=True,
                        title=f"Monthly {metric} Trend"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.dataframe(monthly, use_container_width=True)

                    if {"Brand", "Revenue"}.issubset(time_df.columns):
                        brand_monthly = time_df.groupby(["Month", "Brand"], as_index=False)["Revenue"].sum()
                        fig = px.line(
                            brand_monthly, x="Month", y="Revenue", color="Brand", markers=True,
                            title="Monthly Revenue Trend by Brand"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No supported numeric metrics are available for time analysis.")

    # 6. CORRELATION AND CUSTOM CHART
    elif analysis_section == "6. Correlation & Custom Chart":
        st.subheader("Correlation Analysis")
        numeric_columns = analysis_df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_columns) >= 2:
            corr_columns = st.multiselect(
                "Choose numeric columns for correlation",
                numeric_columns,
                default=numeric_columns[:min(10, len(numeric_columns))],
                key="correlation_columns"
            )
            if len(corr_columns) >= 2:
                corr = analysis_df[corr_columns].corr(numeric_only=True)
                fig = px.imshow(
                    corr, text_auto=".2f", aspect="auto",
                    title="Correlation Heatmap", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Select at least two numeric columns.")
        else:
            st.info("At least two numeric columns are required for a correlation heatmap.")

        st.divider()
        st.subheader("Custom Chart Builder")
        numeric_columns = analysis_df.select_dtypes(include=np.number).columns.tolist()
        categorical_columns = analysis_df.select_dtypes(exclude=np.number).columns.tolist()
        if numeric_columns and categorical_columns:
            c1, c2, c3 = st.columns(3)
            with c1:
                x_axis = st.selectbox("X-axis / category", categorical_columns, key="custom_x")
            with c2:
                y_axis = st.selectbox("Y-axis / numeric value", numeric_columns, key="custom_y")
            with c3:
                chart_type = st.selectbox(
                    "Chart type", ["Bar", "Line", "Scatter", "Box", "Histogram"],
                    key="custom_chart_type"
                )
            plot_df = analysis_df[[x_axis, y_axis]].dropna()
            if len(plot_df) > 5000 and chart_type in ["Scatter", "Box", "Histogram"]:
                plot_df = plot_df.sample(5000, random_state=42)
            if chart_type == "Bar":
                plot_df = plot_df.groupby(x_axis, as_index=False)[y_axis].mean()
                fig = px.bar(plot_df, x=x_axis, y=y_axis, title=f"Average {y_axis} by {x_axis}")
            elif chart_type == "Line":
                plot_df = plot_df.groupby(x_axis, as_index=False)[y_axis].mean()
                fig = px.line(plot_df, x=x_axis, y=y_axis, markers=True, title=f"{y_axis} by {x_axis}")
            elif chart_type == "Scatter":
                fig = px.scatter(plot_df, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}")
            elif chart_type == "Box":
                fig = px.box(plot_df, x=x_axis, y=y_axis, title=f"{y_axis} distribution by {x_axis}")
            else:
                fig = px.histogram(plot_df, x=y_axis, title=f"Distribution of {y_axis}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("The custom chart builder needs at least one categorical and one numeric column.")

    # 7. ADVANCED ANALYSIS
    elif analysis_section == "7. Advanced Analysis":
        st.subheader("Advanced Campaign Performance Analysis")

        # Conversion funnel
        st.markdown("#### A. Conversion Funnel")
        if show_chart_or_message(
            ["Impressions", "Clicks", "Conversions"],
            "The funnel requires Impressions, Clicks and Conversions columns."
        ):
            funnel_values = [
                safe_sum(analysis_df, "Impressions"),
                safe_sum(analysis_df, "Clicks"),
                safe_sum(analysis_df, "Conversions")
            ]
            funnel_df = pd.DataFrame({
                "Stage": ["Impressions", "Clicks", "Conversions"],
                "Count": funnel_values
            })
            fig = px.funnel(funnel_df, x="Count", y="Stage", title="Campaign Conversion Funnel")
            st.plotly_chart(fig, use_container_width=True)
            if funnel_values[0] > 0:
                st.caption(f"Click-through rate: {funnel_values[1] / funnel_values[0]:.2%}")
            if funnel_values[1] > 0:
                st.caption(f"Click-to-conversion rate: {funnel_values[2] / funnel_values[1]:.2%}")

        st.divider()
        # Brand by campaign type heatmap
        st.markdown("#### B. Brand × Campaign Type Revenue Heatmap")
        if show_chart_or_message(
            ["Brand", "Campaign_Type", "Revenue"],
            "This heatmap requires Brand, Campaign_Type and Revenue columns."
        ):
            heatmap_data = analysis_df.pivot_table(
                index="Brand", columns="Campaign_Type", values="Revenue",
                aggfunc="sum", fill_value=0
            )
            fig = px.imshow(
                heatmap_data, text_auto=".2s", aspect="auto",
                title="Total Revenue by Brand and Campaign Type",
                labels={"x": "Campaign Type", "y": "Brand", "color": "Revenue"}
            )
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        # Estimated profit margin
        st.markdown("#### C. Estimated Profit Margin")
        if show_chart_or_message(
            ["Revenue", "Total_Cost"],
            "Profit margin requires Revenue and Total_Cost columns."
        ):
            margin_df = analysis_df.copy()
            margin_df["Estimated_Profit"] = margin_df["Revenue"] - margin_df["Total_Cost"]
            margin_df["Estimated_Profit_Margin (%)"] = np.where(
                margin_df["Revenue"] != 0,
                margin_df["Estimated_Profit"] / margin_df["Revenue"] * 100,
                np.nan
            )
            group_options = [c for c in ["Brand", "Campaign_Type", "Channel_Used", "Target_Audience"]
                             if c in margin_df.columns]
            if group_options:
                group_column = st.selectbox(
                    "Group profit margin by", group_options, key="margin_group"
                )
                margin_summary = margin_df.groupby(group_column, as_index=False).agg(
                    Revenue=("Revenue", "sum"),
                    Total_Cost=("Total_Cost", "sum"),
                    Estimated_Profit=("Estimated_Profit", "sum")
                )
                margin_summary["Estimated_Profit_Margin (%)"] = np.where(
                    margin_summary["Revenue"] != 0,
                    margin_summary["Estimated_Profit"] / margin_summary["Revenue"] * 100,
                    np.nan
                )
                fig = px.bar(
                    margin_summary, x=group_column, y="Estimated_Profit_Margin (%)",
                    color=group_column, title=f"Estimated Profit Margin by {group_column}"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(margin_summary, use_container_width=True)
            else:
                st.info("No suitable grouping column is available.")
            st.caption("This is an estimated margin using Revenue minus Total_Cost; it is not necessarily accounting profit margin.")

        st.divider()
        # Revenue versus cost scatter
        st.markdown("#### D. Revenue vs Campaign Cost")
        if show_chart_or_message(
            ["Revenue", "Total_Cost"],
            "The scatter plot requires Revenue and Total_Cost columns."
        ):
            scatter_df = analysis_df[[c for c in ["Revenue", "Total_Cost", "Brand"]
                                      if c in analysis_df.columns]].dropna(subset=["Revenue", "Total_Cost"])
            if len(scatter_df) > 5000:
                scatter_df = scatter_df.sample(5000, random_state=42)
            fig = px.scatter(
                scatter_df, x="Total_Cost", y="Revenue",
                color="Brand" if "Brand" in scatter_df.columns else None,
                title="Revenue vs Total Campaign Cost", opacity=0.65
            )
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        # Pareto analysis by campaign id
        st.markdown("#### E. Campaign Revenue Pareto Analysis")
        if show_chart_or_message(
            ["Campaign_ID", "Revenue"],
            "Pareto analysis requires Campaign_ID and Revenue columns."
        ):
            pareto = analysis_df.groupby("Campaign_ID", as_index=False)["Revenue"].sum()
            pareto = pareto.sort_values("Revenue", ascending=False).reset_index(drop=True)
            pareto["Cumulative Revenue"] = pareto["Revenue"].cumsum()
            total_pareto_revenue = pareto["Revenue"].sum()
            if total_pareto_revenue != 0:
                pareto["Cumulative Revenue (%)"] = (
                    pareto["Cumulative Revenue"] / total_pareto_revenue * 100
                )
            else:
                pareto["Cumulative Revenue (%)"] = 0
            display_pareto = pareto.head(30).copy()
            fig = px.bar(
                display_pareto, x="Campaign_ID", y="Revenue",
                title="Top 30 Campaigns by Revenue (Pareto View)",
                labels={"Revenue": "Revenue"}
            )
            fig.add_scatter(
                x=display_pareto["Campaign_ID"],
                y=display_pareto["Cumulative Revenue (%)"],
                mode="lines+markers", name="Cumulative Revenue (%)",
                yaxis="y2"
            )
            fig.update_layout(
                yaxis2={"title": "Cumulative Revenue (%)", "overlaying": "y", "side": "right", "range": [0, 105]},
                xaxis_title="Campaign ID"
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("The chart displays the top 30 campaigns; the cumulative percentage is calculated across all campaign IDs.")


# ---------------------------------------------------------
# REVENUE PREDICTION
# ---------------------------------------------------------
elif page == "Revenue Prediction":
    st.header("💰 Revenue Prediction")
    model_path = BASE_DIR / ARTIFACTS["Revenue model"]

    if not model_path.exists():
        st.error(f"Model file not found: {model_path.name}")
        st.write("Train your regression models in the notebook and save best_revenue_model.pkl beside app.py.")
    else:
        try:
            revenue_model = load_model(str(model_path))
            st.write("Enter campaign details. The saved pipeline will apply its preprocessing automatically.")
            
            excluded = {"Profit_Flag", "Campaign_ID", "Date", "Revenue", "Total_Cost"}
            inputs, expected_features = make_prediction_inputs(
                revenue_model, df, excluded, "revenue"
            )

            if st.button("Predict Revenue", type="primary"):
                missing = [c for c in expected_features if c not in inputs]
                if missing:
                    st.error("Missing model inputs: " + ", ".join(missing))
                else:
                    input_df = pd.DataFrame([inputs], columns=expected_features)
                    prediction = float(revenue_model.predict(input_df)[0])
                    st.success(f"Predicted revenue: {money(prediction)}")
        except Exception as exc:
            st.exception(exc)


# ---------------------------------------------------------
# PROFIT / LOSS PREDICTION
# ---------------------------------------------------------
elif page == "Profit/Loss Prediction":
    st.header("⚖️ Profit / Loss Prediction")
    sampling_choice = st.radio(
        "Choose the trained classification model",
        ["Without SMOTENC", "With SMOTENC"],
        horizontal=True
    )
    artifact_key = (
        "Profit model with SMOTENC"
        if sampling_choice == "With SMOTENC"
        else "Profit model without SMOTENC"
    )
    model_path = BASE_DIR / ARTIFACTS[artifact_key]

    if not model_path.exists():
        st.error(f"Model file not found: {model_path.name}")
        st.write("Run the classification training cells in your notebook and save the selected model.")
    else:
        try:
            profit_model = load_model(str(model_path))
            st.write("Enter campaign details to estimate whether the campaign will make a profit or loss.")
            excluded = {
                "Profit_Flag", "ROI", "Campaign_ID", "Date", "Revenue", "Total_Cost"
            }
            inputs, expected_features = make_prediction_inputs(
                profit_model, df, excluded, "profit"
            )

            if st.button("Predict Profit / Loss", type="primary"):
                missing = [c for c in expected_features if c not in inputs]
                if missing:
                    st.error("Missing model inputs: " + ", ".join(missing))
                else:
                    input_df = pd.DataFrame([inputs], columns=expected_features)
                    prediction = int(profit_model.predict(input_df)[0])
                    if prediction == 1:
                        st.success("Prediction: PROFIT")
                    else:
                        st.error("Prediction: LOSS")

                    if hasattr(profit_model, "predict_proba"):
                        probabilities = profit_model.predict_proba(input_df)[0]
                        probability_df = pd.DataFrame({
                            "Outcome": ["Loss", "Profit"],
                            "Probability": probabilities
                        })
                        fig = px.bar(
                            probability_df, x="Outcome", y="Probability",
                            color="Outcome", text_auto=".1%",
                            title="Prediction probability"
                        )
                        fig.update_yaxes(tickformat=".0%")
                        st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.exception(exc)


# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------
elif page == "Model Comparison":
    st.header("🏆 Model Comparison")

    comparison_files = {
        "Regression": ARTIFACTS["Regression comparison"],
        "Classification without SMOTENC": ARTIFACTS["Classification comparison without SMOTENC"],
        "Classification with SMOTENC": ARTIFACTS["Classification comparison with SMOTENC"]
    }

    comparison_type = st.selectbox("Select comparison", list(comparison_files.keys()))
    comparison_path = BASE_DIR / comparison_files[comparison_type]

    if comparison_path.exists():
        comparison_df = load_csv(str(comparison_path))
        st.dataframe(comparison_df, use_container_width=True)

        metric_candidates = [
            c for c in comparison_df.columns
            if c != "Model" and pd.api.types.is_numeric_dtype(comparison_df[c])
        ]

        if metric_candidates and "Model" in comparison_df.columns:
            default_metric = (
                "RMSE" if "RMSE" in metric_candidates
                else "F1 Score" if "F1 Score" in metric_candidates
                else metric_candidates[0]
            )
            metric = st.selectbox(
                "Metric to visualise",
                metric_candidates,
                index=metric_candidates.index(default_metric)
            )
            ascending = metric in ["RMSE", "MAE"]
            chart_df = comparison_df.sort_values(metric, ascending=ascending)
            fig = px.bar(
                chart_df, x="Model", y=metric, color="Model",
                text_auto=".3f", title=f"Model comparison by {metric}"
            )
            fig.update_layout(xaxis_title="", xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)

            if metric in ["RMSE", "MAE"]:
                st.caption("For RMSE and MAE, lower values are better.")
            else:
                st.caption("For Accuracy, Precision, Recall, F1 Score and R2 Score, higher values are generally better.")
    else:
        st.warning(
            f"Comparison file not found: {comparison_path.name}. "
            "Run the matching notebook comparison cell and save its CSV beside app.py."
        )


# ---------------------------------------------------------
# DATASET EXPLORER
# ---------------------------------------------------------
elif page == "Dataset Explorer":
    st.header("🗂️ Dataset Explorer")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    st.subheader("Dataset preview")
    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Column information")
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(df[c].dtype) for c in df.columns],
        "Missing values": [int(df[c].isna().sum()) for c in df.columns],
        "Missing (%)": [round(df[c].isna().mean() * 100, 2) for c in df.columns],
        "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Missing-value chart")
    missing_df = info_df[info_df["Missing values"] > 0].sort_values(
        "Missing values", ascending=False
    )
    if not missing_df.empty:
        fig = px.bar(
            missing_df, x="Column", y="Missing values",
            title="Missing values by column", text="Missing values"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values found in this dataset.")

    st.download_button(
        "⬇️ Download currently loaded dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="marketing_campaign_dataset_download.csv",
        mime="text/csv"
    )

st.sidebar.divider()
st.sidebar.caption("Marketing Campaign Analytics • Streamlit")
