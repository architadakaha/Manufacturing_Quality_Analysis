
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Manufacturing Quality Analysis",
    page_icon="🏭",
    layout="wide"
)

# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.main {
    background-color: #F4F7FB;
}
h1 {
    color: #17365D;
}
h2, h3 {
    color: #24476B;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #DCE3ED;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HEADER
# =========================================================

st.title("🏭 Manufacturing Quality Analysis")

st.subheader(
    "Predictive Maintenance – Interactive Dashboard"
)

st.write(
    "Analyze manufacturing performance, machine failures, "
    "operating parameters and product quality."
)

st.divider()


# =========================================================
# 4. DATASET UPLOAD
# =========================================================

st.sidebar.title("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx", "xls"]
)


@st.cache_data
def load_data(file_bytes, file_name):

    import io

    file_buffer = io.BytesIO(file_bytes)

    if file_name.lower().endswith(".csv"):
        data = pd.read_csv(file_buffer)
    else:
        data = pd.read_excel(file_buffer)

    return data


if uploaded_file is None:

    st.info(
        "Please upload your AI4I 2020 Predictive "
        "Maintenance dataset from the sidebar."
    )

    st.stop()


try:

    df = load_data(
        uploaded_file.getvalue(),
        uploaded_file.name
    )

except Exception as e:

    st.error(f"Error reading dataset: {e}")
    st.stop()


# =========================================================
# 5. DATASET VALIDATION
# =========================================================

required_columns = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        "Required columns missing: "
        + ", ".join(missing_columns)
    )

    st.stop()


df = df.copy()

df["Type"] = df["Type"].astype("string").str.strip()

numeric_columns = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


if df["Machine failure"].isna().any():

    st.error(
        "Machine failure column contains missing or "
        "non-numeric values. Please check your dataset."
    )

    st.stop()


if not df["Machine failure"].isin([0, 1]).all():

    st.error(
        "Machine failure must contain only 0 and 1."
    )

    st.stop()


# =========================================================
# 6. FEATURE ENGINEERING
# =========================================================

df["Temperature Difference"] = (
    df["Process temperature"] -
    df["Air temperature"]
)

df["Estimated Power"] = (
    df["Torque"] *
    2 * np.pi *
    df["Rotational speed"] / 60
)

df["Tool Wear Category"] = pd.cut(
    df["Tool wear"],
    bins=[-np.inf, 50, 100, 150, 200, np.inf],
    labels=[
        "Very Low",
        "Low",
        "Medium",
        "High",
        "Very High"
    ]
)

# Convert category to ordinary string
# This helps prevent Plotly serialization issues.

df["Tool Wear Category"] = (
    df["Tool Wear Category"].astype("string")
)


# =========================================================
# 7. SIDEBAR FILTERS
# =========================================================

st.sidebar.divider()
st.sidebar.header("Dashboard Filters")

product_options = ["All"] + sorted(
    df["Type"].dropna().unique().tolist()
)

selected_product = st.sidebar.selectbox(
    "Product Type",
    product_options
)

selected_status = st.sidebar.selectbox(
    "Machine Status",
    ["All", "No Failure", "Machine Failure"]
)

filtered_df = df.copy()

if selected_product != "All":

    filtered_df = filtered_df[
        filtered_df["Type"] == selected_product
    ]

if selected_status == "No Failure":

    filtered_df = filtered_df[
        filtered_df["Machine failure"] == 0
    ]

elif selected_status == "Machine Failure":

    filtered_df = filtered_df[
        filtered_df["Machine failure"] == 1
    ]


if filtered_df.empty:

    st.warning("No data available for selected filters.")
    st.stop()


# =========================================================
# 8. KPI CALCULATIONS
# =========================================================

total_records = len(filtered_df)

total_failures = int(
    filtered_df["Machine failure"].sum()
)

total_non_failures = (
    total_records - total_failures
)

failure_rate = (
    total_failures / total_records * 100
)

avg_torque = filtered_df["Torque"].mean()
avg_wear = filtered_df["Tool wear"].mean()
avg_speed = filtered_df["Rotational speed"].mean()


# =========================================================
# 9. KPI CARDS
# =========================================================

st.header("📊 Manufacturing Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Records", f"{total_records:,}")
c2.metric("Machine Failures", f"{total_failures:,}")
c3.metric("Failure Rate", f"{failure_rate:.2f}%")
c4.metric("No Failure Records", f"{total_non_failures:,}")

c1, c2, c3 = st.columns(3)

c1.metric("Average Torque", f"{avg_torque:.2f} Nm")
c2.metric("Average Tool Wear", f"{avg_wear:.2f}")
c3.metric("Average Speed", f"{avg_speed:.2f} RPM")

st.divider()


# =========================================================
# 10. DASHBOARD TABS
# =========================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Overview",
    "Data Quality",
    "EDA Analysis",
    "Failure Analysis",
    "Product Analysis",
    "Correlation",
    "Data Explorer"
])


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tab1:

    st.header("Manufacturing Performance")

    col1, col2 = st.columns(2)

    with col1:

        status_data = pd.DataFrame({
            "Machine Status": [
                "No Failure",
                "Machine Failure"
            ],
            "Records": [
                total_non_failures,
                total_failures
            ]
        })

        fig = px.pie(
            status_data,
            names="Machine Status",
            values="Records",
            hole=0.45,
            title="Machine Failure Distribution",
            color="Machine Status",
            color_discrete_map={
                "No Failure": "#3498DB",
                "Machine Failure": "#E74C3C"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        type_data = (
            filtered_df["Type"]
            .value_counts()
            .rename_axis("Product Type")
            .reset_index(name="Records")
        )

        fig = px.bar(
            type_data,
            x="Product Type",
            y="Records",
            color="Product Type",
            text="Records",
            title="Product Type Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Descriptive Statistics")

    desc_columns = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear"
    ]

    st.dataframe(
        filtered_df[desc_columns].describe().round(2),
        use_container_width=True
    )


# =========================================================
# TAB 2: DATA QUALITY
# =========================================================

with tab2:

    st.header("Data Quality Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.subheader("Missing Values")

    missing_data = (
        df.isnull()
        .sum()
        .rename_axis("Column")
        .reset_index(name="Missing Values")
    )

    fig = px.bar(
        missing_data,
        x="Column",
        y="Missing Values",
        color="Missing Values",
        title="Missing Values by Column"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        missing_data,
        use_container_width=True
    )

    st.subheader("Data Types")

    dtype_data = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        dtype_data,
        use_container_width=True
    )


# =========================================================
# TAB 3: EDA ANALYSIS
# =========================================================

with tab3:

    st.header("Exploratory Data Analysis")

    parameters = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
        "Temperature Difference",
        "Estimated Power"
    ]

    st.subheader("Numerical Distribution")

    selected_parameter = st.selectbox(
        "Select Parameter",
        parameters
    )

    plot_data = filtered_df[
        [selected_parameter, "Machine failure"]
    ].dropna().copy()

    plot_data["Machine Status"] = (
        plot_data["Machine failure"]
        .map({
            0: "No Failure",
            1: "Machine Failure"
        })
    )

    fig = px.histogram(
        plot_data,
        x=selected_parameter,
        color="Machine Status",
        marginal="box",
        barmode="overlay",
        opacity=0.7,
        title=f"Distribution of {selected_parameter}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Box Plot Analysis")

    box_parameter = st.selectbox(
        "Select Parameter for Box Plot",
        parameters,
        index=4
    )

    fig = px.box(
        plot_data if box_parameter == selected_parameter
        else filtered_df.dropna(
            subset=[box_parameter, "Machine failure"]
        ).assign(
            **{
                "Machine Status": lambda x:
                x["Machine failure"].map({
                    0: "No Failure",
                    1: "Machine Failure"
                })
            }
        ),
        x="Machine Status",
        y=box_parameter,
        color="Machine Status",
        title=f"{box_parameter} by Machine Status"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Scatter Plot Analysis")

    col1, col2 = st.columns(2)

    with col1:

        x_axis = st.selectbox(
            "X Axis",
            parameters,
            index=2
        )

    with col2:

        y_axis = st.selectbox(
            "Y Axis",
            parameters,
            index=3
        )

    scatter_data = filtered_df[
        [x_axis, y_axis, "Machine failure"]
    ].dropna().copy()

    scatter_data["Machine Status"] = (
        scatter_data["Machine failure"]
        .map({
            0: "No Failure",
            1: "Machine Failure"
        })
    )

    fig = px.scatter(
        scatter_data,
        x=x_axis,
        y=y_axis,
        color="Machine Status",
        title=f"{x_axis} vs {y_axis}",
        opacity=0.7
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# TAB 4: FAILURE ANALYSIS
# =========================================================

with tab4:

    st.header("Machine Failure Analysis")

    failure_columns = [
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ]

    failure_data = (
        filtered_df[failure_columns]
        .sum()
        .rename_axis("Failure Type")
        .reset_index(name="Count")
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            failure_data,
            x="Failure Type",
            y="Count",
            color="Failure Type",
            text="Count",
            title="Failure Type Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.pie(
            failure_data,
            names="Failure Type",
            values="Count",
            hole=0.4,
            title="Failure Flag Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Failure flags may overlap. Their counts should not be "
        "treated as unique machine failure records."
    )

    st.dataframe(
        failure_data,
        use_container_width=True
    )

    st.divider()

    st.subheader("Failure Rate by Operating Conditions")

    condition = st.selectbox(
        "Select Operating Parameter",
        [
            "Air temperature",
            "Process temperature",
            "Rotational speed",
            "Torque",
            "Tool wear"
        ]
    )

    # Automatically generate safe numeric bins

    condition_values = filtered_df[condition].dropna()

    if condition_values.nunique() > 1:

        bins = np.linspace(
            condition_values.min(),
            condition_values.max(),
            6
        )

        bins = np.unique(bins)

        if len(bins) > 1:

            condition_data = filtered_df.dropna(
                subset=[condition, "Machine failure"]
            ).copy()

            condition_data["Operating Range"] = pd.cut(
                condition_data[condition],
                bins=bins,
                include_lowest=True
            ).astype(str)

            rate_data = (
                condition_data.groupby(
                    "Operating Range",
                    observed=True
                )["Machine failure"]
                .agg(
                    Total_Records="count",
                    Total_Failures="sum",
                    Failure_Rate="mean"
                )
                .reset_index()
            )

            rate_data["Failure Rate"] = (
                rate_data["Failure_Rate"] * 100
            )

            # Remove intermediate column
            rate_data = rate_data.drop(
                columns=["Failure_Rate"]
            )

            # Ensure Plotly receives standard Python values
            rate_data["Operating Range"] = (
                rate_data["Operating Range"].astype(str)
            )

            rate_data["Total Records"] = (
                rate_data["Total_Records"].astype(int)
            )

            rate_data["Total Failures"] = (
                rate_data["Total_Failures"].astype(int)
            )

            rate_data["Failure Rate"] = (
                rate_data["Failure Rate"].astype(float)
            )

            rate_data = rate_data.drop(
                columns=["Total_Records", "Total_Failures"]
            )

            fig = px.bar(
                rate_data,
                x="Operating Range",
                y="Failure Rate",
                color="Failure Rate",
                text="Failure Rate",
                title=f"Failure Rate by {condition}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                rate_data.round(2),
                use_container_width=True
            )

        else:

            st.info("Not enough unique values to create ranges.")

    else:

        st.info("Not enough variation in the selected parameter.")


# =========================================================
# TAB 5: PRODUCT ANALYSIS
# =========================================================

with tab5:

    st.header("Product Type Analysis")

    product_analysis = (
        filtered_df.groupby("Type", observed=True)
        .agg(
            Total_Records=("Machine failure", "count"),
            Total_Failures=("Machine failure", "sum")
        )
        .reset_index()
    )

    product_analysis["Failure Rate"] = (
        product_analysis["Total_Failures"] /
        product_analysis["Total_Records"] * 100
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            product_analysis,
            x="Type",
            y="Total_Records",
            color="Type",
            text="Total_Records",
            title="Records by Product Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            product_analysis,
            x="Type",
            y="Failure Rate",
            color="Type",
            text="Failure Rate",
            title="Failure Rate by Product Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Product Failure Statistics")

    st.dataframe(
        product_analysis.round(2),
        use_container_width=True
    )

    st.divider()

    st.subheader("Tool Wear Category Analysis")

    wear_data = (
        filtered_df["Tool Wear Category"]
        .value_counts()
        .rename_axis("Tool Wear Category")
        .reset_index(name="Records")
    )

    fig = px.bar(
        wear_data,
        x="Tool Wear Category",
        y="Records",
        color="Tool Wear Category",
        text="Records",
        title="Tool Wear Category Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# TAB 6: CORRELATION ANALYSIS
# =========================================================

with tab6:

    st.header("Correlation Analysis")

    correlation_columns = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
        "Temperature Difference",
        "Estimated Power",
        "Machine failure"
    ]

    correlation = (
        filtered_df[correlation_columns]
        .corr()
    )

    fig = px.imshow(
        correlation.to_numpy(dtype=float),
        x=correlation.columns.astype(str).tolist(),
        y=correlation.index.astype(str).tolist(),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Manufacturing Parameters Correlation Heatmap"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Correlation with Machine Failure")

    corr_failure = (
        correlation["Machine failure"]
        .drop("Machine failure")
        .sort_values()
        .reset_index()
    )

    corr_failure.columns = [
        "Parameter",
        "Correlation"
    ]

    fig = px.bar(
        corr_failure,
        x="Correlation",
        y="Parameter",
        orientation="h",
        color="Correlation",
        color_continuous_scale="RdBu_r",
        title="Parameter Correlation with Machine Failure"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        corr_failure.round(3),
        use_container_width=True
    )


# =========================================================
# TAB 7: DATA EXPLORER
# =========================================================

with tab7:

    st.header("Dataset Explorer")

    st.write(
        "View and download your uploaded manufacturing dataset."
    )

    st.metric(
        "Filtered Records",
        f"{len(filtered_df):,}"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=450
    )

    filtered_csv = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇ Download Filtered Dataset",
        data=filtered_csv,
        file_name="manufacturing_analysis.csv",
        mime="text/csv"
    )

    full_csv = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇ Download Feature Engineered Dataset",
        data=full_csv,
        file_name="feature_engineered_dataset.csv",
        mime="text/csv"
    )


# =========================================================
# 11. EXECUTIVE SUMMARY
# =========================================================

st.divider()

st.header("📋 Executive Summary")

original_failure_rate = (
    df["Machine failure"].mean() * 100
)

st.write(
    f"**Total Dataset Records:** {len(df):,}"
)

st.write(
    f"**Total Machine Failures:** "
    f"{int(df['Machine failure'].sum()):,}"
)

st.write(
    f"**Overall Failure Rate:** "
    f"{original_failure_rate:.2f}%"
)

st.write(
    f"**Average Tool Wear:** "
    f"{df['Tool wear'].mean():.2f}"
)

st.write(
    f"**Average Torque:** "
    f"{df['Torque'].mean():.2f} Nm"
)

most_common_failure = (
    df[["TWF", "HDF", "PWF", "OSF", "RNF"]]
    .sum()
    .idxmax()
)

st.write(
    f"**Most Frequent Failure Flag:** "
    f"{most_common_failure}"
)

st.info(
    "This dashboard performs descriptive and exploratory "
    "data analysis. It does not generate machine learning "
    "predictions."
)

st.caption(
    "Manufacturing Quality Analysis – Predictive Maintenance"
)
