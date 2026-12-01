
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Manufacturing Quality Analysis",
    page_icon="🏭",
    layout="wide"
)

# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #F4F7FB;
}

h1 {
    color: #17365D;
    font-weight: bold;
}

h2, h3 {
    color: #24476B;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #DCE3ED;
    box-shadow: 0 2px 5px rgba(0,0,0,0.05);
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. DASHBOARD HEADER
# ============================================================

st.title("🏭 Manufacturing Quality Analysis")

st.subheader(
    "Predictive Maintenance – Interactive Data Analysis Dashboard"
)

st.markdown("""
Analyze manufacturing machine performance, operating conditions,
product quality and machine failure patterns using interactive
visualizations.
""")

st.divider()

# ============================================================
# 4. DATASET UPLOAD
# ============================================================

st.sidebar.title("📂 Dataset Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload Manufacturing Dataset",
    type=["csv", "xlsx", "xls"]
)

@st.cache_data
def load_uploaded_data(file_bytes, file_name):

    import io

    file_buffer = io.BytesIO(file_bytes)

    if file_name.lower().endswith(".csv"):
        data = pd.read_csv(file_buffer)

    else:
        data = pd.read_excel(file_buffer)

    return data


if uploaded_file is not None:

    try:
        df = load_uploaded_data(
            uploaded_file.getvalue(),
            uploaded_file.name
        )

        st.sidebar.success("Dataset Uploaded Successfully!")

    except Exception as e:

        st.error(f"Unable to read file: {e}")
        st.stop()

else:

    st.info(
        "Please upload your AI4I 2020 Predictive Maintenance "
        "CSV or Excel dataset using the sidebar."
    )

    st.stop()


# ============================================================
# 5. DATASET VALIDATION
# ============================================================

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
        "Uploaded dataset is missing required columns: "
        + ", ".join(missing_columns)
    )

    st.stop()


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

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
    bins=[-1, 50, 100, 150, 200, 260],
    labels=[
        "Very Low",
        "Low",
        "Medium",
        "High",
        "Very High"
    ]
)

# ============================================================
# 7. SIDEBAR FILTERS
# ============================================================

st.sidebar.divider()

st.sidebar.header("Dashboard Filters")

product_options = ["All"] + sorted(
    df["Type"].dropna().unique().tolist()
)

selected_product = st.sidebar.selectbox(
    "Select Product Type",
    product_options
)

status_options = {
    "All": "All",
    "No Failure": 0,
    "Machine Failure": 1
}

selected_status = st.sidebar.selectbox(
    "Machine Status",
    list(status_options.keys())
)

# Apply filters

filtered_df = df.copy()

if selected_product != "All":

    filtered_df = filtered_df[
        filtered_df["Type"] == selected_product
    ]

if selected_status != "All":

    filtered_df = filtered_df[
        filtered_df["Machine failure"] ==
        status_options[selected_status]
    ]


if filtered_df.empty:

    st.warning("No records available for selected filters.")
    st.stop()


# ============================================================
# 8. KPI CARDS
# ============================================================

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

average_torque = filtered_df["Torque"].mean()

average_tool_wear = filtered_df["Tool wear"].mean()

average_speed = filtered_df["Rotational speed"].mean()

st.header("📊 Manufacturing Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Records",
    f"{total_records:,}"
)

c2.metric(
    "Machine Failures",
    f"{total_failures:,}"
)

c3.metric(
    "Failure Rate",
    f"{failure_rate:.2f}%"
)

c4.metric(
    "Non-Failure Records",
    f"{total_non_failures:,}"
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Average Torque",
    f"{average_torque:.2f} Nm"
)

c2.metric(
    "Average Tool Wear",
    f"{average_tool_wear:.2f}"
)

c3.metric(
    "Average Rotational Speed",
    f"{average_speed:.2f} RPM"
)

st.divider()


# ============================================================
# 9. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Overview",
    "Data Quality",
    "EDA Analysis",
    "Failure Analysis",
    "Product Analysis",
    "Correlation",
    "Data Explorer"
])


# ============================================================
# TAB 1: OVERVIEW
# ============================================================

with tab1:

    st.header("Manufacturing Performance Overview")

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
            title="Overall Machine Failure Distribution",
            color="Machine Status",
            color_discrete_map={
                "No Failure": "#3498DB",
                "Machine Failure": "#E74C3C"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        type_data = (
            filtered_df["Type"]
            .value_counts()
            .reset_index()
        )

        type_data.columns = [
            "Product Type",
            "Records"
        ]

        fig = px.bar(
            type_data,
            x="Product Type",
            y="Records",
            color="Product Type",
            text="Records",
            title="Product Type Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Descriptive Statistical Summary")

    numerical_columns = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear"
    ]

    st.dataframe(
        filtered_df[numerical_columns].describe().round(2),
        use_container_width=True
    )


# ============================================================
# TAB 2: DATA QUALITY ANALYSIS
# ============================================================

with tab2:

    st.header("Data Quality and Preprocessing Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Rows",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Columns",
        len(df.columns)
    )

    col3.metric(
        "Duplicate Rows",
        f"{df.duplicated().sum():,}"
    )

    st.subheader("Missing Values Analysis")

    missing_data = df.isnull().sum().reset_index()

    missing_data.columns = [
        "Column",
        "Missing Values"
    ]

    fig = px.bar(
        missing_data,
        x="Column",
        y="Missing Values",
        color="Missing Values",
        title="Missing Values by Column"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        missing_data,
        use_container_width=True
    )

    st.subheader("Data Types")

    dtype_data = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        dtype_data,
        use_container_width=True
    )


# ============================================================
# TAB 3: EDA ANALYSIS
# ============================================================

with tab3:

    st.header("Exploratory Data Analysis")

    st.subheader("Numerical Feature Distributions")

    parameter = st.selectbox(
        "Select Numerical Parameter",
        [
            "Air temperature",
            "Process temperature",
            "Rotational speed",
            "Torque",
            "Tool wear",
            "Temperature Difference",
            "Estimated Power"
        ]
    )

    fig = px.histogram(
        filtered_df,
        x=parameter,
        color="Machine failure",
        marginal="box",
        barmode="overlay",
        opacity=0.7,
        title=f"Distribution of {parameter}",
        color_discrete_map={
            0: "#3498DB",
            1: "#E74C3C"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader("Operating Parameter Comparison")

    parameter_list = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear"
    ]

    fig = px.box(
        filtered_df,
        x="Machine failure",
        y=parameter_list[0],
        color="Machine failure",
        title="Air Temperature by Machine Status",
        color_discrete_map={
            0: "#3498DB",
            1: "#E74C3C"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    selected_box_parameter = st.selectbox(
        "Select Parameter for Boxplot",
        parameter_list,
        index=4
    )

    fig = px.box(
        filtered_df,
        x="Machine failure",
        y=selected_box_parameter,
        color="Machine failure",
        title=f"{selected_box_parameter} by Machine Status",
        color_discrete_map={
            0: "#3498DB",
            1: "#E74C3C"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Operating Condition Relationship")

    x_axis = st.selectbox(
        "Select X-axis",
        parameter_list,
        index=2
    )

    y_axis = st.selectbox(
        "Select Y-axis",
        parameter_list,
        index=3
    )

    fig = px.scatter(
        filtered_df,
        x=x_axis,
        y=y_axis,
        color="Machine failure",
        title=f"{x_axis} vs {y_axis}",
        color_discrete_map={
            0: "#3498DB",
            1: "#E74C3C"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# TAB 4: FAILURE ANALYSIS
# ============================================================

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
        .reset_index()
    )

    failure_data.columns = [
        "Failure Type",
        "Count"
    ]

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

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.pie(
            failure_data,
            names="Failure Type",
            values="Count",
            hole=0.4,
            title="Failure Type Contribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "Failure flags can overlap. Their sum is not the number "
        "of unique machine failures."
    )

    st.dataframe(
        failure_data,
        use_container_width=True
    )

    st.subheader("Failure Rate by Operating Conditions")

    condition = st.selectbox(
        "Select Operating Condition",
        [
            "Air temperature",
            "Process temperature",
            "Rotational speed",
            "Torque",
            "Tool wear"
        ]
    )

    if condition == "Air temperature":
        bins = [295, 298, 301, 304, 305]
    elif condition == "Process temperature":
        bins = [305, 308, 311, 314]
    elif condition == "Rotational speed":
        bins = [1100, 1400, 1700, 2000, 2900]
    elif condition == "Torque":
        bins = [0, 20, 40, 60, 80]
    else:
        bins = [0, 50, 100, 150, 200, 260]

    range_column = "Selected Range"

    condition_data = filtered_df.copy()

    condition_data[range_column] = pd.cut(
        condition_data[condition],
        bins=bins,
        include_lowest=True
    )

rate_data = (
    condition_data.groupby(
        range_column,
        observed=False
    )["Machine failure"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

rate_data.columns = [
    "Operating Range",
    "Total Records",
    "Total Failures",
    "Failure Rate"
]

rate_data["Operating Range"] = (
    rate_data["Operating Range"].astype(str)
)

rate_data["Failure Rate"] = (
    rate_data["Failure Rate"] * 100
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

    ]

    rate_data["Failure Rate"] *= 100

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


# ============================================================
# TAB 5: PRODUCT ANALYSIS
# ============================================================

with tab5:

    st.header("Product Type Analysis")

    product_analysis = (
        filtered_df.groupby("Type")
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
            title="Product Type Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            product_analysis,
            x="Type",
            y="Failure Rate",
            color="Type",
            text="Failure Rate",
            title="Failure Rate by Product Type"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Product Type Failure Statistics")

    st.dataframe(
        product_analysis.round(2),
        use_container_width=True
    )

    st.subheader("Tool Wear Category Analysis")

    wear_data = (
        filtered_df["Tool Wear Category"]
        .value_counts()
        .reindex([
            "Very Low",
            "Low",
            "Medium",
            "High",
            "Very High"
        ])
        .reset_index()
    )

    wear_data.columns = [
        "Tool Wear Category",
        "Records"
    ]

    fig = px.bar(
        wear_data,
        x="Tool Wear Category",
        y="Records",
        color="Tool Wear Category",
        text="Records",
        title="Tool Wear Category Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# TAB 6: CORRELATION ANALYSIS
# ============================================================

with tab6:

    st.header("Correlation Analysis")

    numerical_df = filtered_df.select_dtypes(
        include="number"
    )

    correlation = numerical_df.corr()

    fig = px.imshow(
        correlation,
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
        .drop(
            ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"],
            errors="ignore"
        )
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


# ============================================================
# TAB 7: DATA EXPLORER
# ============================================================

with tab7:

    st.header("Manufacturing Dataset Explorer")

    st.write(
        "Explore, inspect and download the uploaded dataset."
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

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Filtered Dataset",
        data=csv_data,
        file_name="manufacturing_analysis.csv",
        mime="text/csv"
    )

    full_csv = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Feature Engineered Dataset",
        data=full_csv,
        file_name="feature_engineered_dataset.csv",
        mime="text/csv"
    )


# ============================================================
# 10. EXECUTIVE SUMMARY
# ============================================================

st.divider()

st.header("📋 Executive Summary")

st.write(
    f"Total uploaded records: **{len(df):,}**"
)

st.write(
    f"Total machine failures: **{int(df['Machine failure'].sum()):,}**"
)

st.write(
    f"Overall machine failure rate: "
    f"**{df['Machine failure'].mean() * 100:.2f}%**"
)

st.write(
    f"Average tool wear: **{df['Tool wear'].mean():.2f}**"
)

st.write(
    f"Average torque: **{df['Torque'].mean():.2f} Nm**"
)

st.write(
    f"Most frequent failure flag: "
    f"**{df[['TWF','HDF','PWF','OSF','RNF']].sum().idxmax()}**"
)

st.info(
    "This dashboard presents descriptive and exploratory analysis "
    "of manufacturing data. It does not generate machine learning "
    "predictions."
)

st.caption(
    "Manufacturing Quality Analysis – Predictive Maintenance | "
    "AI4I 2020 Dataset"
)
