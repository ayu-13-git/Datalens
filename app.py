
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# Page configuration
st.set_page_config(
    page_title="DataLens",
    page_icon="📊",
    layout="wide"
)


# Custom CSS
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #f8fafc;
    }

    [data-testid="stSidebar"] {
        background-color: #151922;
    }

    .stApp p,
    .stApp label,
    .stApp span,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp div {
        color: #f1f5f9;
    }

    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #ffffff !important;
    }

    .subtitle {
        color: #a1a1aa !important;
        font-size: 16px;
    }

    [data-testid="stFileUploader"] {
        background-color: #1c2330;
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 16px;
    }

    [data-testid="stFileUploader"] button {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
    }

    [data-testid="stFileUploader"] button:hover {
        background-color: #3b82f6 !important;
    }

    .stButton button {
        background-color: #2563eb;
        color: white !important;
        border-radius: 8px;
        border: none;
    }

    /* Download Buttons */
    .stDownloadButton button {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: 1px solid #2563eb !important;
        border-radius: 8px !important;
        transition: background-color 0.2s ease;
    }

    .stDownloadButton button p,
    .stDownloadButton button span {
        color: #ffffff !important;
    }

    .stDownloadButton button:hover {
        background-color: #3b82f6 !important;
        color: #ffffff !important;
        border-color: #3b82f6 !important;
    }

    .stDownloadButton button:focus,
    .stDownloadButton button:active {
        background-color: #2563eb !important;
        color: #ffffff !important;
    }

    [data-testid="stMetric"] {
        background-color: #1c2330;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #374151;
    }

    [data-testid="stDataFrame"] [role="toolbar"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }

    [data-testid="stDataFrame"] [role="toolbar"] button {
        background-color: #1e293b !important;
        color: #ffffff !important;
    }

    [data-testid="stDataFrame"] [role="toolbar"] button:hover {
        background-color: #2563eb !important;
    }
</style>
""", unsafe_allow_html=True)


# Store uploaded dataset
if "df" not in st.session_state:
    st.session_state.df = None


# Helper function: Create PDF table
def create_pdf_table(data, column_widths=None):

    table = Table(
        data,
        colWidths=column_widths,
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f1f5f9")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#111827")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    return table


# Sidebar
with st.sidebar:

    st.title("📊 DataLens")
    st.caption("CSV Data Analysis Platform")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Data Preview",
            "Data Quality Overview",
            "Data Cleaning",
            "Data Filtering",
            "Visualizations",
            "Statistical Summary",
            "Correlation Analysis",
            "Outlier Detection",
            "Report Generation"
        ]
    )

    st.divider()
    st.caption("Version 1.0.0")


# Dashboard
if page == "Dashboard":

    st.markdown(
        '<p class="main-title">Welcome to DataLens</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Explore, clean and visualize your data.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Upload your dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            st.session_state.df = pd.read_csv(uploaded_file)
            df = st.session_state.df

            st.success("Dataset uploaded successfully!")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Total Rows", len(df))

            with col2:
                st.metric("Total Columns", len(df.columns))

            with col3:
                st.metric(
                    "Missing Values",
                    int(df.isnull().sum().sum())
                )

            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

        except Exception as e:
            st.error(f"Unable to read CSV file: {e}")

    else:
        st.info("Upload a CSV file to start analyzing your data.")


# Data Preview
elif page == "Data Preview":

    st.title("Data Preview")

    if st.session_state.df is not None:

        df = st.session_state.df

        st.subheader("Complete Dataset")
        st.dataframe(df, use_container_width=True)

        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(column_info, use_container_width=True)

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Data Quality Overview
elif page == "Data Quality Overview":

    st.title("Data Quality Overview")
    st.write("Evaluate the quality and completeness of your dataset.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        total_rows = len(df)
        total_columns = len(df.columns)
        total_cells = total_rows * total_columns

        missing_count = int(df.isnull().sum().sum())
        duplicate_count = int(df.duplicated().sum())

        # Calculate percentages
        missing_percentage = (
            (missing_count / total_cells) * 100
            if total_cells > 0 else 0
        )

        duplicate_percentage = (
            (duplicate_count / total_rows) * 100
            if total_rows > 0 else 0
        )

        # Calculate quality score
        quality_score = max(
            0,
            100 - ((missing_percentage + duplicate_percentage) / 2)
        )

        # Determine quality status
        if quality_score >= 90:
            quality_status = "Good"
        elif quality_score >= 70:
            quality_status = "Needs Attention"
        else:
            quality_status = "Poor"

        st.divider()

        # Overall Quality Score
        st.subheader("Overall Dataset Quality")

        score_col1, score_col2 = st.columns(2)

        with score_col1:
            st.metric(
                "Dataset Quality Score",
                f"{quality_score:.2f}%"
            )

        with score_col2:
            st.metric(
                "Quality Status",
                quality_status
            )

        st.progress(int(round(quality_score)))

        st.caption(
            "Score formula: 100 - average of missing-value "
            "percentage and duplicate-row percentage."
        )

        st.divider()

        # Dataset Quality Metrics
        st.subheader("Dataset Quality Metrics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Rows",
                total_rows
            )

        with col2:
            st.metric(
                "Total Columns",
                total_columns
            )

        with col3:
            st.metric(
                "Missing Values",
                missing_count
            )

        with col4:
            st.metric(
                "Duplicate Rows",
                duplicate_count
            )

        st.divider()

        # Missing Values Analysis
        st.subheader("Missing Values Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Missing Values",
                missing_count
            )

        with col2:
            st.metric(
                "Missing Percentage",
                f"{missing_percentage:.2f}%"
            )

        if missing_count == 0:
            st.success("No missing values found in your dataset.")
        else:
            st.warning(
                f"Your dataset contains {missing_count} missing values."
            )

        st.divider()

        # Duplicate Rows Analysis
        st.subheader("Duplicate Rows Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Duplicate Rows",
                duplicate_count
            )

        with col2:
            st.metric(
                "Duplicate Percentage",
                f"{duplicate_percentage:.2f}%"
            )

        if duplicate_count == 0:
            st.success("No duplicate rows found.")
        else:
            st.warning(
                f"Your dataset contains {duplicate_count} duplicate rows."
            )

        st.divider()

        # Column-wise Quality Report
        st.subheader("Column-wise Quality Report")

        column_quality = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": [
                (
                    df[column].isnull().sum() / total_rows * 100
                    if total_rows > 0 else 0
                )
                for column in df.columns
            ],
            "Unique Values": [
                df[column].nunique()
                for column in df.columns
            ]
        })

        st.dataframe(
            column_quality.round(2),
            use_container_width=True
        )

        st.divider()

        # Quality Recommendations
        st.subheader("Data Quality Recommendations")

        recommendations = []

        if missing_count > 0:
            recommendations.append(
                "Handle missing values using the Data Cleaning page."
            )

        if duplicate_count > 0:
            recommendations.append(
                "Remove duplicate rows using the Data Cleaning page."
            )

        if missing_count == 0 and duplicate_count == 0:
            recommendations.append(
                "Your dataset has no missing values or duplicate rows."
            )

        for recommendation in recommendations:
            st.info(recommendation)

        st.divider()

        # Download Quality Report
        st.subheader("Download Quality Report")

        quality_csv = column_quality.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Quality Report",
            data=quality_csv,
            file_name="datalens_quality_report.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Data Cleaning
elif page == "Data Cleaning":

    st.title("Data Cleaning")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        st.subheader("Remove Duplicate Rows")

        duplicate_count = df.duplicated().sum()
        st.write(f"Duplicate Rows Found: {duplicate_count}")

        if st.button("Remove Duplicates"):

            df = df.drop_duplicates()
            st.session_state.df = df

            st.success("Duplicate rows removed successfully!")
            st.rerun()

        st.divider()

        st.subheader("Handle Missing Values")

        missing_count = df.isnull().sum().sum()
        st.write(f"Missing Values Found: {missing_count}")

        if st.button("Remove Rows with Missing Values"):

            df = df.dropna()
            st.session_state.df = df

            st.success("Rows with missing values removed!")
            st.rerun()

        if st.button("Fill Missing Values"):

            for column in df.columns:

                if pd.api.types.is_numeric_dtype(df[column]):

                    if df[column].notna().any():
                        df[column] = df[column].fillna(
                            df[column].mean()
                        )

                else:

                    if df[column].isnull().any():

                        mode_values = df[column].mode()

                        if not mode_values.empty:
                            df[column] = df[column].fillna(
                                mode_values[0]
                            )

            st.session_state.df = df

            st.success("Missing values handled successfully!")
            st.rerun()

        st.divider()

        st.subheader("Download Cleaned Dataset")

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Cleaned CSV",
            data=csv_data,
            file_name="cleaned_data.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Data Filtering
elif page == "Data Filtering":

    st.title("Data Filtering")
    st.write("Filter your dataset using specific column values.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        st.subheader("Select Filter")

        selected_column = st.selectbox(
            "Choose a column",
            df.columns.tolist()
        )

        unique_values = df[selected_column].dropna().unique().tolist()

        selected_values = st.multiselect(
            "Choose values to display",
            options=unique_values
        )

        if selected_values:
            filtered_df = df[
                df[selected_column].isin(selected_values)
            ]
        else:
            filtered_df = df.copy()

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Original Rows", len(df))

        with col2:
            st.metric("Filtered Rows", len(filtered_df))

        st.subheader("Filtered Dataset")

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        filtered_csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Filtered CSV",
            data=filtered_csv,
            file_name="filtered_data.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Visualizations
elif page == "Visualizations":

    st.title("Visualizations")

    if st.session_state.df is not None:

        df = st.session_state.df

        st.subheader("Create Interactive Charts")

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        all_columns = df.columns.tolist()

        if len(all_columns) > 0:

            chart_type = st.selectbox(
                "Select Chart Type",
                ["Bar Chart", "Line Chart", "Scatter Plot", "Pie Chart"]
            )

            if chart_type == "Bar Chart":

                x_column = st.selectbox(
                    "Select X-axis",
                    all_columns
                )

                y_column = st.selectbox(
                    "Select Y-axis",
                    numeric_columns
                ) if numeric_columns else None

                if y_column is not None:

                    fig = px.bar(
                        df,
                        x=x_column,
                        y=y_column,
                        title=f"{y_column} by {x_column}"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.warning("No numeric columns available for Bar Chart.")

            elif chart_type == "Line Chart":

                if numeric_columns:

                    x_column = st.selectbox(
                        "Select X-axis",
                        all_columns
                    )

                    y_column = st.selectbox(
                        "Select Y-axis",
                        numeric_columns
                    )

                    fig = px.line(
                        df,
                        x=x_column,
                        y=y_column,
                        title=f"{y_column} over {x_column}"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.warning("No numeric columns available for Line Chart.")

            elif chart_type == "Scatter Plot":

                if len(numeric_columns) >= 2:

                    x_column = st.selectbox(
                        "Select X-axis",
                        numeric_columns
                    )

                    y_options = [
                        col for col in numeric_columns
                        if col != x_column
                    ]

                    y_column = st.selectbox(
                        "Select Y-axis",
                        y_options
                    )

                    fig = px.scatter(
                        df,
                        x=x_column,
                        y=y_column,
                        title=f"{x_column} vs {y_column}"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.warning("Scatter Plot requires at least two numeric columns.")

            elif chart_type == "Pie Chart":

                pie_column = st.selectbox(
                    "Select Column",
                    all_columns
                )

                pie_data = df[pie_column].value_counts().reset_index()
                pie_data.columns = [pie_column, "Count"]

                fig = px.pie(
                    pie_data,
                    names=pie_column,
                    values="Count",
                    title=f"Distribution of {pie_column}"
                )

                st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Your dataset does not contain any columns.")

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Statistical Summary
elif page == "Statistical Summary":

    st.title("Statistical Summary")
    st.write("Understand the statistical properties of your dataset.")

    if st.session_state.df is not None:

        df = st.session_state.df

        numeric_df = df.select_dtypes(include=np.number)

        if not numeric_df.empty:

            st.subheader("Descriptive Statistics")

            summary = numeric_df.describe().T

            summary["Median"] = numeric_df.median()
            summary["Mode"] = numeric_df.mode().iloc[0]
            summary["Variance"] = numeric_df.var()

            summary = summary.rename(columns={
                "count": "Count",
                "mean": "Mean",
                "std": "Standard Deviation",
                "min": "Minimum",
                "25%": "25th Percentile",
                "50%": "50th Percentile",
                "75%": "75th Percentile",
                "max": "Maximum"
            })

            st.dataframe(
                summary.round(2),
                use_container_width=True
            )

            st.divider()

            st.subheader("Select a Column for Detailed Analysis")

            selected_column = st.selectbox(
                "Choose Numeric Column",
                numeric_df.columns.tolist()
            )

            selected_data = numeric_df[selected_column]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Mean", round(selected_data.mean(), 2))

            with col2:
                st.metric("Median", round(selected_data.median(), 2))

            with col3:
                st.metric("Mode", round(selected_data.mode().iloc[0], 2))

            col4, col5, col6 = st.columns(3)

            with col4:
                st.metric("Minimum", selected_data.min())

            with col5:
                st.metric("Maximum", selected_data.max())

            with col6:
                st.metric(
                    "Standard Deviation",
                    round(selected_data.std(), 2)
                )

        else:
            st.warning("No numeric columns found in this dataset.")

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Correlation Analysis
elif page == "Correlation Analysis":

    st.title("Correlation Analysis")
    st.write("Explore relationships between numeric columns.")

    if st.session_state.df is not None:

        df = st.session_state.df
        numeric_df = df.select_dtypes(include=np.number)

        if len(numeric_df.columns) >= 2:

            st.subheader("Correlation Method")

            method = st.selectbox(
                "Choose a calculation method",
                ["pearson", "spearman"]
            )

            correlation_matrix = numeric_df.corr(
                method=method
            )

            st.divider()

            st.subheader("Correlation Matrix")

            st.dataframe(
                correlation_matrix.round(2),
                use_container_width=True
            )

            st.divider()

            st.subheader("Correlation Heatmap")

            fig = px.imshow(
                correlation_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
                title=f"{method.title()} Correlation Heatmap"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            st.subheader("How to Read Correlation")

            st.write("**+1:** Perfect positive correlation")
            st.write("**0:** No linear correlation")
            st.write("**-1:** Perfect negative correlation")

        else:
            st.warning(
                "Correlation Analysis requires at least two numeric columns."
            )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Outlier Detection
elif page == "Outlier Detection":

    st.title("Outlier Detection")
    st.write("Identify unusually high or low values in your dataset.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            st.subheader("Outlier Detection Method")

            st.write(
                "DataLens uses the Interquartile Range (IQR) method "
                "to identify potential outliers."
            )

            st.info(
                "IQR = Q3 - Q1. Values below Q1 - 1.5 × IQR "
                "or above Q3 + 1.5 × IQR are flagged as potential outliers."
            )

            outlier_summary = []

            for column in numeric_columns:

                series = df[column].dropna()

                if series.empty:
                    continue

                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)

                iqr = q3 - q1

                lower_limit = q1 - (1.5 * iqr)
                upper_limit = q3 + (1.5 * iqr)

                outliers = series[
                    (series < lower_limit) |
                    (series > upper_limit)
                ]

                outlier_summary.append({
                    "Column": column,
                    "Outliers": len(outliers),
                    "Lower Limit": lower_limit,
                    "Upper Limit": upper_limit
                })

            summary_df = pd.DataFrame(outlier_summary)

            st.divider()

            st.subheader("Outlier Summary")

            st.dataframe(
                summary_df.round(2),
                use_container_width=True
            )

            total_outliers = summary_df["Outliers"].sum()

            st.metric(
                "Total Detected Outliers",
                int(total_outliers)
            )

            st.divider()

            st.subheader("Visualize Outliers")

            selected_column = st.selectbox(
                "Choose Numeric Column",
                numeric_columns
            )

            fig = px.box(
                df,
                y=selected_column,
                points="outliers",
                title=f"Outlier Detection: {selected_column}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            st.subheader("Remove Outliers")

            st.caption(
                "A row will be removed if it contains an outlier "
                "in any selected column."
            )

            selected_columns = st.multiselect(
                "Choose columns",
                numeric_columns,
                default=numeric_columns
            )

            if st.button("Remove Selected Outliers"):

                if selected_columns:

                    cleaned_df = df.copy()

                    for column in selected_columns:

                        series = cleaned_df[column].dropna()

                        if series.empty:
                            continue

                        q1 = series.quantile(0.25)
                        q3 = series.quantile(0.75)

                        iqr = q3 - q1

                        lower_limit = q1 - (1.5 * iqr)
                        upper_limit = q3 + (1.5 * iqr)

                        cleaned_df = cleaned_df[
                            cleaned_df[column].isna() |
                            (
                                (cleaned_df[column] >= lower_limit) &
                                (cleaned_df[column] <= upper_limit)
                            )
                        ]

                    removed_rows = len(df) - len(cleaned_df)

                    st.session_state.df = cleaned_df

                    st.success(
                        f"Outlier removal complete! {removed_rows} rows removed."
                    )

                    st.rerun()

                else:
                    st.warning("Please select at least one column.")

            st.divider()

            st.subheader("Download Dataset")

            csv_data = st.session_state.df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Current Dataset",
                data=csv_data,
                file_name="outlier_cleaned_data.csv",
                mime="text/csv"
            )

        else:
            st.warning(
                "No numeric columns found. Outlier Detection requires numeric data."
            )

    else:
        st.info("Upload a dataset from the Dashboard first.")


# Report Generation
elif page == "Report Generation":

    st.title("Report Generation")
    st.write("Export your dataset and analysis reports.")

    if st.session_state.df is not None:

        df = st.session_state.df.copy()

        numeric_df = df.select_dtypes(include=np.number)

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", len(df))

        with col2:
            st.metric("Total Columns", len(df.columns))

        with col3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        st.divider()

        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

        st.divider()

        st.subheader("Statistical Summary")

        if not numeric_df.empty:

            statistics = numeric_df.describe().T.round(2)

            st.dataframe(
                statistics,
                use_container_width=True
            )

        else:
            statistics = pd.DataFrame()
            st.info("No numeric columns available for statistical analysis.")

        st.divider()

        # CSV Export
        st.subheader("1. Export CSV")

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="datalens_dataset.csv",
            mime="text/csv"
        )

        st.divider()

        # Excel Export
        st.subheader("2. Export Excel")

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            df.to_excel(
                writer,
                sheet_name="Dataset",
                index=False
            )

            column_info.to_excel(
                writer,
                sheet_name="Column Information",
                index=False
            )

            if not statistics.empty:

                statistics.to_excel(
                    writer,
                    sheet_name="Statistics"
                )

            missing_info = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": df.isnull().sum().values
            })

            missing_info.to_excel(
                writer,
                sheet_name="Missing Values",
                index=False
            )

        excel_buffer.seek(0)

        st.download_button(
            label="Download Excel Report",
            data=excel_buffer.getvalue(),
            file_name="datalens_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.divider()

        # PDF Export
        st.subheader("3. Export PDF Report")

        if st.button("Generate PDF Report"):

            try:

                pdf_buffer = io.BytesIO()

                document = SimpleDocTemplate(
                    pdf_buffer,
                    pagesize=landscape(A4),
                    rightMargin=30,
                    leftMargin=30,
                    topMargin=30,
                    bottomMargin=30
                )

                styles = getSampleStyleSheet()

                story = []

                story.append(
                    Paragraph("DataLens - Dataset Analysis Report", styles["Title"])
                )

                story.append(Spacer(1, 15))

                story.append(
                    Paragraph("Dataset Overview", styles["Heading2"])
                )

                overview_data = [
                    ["Metric", "Value"],
                    ["Total Rows", str(len(df))],
                    ["Total Columns", str(len(df.columns))],
                    ["Missing Values", str(int(df.isnull().sum().sum()))],
                    ["Duplicate Rows", str(int(df.duplicated().sum()))]
                ]

                story.append(create_pdf_table(overview_data))
                story.append(Spacer(1, 18))

                story.append(
                    Paragraph("Column Information", styles["Heading2"])
                )

                column_data = [
                    ["Column Name", "Data Type", "Missing Values"]
                ]

                for _, row in column_info.iterrows():

                    column_data.append([
                        str(row["Column Name"])[:40],
                        str(row["Data Type"]),
                        str(row["Missing Values"])
                    ])

                story.append(create_pdf_table(column_data))
                story.append(Spacer(1, 18))

                if not statistics.empty:

                    story.append(
                        Paragraph("Statistical Summary", styles["Heading2"])
                    )

                    stats_data = [
                        ["Column"] +
                        [str(column) for column in statistics.columns]
                    ]

                    for index, row in statistics.iterrows():

                        stats_data.append(
                            [str(index)] +
                            [
                                str(value)
                                for value in row.tolist()
                            ]
                        )

                    story.append(create_pdf_table(stats_data))

                story.append(Spacer(1, 18))

                story.append(
                    Paragraph(
                        "Generated using DataLens - CSV Data Analysis Platform",
                        styles["Italic"]
                    )
                )

                document.build(story)

                pdf_buffer.seek(0)

                st.session_state.pdf_report = pdf_buffer.getvalue()

                st.success("PDF report generated successfully!")

            except Exception as e:

                st.error(f"Unable to generate PDF report: {e}")

        if "pdf_report" in st.session_state:

            st.download_button(
                label="Download PDF Report",
                data=st.session_state.pdf_report,
                file_name="datalens_report.pdf",
                mime="application/pdf"
            )

    else:
        st.info("Upload a dataset from the Dashboard first.")
