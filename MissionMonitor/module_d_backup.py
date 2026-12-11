from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st


# Place this file next to dashboard.py.
# Copy the extracted "Inverter data", "models_energy_regression_tuned",
# "models", and clustered_energy_daily_final.xlsx into the same project folder.
BASE_DIR = Path(__file__).resolve().parent

# All eight files are currently stored directly beside dashboard.py.
# The alternative nested paths are also checked, so either folder layout works.
def find_backup_file(filename, *alternative_paths):
    candidates = [BASE_DIR / filename]
    candidates.extend(BASE_DIR / path for path in alternative_paths)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Return the expected root path so the dashboard can report it as missing.
    return BASE_DIR / filename


BACKUP_FILES = {
    "cluster_daily": find_backup_file(
    "clustered_energy_daily_final.xlsx",
    "Inverter data/clustered_energy_daily_final.xlsx",
    ),
    "cluster_input": find_backup_file("daily_cluster_input.csv"),
    "inverter_health": find_backup_file(
        "inverter_health_summary.csv",
        "Inverter data/anomaly_outputs/inverter_health_summary.csv",
    ),
    "underperformance": find_backup_file(
        "underperf_days.csv",
        "Inverter data/anomaly_outputs/underperf_days.csv",
    ),
    "anomaly_summary": find_backup_file(
        "overall_summary.json",
        "Inverter data/anomaly_outputs/overall_summary.json",
    ),
    "forecast_predictions": find_backup_file(
        "test_predictions_all.csv",
        "models_energy_regression_tuned/test_predictions_all.csv",
    ),
    "forecast_comparison": find_backup_file(
        "model_comparison.csv",
        "models_energy_regression_tuned/model_comparison.csv",
    ),
    "classifier_benchmark": find_backup_file(
        "benchmark_summary.csv",
        "models/classifier_models/benchmark_summary.csv",
    ),
}


@st.cache_data(show_spinner=False)
def read_csv_backup(path_string):
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_excel_backup(path_string):
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_json_backup(path_string):
    path = Path(path_string)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def _file_status(path):
    return "Available" if path.exists() else "Not found"


def _show_missing(message):
    st.info(message)


def render_backup_data_section():

    st.header("🗄️ Backup Data & Analytics")
    st.markdown(
        "Explore backup datasets, model predictions, "
        "inverter health and energy clustering results."
    )

    # Load all backup datasets
    cluster_daily = read_excel_backup(str(BACKUP_FILES["cluster_daily"]))
    cluster_input = read_csv_backup(str(BACKUP_FILES["cluster_input"]))
    inverter_health = read_csv_backup(str(BACKUP_FILES["inverter_health"]))
    underperformance = read_csv_backup(str(BACKUP_FILES["underperformance"]))
    forecast_predictions = read_csv_backup(str(BACKUP_FILES["forecast_predictions"]))
    forecast_comparison = read_csv_backup(str(BACKUP_FILES["forecast_comparison"]))
    classifier_benchmark = read_csv_backup(str(BACKUP_FILES["classifier_benchmark"]))
    anomaly_summary = read_json_backup(str(BACKUP_FILES["anomaly_summary"]))

    datasets = {
        "Daily Energy Clustering": cluster_daily,
        "Daily Cluster Input": cluster_input,
        "Inverter Health Summary": inverter_health,
        "Underperformance Days": underperformance,
        "Forecast Predictions": forecast_predictions,
        "Forecast Model Comparison": forecast_comparison,
        "Classifier Benchmark": classifier_benchmark,
    }

    # File availability
    st.subheader("📁 Backup File Availability")

    status_columns = st.columns(4)

    for index, (key, path) in enumerate(BACKUP_FILES.items()):
        with status_columns[index % 4]:
            if path.exists():
                st.success(f"✅ {key.replace('_', ' ').title()}")
            else:
                st.error(f"❌ {key.replace('_', ' ').title()}")

    st.markdown("---")

    # Overall metrics
    total_records = sum(len(df) for df in datasets.values())

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Total Backup Files", len(BACKUP_FILES))

    with c2:
        st.metric("Available Files", sum(p.exists() for p in BACKUP_FILES.values()))

    with c3:
        st.metric("Total Dataset Records", total_records)

    st.markdown("---")

    # Anomaly summary
    st.subheader("🔥 Inverter Anomaly Summary")

    if anomaly_summary:
        st.json(anomaly_summary)
    else:
        st.info("Anomaly summary JSON is not available.")

    st.markdown("---")

    # Dataset explorer
    st.subheader("📊 Backup Dataset Explorer")

    selected_name = st.selectbox(
        "Select dataset to explore",
        list(datasets.keys())
    )

    selected_df = datasets[selected_name]

    if not selected_df.empty:

        st.write(f"**{selected_name}**")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Records", len(selected_df))

        with col2:
            st.metric("Columns", len(selected_df.columns))

        with col3:
            st.metric(
                "Missing Values",
                int(selected_df.isnull().sum().sum())
            )

        st.dataframe(
            selected_df,
            use_container_width=True,
            height=350
        )

        st.download_button(
            "⬇️ Download Selected Dataset",
            data=selected_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_name.replace(' ', '_')}.csv",
            mime="text/csv",
            key="module_d_selected_download"
        )

        # Numerical analytics
        numeric_columns = selected_df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            st.markdown("### 📈 Numerical Data Analysis")

            selected_column = st.selectbox(
                "Choose numerical column",
                numeric_columns,
                key="module_d_numeric_column"
            )

            fig = px.histogram(
                selected_df,
                x=selected_column,
                title=f"Distribution of {selected_column}",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No numerical columns available for this dataset.")

    else:
        st.warning(
            f"No data available for {selected_name}. "
            "Please check the backup file location."
        )

    st.markdown("---")

    # Forecast comparison
    st.subheader("🔮 Energy Forecast Model Comparison")

    if not forecast_comparison.empty:

        st.dataframe(
            forecast_comparison,
            use_container_width=True
        )

        numeric_cols = forecast_comparison.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:
            metric_column = st.selectbox(
                "Select model evaluation metric",
                numeric_cols,
                key="module_d_forecast_metric"
            )

            fig = px.bar(
                forecast_comparison,
                y=metric_column,
                title=f"Model Comparison - {metric_column}",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:
        st.info("Forecast model comparison file is not available.")

    # Classifier benchmark
    st.markdown("---")
    st.subheader("🤖 Classifier Benchmark")

    if not classifier_benchmark.empty:
        st.dataframe(
            classifier_benchmark,
            use_container_width=True
        )
    else:
        st.info("Classifier benchmark file is not available.")

    # Forecast predictions
    st.markdown("---")
    st.subheader("⚡ Energy Forecast Predictions")

    if not forecast_predictions.empty:
        st.dataframe(
            forecast_predictions.head(100),
            use_container_width=True
        )

        st.caption(
            f"Showing up to 100 of {len(forecast_predictions)} records."
        )
    else:
        st.info("Forecast predictions are not available.")

    # Inverter health
    st.markdown("---")
    st.subheader("🛠️ Inverter Health Analysis")

    if not inverter_health.empty:
        st.dataframe(
            inverter_health,
            use_container_width=True
        )
    else:
        st.info("Inverter health summary is not available.")

    # Underperformance
    st.markdown("---")
    st.subheader("📉 Underperformance Analysis")

    if not underperformance.empty:
        st.dataframe(
            underperformance,
            use_container_width=True
        )
    else:
        st.info("Underperformance data is not available.")

    st.markdown("---")
    st.success("Backup Data & Analytics section loaded.")
