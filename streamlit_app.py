"""Streamlit dashboard entry point for interactive sensor review."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure the src layout is on the path when run directly (e.g. streamlit run)
_src = Path(__file__).parent / "src"
if _src.exists() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from field_sensor_radar.anomaly import detect_anomalies
from field_sensor_radar.exceptions import SensorDataError
from field_sensor_radar.ingestion import load_dataset
from field_sensor_radar.logging_config import configure_logging
from field_sensor_radar.reporting import build_technical_report, issues_csv_bytes, json_bytes
from field_sensor_radar.signals import analyze_signal, apply_filter
from field_sensor_radar.validation import validate_dataset

configure_logging(logging.WARNING)
st.set_page_config(page_title="Field Sensor Radar Analysis", page_icon="ðŸ“¡", layout="wide")
st.title("Field Sensor Data Validation & Radar Signal Analysis")
st.caption("Software analysis of supplied records. The bundled examples are synthetic and do not represent hardware measurements.")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload CSV or JSON", type=["csv", "json"])
    sample_choice = st.selectbox(
        "Or load a bundled example",
        ["Synthetic field log", "Synthetic quality issues"],
    )

source = uploaded
if source is None:
    filename = "synthetic_field_log.csv" if sample_choice == "Synthetic field log" else "synthetic_quality_issues.csv"
    source = Path(__file__).parent / "data" / filename

try:
    dataset = load_dataset(source)
    quality = validate_dataset(dataset)
except (SensorDataError, OSError, ValueError) as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()

frame = dataset.frame
signal_result = None
anomalies = ()
selected_sensor = None
sample_rate = None

overview = st.columns(4)
overview[0].metric("Records", f"{len(frame):,}")
overview[1].metric("Sensors", frame["sensor_id"].nunique(dropna=True))
overview[2].metric("Quality score", f"{quality.score:.1f}/100")
overview[3].metric("Classification", quality.status.value)

left, right = st.columns([1.3, 1])
with left:
    st.subheader("Dataset preview")
    st.dataframe(frame.head(100), use_container_width=True, hide_index=True)
with right:
    st.subheader("Quality findings")
    if quality.issues:
        issue_rows = [
            {"code": issue.code, "severity": issue.severity, "count": issue.count, "message": issue.message}
            for issue in quality.issues
        ]
        st.dataframe(pd.DataFrame(issue_rows), use_container_width=True, hide_index=True)
    else:
        st.success("No configured quality issues were detected.")
    st.json(quality.metrics)
