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
