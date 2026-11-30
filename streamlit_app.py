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
st.set_page_config(page_title="Field Sensor Radar Analysis", page_icon="📡", layout="wide")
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

st.subheader("GPS and timestamp review")
valid_gps = frame.loc[
    frame["latitude"].between(-90, 90) & frame["longitude"].between(-180, 180),
    ["latitude", "longitude", "sensor_id", "timestamp"],
].dropna(subset=["latitude", "longitude"])
gps_col, time_col = st.columns([1, 1])
with gps_col:
    if valid_gps.empty:
        st.info("No valid GPS coordinates are available to plot.")
    else:
        gps_figure = px.scatter_geo(
            valid_gps, lat="latitude", lon="longitude", color="sensor_id",
            hover_data=["timestamp"], title="Valid recorded GPS coordinates",
        )
        st.plotly_chart(gps_figure, use_container_width=True)
with time_col:
    timed = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    if timed.empty:
        st.info("No parseable timestamps are available to plot.")
    else:
        timestamp_figure = px.scatter(
            timed.reset_index(names="record_index"), x="timestamp", y="record_index", color="sensor_id",
            title="Timestamp coverage by record index", labels={"record_index": "Record index"},
        )
        st.plotly_chart(timestamp_figure, use_container_width=True)

st.subheader("Signal and FFT analysis")
sensors = [str(value) for value in frame["sensor_id"].dropna().unique()]
if sensors:
    selected_sensor = st.selectbox("Sensor", sensors)
    sensor_frame = frame.loc[frame["sensor_id"] == selected_sensor].dropna(subset=["reading"]).sort_values("timestamp")
    readings = sensor_frame["reading"].to_numpy(dtype=float)
    time_deltas = sensor_frame["timestamp"].diff().dt.total_seconds().dropna()
    positive_deltas = time_deltas[time_deltas > 0]
    sample_rate = 1.0 / float(positive_deltas.median()) if not positive_deltas.empty else None
    if len(readings) >= 2 and sample_rate and np.isfinite(readings).all():
        max_cutoff = sample_rate / 2.0
        with st.sidebar:
            filter_kind = st.selectbox("Filter", ["None", "Low-pass", "High-pass"])
            cutoff = st.slider("Cutoff frequency (Hz)", min_value=0.1, max_value=float(max(0.2, max_cutoff * 0.95)), value=float(min(5.0, max_cutoff * 0.5)))
        try:
            display_values = readings
            if filter_kind != "None":
                display_values = apply_filter(
                    readings,
                    sample_rate_hz=sample_rate,
                    cutoff_hz=cutoff,
                    kind="lowpass" if filter_kind == "Low-pass" else "highpass",
                )
            signal_result = analyze_signal(display_values, sample_rate)
            anomalies = detect_anomalies(readings)
            signal_figure = go.Figure()
            signal_figure.add_trace(go.Scatter(y=readings, mode="lines", name="Raw readings"))
            if filter_kind != "None":
                signal_figure.add_trace(go.Scatter(y=display_values, mode="lines", name=f"{filter_kind} filtered"))
            signal_figure.update_layout(title="Sensor samples", xaxis_title="Sample index", yaxis_title="Reading", hovermode="x unified")
            st.plotly_chart(signal_figure, use_container_width=True)

            frequency_figure = go.Figure(
                data=[go.Scatter(x=signal_result.frequencies_hz, y=signal_result.amplitudes, mode="lines", name="Magnitude")]
            )
            frequency_figure.update_layout(title="One-sided FFT magnitude spectrum", xaxis_title="Frequency (Hz)", yaxis_title="Amplitude")
            st.plotly_chart(frequency_figure, use_container_width=True)

            metrics = st.columns(6)
            metrics[0].metric("RMS", f"{signal_result.rms:.4g}")
            metrics[1].metric("Peak-to-peak", f"{signal_result.peak_to_peak:.4g}")
            metrics[2].metric("Dominant frequency", f"{signal_result.dominant_frequency_hz:.3g} Hz" if signal_result.dominant_frequency_hz is not None else "N/A")
            metrics[3].metric("Dominant phase", f"{signal_result.dominant_phase_rad:.3g} rad" if signal_result.dominant_phase_rad is not None else "N/A")
            metrics[4].metric("Spectral noise floor", f"{signal_result.noise_floor_amplitude:.3g}" if signal_result.noise_floor_amplitude is not None else "N/A")
            metrics[5].metric("Peak / floor", f"{signal_result.peak_to_noise_floor_db:.2f} dB" if signal_result.peak_to_noise_floor_db is not None else "N/A")
        except (ValueError, SensorDataError) as exc:
            st.warning(f"Signal processing could not be completed: {exc}")
    else:
        st.info("Signal analysis needs at least two finite readings and a positive timestamp-derived sampling rate.")
else:
    st.info("No sensor IDs are available for signal analysis.")

st.subheader("Explainable anomaly findings")
if anomalies:
    st.dataframe(
        pd.DataFrame(
            [{"sample_index": item.index, "reading": item.value, "detectors": ", ".join(item.methods), "explanation": item.explanation} for item in anomalies]
        ),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.write("No samples exceeded the configured Z-score or moving-window thresholds.")

if quality.metrics.get("irregular_sampling_rows", 0):
    st.warning("Irregular sampling was detected. FFT and digital filter results use a median timestamp-derived rate and should be treated as diagnostic until the samples are resampled onto a uniform time grid.")

report = build_technical_report(dataset, quality, signal_analysis=signal_result, anomalies=anomalies)
st.subheader("Download reports")
download_json, download_csv = st.columns(2)
with download_json:
    st.download_button("Download technical summary (JSON)", json_bytes(report), file_name="technical_summary.json", mime="application/json")
with download_csv:
    st.download_button("Download validation findings (CSV)", issues_csv_bytes(quality), file_name="validation_issues.csv", mime="text/csv")
