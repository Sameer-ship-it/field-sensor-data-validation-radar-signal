"""Generate deterministic synthetic sensor datasets for demos and tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    destination = Path(__file__).parents[1] / "data"
    destination.mkdir(exist_ok=True)
    rng = np.random.default_rng(17)
    sample_rate = 50.0
    count = 100
    times = pd.date_range("2025-01-15T10:00:00Z", periods=count, freq="20ms")
    readings = 2.1 + 0.32 * np.sin(2 * np.pi * 8.0 * np.arange(count) / sample_rate + 0.45)
    readings += rng.normal(0, 0.025, count)
    clean = pd.DataFrame(
        {
            "timestamp": times.astype(str),
            "sensor_id": "SIM-RADAR-001",
            "latitude": 12.9716 + np.linspace(0, 0.0008, count),
            "longitude": 77.5946 + np.linspace(0, 0.0007, count),
            "reading": readings.round(6),
            "sample_rate_hz": sample_rate,
            "gain_db": 18.0,
            "capture_id": "SIM-CAPTURE-001",
        }
    )
    clean.to_csv(destination / "synthetic_field_log.csv", index=False)

    records = []
    for index in range(24):
        records.append(
            {
                "timestamp": str(times[index]),
                "sensor_id": "SIM-RADAR-JSON-001",
                "latitude": 19.0760 + index * 0.0001,
                "longitude": 72.8777 + index * 0.0001,
                "reading": round(float(readings[index]), 6),
                "sample_rate_hz": sample_rate,
                "gain_db": 18.0,
                "capture_id": "SIM-JSON-CAPTURE-001",
            }
        )
    json_capture = {
        "metadata": {
            "classification": "synthetic",
            "description": "Simulated field capture; not real radar or hardware data.",
            "sample_rate_hz": sample_rate,
            "instrument": "software signal generator",
        },
        "records": records,
    }
    (destination / "synthetic_capture.json").write_text(json.dumps(json_capture, indent=2), encoding="utf-8")

    issues = clean.iloc[:18].copy()
    issues.loc[2, "latitude"] = 105.0
    issues.loc[5, "reading"] = 15.0
    issues.loc[7, "reading"] = np.nan
    issues.loc[8, "timestamp"] = issues.loc[7, "timestamp"]
    issues.loc[12, "timestamp"] = str(pd.Timestamp(issues.loc[11, "timestamp"]) + pd.Timedelta(milliseconds=90))
    issues.to_csv(destination / "synthetic_quality_issues.csv", index=False)


if __name__ == "__main__":
    main()
