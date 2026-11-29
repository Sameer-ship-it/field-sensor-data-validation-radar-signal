import json

import pandas as pd

from field_sensor_radar.models import SensorDataset
from field_sensor_radar.reporting import build_technical_report, issues_csv_bytes, json_bytes
from field_sensor_radar.validation import validate_dataset


def test_report_serializers_include_provenance_and_csv_header():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=3, freq="1s", tz="UTC"),
            "sensor_id": ["S1"] * 3,
            "latitude": [1.0] * 3,
            "longitude": [2.0] * 3,
            "reading": [0.9, 1.0, 1.1],
        }
    )
    dataset = SensorDataset(frame, "sample.csv", "csv", {"classification": "synthetic"})
    quality = validate_dataset(dataset)
    report = build_technical_report(dataset, quality)
    parsed = json.loads(json_bytes(report))
    assert parsed["data_provenance"]["classification"] == "synthetic"
    assert issues_csv_bytes(quality).startswith(b"code,severity,message,count")
