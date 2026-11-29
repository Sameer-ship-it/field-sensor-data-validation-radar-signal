# Synthetic example data

Every file in this directory is software-generated sample data. None of the
readings were acquired from radar equipment, RF hardware, or a field sensor.

- `synthetic_field_log.csv`: regular 50 Hz synthetic capture for the main dashboard and CLI.
- `synthetic_capture.json`: JSON-formatted capture with synthetic provenance metadata.
- `synthetic_quality_issues.csv`: intentionally includes a GPS out-of-range row, duplicate timestamp, irregular interval, missing reading, and large reading for validation demonstrations.

Recreate the examples with `python scripts/generate_synthetic_data.py`.
