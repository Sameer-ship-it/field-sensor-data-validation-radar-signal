# Dataset schema

CSV files and JSON record objects must include:

| Field | Type | Meaning |
| --- | --- | --- |
| `timestamp` | ISO 8601 text | Sample acquisition time; normalized to UTC |
| `sensor_id` | text | Stable identifier for grouping records |
| `latitude` | number | WGS 84 latitude in degrees, inclusive range `[-90, 90]` |
| `longitude` | number | WGS 84 longitude in degrees, inclusive range `[-180, 180]` |
| `reading` | number | Sensor sample or measurement value |

Optional columns are retained for acquisition context. Examples use
`sample_rate_hz`, `gain_db`, and `capture_id`. A JSON document may be a top-level
array of records or an object with `metadata` and `records` properties. The
bundled JSON example declares `classification: synthetic`.

Unparseable non-empty timestamp and numeric values are coerced to missing
values and separately reported. Required columns absent from the file cause a
schema error. Row indices in generated issue reports are zero-based relative
to the parsed record table.
