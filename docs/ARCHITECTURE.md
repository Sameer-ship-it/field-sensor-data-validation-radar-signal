# Architecture

## Processing flow

```text
CSV / JSON
    |
    v
ingestion.load_dataset  ---> normalized DataFrame + ingestion parse findings
    |
    +----> validation.validate_dataset ---> PASS / WARNING / FAIL + issue metrics
    |
    +----> anomaly.detect_anomalies ------> explainable sample findings
    |
    +----> signals.analyze_signal --------> amplitude + FFT + phase estimate
                 |
                 +----> signals.apply_filter (Butterworth low-pass / high-pass)
    |
    +----> reporting ---------------------> JSON technical summary + CSV issue list
    |
    +----> streamlit_app.py --------------> interactive review and downloads
```

## Module boundaries

- `ingestion.py` owns format decoding, required-column checks, timestamp parsing, and numeric coercion.
- `validation.py` owns record completeness, duplicate timestamps, interval deviations, GPS bounds, robust sensor outliers, and dataset classification.
- `signals.py` contains pure signal generation, one-sided FFT characterization, a median spectral noise-floor estimate, and Butterworth filtering. The noise-floor ratio is descriptive and is not a calibrated SNR measurement.
- `anomaly.py` evaluates global Z-score and centered moving-window deviations with detector names and readable explanations.
- `reporting.py` converts results into portable JSON and CSV without binding to Streamlit or the CLI.
- `cli.py` and `streamlit_app.py` are thin interfaces over the same library modules.

## Quality score

The score begins at 100. It deducts 40 points multiplied by the fraction of unique rows with at least one failing issue, then deducts 10 points multiplied by the fraction of unique warning-only rows. It is clamped to 0–100. Any failing issue or score below 60 produces `FAIL`; otherwise any issue or score below 90 produces `WARNING`; remaining datasets are `PASS`. Thresholds are implementation defaults and should be reviewed for each deployment context.

## Sampling assumptions and limits

Sampling interval checks use the per-sensor median positive interval as a baseline and flag later records that differ by more than the configured relative tolerance. Signal sample rate is inferred from the median positive timestamp interval unless the CLI receives an explicit override. FFT frequency resolution depends on capture duration and sample count. Phase is the angle of the dominant complex FFT bin under the NumPy DFT convention; it is not an absolute hardware phase calibration. The spectral noise-floor estimate is the median of FFT bins excluding DC and the dominant bin plus its immediate neighbors; it is not calibrated SNR. Filters assume a uniformly sampled sequence. These tools do not validate radar hardware, RF front ends, antenna chains, calibration, or deployment performance.
