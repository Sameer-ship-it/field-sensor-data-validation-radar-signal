from pathlib import Path

import numpy as np
import pytest

from field_sensor_radar.plotting import save_signal_analysis_figure
from field_sensor_radar.signals import analyze_signal


def test_static_signal_figure_is_written(tmp_path: Path):
    values = np.sin(2 * np.pi * 4 * np.arange(100) / 100)
    analysis = analyze_signal(values, 100)
    output = save_signal_analysis_figure(values, analysis, tmp_path / "signal.png")
    assert output.exists()
    assert output.stat().st_size > 0


def test_mismatched_sample_count_raises_value_error(tmp_path: Path):
    values = np.sin(2 * np.pi * 4 * np.arange(100) / 100)
    analysis = analyze_signal(values, 100)
    with pytest.raises(ValueError, match="sample count"):
        save_signal_analysis_figure(values[:10], analysis, tmp_path / "bad.png")
