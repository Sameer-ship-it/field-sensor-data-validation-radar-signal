from pathlib import Path

import numpy as np

from field_sensor_radar.plotting import save_signal_analysis_figure
from field_sensor_radar.signals import analyze_signal


def test_static_signal_figure_is_written(tmp_path: Path):
    values = np.sin(2 * np.pi * 4 * np.arange(100) / 100)
    analysis = analyze_signal(values, 100)
    output = save_signal_analysis_figure(values, analysis, tmp_path / "signal.png")
    assert output.exists()
    assert output.stat().st_size > 0
