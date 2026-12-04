import argparse

import pytest

from field_sensor_radar.cli import build_parser, main


def test_build_parser_rejects_non_positive_sample_rate():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["sample.csv", "--sample-rate-hz", "0"])


def test_main_returns_exit_code_2_for_missing_file():
    assert isinstance(build_parser(), argparse.ArgumentParser)
    assert main(["nonexistent_sensor_file.csv"]) == 2
