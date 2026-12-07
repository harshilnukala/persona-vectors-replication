from pathlib import Path

import pytest

from persona_steering.plots import MissingResultsError, plot_steering_curve


def test_plot_refuses_missing_results(tmp_path: Path):
    with pytest.raises(MissingResultsError):
        plot_steering_curve(tmp_path)
