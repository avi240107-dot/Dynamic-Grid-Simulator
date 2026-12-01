from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_experiments import make_demo_series, chronological_split
from data_pipeline import make_one_step_features


def test_feature_pipeline_is_next_hour_and_chronological():
    hourly = make_demo_series(days=60)
    X, y = make_one_step_features(hourly)
    assert len(X) == len(y)
    assert X.index.equals(y.index)
    assert (X.index[0] > hourly.index[0])
    assert X.index.is_monotonic_increasing
    assert y.notna().all()


def test_chronological_split_has_no_overlap():
    hourly = make_demo_series(days=60)
    X, y = make_one_step_features(hourly)
    train_x, train_y, val_x, val_y, test_x, test_y = chronological_split(X, y)
    assert train_x.index.max() < val_x.index.min()
    assert val_x.index.max() < test_x.index.min()
    assert len(train_x) > len(val_x) > 0
    assert len(test_x) > 0


def test_feature_engineering_does_not_bridge_missing_hours():
    import numpy as np
    import pandas as pd
    from data_pipeline import make_one_step_features
    idx = pd.date_range("2024-01-01", periods=24 * 35, freq="h")
    values = np.linspace(0.2, 1.8, len(idx))
    series = pd.Series(values, index=idx)
    series.iloc[24 * 15:24 * 16] = float("nan")
    X, y = make_one_step_features(series)
    # The first valid rows after the gap must wait for a complete 24-hour window.
    after_gap = X.index[X.index >= idx[24 * 16]]
    assert len(after_gap) > 0
    assert after_gap.min() >= idx[24 * 16 + 24]


def test_uci_semicolon_loader(tmp_path):
    import pandas as pd
    from data_pipeline import load_hourly_load
    timestamps = pd.date_range("2024-01-01", periods=24 * 11, freq="h")
    frame = pd.DataFrame({
        "Date": timestamps.strftime("%d/%m/%Y"),
        "Time": timestamps.strftime("%H:%M:%S"),
        "Global_active_power": ["1.25"] * len(timestamps),
    })
    path = tmp_path / "uci_sample.txt"
    frame.to_csv(path, sep=";", index=False)
    hourly = load_hourly_load(path)
    assert len(hourly) == len(timestamps)
    assert abs(float(hourly.iloc[0]) - 1.25) < 1e-9
