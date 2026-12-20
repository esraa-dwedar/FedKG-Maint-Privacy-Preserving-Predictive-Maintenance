
import numpy as np
import pytest
import torch

from fedkg.data_azure import _impute_telemetry, _windows, W, HORIZON


def test_imputation_returns_finite_values_and_missingness():
    tele = np.array(
        [[[1, np.nan, 3, 4],
          [np.nan, 2, 3, 4],
          [5, 2, np.nan, 4],
          [6, 2, 7, 4]]],
        dtype=np.float32,
    )
    observed = np.isfinite(tele)

    imputed, missing = _impute_telemetry(tele, observed, train_end=3)

    assert imputed.shape == tele.shape
    assert missing.shape == tele.shape
    assert np.isfinite(imputed).all()
    assert set(np.unique(missing)).issubset({0.0, 1.0})
    assert missing[0, 0, 1] == 1.0
    assert missing[0, 1, 0] == 1.0


def test_imputation_forward_fills_and_uses_training_median():
    tele = np.array(
        [[[2, 10, 1, 4],
          [np.nan, np.nan, 3, 5],
          [6, 30, np.nan, 6],
          [np.nan, 1000, 9, 7]]],
        dtype=np.float32,
    )
    observed = np.isfinite(tele)

    imputed, _ = _impute_telemetry(tele, observed, train_end=3)

    # Leading missing value in channel 2 uses its training median.
    assert imputed[0, 0, 1] == pytest.approx(10.0)

    # Missing readings after an observation are forward-filled.
    assert imputed[0, 1, 0] == pytest.approx(2.0)
    assert imputed[0, 1, 1] == pytest.approx(10.0)

    # The missing reading at time 2 is filled from time 1.
    assert imputed[0, 2, 2] == pytest.approx(3.0)

    # A leading/following missing value uses prior data, not future data.
    assert imputed[0, 3, 0] == pytest.approx(6.0)


def test_imputation_uses_training_only_median_for_leading_missing_values():
    tele = np.array(
        [[[np.nan, 1, 1, 1],
          [2, 2, 2, 2],
          [4, 3, 3, 3],
          [1000, 4, 4, 4]]],
        dtype=np.float32,
    )
    observed = np.isfinite(tele)

    imputed, _ = _impute_telemetry(tele, observed, train_end=3)

    # Median of training observations [2, 4] is 3.
    # The future value 1000 must not affect this fallback.
    assert imputed[0, 0, 0] == pytest.approx(3.0)


def test_entirely_missing_channel_uses_zero_fallback():
    tele = np.full((2, 5, 4), np.nan, dtype=np.float32)
    observed = np.zeros_like(tele, dtype=bool)

    imputed, missing = _impute_telemetry(tele, observed, train_end=3)

    assert np.isfinite(imputed).all()
    assert np.all(imputed == 0.0)
    assert np.all(missing == 1.0)


@pytest.mark.parametrize(
    "tele,observed,train_end",
    [
        (np.zeros((2, 5, 3)), np.zeros((2, 5, 3), dtype=bool), 3),
        (np.zeros((2, 5, 4)), np.zeros((2, 5, 4), dtype=bool), 0),
        (np.zeros((2, 5, 4)), np.zeros((2, 5, 4), dtype=bool), 6),
    ],
)
def test_imputation_rejects_invalid_inputs(tele, observed, train_end):
    with pytest.raises(ValueError):
        _impute_telemetry(tele, observed, train_end)


def test_windows_shapes_and_labels():
    # Timeline is long enough for the 24-hour input and prediction horizon.
    machines, timeline, features = 2, 100, 5
    F = np.zeros((machines, timeline, features), dtype=np.float32)
    fail_cs = np.zeros((machines, timeline, 4), dtype=np.float32)

    # Machine 0, component 0 fails at hour 40.
    fail_cs[0, 40:, 0] = 1.0

    timestamps = np.array([30, 50], dtype=np.int64)

    X, y = _windows(F, fail_cs, timestamps, stride=1)

    assert isinstance(X, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    assert X.shape == (machines * len(timestamps), W, features)
    assert y.shape == (machines * len(timestamps), 4)

    # At t=30, failure at t+1...t+24 includes hour 40.
    assert y[0, 0].item() == 1.0

    # At t=50, the failure at hour 40 is outside the future horizon.
    assert y[1, 0].item() == 0.0


def test_windows_reject_invalid_stride():
    F = np.zeros((1, 100, 5), dtype=np.float32)
    fail_cs = np.zeros((1, 100, 4), dtype=np.float32)

    with pytest.raises(ValueError):
        _windows(F, fail_cs, np.array([30]), stride=0)


def test_windows_reject_incomplete_input_history():
    F = np.zeros((1, 100, 5), dtype=np.float32)
    fail_cs = np.zeros((1, 100, 4), dtype=np.float32)

    with pytest.raises(ValueError):
        _windows(F, fail_cs, np.array([W - 2]))


def test_windows_reject_prediction_horizon_beyond_timeline():
    F = np.zeros((1, 100, 5), dtype=np.float32)
    fail_cs = np.zeros((1, 100, 4), dtype=np.float32)

    with pytest.raises(ValueError):
        _windows(F, fail_cs, np.array([100 - HORIZON]))
