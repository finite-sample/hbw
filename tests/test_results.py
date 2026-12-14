"""Check the report against the sample and objective the user can reconstruct."""

import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import hbw


def _sample():
    rng = np.random.default_rng(263)
    data = rng.standard_normal((100, 2))
    y = np.sin(data[:, 0]) + 0.1 * rng.standard_normal(len(data))
    return data, y


def _gaussian_score(x, y, h):
    # Pairwise Gaussian densities and their convolution, independent of hbw.
    n, d = x.shape
    dist2 = np.sum(((x[:, None] - x) / h) ** 2, axis=2)
    weights = np.exp(-dist2 / 2)
    np.fill_diagonal(weights, 0)
    if y is not None:
        prediction = weights @ y / weights.sum(axis=1)
        return np.mean((y - prediction) ** 2)
    integrated = np.mean(np.exp(-dist2 / 4)) / (2 * np.sqrt(np.pi) * h) ** d
    loo = weights.sum() / (n * (n - 1) * (np.sqrt(2 * np.pi) * h) ** d)
    return integrated - 2 * loo


@pytest.mark.parametrize(
    ("selector", "regression", "multivariate"),
    [
        (hbw.kde_bandwidth, False, False),
        (hbw.nw_bandwidth, True, False),
        (hbw.kde_bandwidth_mv, False, True),
        (hbw.nw_bandwidth_mv, True, True),
    ],
)
def test_result_uses_realized_sample(selector, regression, multivariate):
    data, y = _sample()
    x = data if multivariate else data[:, :1]
    args = (x, y) if regression else (x,)
    opts = {"seed": 7, "max_n": 40}
    h = selector(*args, **opts)
    result = selector(*args, **opts, return_result=True)
    assert isinstance(h, float)
    assert isinstance(result, hbw.BandwidthResult)
    assert result.bandwidth == h
    assert result.n_input == 100
    assert result.n_used == result.max_n == 40
    assert result.seed == 7
    assert result.n_features == x.shape[1]
    assert result.method == "newton_armijo"
    assert result.iterations >= 0
    assert result.criterion == ("loocv_mse" if regression else "lscv")
    idx = np.random.default_rng(7).choice(100, 40, replace=False)
    used = x[idx]
    if multivariate:
        assert result.scales == pytest.approx(used.std(axis=0, ddof=1))
        used = used / result.scales
    else:
        assert result.scales is None
    score = _gaussian_score(used, y[idx] if regression else None, h)
    assert result.score == pytest.approx(score, rel=1e-9)
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["bandwidth"] == h
    assert "40 of 100" in str(result)
    assert "seed 7" in result.summary()
    with pytest.raises(FrozenInstanceError):
        result.bandwidth = 0.0


@pytest.mark.parametrize(("max_n", "method"), [(40, "exact"), (None, "grid")])
def test_uniform_windows(max_n, method):
    x = np.linspace(-2, 2, 100)
    y = np.sin(x)
    opts = {"kernel": "unif", "max_n": max_n, "seed": 7}
    result = hbw.nw_bandwidth(x, y, **opts, return_result=True)
    assert result.bandwidth == hbw.nw_bandwidth(x, y, **opts)
    assert result.method == method
    assert result.candidates > 1
    assert result.iterations is None
    if max_n:
        idx = np.random.default_rng(7).choice(len(x), max_n, replace=False)
        x, y = x[idx], y[idx]
    mask = abs(x[:, None] - x) <= result.bandwidth
    np.fill_diagonal(mask, False)
    prediction = mask @ y / np.maximum(1, mask.sum(axis=1))
    assert result.score == pytest.approx(np.mean((prediction - y) ** 2))


@pytest.mark.parametrize("kernel", ["gauss", "unif"])
def test_full_sample_invariance(kernel):
    x, y = _sample()
    x = x[:, 0]
    opts = {"kernel": kernel, "return_result": True}
    original = hbw.nw_bandwidth(x, y, **opts)
    idx = np.random.default_rng(5).permutation(len(y))
    changed = hbw.nw_bandwidth(8 * x[idx], -2 * y[idx], **opts)
    assert changed.bandwidth == pytest.approx(8 * original.bandwidth, rel=1e-9)
    assert changed.score == pytest.approx(4 * original.score, rel=1e-9)
    assert "seed" not in original.summary()


def test_uniform_kde_multistart():
    data, _ = _sample()
    x = data[:, 0]
    result = hbw.kde_bandwidth(x, kernel="unif", return_result=True)
    assert result.starts == 12
    assert result.bandwidth == hbw.kde_bandwidth(x, kernel="unif")
    assert result.score == pytest.approx(hbw.lscv_score(x, result.bandwidth, "unif"))


def test_uniform_degenerate_and_extreme():
    opts = {"kernel": "unif", "return_result": True}
    constant = hbw.nw_bandwidth([1, 1, 1], [1, 2, 3], h0=2.5, **opts)
    assert constant.stop_reason == "constant_predictor"
    assert constant.bandwidth == 2.5
    assert constant.score is None
    zeros = hbw.nw_bandwidth(np.arange(100), np.zeros(100), **opts)
    assert zeros.stop_reason == "zero_response"
    assert zeros.score == 0
    large = hbw.nw_bandwidth([1, 2], [1e308, -1e308], **opts)
    assert large.score is None
    json.dumps(large.to_dict(), allow_nan=False)


def test_iteration_limit_retains_last_accepted_score():
    from hbw._optim import _newton_armijo

    def objective(h):
        return (h - 2) ** 2, 2 * (h - 2), 2

    result = _newton_armijo(objective, lambda h: (h - 2) ** 2, 1.0, 1e-6, max_iter=1)
    assert result.stop_reason == "iteration_limit"
    assert result.iterations == 1
    assert result.bandwidth == 2
    assert result.score == 0


def test_unsuccessful_search_is_visible():
    from hbw._optim import _newton_armijo

    result = _newton_armijo(lambda h: (1, 1, 1), lambda h: 1, 1.0, 1e-6)
    assert result.stop_reason == "line_search_failed"
    assert result.iterations == 0
    assert result.bandwidth == result.initial_bandwidth


@pytest.mark.parametrize("regression", [True, False])
def test_multivariate_raw_units(regression):
    x, y = _sample()
    opts = {"kernel": "epan", "standardize": False, "return_result": True}
    if regression:
        result = hbw.nw_bandwidth_mv(x, y, **opts)
        score = hbw.loocv_mse_mv(x, y, result.bandwidth, "epan")[0]
    else:
        result = hbw.kde_bandwidth_mv(x, **opts)
        score = hbw.lscv_mv(x, result.bandwidth, "epan")[0]
    assert result.scales is None
    assert result.score == pytest.approx(score)
