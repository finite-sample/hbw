"""Compare Gaussian regression against independent normalized weights."""

import numpy as np
import pytest
from scipy.special import softmax

from hbw import (
    loocv_mse,
    loocv_mse_grad,
    loocv_mse_mv,
    loocv_mse_score,
    nw_predict,
    nw_predict_mv,
)
from hbw._numba_nw import (
    loocv_mv_numba_gauss,
    loocv_numba_gauss,
    loocv_score_mv_numba_gauss,
    loocv_score_numba_gauss,
)


def test_prediction_inside_gap():
    x = np.arange(4.0)
    y = np.array([0.0, 10.0, 10.0, 0.0])
    for h in (0.1, 0.01):
        np.testing.assert_allclose(nw_predict(x, y, [1.5], h), [10.0])
        np.testing.assert_allclose(
            nw_predict_mv(np.column_stack([x, x]), y, [[1.5, 1.5]], h), [10.0]
        )


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        ([0.0, 10.0, 10.0, 0.0], 62.5),
        ([10.0, 20.0, 20.0, 10.0], 62.5),
        ([10.0, 10.0, 10.0, 10.0], 0.0),
    ],
)
def test_leave_one_out_at_small_bandwidth(y, expected):
    x = np.arange(4.0)
    y = np.array(y)
    h = 0.01
    xy = np.column_stack([x, x])
    for fn, data in (
        (loocv_mse, x),
        (loocv_numba_gauss, x),
        (loocv_mse_mv, xy),
        (loocv_mv_numba_gauss, xy),
    ):
        np.testing.assert_allclose(fn(data, y, h), [expected, 0, 0], atol=1e-12)
    np.testing.assert_allclose(loocv_mse_grad(x, y, h), [expected, 0])
    assert loocv_mse_score(x, y, h) == pytest.approx(expected)
    assert loocv_score_numba_gauss(x, y, h) == pytest.approx(expected)
    assert loocv_score_mv_numba_gauss(xy, y, h) == pytest.approx(expected)


@pytest.mark.parametrize("distance", [24.0, 42.0])
@pytest.mark.parametrize("ndim", [1, 2])
def test_derivatives_for_isolated_points(distance, ndim):
    # At the isolated point, the two closest observations have comparable
    # relative weights. Their absolute weights or their cubes underflow.
    x = np.array([0.0, 0.01, 0.02, distance])
    y = np.array([1.0, 3.0, 0.0, 4.0])
    data = x[:, None]
    if ndim == 2:
        data = np.column_stack([x, x / 3])
    d2 = ((data[:, None, :] - data[None, :, :]) ** 2).sum(axis=2)

    def loss(h):
        logits = -0.5 * d2 / h**2
        np.fill_diagonal(logits, -np.inf)
        return np.mean((softmax(logits, axis=1) @ y - y) ** 2)

    eps = 0.001
    below, score, above = (loss(h) for h in (1.0 - eps, 1.0, 1.0 + eps))
    grad = (above - below) / (2 * eps)
    hess = (above - 2 * score + below) / eps**2
    expected = [score, grad, hess]
    opts = {"rtol": 1e-5, "atol": 1e-6}
    point = softmax(-0.5 * d2[-1, :-1]) @ y[:-1]
    np.testing.assert_allclose(nw_predict_mv(data[:-1], y[:-1], data[-1:], 1), [point])
    if ndim == 1:
        np.testing.assert_allclose(nw_predict(x[:-1], y[:-1], x[-1:], 1), [point])
        np.testing.assert_allclose(loocv_mse(x, y, 1.0), expected, **opts)
        np.testing.assert_allclose(loocv_mse_grad(x, y, 1.0), expected[:2], **opts)
        np.testing.assert_allclose(loocv_numba_gauss(x, y, 1.0), expected, **opts)
        assert loocv_mse_score(x, y, 1.0) == pytest.approx(score)
        assert loocv_score_numba_gauss(x, y, 1.0) == pytest.approx(score)
    np.testing.assert_allclose(loocv_mse_mv(data, y, 1.0), expected, **opts)
    np.testing.assert_allclose(loocv_mv_numba_gauss(data, y, 1.0), expected, **opts)
    assert loocv_score_mv_numba_gauss(data, y, 1.0) == pytest.approx(score)


def test_compiled_weights_do_not_square_integers():
    x = np.array([0, 1, 4_000_000_000], dtype=np.int64)
    y = np.array([0.0, 0.0, 1.0])
    # Only the isolated last observation can have nonzero error.
    for fn, score, data in (
        (loocv_numba_gauss, loocv_score_numba_gauss, x),
        (loocv_mv_numba_gauss, loocv_score_mv_numba_gauss, x[:, None]),
    ):
        assert fn(data, y, 1.0)[0] == pytest.approx(1 / 3)
        assert score(data, y, 1.0) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("points", "other_loss"),
    [
        ([[0.0, 0.0], [0.0, 2.0], [2.0**30, 0.0]], 2),
        ([[2.0**30, 0.0, 0.0], [0.0, 2.0**30, 2.0], [0.0, 0.0, 0.0]], 1),
    ],
)
def test_common_distance_cancels_across_predictors(points, other_loss):
    x = np.array(points)
    y = np.array([0.0, 1.0, 0.0])
    # For the last row, squared distances differ by exactly four,
    # leaving weights proportional to 1 and exp(-2).
    prediction = 1 / (1 + np.exp(2))
    np.testing.assert_allclose(nw_predict_mv(x[:2], y[:2], x[2:], 1), [prediction])
    expected = (other_loss + prediction**2) / 3
    assert loocv_mse_mv(x, y, 1.0)[0] == pytest.approx(expected)
    assert loocv_mv_numba_gauss(x, y, 1.0)[0] == pytest.approx(expected)
    assert loocv_score_mv_numba_gauss(x, y, 1.0) == pytest.approx(expected)


@pytest.mark.parametrize("scale", [1e155, 1e-155])
def test_scale_before_squaring_distances(scale):
    x = np.arange(3.0)
    y = np.array([0.0, 1.0, 0.0])
    expected = loocv_mse_score(x, y, 1.0)
    for data in (x * scale, x[:, None] * scale):
        assert loocv_numba_gauss(data, y, scale)[0] == pytest.approx(expected)
        assert loocv_score_numba_gauss(data, y, scale) == pytest.approx(expected)


@pytest.mark.parametrize("offset", [0, 2**53])
def test_integer_translation(offset):
    x = np.arange(3, dtype=np.int64) + offset
    y = np.array([0.0, 1.0, 0.0])
    for data in (x, x[:, None]):
        assert loocv_numba_gauss(data, y, 0.01)[0] == pytest.approx(1.0)
        assert loocv_score_numba_gauss(data, y, 0.01) == pytest.approx(1.0)


def test_infinite_distance_has_zero_weight():
    np.testing.assert_allclose(
        nw_predict_mv([[0.0], [1e155]], [1.0, 0.0], [[0.0]], 1.0), [1.0]
    )
    # The two pairs each have a single eligible, finite neighbor.
    x = np.array([0.0, 1.0, 1e155, 1e155])
    y = np.array([0.0, 1.0, 0.0, 2.0])
    expected = [2.5, 0.0, 0.0]
    np.testing.assert_allclose(loocv_mse(x, y, 1.0), expected)
    np.testing.assert_allclose(loocv_mse_mv(x[:, None], y, 1.0), expected)
    for data in (x, x[:, None]):
        np.testing.assert_allclose(loocv_numba_gauss(data, y, 1.0), expected)
        assert loocv_score_numba_gauss(data, y, 1.0) == pytest.approx(expected[0])


def test_tie_across_zero():
    x = np.array([-1.0, 4.0, 9.0])
    y = np.array([0.0, 0.0, 1.0])
    h = 3 * 2.0**-30
    for data in (x, x[:, None]):
        assert loocv_numba_gauss(data, y, h)[0] == pytest.approx(5 / 12)
        assert loocv_score_numba_gauss(data, y, h) == pytest.approx(5 / 12)


def test_normalize_before_averaging():
    x = np.zeros(2)
    y = np.full(2, 1e308)
    np.testing.assert_allclose(nw_predict(x, y, [0.0], 1.0), [1e308])
    np.testing.assert_allclose(nw_predict_mv(x[:, None], y, [[0.0]], 1.0), [1e308])


def test_large_constant_response_has_zero_error():
    x = np.zeros(3)
    y = np.full(3, 2.0**1023)
    for data in (x, x[:, None]):
        np.testing.assert_allclose(loocv_numba_gauss(data, y, 1.0), [0.0, 0.0, 0.0])
        assert loocv_score_numba_gauss(data, y, 1.0) == 0.0
    np.testing.assert_allclose(loocv_mse(x, y, 1.0), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(loocv_mse_grad(x, y, 1.0), [0.0, 0.0])
    assert loocv_mse_score(x, y, 1.0) == 0.0


def test_unsigned_distances():
    x = np.arange(3, dtype=np.uint8)
    y = np.array([0.0, 1.0, 0.0])
    assert loocv_mse_score(x, y, 0.01) == 1.0
    assert loocv_mse_grad(x, y, 0.01)[0] == 1.0
    assert loocv_mse(x, y, 0.01)[0] == 1.0
    assert loocv_mse_mv(x[:, None], y, 0.01)[0] == 1.0


def test_opposite_signs_at_large_scale():
    x = np.array([0.0, 1e308])
    y = np.array([0.0, 1.0])
    expected = [1 / (1 + np.exp(1.5))]
    np.testing.assert_allclose(nw_predict(x, y, [-1e308], 1e308), expected)
    np.testing.assert_allclose(
        nw_predict_mv(x[:, None], y, [[-1e308]], 1e308), expected
    )


@pytest.mark.parametrize(
    ("x", "y", "h", "expected"),
    [
        (np.array([0.0, 0.0, 40.0, 40.0]), [2.0**60, 2.0**60, 0.0, 1.0], 1.0, 0.5),
        (
            np.array([2**53, 2**53 + 1, 2**53 + 2, -(2**63), -(2**63)]),
            [0.0, 1.0, 0.0, 0.0, 0.0],
            0.01,
            0.6,
        ),
    ],
)
def test_local_neighborhoods_are_independent_of_distant_pairs(x, y, h, expected):
    y = np.asarray(y)
    for order in (np.arange(len(x)), np.roll(np.arange(len(x)), 2)):
        a, b = x[order], y[order]
        assert loocv_mse_score(a, b, h) == pytest.approx(expected)
        np.testing.assert_allclose(loocv_mse_grad(a, b, h), [expected, 0])
        np.testing.assert_allclose(loocv_mse(a, b, h), [expected, 0, 0])
        np.testing.assert_allclose(loocv_mse_mv(a[:, None], b, h), [expected, 0, 0])
        for data in (a, a[:, None]):
            np.testing.assert_allclose(loocv_numba_gauss(data, b, h), [expected, 0, 0])


def test_held_out_response_does_not_change_neighbor_derivative():
    x = np.array([0.0, 16.0, 16.0625])
    y = np.array([2.0**60, 0.0, 1.0])
    r = x[2] ** 2 - x[1] ** 2
    p = 1 / (1 + np.exp(r / 2))
    # The other rows give negligible weight to the isolated point.
    expected = -2 * (y[0] - p) * r * p * (1 - p) / 3
    for fn in (loocv_mse, loocv_mse_grad, loocv_numba_gauss):
        assert fn(x, y, 1.0)[1] == pytest.approx(expected)
    for fn in (loocv_mse_mv, loocv_mv_numba_gauss):
        assert fn(x[:, None], y, 1.0)[1] == pytest.approx(expected)


def test_divide_by_bandwidth_after_canceling_moments():
    for x, y, h, loss in (
        (np.array([0, 1, 3]) * 1e-155, np.ones(3), 1e-155, 0.0),
        (np.zeros(3), np.arange(3.0), 1e-310, 1.5),
    ):
        for fn in (loocv_mse, loocv_numba_gauss):
            np.testing.assert_allclose(fn(x, y, h), [loss, 0, 0])
        for fn in (loocv_mse_mv, loocv_mv_numba_gauss):
            np.testing.assert_allclose(fn(x[:, None], y, h), [loss, 0, 0])


def test_equal_norms_are_tied_before_bandwidth_scaling():
    points = np.array([[3.0, 4.0], [5.0, 0.0], [0.0, 0.0]])
    y = np.array([0.0, 1.0, 0.0])
    h = 3 * 2.0**-30
    for order in ([0, 1, 2], [1, 0, 2]):
        a, b = points[order], y[order]
        np.testing.assert_allclose(nw_predict_mv(a[:2], b[:2], a[2:], h), [0.5])
        for fn in (loocv_mse_mv, loocv_mv_numba_gauss):
            np.testing.assert_allclose(fn(a, b, h), [0.75, 0.0, 0.0])
        assert loocv_score_mv_numba_gauss(a, b, h) == pytest.approx(0.75)


@pytest.mark.parametrize("h", [1e-160, 1e-320])
def test_no_representable_squared_distance(h):
    x = np.arange(3.0)
    # At the middle point the endpoints tie. Each endpoint predicts 1.
    expected = [2 / 3, 0, 0]
    np.testing.assert_allclose(nw_predict(x, x, [0.5, 3.0], h), [0.5, 2])
    np.testing.assert_allclose(
        nw_predict_mv(x[:, None], x, [[0.5], [3.0]], h), [0.5, 2]
    )
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(loocv_mse(x, x, h), expected)
        np.testing.assert_allclose(loocv_mse(x.astype(int), x, h), expected)
    np.testing.assert_allclose(loocv_mse_mv(x[:, None], x, h), expected)
    np.testing.assert_allclose(loocv_mse_grad(x, x, h), expected[:2])
    assert loocv_mse_score(x, x, h) == pytest.approx(expected[0])
    for data in (x, x[:, None]):
        np.testing.assert_allclose(loocv_numba_gauss(data, x, h), expected)
        assert loocv_score_numba_gauss(data, x, h) == pytest.approx(expected[0])


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ((2**27 + 1, 0, 0), (2**27, 2**14, 1)),
        ((3 * (2**27 + 3), 4 * (2**27 + 3), 0), (5 * (2**27 + 3), 0, 0)),
        # The apparent gap exceeds the entire range of nonzero weights.
        ((3 * (2**50 + 3), 4 * (2**50 + 3), 0), (5 * (2**50 + 3), 0, 0)),
    ],
)
def test_rounding_an_individual_square_preserves_ties(a, b):
    assert sum(v**2 for v in a) == sum(v**2 for v in b)
    x = np.array([a, b, (0, 0, 0)], dtype=float)
    y = np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(nw_predict_mv(x[:2], y[:2], x[2:], 1.0), [0.5])
    for fn in (loocv_mse_mv, loocv_mv_numba_gauss):
        np.testing.assert_allclose(fn(x, y, 1.0), [0.75, 0.0, 0.0])
    assert loocv_score_mv_numba_gauss(x, y, 1.0) == pytest.approx(0.75)


def test_remote_single_candidate_avoids_exact_arithmetic(monkeypatch):
    def unexpected(*args):
        pytest.fail("A unique, isolated neighbor needs no exact arithmetic")

    monkeypatch.setattr("hbw.nw.exact_gaussian_row", unexpected)
    x = np.arange(3.0)
    np.testing.assert_allclose(nw_predict(x, x, [10.0], 1e-6), [2.0])
    np.testing.assert_allclose(nw_predict_mv(x[:, None], x, [[10.0]], 1e-6), [2.0])
