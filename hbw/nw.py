"""NW bandwidth selection via LOOCV-MSE minimization."""

import warnings
from typing import Any, Literal, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._kernels import _KERNELS
from ._numba_nw import (
    _EXACT_THRESHOLD,
    exact_gaussian_row,
    gaussian_candidate_limit,
    gaussian_scale,
    loocv_mv_numba_gauss,
    loocv_numba_biweight,
    loocv_numba_cosine,
    loocv_numba_epan,
    loocv_numba_gauss,
    loocv_numba_triweight,
    loocv_numba_unif,
    loocv_score_mv_numba_gauss,
    loocv_score_numba_biweight,
    loocv_score_numba_cosine,
    loocv_score_numba_epan,
    loocv_score_numba_gauss,
    loocv_score_numba_triweight,
    loocv_score_numba_unif,
)
from ._optim import (
    _newton_armijo,
    _silverman_h,
    _subsample,
    _univariate_search,
)
from ._uniform_nw import _uniform_nw_bandwidth
from .result import BandwidthResult, _Search, _selection


def _gaussian_gaps(a: NDArray[Any], b: NDArray[Any], h: float) -> NDArray[Any]:
    """Scale pairwise differences before squaring, including integer inputs."""
    if np.issubdtype(a.dtype, np.integer):
        gap = np.maximum(a, b) - np.minimum(a, b)
        overflow = gap < 0
        with np.errstate(over="ignore"):
            scaled = gap / h
            if overflow.any():
                left, right = np.broadcast_arrays(a, b)
                scaled[overflow] = (left[overflow].astype(float) - right[overflow]) / h
        return scaled
    with np.errstate(over="ignore"):
        gap = np.subtract(a, b, dtype=float)
        overflow = ~np.isfinite(gap)
        gap /= h
        if overflow.any():
            left, right = np.broadcast_arrays(a, b)
            gap[overflow] = left[overflow] / h - right[overflow] / h
        return gap


def _gaussian_weights(
    u: NDArray[Any],
    *,
    leave_one_out: bool = False,
    factor: float = 1.0,
    points: tuple[NDArray[Any], NDArray[Any], float] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Return relative Gaussian weights and excess squared distances."""
    # The largest eligible weight cancels in the regression ratio. Dividing
    # by it before exponentiation keeps a neighbor even in a very sparse tail.
    if leave_one_out and len(u) < 2:
        msg = "Gaussian leave-one-out regression requires at least two rows"
        raise ValueError(msg)
    error = None
    if u.ndim == 3:
        # Keep the Neumaier summation error separate until the common
        # distance cancels, as in the compiled _gaussian_distances.
        r = np.zeros(u.shape[:2])
        error = np.zeros_like(r)
        for k in range(u.shape[2]):
            # A distant point can have an infinite squared distance and
            # zero weight. Leave it out of the rounding-error calculation.
            with np.errstate(over="ignore"):
                term = np.square(u[:, :, k])
                total = r + term
            delta = np.zeros_like(r)
            np.subtract(np.maximum(r, term), total, out=delta, where=np.isfinite(total))
            error += delta + np.minimum(r, term)
            r = total
    else:
        with np.errstate(over="ignore"):
            r = np.square(u)
    if leave_one_out:
        np.fill_diagonal(r, np.inf)
    nearest = r.min(axis=-1, keepdims=True)
    if points is not None:
        train, queries, scale = points
        for j in np.flatnonzero(nearest >= _EXACT_THRESHOLD):
            minimum = float(nearest[j, 0])
            if np.isfinite(minimum):
                limit = gaussian_candidate_limit(minimum)
                if np.count_nonzero(r[j] <= limit) == 1:
                    continue
            exact_gaussian_row(
                train, queries[j], scale, r[j], int(j) if leave_one_out else -1
            )
            nearest[j] = 0.0
            if error is not None:
                error[j] = 0.0
    r -= nearest
    if error is not None:
        r += error
        r -= r.min(axis=-1, keepdims=True)
    with np.errstate(over="ignore"):
        r *= factor
    w = np.exp(-0.5 * r)
    # Held-out and infinitely distant points make no derivative contribution.
    r[w == 0] = 0.0
    return w, r


def _gaussian_cv(
    x: NDArray[Any], y: NDArray[Any], h: float, order: int
) -> tuple[float, float, float]:
    """Return the loss and requested bandwidth derivatives for Gaussian weights."""
    scale, factor = gaussian_scale(h)
    u = _gaussian_gaps(x[:, None], x[None, :], scale)
    w, r = _gaussian_weights(u, leave_one_out=True, factor=factor, points=(x, x, scale))
    # A distant held-out response can dwarf differences between its
    # neighbors. Center at an eligible neighbor instead.
    reference = y[w.argmax(axis=1)].astype(float)
    change = np.zeros_like(w)
    np.subtract(y[None, :], reference[:, None], out=change, where=w != 0, dtype=float)
    den = w.sum(axis=1)
    mean = np.einsum("ij,ij->i", w, change) / den
    resid = (y - reference) - mean
    loss = float(np.mean(resid**2))
    if order == 0:
        return loss, 0.0, 0.0

    # Cancel the normalized moments before dividing by a small bandwidth.
    change -= mean[:, None]
    wp = w * r
    first = np.einsum("ij,ij->i", wp, change) / den
    mp = first / h
    grad = float(-2 * np.mean(resid * mp))
    if order == 1:
        return loss, grad, 0.0
    wpp = wp * (r - 3)
    second = np.einsum("ij,ij->i", wpp, change) - 2 * first * wp.sum(axis=1)
    mpp = second / den / h / h
    return loss, grad, float(2 * np.mean(mp * mp - resid * mpp))


def _nw_weights(
    u: NDArray[Any],
    h: float,
    kernel: str,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Return regression weights and their first two bandwidth derivatives.

    Gaussian weights are relative to the nearest eligible point. With
    r = (distance² - minimum distance²) / h², dr/dh = -2r/h. The compact
    kernels use their ordinary density weights K(u)/h.
    """
    if kernel == "gauss":
        w, r = _gaussian_weights(u)
        w1 = w * r / h
        return w, w1, w1 * (r - 3.0) / h
    if kernel == "epan":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        w2 = np.zeros_like(u, dtype=float)
        uu = u * u
        w[mask] = 0.75 * (1 - uu[mask]) / h
        w1[mask] = 0.75 * (-1 + 3 * uu[mask]) / (h * h)
        w2[mask] = 1.5 * (1 - 6 * uu[mask]) / (h**3)
        return w, w1, w2
    if kernel == "unif":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w[mask] = 0.5 / h
        w1 = np.zeros_like(u, dtype=float)
        w2 = np.zeros_like(u, dtype=float)
        w1[mask] = -0.5 / (h * h)
        w2[mask] = 1.0 / (h**3)
        return w, w1, w2
    if kernel == "biweight":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        w2 = np.zeros_like(u, dtype=float)
        uu = u * u
        one_minus_uu = 1 - uu
        w[mask] = (15 / 16) * one_minus_uu[mask] ** 2 / h
        w1[mask] = (15 / 16) * one_minus_uu[mask] * (5 * uu[mask] - 1) / (h * h)
        w2[mask] = (15 / 8) * (1 - 12 * uu[mask] + 15 * uu[mask] ** 2) / (h**3)
        return w, w1, w2
    if kernel == "triweight":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        w2 = np.zeros_like(u, dtype=float)
        uu = u * u
        one_minus_uu = 1 - uu
        w[mask] = (35 / 32) * one_minus_uu[mask] ** 3 / h
        w1[mask] = (35 / 32) * one_minus_uu[mask] ** 2 * (7 * uu[mask] - 1) / (h * h)
        w2[mask] = (
            (35 / 16)
            * (1 - 18 * uu[mask] + 45 * uu[mask] ** 2 - 28 * uu[mask] ** 3)
            / (h**3)
        )
        return w, w1, w2
    if kernel == "cosine":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        w2 = np.zeros_like(u, dtype=float)
        uu = u * u
        cos_val = np.cos(np.pi * u / 2)
        sin_val = np.sin(np.pi * u / 2)
        pi = np.pi
        w[mask] = (pi / 4) * cos_val[mask] / h
        w1[mask] = (
            (pi / 4) * (-cos_val[mask] + (pi * u[mask] / 2) * sin_val[mask]) / (h * h)
        )
        w2[mask] = (
            (pi / 4)
            * (
                (2 - pi**2 * uu[mask] / 4) * cos_val[mask]
                - 2 * pi * u[mask] * sin_val[mask]
            )
            / (h**3)
        )
        return w, w1, w2
    raise ValueError(f"Unknown kernel: {kernel}")


def loocv_mse_score(
    x: NDArray[Any],
    y: NDArray[Any],
    h: float,
    kernel: str = "gauss",
) -> float:
    """Compute only the LOOCV MSE (no gradient/Hessian).

    This is more efficient for grid search where only the score is needed.

    Args:
        x: Predictor values (1D array).
        y: Response values (1D array).
        h: Bandwidth.
        kernel: Kernel name: "gauss", "epan", or "unif".

    Returns:
        float: LOOCV MSE score.
    """
    if kernel == "gauss":
        return _gaussian_cv(x, y, h, order=0)[0]
    if kernel == "epan":
        u = (x[:, None] - x[None, :]) / h
        mask = np.abs(u) <= 1
        base = np.zeros_like(u, dtype=float)
        base[mask] = 0.75 * (1 - u[mask] ** 2) / h
    elif kernel == "unif":
        u = (x[:, None] - x[None, :]) / h
        mask = np.abs(u) <= 1
        base = np.zeros_like(u, dtype=float)
        base[mask] = 0.5 / h
    elif kernel == "biweight":
        u = (x[:, None] - x[None, :]) / h
        mask = np.abs(u) <= 1
        base = np.zeros_like(u, dtype=float)
        base[mask] = (15 / 16) * (1 - u[mask] ** 2) ** 2 / h
    elif kernel == "triweight":
        u = (x[:, None] - x[None, :]) / h
        mask = np.abs(u) <= 1
        base = np.zeros_like(u, dtype=float)
        base[mask] = (35 / 32) * (1 - u[mask] ** 2) ** 3 / h
    elif kernel == "cosine":
        u = (x[:, None] - x[None, :]) / h
        mask = np.abs(u) <= 1
        base = np.zeros_like(u, dtype=float)
        base[mask] = (np.pi / 4) * np.cos(np.pi * u[mask] / 2) / h
    else:
        raise ValueError(f"Unknown kernel: {kernel}")

    np.fill_diagonal(base, 0.0)
    num = base @ y
    den = base.sum(axis=1)
    den_safe = np.where(den == 0, np.finfo(float).eps, den)
    m = num / den_safe
    resid = y - m
    return float(np.mean(resid**2))


def _nw_weights_grad(
    u: NDArray[Any],
    h: float,
    kernel: str,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Return weights w, w' for Nadaraya-Watson (no second derivative)."""
    if kernel == "epan":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        uu = u * u
        w[mask] = 0.75 * (1 - uu[mask]) / h
        w1[mask] = 0.75 * (-1 + 3 * uu[mask]) / (h * h)
        return w, w1
    if kernel == "unif":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w[mask] = 0.5 / h
        w1 = np.zeros_like(u, dtype=float)
        w1[mask] = -0.5 / (h * h)
        return w, w1
    if kernel == "biweight":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        uu = u * u
        one_minus_uu = 1 - uu
        w[mask] = (15 / 16) * one_minus_uu[mask] ** 2 / h
        w1[mask] = (15 / 16) * one_minus_uu[mask] * (5 * uu[mask] - 1) / (h * h)
        return w, w1
    if kernel == "triweight":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        uu = u * u
        one_minus_uu = 1 - uu
        w[mask] = (35 / 32) * one_minus_uu[mask] ** 3 / h
        w1[mask] = (35 / 32) * one_minus_uu[mask] ** 2 * (7 * uu[mask] - 1) / (h * h)
        return w, w1
    if kernel == "cosine":
        mask = np.abs(u) <= 1
        w = np.zeros_like(u, dtype=float)
        w1 = np.zeros_like(u, dtype=float)
        cos_val = np.cos(np.pi * u / 2)
        sin_val = np.sin(np.pi * u / 2)
        pi = np.pi
        w[mask] = (pi / 4) * cos_val[mask] / h
        w1[mask] = (
            (pi / 4) * (-cos_val[mask] + (pi * u[mask] / 2) * sin_val[mask]) / (h * h)
        )
        return w, w1
    raise ValueError(f"Unknown kernel: {kernel}")


def loocv_mse_grad(
    x: NDArray[Any],
    y: NDArray[Any],
    h: float,
    kernel: str = "gauss",
) -> tuple[float, float]:
    """Compute LOOCV MSE and gradient (no Hessian) for NW bandwidth selection.

    This is more efficient than loocv_mse() when only loss and gradient are needed,
    as it skips the w'' computation required for the Hessian.

    Args:
        x: Predictor values (1D array).
        y: Response values (1D array).
        h: Bandwidth.
        kernel: Kernel name: "gauss", "epan", or "unif".

    Returns:
        tuple[float, float]: (loss, gradient) of the LOOCV MSE objective.
    """
    n = len(x)
    if kernel == "gauss":
        return _gaussian_cv(x, y, h, order=1)[:2]
    u = (x[:, None] - x[None, :]) / h
    w, w1 = _nw_weights_grad(u, h, kernel)
    np.fill_diagonal(w, 0.0)
    np.fill_diagonal(w1, 0.0)

    num = w @ y
    den = w.sum(axis=1)
    den_safe = np.where(den == 0, np.finfo(float).eps, den)
    m = num / den_safe

    num1 = w1 @ y
    den1 = w1.sum(axis=1)
    m1 = (num1 * den_safe - num * den1) / (den_safe**2)

    resid = y - m
    loss = float(np.mean(resid**2))
    grad = float((-2.0 / n) * np.sum(resid * m1))
    return loss, grad


def loocv_mse(
    x: NDArray[Any],
    y: NDArray[Any],
    h: float,
    kernel: str = "gauss",
) -> tuple[float, float, float]:
    """Compute LOOCV MSE, gradient, and Hessian for NW bandwidth selection.

    Args:
        x: Predictor values (1D array).
        y: Response values (1D array).
        h: Bandwidth.
        kernel: Kernel name: "gauss" or "epan".

    Returns:
        tuple[float, float, float]: (loss, gradient, hessian) of the LOOCV MSE
            objective.
    """
    n = len(x)
    if kernel == "gauss":
        return _gaussian_cv(x, y, h, order=2)
    u = (x[:, None] - x[None, :]) / h
    w, w1, w2 = _nw_weights(u, h, kernel)
    np.fill_diagonal(w, 0.0)
    np.fill_diagonal(w1, 0.0)
    np.fill_diagonal(w2, 0.0)

    num = w @ y
    den = w.sum(axis=1)
    den_safe = np.where(den == 0, np.finfo(float).eps, den)
    m = num / den_safe

    num1 = w1 @ y
    den1 = w1.sum(axis=1)
    m1 = (num1 * den_safe - num * den1) / (den_safe**2)

    num2 = w2 @ y
    den2 = w2.sum(axis=1)
    m2 = (num2 * den_safe - num * den2) / (den_safe**2) - 2 * m1 * den1 / den_safe

    resid = y - m
    loss = float(np.mean(resid**2))
    grad = float((-2.0 / n) * np.sum(resid * m1))
    hess = float((2.0 / n) * np.sum(m1 * m1 - resid * m2))
    return loss, grad, hess


# The compiled LOOCV objective for each kernel: (loss with gradient and
# Hessian, loss alone).
_LOOCV_NUMBA = {
    "gauss": (loocv_numba_gauss, loocv_score_numba_gauss),
    "epan": (loocv_numba_epan, loocv_score_numba_epan),
    "unif": (loocv_numba_unif, loocv_score_numba_unif),
    "biweight": (loocv_numba_biweight, loocv_score_numba_biweight),
    "triweight": (loocv_numba_triweight, loocv_score_numba_triweight),
    "cosine": (loocv_numba_cosine, loocv_score_numba_cosine),
}


@overload
def nw_bandwidth(
    x: ArrayLike,
    y: ArrayLike,
    kernel: str = "gauss",
    h0: float | None = None,
    max_n: int | None = 5000,
    seed: int | None = None,
    *,
    return_result: Literal[False] = False,
) -> float: ...


@overload
def nw_bandwidth(
    x: ArrayLike,
    y: ArrayLike,
    kernel: str = "gauss",
    h0: float | None = None,
    max_n: int | None = 5000,
    seed: int | None = None,
    *,
    return_result: Literal[True],
) -> BandwidthResult: ...


def nw_bandwidth(
    x: ArrayLike,
    y: ArrayLike,
    kernel: str = "gauss",
    h0: float | None = None,
    max_n: int | None = 5000,
    seed: int | None = None,
    *,
    return_result: bool = False,
) -> float | BandwidthResult:
    """Select a Nadaraya-Watson bandwidth by leave-one-out mean squared error.

    The uniform kernel searches distinct neighborhoods on samples up to 64
    observations and a fixed grid on larger samples. Other kernels use
    Newton-Armijo iterations with analytic gradients and Hessians.

    Args:
        x: Predictor values (1D array-like).
        y: Response values (1D array-like).
        kernel: Kernel name, including "gauss", "epan", or "unif".
        h0: Initial bandwidth guess. If None, uses Silverman's rule on x.
        max_n: Maximum sample size for optimization. If len(x) > max_n, a random
            subsample is used. Set to None to disable subsampling.
        seed: Random seed for reproducible subsampling.
        return_result: Return the score, sample and search diagnostics.

    Returns:
        The selected bandwidth, or a BandwidthResult if return_result=True.

    Examples:
        >>> import numpy as np
        >>> from hbw import nw_bandwidth
        >>> x = np.linspace(-2, 2, 200)
        >>> y = np.sin(x) + 0.1 * np.random.randn(len(x))
        >>> h = nw_bandwidth(x, y)
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if len(x_arr) != len(y_arr):
        raise ValueError(
            f"x and y must have same length, got {len(x_arr)} and {len(y_arr)}"
        )
    if kernel not in _KERNELS:
        raise ValueError(
            f"kernel must be one of {list(_KERNELS.keys())}, got {kernel!r}"
        )

    x_opt, y_opt = _subsample(x_arr, y_arr, max_n, np.random.default_rng(seed))
    response = cast("NDArray[Any]", y_opt)
    if kernel == "unif":
        search = _uniform_nw_bandwidth(x_opt, response, h0)
    else:
        objective, objective_score = _LOOCV_NUMBA[kernel]
        search = _univariate_search(
            lambda h: objective(x_opt, response, h),
            lambda h: objective_score(x_opt, response, h),
            x_opt,
            _silverman_h(x_opt, kernel) if h0 is None else h0,
            kernel,
        )
    return _selection(
        search, return_result, "loocv_mse", kernel, len(x_arr), len(x_opt), max_n, seed
    )


def loocv_mse_mv(
    data: NDArray[Any],
    y: NDArray[Any],
    h: float,
    kernel: str = "gauss",
) -> tuple[float, float, float]:
    """Compute LOOCV MSE, gradient, and Hessian for multivariate NW bandwidth selection.

    Uses product kernel with isotropic bandwidth h across all dimensions.

    Args:
        data: Predictor values, shape (n, d) where n is samples and d is dimension.
        y: Response values (1D array of length n).
        h: Bandwidth (scalar, applied to all dimensions).
        kernel: Kernel name: "gauss".

    Returns:
        tuple[float, float, float]: (loss, gradient, hessian) of the LOOCV MSE
            objective.
    """
    if kernel == "gauss":
        # The isotropic product is one Gaussian in squared Euclidean distance.
        return loocv_mse(data, y, h, kernel=kernel)
    K, Kp, Kpp, _, _, _ = _KERNELS[kernel]
    n, d = data.shape

    U = (data[:, None, :] - data[None, :, :]) / h

    K_vals = K(U)
    K_prod = np.prod(K_vals, axis=2) / h**d

    np.fill_diagonal(K_prod, 0.0)
    num = K_prod @ y
    den = K_prod.sum(axis=1)
    den_safe = np.where(den == 0, np.finfo(float).eps, den)
    m = num / den_safe

    Kp_vals = Kp(U)
    sum_ratio = np.zeros((n, n))
    for k in range(d):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                K_vals[:, :, k] != 0, Kp_vals[:, :, k] / K_vals[:, :, k], 0
            )
        sum_ratio += U[:, :, k] * ratio

    w1 = -(K_prod / h) * (d + sum_ratio)
    np.fill_diagonal(w1, 0.0)
    num1 = w1 @ y
    den1 = w1.sum(axis=1)
    m1 = (num1 * den_safe - num * den1) / (den_safe**2)

    Kpp_vals = Kpp(U)
    sum_d2 = np.zeros((n, n))
    for k in range(d):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(K_vals[:, :, k] != 0, Kp_vals[:, :, k] / K_vals[:, :, k], 0)
            r2 = np.where(K_vals[:, :, k] != 0, Kpp_vals[:, :, k] / K_vals[:, :, k], 0)
        sum_d2 += U[:, :, k] ** 2 * (r2 - r * r)

    # d2/dh2 [h^-d A] = h^-(d+2) A (d(d+1) + 2(d+1)S + S^2
    #                                + sum_k U_k^2 (K''/K - (K'/K)^2))
    w2 = (K_prod / (h * h)) * (
        (d + 1) * d + 2.0 * (d + 1) * sum_ratio + sum_ratio**2 + sum_d2
    )
    np.fill_diagonal(w2, 0.0)
    num2 = w2 @ y
    den2 = w2.sum(axis=1)
    m2 = (num2 * den_safe - num * den2) / (den_safe**2) - 2 * m1 * den1 / den_safe

    resid = y - m
    loss = float(np.mean(resid**2))
    grad = float((-2.0 / n) * np.sum(resid * m1))
    hess = float((2.0 / n) * np.sum(m1 * m1 - resid * m2))
    return loss, grad, hess


def _scott_h_mv_nw(data: NDArray[Any]) -> float:
    """Scott's rule of thumb for multivariate NW initial bandwidth."""
    n, d = data.shape
    std_avg = float(np.mean(np.std(data, axis=0, ddof=1)))
    return std_avg * n ** (-1.0 / (d + 4))


def _newton_armijo_mv_nw(
    data: NDArray[Any],
    y: NDArray[Any],
    h0: float,
    kernel: str,
    tol: float = 1e-5,
    max_iter: int = 15,
) -> _Search:
    """Run the multivariate search with the configured objective."""
    return _newton_armijo(
        lambda h: loocv_mse_mv(data, y, h, kernel),
        lambda h: loocv_mse_mv(data, y, h, kernel)[0],
        h0,
        0.01 * h0,
        tol=tol,
        max_iter=max_iter,
        check_change=True,
    )


def _newton_armijo_mv_nw_numba(
    data: NDArray[Any],
    y: NDArray[Any],
    h0: float,
    tol: float = 1e-5,
    max_iter: int = 15,
) -> _Search:
    """Run the multivariate search with the configured objective."""
    return _newton_armijo(
        lambda h: loocv_mv_numba_gauss(data, y, h),
        lambda h: loocv_score_mv_numba_gauss(data, y, h),
        h0,
        0.01 * h0,
        tol=tol,
        max_iter=max_iter,
        check_change=True,
    )


def nw_predict(
    x_train: ArrayLike,
    y_train: ArrayLike,
    x_test: ArrayLike,
    h: float,
    kernel: str = "gauss",
) -> NDArray[Any]:
    """Nadaraya-Watson kernel regression predictions.

    Args:
        x_train: Training predictor values (1D array-like).
        y_train: Training response values (1D array-like).
        x_test: Test predictor values where predictions are desired (1D array-like).
        h: Bandwidth (obtained from nw_bandwidth).
        kernel: Kernel function: "gauss", "epan", "unif", "biweight",
            "triweight", or "cosine".

    Returns:
        Predicted values at x_test locations.

    Examples:
        >>> import numpy as np
        >>> from hbw import nw_bandwidth, nw_predict
        >>> x = np.linspace(-2, 2, 200)
        >>> y = np.sin(x) + 0.1 * np.random.randn(len(x))
        >>> h = nw_bandwidth(x, y)
        >>> y_pred = nw_predict(x, y, x, h)  # in-sample predictions

    Notes:
        This function returns point estimates only. No confidence intervals or
        standard errors are provided. Key assumptions: smooth regression function,
        IID observations, design density bounded away from zero in region of interest.

        For inference, consider bootstrap resampling or see statsmodels.nonparametric.
    """
    x_tr = np.asarray(x_train, dtype=float).ravel()
    y_tr = np.asarray(y_train, dtype=float).ravel()
    x_te = np.asarray(x_test, dtype=float).ravel()

    if len(x_tr) != len(y_tr):
        raise ValueError(
            f"x_train and y_train must have same length, "
            f"got {len(x_tr)} and {len(y_tr)}"
        )
    if kernel not in _KERNELS:
        raise ValueError(
            f"kernel must be one of {list(_KERNELS.keys())}, got {kernel!r}"
        )

    K, _, _, _, _, _ = _KERNELS[kernel]

    if kernel == "gauss":
        scale, factor = gaussian_scale(h)
        u = _gaussian_gaps(x_te[:, None], x_tr[None, :], scale)
        w, _ = _gaussian_weights(u, factor=factor, points=(x_tr, x_te, scale))
        w /= w.sum(axis=1, keepdims=True)
        return w @ y_tr
    u = (x_te[:, None] - x_tr[None, :]) / h
    w = K(u)

    w_sum = w.sum(axis=1)
    w_sum_safe = np.where(w_sum == 0, np.finfo(float).eps, w_sum)
    y_pred = (w @ y_tr) / w_sum_safe

    zero_weight_mask = w_sum == 0
    if np.any(zero_weight_mask):
        y_pred[zero_weight_mask] = np.mean(y_tr)

    return y_pred


def nw_predict_mv(
    data_train: ArrayLike,
    y_train: ArrayLike,
    data_test: ArrayLike,
    h: float,
    kernel: str = "gauss",
) -> NDArray[Any]:
    """Multivariate Nadaraya-Watson kernel regression predictions using product kernel.

    Args:
        data_train: Training predictor values, shape (n_train, d).
        y_train: Training response values (1D array of length n_train).
        data_test: Test predictor values where predictions are desired, shape
            (n_test, d).
        h: Bandwidth (scalar, applied to all dimensions; obtained from
            nw_bandwidth_mv).
        kernel: Kernel function: "gauss", "epan", "unif", "biweight",
            "triweight", or "cosine".

    Returns:
        Predicted values at data_test locations.

    Examples:
        >>> import numpy as np
        >>> from hbw import nw_bandwidth_mv, nw_predict_mv
        >>> data = np.random.randn(500, 2)
        >>> y = np.sin(data[:, 0]) + 0.5 * data[:, 1] + 0.3 * np.random.randn(500)
        >>> h = nw_bandwidth_mv(data, y)
        >>> y_pred = nw_predict_mv(data, y, data, h)  # in-sample predictions

    Notes:
        This function returns point estimates only. No confidence intervals or
        standard errors are provided. Key assumptions: smooth regression function,
        IID observations, design density bounded away from zero in region of interest.
        Uses product kernel with isotropic bandwidth; data should be standardized
        for best results.

        For inference, consider bootstrap resampling or see statsmodels.nonparametric.
    """
    data_tr = np.asarray(data_train, dtype=float)
    y_tr = np.asarray(y_train, dtype=float).ravel()
    data_te = np.asarray(data_test, dtype=float)

    if data_tr.ndim == 1:
        data_tr = data_tr.reshape(-1, 1)
    if data_te.ndim == 1:
        data_te = data_te.reshape(-1, 1)

    if data_tr.ndim != 2:
        raise ValueError(f"data_train must be 2D array, got shape {data_tr.shape}")
    if data_te.ndim != 2:
        raise ValueError(f"data_test must be 2D array, got shape {data_te.shape}")
    if len(data_tr) != len(y_tr):
        raise ValueError(
            f"data_train and y_train must have same length, "
            f"got {len(data_tr)} and {len(y_tr)}"
        )
    if data_tr.shape[1] != data_te.shape[1]:
        raise ValueError(
            f"data_train and data_test must have same number of dimensions, "
            f"got {data_tr.shape[1]} and {data_te.shape[1]}"
        )
    if kernel not in _KERNELS:
        raise ValueError(
            f"kernel must be one of {list(_KERNELS.keys())}, got {kernel!r}"
        )

    K, _, _, _, _, _ = _KERNELS[kernel]

    if kernel == "gauss":
        scale, factor = gaussian_scale(h)
        U = _gaussian_gaps(data_te[:, None, :], data_tr[None, :, :], scale)
        w, _ = _gaussian_weights(U, factor=factor, points=(data_tr, data_te, scale))
        w /= w.sum(axis=1, keepdims=True)
        return w @ y_tr
    U = (data_te[:, None, :] - data_tr[None, :, :]) / h
    K_vals = K(U)
    w = np.prod(K_vals, axis=2)

    w_sum = w.sum(axis=1)
    w_sum_safe = np.where(w_sum == 0, np.finfo(float).eps, w_sum)
    y_pred = (w @ y_tr) / w_sum_safe

    zero_weight_mask = w_sum == 0
    if np.any(zero_weight_mask):
        y_pred[zero_weight_mask] = np.mean(y_tr)

    return y_pred


@overload
def nw_bandwidth_mv(
    data: ArrayLike,
    y: ArrayLike,
    kernel: str = "gauss",
    h0: float | None = None,
    max_n: int | None = 3000,
    seed: int | None = None,
    standardize: bool = True,
    *,
    return_result: Literal[False] = False,
) -> float: ...


@overload
def nw_bandwidth_mv(
    data: ArrayLike,
    y: ArrayLike,
    kernel: str = "gauss",
    h0: float | None = None,
    max_n: int | None = 3000,
    seed: int | None = None,
    standardize: bool = True,
    *,
    return_result: Literal[True],
) -> BandwidthResult: ...


def nw_bandwidth_mv(
    data: ArrayLike,
    y: ArrayLike,
    kernel: str = "gauss",
    h0: float | None = None,
    max_n: int | None = 3000,
    seed: int | None = None,
    standardize: bool = True,
    *,
    return_result: bool = False,
) -> float | BandwidthResult:
    """Select optimal multivariate NW bandwidth via Newton-Armijo on LOOCV-MSE.

    Uses product kernel with isotropic bandwidth across all dimensions.
    For best results, predictors should be standardized (each dimension scaled
    to similar variance).

    Args:
        data: Predictor values, shape (n, d) where n is samples and d is dimension.
        y: Response values (1D array of length n).
        kernel: Kernel function: "gauss", "epan", or "unif".
        h0: Initial bandwidth guess. If None, uses Scott's rule.
        max_n: Maximum sample size for optimization. If n > max_n, a random
            subsample is used. Set to None to disable subsampling.
        seed: Random seed for reproducible subsampling.
        standardize: If True, standardize each predictor dimension to unit
            variance before bandwidth selection.
        return_result: Return the score, sample and search diagnostics.

    Returns:
        The selected bandwidth, or a BandwidthResult if return_result=True.
        When standardized, the bandwidth is in scaled predictor units.

    Examples:
        >>> import numpy as np
        >>> from hbw import nw_bandwidth_mv
        >>> data = np.random.randn(500, 2)
        >>> y = np.sin(data[:, 0]) + 0.5 * data[:, 1] + 0.3 * np.random.randn(500)
        >>> h = nw_bandwidth_mv(data, y)
    """
    data_arr = np.asarray(data, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    if data_arr.ndim == 1:
        data_arr = data_arr.reshape(-1, 1)
    if data_arr.ndim != 2:
        raise ValueError(f"data must be 2D array, got shape {data_arr.shape}")
    if len(data_arr) != len(y_arr):
        raise ValueError(
            f"data and y must have same length, got {len(data_arr)} and {len(y_arr)}"
        )

    n, d = data_arr.shape
    if kernel not in _KERNELS:
        raise ValueError(
            f"kernel must be one of {list(_KERNELS.keys())}, got {kernel!r}"
        )
    if d > 4:
        warnings.warn(
            f"Dimension d={d} is high; NW regression becomes unreliable due to "
            "curse of dimensionality",
            stacklevel=2,
        )

    data_opt, sampled_y = _subsample(
        data_arr, y_arr, max_n, np.random.default_rng(seed)
    )
    y_opt = cast("NDArray[Any]", sampled_y)
    scales = None
    if standardize:
        stds = np.std(data_opt, axis=0, ddof=1)
        stds = np.where(stds > 0, stds, 1.0)
        data_opt = data_opt / stds
        scales = tuple(map(float, stds))

    if h0 is None:
        h0 = _scott_h_mv_nw(data_opt)

    if kernel == "gauss":
        search = _newton_armijo_mv_nw_numba(data_opt, y_opt, h0)
    else:
        search = _newton_armijo_mv_nw(data_opt, y_opt, h0, kernel)
    return _selection(
        search,
        return_result,
        "loocv_mse",
        kernel,
        n,
        len(data_opt),
        max_n,
        seed,
        d,
        scales,
    )
