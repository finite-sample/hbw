"""Numba-accelerated NW regression bandwidth selection via fused LOOCV computation."""

# numba ships py.typed but re-exports `get_thread_id` without naming it in
# __all__, so pyright treats every `numba.get_thread_id()` here as a private
# import. It is numba's documented threading-layer API and exists at runtime;
# the gap is in numba's own re-export, not in this module.
# pyright: reportPrivateImportUsage=false

import math
from fractions import Fraction

import numba
import numpy as np
from numba.extending import register_jitable
from numpy.typing import NDArray

_PI = math.pi
_PI_4 = _PI / 4
_PI_2 = _PI / 2


@register_jitable
def gaussian_scale(h: float) -> tuple[float, float]:
    """Split h so a common power of two scales distances before summing."""
    # Dividing by h directly can break an exact tie such as (3, 4) and
    # (5, 0). Apply the remaining factor after subtracting the nearest norm.
    scale = math.ldexp(1.0, min(math.frexp(h)[1], 1023))
    return scale, (scale / h) ** 2


@numba.njit(inline="always")
def _scaled_gap(a: float, b: float, h: float) -> float:
    """Preserve adjacent integers even when their absolute levels exceed 2**53."""
    if (a < 0) != (b < 0):
        # Opposite signs can overflow integer subtraction.
        gap = float(a) - float(b)
        if math.isfinite(gap):
            return gap / h
        return float(a) / h - float(b) / h
    return (max(a, b) - min(a, b)) / h


# Once a squared distance loses half the significand to the integer part,
# rounding a single square can affect the differences used by the kernel.
_EXACT_THRESHOLD = 2.0**26


@register_jitable
def gaussian_candidate_limit(nearest: float) -> float:
    """Allow both for rounding at large distances and for nonzero weights."""
    # With the minimum remaining scale factor (1/4), exp(-8192/8) is zero.
    # Keep an extra half-significand margin in case a rounded square or sum
    # made a true tie look like a unique minimum.
    return nearest * (1.0 + 2.0**-26) + 8192.0


@numba.njit
def _needs_exact_loo(distances: NDArray, j: int, nearest: float) -> bool:
    """Skip exact arithmetic when only one observation can carry weight."""
    if nearest < _EXACT_THRESHOLD:
        return False
    limit = gaussian_candidate_limit(nearest)
    found = False
    for i in range(len(distances)):
        if i != j and distances[i] <= limit:
            if found:
                return True
            found = True
    return not math.isfinite(nearest)


def exact_gaussian_row(
    train: NDArray, query: NDArray, scale: float, distances: NDArray, omit: int
) -> int:
    """Subtract squared distances exactly before scaling a very remote row."""
    # Using the original coordinates also recovers gaps that overflowed.
    target = [Fraction(v) for v in np.atleast_1d(query).tolist()]
    norms = {}
    for i, point in enumerate(train.reshape(len(train), -1).tolist()):
        if i != omit:
            norms[i] = sum(
                (a - Fraction(b)) ** 2 for a, b in zip(target, point, strict=True)
            )
    index = min(norms, key=norms.__getitem__)
    unit = Fraction(float(scale)) ** 2
    for i, norm in norms.items():
        excess = (norm - norms[index]) / unit
        # gaussian_scale's remaining multiplier is at least 1/4. Even
        # then exp(-8192/8) rounds to zero. Avoid converting huge fractions.
        distances[i] = float(excess) if excess < 8192 else math.inf
    return index


@numba.njit
def _exact_loo(x: NDArray, j: int, h: float, distances: NDArray) -> int:
    """Keep the Python callback outside the ordinary compiled loop."""
    with numba.objmode(index="int64"):
        index = exact_gaussian_row(x, x[j], h, distances, j)
    return int(index)


@numba.njit
def _gaussian_distances(
    x: NDArray, j: int, h: float, distances: NDArray
) -> tuple[float, int]:
    """Store standardized squared distances, excluding the held-out point."""
    n = len(x)
    nearest = math.inf
    index = 0
    if x.ndim == 1:
        for i in range(n):
            if i != j:
                d = _scaled_gap(x[j], x[i], h)
                distances[i] = d * d
                if distances[i] < nearest:
                    nearest, index = distances[i], i
        if _needs_exact_loo(distances, j, nearest):
            return 0.0, _exact_loo(x, j, h, distances)
        return nearest, index

    # Neumaier summation retains the small terms until the nearest total
    # cancels. Rounding the full sum first would make 2**60 and 2**60 + 4
    # identical. Fastmath reassociation would erase the correction.
    errors = np.empty(n)
    for i in range(n):
        if i == j:
            continue
        dist = error = 0.0
        for k in range(x.shape[1]):
            d = _scaled_gap(x[j, k], x[i, k], h)
            term = d * d
            total = dist + term
            if not math.isfinite(total):
                dist = math.inf
                error = 0.0
                break
            error += (max(dist, term) - total) + min(dist, term)
            dist = total
        distances[i] = dist
        errors[i] = error
        nearest = min(nearest, dist)
    if _needs_exact_loo(distances, j, nearest):
        return 0.0, _exact_loo(x, j, h, distances)
    centered_min = math.inf
    for i in range(n):
        if i != j:
            distances[i] = (distances[i] - nearest) + errors[i]
            if distances[i] < centered_min:
                centered_min, index = distances[i], i
    return centered_min, index


@numba.njit(parallel=True)
def loocv_numba_gauss(x: NDArray, y: NDArray, h: float) -> tuple[float, float, float]:
    """Gaussian leave-one-out loss and derivatives, for vectors or matrices."""
    n = len(x)
    if n < 2:
        raise ValueError("Gaussian leave-one-out regression requires at least two rows")
    n_threads = numba.get_num_threads()
    local_loss = np.zeros(n_threads)
    local_grad = np.zeros(n_threads)
    local_hess = np.zeros(n_threads)

    scale, factor = gaussian_scale(h)
    for j in numba.prange(n):
        tid = numba.get_thread_id()
        distances = np.empty(n)
        nearest, index = _gaussian_distances(x, j, scale, distances)
        reference = float(y[index])
        num = den = num_p = den_p = num_pp = den_pp = 0.0

        # Dividing by the closest neighbor's weight cancels in the ratio.
        # Accumulate h*w' and h²*w'' for these relative weights.
        for i in range(n):
            if i == j:
                continue
            r = (distances[i] - nearest) * factor
            w = math.exp(-0.5 * r)
            if w == 0.0:
                continue
            wp = w * r
            wpp = wp * (r - 3.0)
            # As in _gaussian_cv, preserve differences between neighbors.
            change = float(y[i]) - reference
            num += w * change
            den += w
            num_p += wp * change
            den_p += wp
            num_pp += wpp * change
            den_pp += wpp

        m = num / den
        scaled_prime = (num_p - m * den_p) / den
        mp = scaled_prime / h
        mpp = (num_pp - m * den_pp - 2 * scaled_prime * den_p) / den / h / h
        resid = (float(y[j]) - reference) - m
        local_loss[tid] += resid * resid
        local_grad[tid] += -2.0 * resid * mp
        local_hess[tid] += 2.0 * (mp * mp - resid * mpp)

    inv_n = 1.0 / n
    return local_loss.sum() * inv_n, local_grad.sum() * inv_n, local_hess.sum() * inv_n


@numba.njit(parallel=True)
def loocv_score_numba_gauss(x: NDArray, y: NDArray, h: float) -> float:
    """Compute Gaussian leave-one-out loss alone for Armijo backtracking."""
    n = len(x)
    if n < 2:
        raise ValueError("Gaussian leave-one-out regression requires at least two rows")
    local_loss = np.zeros(numba.get_num_threads())
    scale, factor = gaussian_scale(h)
    for j in numba.prange(n):
        tid = numba.get_thread_id()
        distances = np.empty(n)
        nearest, index = _gaussian_distances(x, j, scale, distances)
        reference = float(y[index])
        num = den = 0.0
        for i in range(n):
            if i == j:
                continue
            r = (distances[i] - nearest) * factor
            w = math.exp(-0.5 * r)
            if w != 0.0:
                num += w * (float(y[i]) - reference)
                den += w
        resid = (float(y[j]) - reference) - num / den
        local_loss[tid] += resid * resid

    return local_loss.sum() / n


# A product of Gaussians uses the same relative weights in squared Euclidean
# distance. Numba specializes the compiled loops for 1-D and 2-D inputs.
def loocv_mv_numba_gauss(
    data: NDArray, y: NDArray, h: float
) -> tuple[float, float, float]:
    """Compute the Gaussian product kernel loss and derivatives."""
    return loocv_numba_gauss(data, y, h)


def loocv_score_mv_numba_gauss(data: NDArray, y: NDArray, h: float) -> float:
    """Compute the Gaussian product kernel loss for Armijo backtracking."""
    return loocv_score_numba_gauss(data, y, h)


# Keep separate compiled loops for each compact kernel.
# jscpd:ignore-start
@numba.njit(fastmath=True, parallel=True)
def loocv_numba_epan(x: NDArray, y: NDArray, h: float) -> tuple[float, float, float]:
    """Fused-loop LOOCV-MSE score, gradient, Hessian for Epanechnikov kernel."""
    n = len(x)
    inv_h = 1.0 / h
    h2 = h * h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)
    local_grad = np.zeros(n_threads)
    local_hess = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0
        num_p = 0.0
        den_p = 0.0
        num_pp = 0.0
        den_pp = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            absu = abs(u)

            if absu <= 1.0:
                u2 = u * u
                k = 0.75 * (1.0 - u2)
                kp = -1.5 * u
                kpp = -1.5

                w = k / h
                wp = -(u * kp + k) / h2
                wpp = (u2 * kpp + 4.0 * u * kp + 2.0 * k) / (h2 * h)

                yi = y[i]
                num += w * yi
                den += w
                num_p += wp * yi
                den_p += wp
                num_pp += wpp * yi
                den_pp += wpp

        # The loss must be accumulated even when every weight underflowed
        # (den == 0, m = 0), or h -> 0 reports a loss of 0 and looks optimal.
        # The derivatives of m are undefined there, so they contribute nothing.
        if den > 0:
            m = num / den
            den2 = den * den

            mp = (num_p * den - num * den_p) / den2

            mpp_num = (num_pp * den - num * den_pp) * den - 2.0 * (
                num_p * den - num * den_p
            ) * den_p
            mpp = mpp_num / (den2 * den)

            resid = y[j] - m
            local_loss[tid] += resid * resid
            local_grad[tid] += -2.0 * resid * mp
            local_hess[tid] += 2.0 * (mp * mp - resid * mpp)
        else:
            local_loss[tid] += y[j] * y[j]

    inv_n = 1.0 / n
    return local_loss.sum() * inv_n, local_grad.sum() * inv_n, local_hess.sum() * inv_n


@numba.njit(fastmath=True, parallel=True)
def loocv_score_numba_epan(x: NDArray, y: NDArray, h: float) -> float:
    """Compute LOOCV-MSE score only (for Armijo backtracking) - Epanechnikov kernel."""
    n = len(x)
    inv_h = 1.0 / h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            if abs(u) <= 1.0:
                k = 0.75 * (1.0 - u * u)
                w = k / h
                num += w * y[i]
                den += w

        # den == 0 means every weight underflowed; the NumPy reference then
        # yields m = 0. Skipping the point instead would report a loss of 0
        # and make h -> 0 look like a global minimum.
        m = num / den if den > 0 else 0.0
        resid = y[j] - m
        local_loss[tid] += resid * resid

    return local_loss.sum() / n


@numba.njit(fastmath=True, parallel=True)
def loocv_numba_unif(x: NDArray, y: NDArray, h: float) -> tuple[float, float, float]:
    """Fused-loop LOOCV-MSE score, gradient, Hessian for uniform kernel."""
    n = len(x)
    inv_h = 1.0 / h
    h2 = h * h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)
    local_grad = np.zeros(n_threads)
    local_hess = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0
        num_p = 0.0
        den_p = 0.0
        num_pp = 0.0
        den_pp = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            absu = abs(u)

            if absu <= 1.0:
                k = 0.5
                w = k / h
                wp = -k / h2
                wpp = 2.0 * k / (h2 * h)

                yi = y[i]
                num += w * yi
                den += w
                num_p += wp * yi
                den_p += wp
                num_pp += wpp * yi
                den_pp += wpp

        # The loss must be accumulated even when every weight underflowed
        # (den == 0, m = 0), or h -> 0 reports a loss of 0 and looks optimal.
        # The derivatives of m are undefined there, so they contribute nothing.
        if den > 0:
            m = num / den
            den2 = den * den

            mp = (num_p * den - num * den_p) / den2

            mpp_num = (num_pp * den - num * den_pp) * den - 2.0 * (
                num_p * den - num * den_p
            ) * den_p
            mpp = mpp_num / (den2 * den)

            resid = y[j] - m
            local_loss[tid] += resid * resid
            local_grad[tid] += -2.0 * resid * mp
            local_hess[tid] += 2.0 * (mp * mp - resid * mpp)
        else:
            local_loss[tid] += y[j] * y[j]

    inv_n = 1.0 / n
    return local_loss.sum() * inv_n, local_grad.sum() * inv_n, local_hess.sum() * inv_n


@numba.njit(fastmath=True, parallel=True)
def loocv_score_numba_unif(x: NDArray, y: NDArray, h: float) -> float:
    """Compute LOOCV-MSE score only (for Armijo backtracking) - uniform kernel."""
    n = len(x)
    inv_h = 1.0 / h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            if abs(u) <= 1.0:
                w = 0.5 / h
                num += w * y[i]
                den += w

        # den == 0 means every weight underflowed; the NumPy reference then
        # yields m = 0. Skipping the point instead would report a loss of 0
        # and make h -> 0 look like a global minimum.
        m = num / den if den > 0 else 0.0
        resid = y[j] - m
        local_loss[tid] += resid * resid

    return local_loss.sum() / n


@numba.njit(fastmath=True, parallel=True)
def loocv_numba_biweight(
    x: NDArray, y: NDArray, h: float
) -> tuple[float, float, float]:
    """Fused-loop LOOCV-MSE score, gradient, Hessian for biweight kernel."""
    n = len(x)
    inv_h = 1.0 / h
    h2 = h * h
    h3 = h2 * h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)
    local_grad = np.zeros(n_threads)
    local_hess = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0
        num_p = 0.0
        den_p = 0.0
        num_pp = 0.0
        den_pp = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            absu = abs(u)

            if absu <= 1.0:
                u2 = u * u
                one_minus_u2 = 1.0 - u2

                k = (15.0 / 16.0) * one_minus_u2 * one_minus_u2
                w = k / h

                wp = (15.0 / 16.0) * one_minus_u2 * (5.0 * u2 - 1.0) / h2

                wpp = (15.0 / 8.0) * (1.0 - 12.0 * u2 + 15.0 * u2 * u2) / h3

                yi = y[i]
                num += w * yi
                den += w
                num_p += wp * yi
                den_p += wp
                num_pp += wpp * yi
                den_pp += wpp

        # The loss must be accumulated even when every weight underflowed
        # (den == 0, m = 0), or h -> 0 reports a loss of 0 and looks optimal.
        # The derivatives of m are undefined there, so they contribute nothing.
        if den > 0:
            m = num / den
            den2 = den * den

            mp = (num_p * den - num * den_p) / den2

            mpp_num = (num_pp * den - num * den_pp) * den - 2.0 * (
                num_p * den - num * den_p
            ) * den_p
            mpp = mpp_num / (den2 * den)

            resid = y[j] - m
            local_loss[tid] += resid * resid
            local_grad[tid] += -2.0 * resid * mp
            local_hess[tid] += 2.0 * (mp * mp - resid * mpp)
        else:
            local_loss[tid] += y[j] * y[j]

    inv_n = 1.0 / n
    return local_loss.sum() * inv_n, local_grad.sum() * inv_n, local_hess.sum() * inv_n


@numba.njit(fastmath=True, parallel=True)
def loocv_score_numba_biweight(x: NDArray, y: NDArray, h: float) -> float:
    """Compute LOOCV-MSE score only (for Armijo backtracking) - biweight kernel."""
    n = len(x)
    inv_h = 1.0 / h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            if abs(u) <= 1.0:
                u2 = u * u
                one_minus_u2 = 1.0 - u2
                k = (15.0 / 16.0) * one_minus_u2 * one_minus_u2
                w = k / h
                num += w * y[i]
                den += w

        # den == 0 means every weight underflowed; the NumPy reference then
        # yields m = 0. Skipping the point instead would report a loss of 0
        # and make h -> 0 look like a global minimum.
        m = num / den if den > 0 else 0.0
        resid = y[j] - m
        local_loss[tid] += resid * resid

    return local_loss.sum() / n


@numba.njit(fastmath=True, parallel=True)
def loocv_numba_triweight(
    x: NDArray, y: NDArray, h: float
) -> tuple[float, float, float]:
    """Fused-loop LOOCV-MSE score, gradient, Hessian for triweight kernel."""
    n = len(x)
    inv_h = 1.0 / h
    h2 = h * h
    h3 = h2 * h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)
    local_grad = np.zeros(n_threads)
    local_hess = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0
        num_p = 0.0
        den_p = 0.0
        num_pp = 0.0
        den_pp = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            absu = abs(u)

            if absu <= 1.0:
                u2 = u * u
                one_minus_u2 = 1.0 - u2
                one_minus_u2_sq = one_minus_u2 * one_minus_u2

                k = (35.0 / 32.0) * one_minus_u2_sq * one_minus_u2
                w = k / h

                wp = (35.0 / 32.0) * one_minus_u2_sq * (7.0 * u2 - 1.0) / h2

                wpp = (
                    (35.0 / 16.0)
                    * (1.0 - 18.0 * u2 + 45.0 * u2 * u2 - 28.0 * u2 * u2 * u2)
                    / h3
                )

                yi = y[i]
                num += w * yi
                den += w
                num_p += wp * yi
                den_p += wp
                num_pp += wpp * yi
                den_pp += wpp

        # The loss must be accumulated even when every weight underflowed
        # (den == 0, m = 0), or h -> 0 reports a loss of 0 and looks optimal.
        # The derivatives of m are undefined there, so they contribute nothing.
        if den > 0:
            m = num / den
            den2 = den * den

            mp = (num_p * den - num * den_p) / den2

            mpp_num = (num_pp * den - num * den_pp) * den - 2.0 * (
                num_p * den - num * den_p
            ) * den_p
            mpp = mpp_num / (den2 * den)

            resid = y[j] - m
            local_loss[tid] += resid * resid
            local_grad[tid] += -2.0 * resid * mp
            local_hess[tid] += 2.0 * (mp * mp - resid * mpp)
        else:
            local_loss[tid] += y[j] * y[j]

    inv_n = 1.0 / n
    return local_loss.sum() * inv_n, local_grad.sum() * inv_n, local_hess.sum() * inv_n


@numba.njit(fastmath=True, parallel=True)
def loocv_score_numba_triweight(x: NDArray, y: NDArray, h: float) -> float:
    """Compute LOOCV-MSE score only (for Armijo backtracking) - triweight kernel."""
    n = len(x)
    inv_h = 1.0 / h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            if abs(u) <= 1.0:
                u2 = u * u
                one_minus_u2 = 1.0 - u2
                k = (35.0 / 32.0) * one_minus_u2 * one_minus_u2 * one_minus_u2
                w = k / h
                num += w * y[i]
                den += w

        # den == 0 means every weight underflowed; the NumPy reference then
        # yields m = 0. Skipping the point instead would report a loss of 0
        # and make h -> 0 look like a global minimum.
        m = num / den if den > 0 else 0.0
        resid = y[j] - m
        local_loss[tid] += resid * resid

    return local_loss.sum() / n


@numba.njit(fastmath=True, parallel=True)
def loocv_numba_cosine(x: NDArray, y: NDArray, h: float) -> tuple[float, float, float]:
    """Fused-loop LOOCV-MSE score, gradient, Hessian for cosine kernel."""
    n = len(x)
    inv_h = 1.0 / h
    h2 = h * h
    h3 = h2 * h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)
    local_grad = np.zeros(n_threads)
    local_hess = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0
        num_p = 0.0
        den_p = 0.0
        num_pp = 0.0
        den_pp = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            absu = abs(u)

            if absu <= 1.0:
                u2 = u * u
                cos_val = math.cos(_PI_2 * u)
                sin_val = math.sin(_PI_2 * u)

                k = _PI_4 * cos_val
                w = k / h

                wp = _PI_4 * (-cos_val + (_PI_2 * u) * sin_val) / h2

                wpp = (
                    _PI_4
                    * ((2.0 - _PI * _PI * u2 / 4.0) * cos_val - 2.0 * _PI * u * sin_val)
                    / h3
                )

                yi = y[i]
                num += w * yi
                den += w
                num_p += wp * yi
                den_p += wp
                num_pp += wpp * yi
                den_pp += wpp

        # The loss must be accumulated even when every weight underflowed
        # (den == 0, m = 0), or h -> 0 reports a loss of 0 and looks optimal.
        # The derivatives of m are undefined there, so they contribute nothing.
        if den > 0:
            m = num / den
            den2 = den * den

            mp = (num_p * den - num * den_p) / den2

            mpp_num = (num_pp * den - num * den_pp) * den - 2.0 * (
                num_p * den - num * den_p
            ) * den_p
            mpp = mpp_num / (den2 * den)

            resid = y[j] - m
            local_loss[tid] += resid * resid
            local_grad[tid] += -2.0 * resid * mp
            local_hess[tid] += 2.0 * (mp * mp - resid * mpp)
        else:
            local_loss[tid] += y[j] * y[j]

    inv_n = 1.0 / n
    return local_loss.sum() * inv_n, local_grad.sum() * inv_n, local_hess.sum() * inv_n


@numba.njit(fastmath=True, parallel=True)
def loocv_score_numba_cosine(x: NDArray, y: NDArray, h: float) -> float:
    """Compute LOOCV-MSE score only (for Armijo backtracking) - cosine kernel."""
    n = len(x)
    inv_h = 1.0 / h
    n_threads = numba.get_num_threads()

    local_loss = np.zeros(n_threads)

    for j in numba.prange(n):
        tid = numba.get_thread_id()
        num = 0.0
        den = 0.0

        for i in range(n):
            if i == j:
                continue

            u = (x[j] - x[i]) * inv_h
            if abs(u) <= 1.0:
                k = _PI_4 * math.cos(_PI_2 * u)
                w = k / h
                num += w * y[i]
                den += w

        # den == 0 means every weight underflowed; the NumPy reference then
        # yields m = 0. Skipping the point instead would report a loss of 0
        # and make h -> 0 look like a global minimum.
        m = num / den if den > 0 else 0.0
        resid = y[j] - m
        local_loss[tid] += resid * resid

    return local_loss.sum() / n


# jscpd:ignore-end


def warmup() -> None:
    """Trigger JIT compilation with small arrays."""
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 0.5])
    X_mv = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    loocv_numba_gauss(x, y, 1.0)
    loocv_score_numba_gauss(x, y, 1.0)
    loocv_numba_epan(x, y, 1.0)
    loocv_score_numba_epan(x, y, 1.0)
    loocv_numba_unif(x, y, 1.0)
    loocv_score_numba_unif(x, y, 1.0)
    loocv_numba_biweight(x, y, 1.0)
    loocv_score_numba_biweight(x, y, 1.0)
    loocv_numba_triweight(x, y, 1.0)
    loocv_score_numba_triweight(x, y, 1.0)
    loocv_numba_cosine(x, y, 1.0)
    loocv_score_numba_cosine(x, y, 1.0)
    loocv_mv_numba_gauss(X_mv, y, 1.0)
    loocv_score_mv_numba_gauss(X_mv, y, 1.0)
