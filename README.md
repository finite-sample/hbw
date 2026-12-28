<!-- py-canon:title:start -->
# hbw: bandwidth selection for kernel density estimation and regression
<!-- py-canon:title:end -->

[![PyPI](https://img.shields.io/pypi/v/hbw)](https://pypi.org/project/hbw/)
[![CI](https://github.com/finite-sample/hbw/actions/workflows/ci.yml/badge.svg)](https://github.com/finite-sample/hbw/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Downloads](https://static.pepy.tech/badge/hbw)](https://pepy.tech/project/hbw)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://finite-sample.github.io/hbw)

Select smoothing bandwidths by cross-validation for kernel density estimation and Nadaraya-Watson regression.

## Installation

```bash
pip install hbw
```

## Quick Start

```python
import numpy as np
from hbw import kde_bandwidth, nw_bandwidth

# KDE bandwidth selection
x = np.random.randn(1000)
h = kde_bandwidth(x)
print(f"Optimal KDE bandwidth: {h:.4f}")

# Nadaraya-Watson regression bandwidth
x = np.linspace(-2, 2, 500)
y = np.sin(2 * x) + 0.3 * np.random.randn(len(x))
h = nw_bandwidth(x, y)
print(f"Optimal NW bandwidth: {h:.4f}")

# Large datasets: automatic subsampling
x_large = np.random.randn(100_000)
h = kde_bandwidth(x_large, max_n=5000, seed=42)  # Uses 5000 random points

# Multivariate KDE (2D example)
from hbw import kde_bandwidth_mv

X = np.random.randn(500, 2)
h = kde_bandwidth_mv(X)
print(f"Optimal 2D KDE bandwidth: {h:.4f}")

# Multivariate NW regression (2D predictors)
from hbw import nw_bandwidth_mv

X = np.random.randn(500, 2)
y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + 0.3 * np.random.randn(500)
h = nw_bandwidth_mv(X, y)
print(f"Optimal 2D NW bandwidth: {h:.4f}")
```

## When to Use Data-Driven Bandwidth Selection

Silverman's rule-of-thumb assumes your data is unimodal and roughly Gaussian. Use `hbw` when:

- **Multimodal distributions**: Silverman oversmooths multiple peaks into a single blob. LSCV adapts to reveal distinct modes.
- **Non-Gaussian data**: Heavy tails or skewness cause Silverman to choose suboptimal bandwidths. Cross-validation optimizes for your actual data shape.
- **Regression (Nadaraya-Watson)**: Silverman's rule is designed for density estimation, not the x-y relationship in regression. NW bandwidth selection requires data-driven LOOCV.
- **Bootstrap/uncertainty quantification**: Each resample has different structure; rule-of-thumb bandwidths don't adapt. CV selection per resample is critical—and with Newton optimization, now practical.

## API Reference

### `kde_bandwidth(x, kernel="gauss", h0=None, max_n=5000, seed=None)`

Select optimal KDE bandwidth via LSCV minimization.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | array-like | Sample data |
| `kernel` | str | `"gauss"`, `"epan"`, `"unif"`, `"biweight"`, `"triweight"`, or `"cosine"` |
| `h0` | float | Initial bandwidth (default: Silverman's rule) |
| `max_n` | int | Subsample size for large data (None to disable) |
| `seed` | int | Random seed for reproducible subsampling |

**Returns:** `float` - optimal bandwidth

### `nw_bandwidth(x, y, kernel="gauss", h0=None, max_n=5000, seed=None)`

The selector minimizes leave-one-out mean squared error. With `kernel="unif"`, each prediction averages neighbors inside the bandwidth.
The leave-one-out error changes only when another observation enters the window.
The selector checks every attainable neighborhood for up to 64 observations.
For larger samples it compares a fixed grid, the initial bandwidth, and several
multiples of the sample standard deviation. A point with no other observation
inside its window contributes its squared response to the cross-validation loss.
The separate `nw_predict` function uses the training mean when predicting an
observation with an empty window.

| Parameter | Type | Description |
|-----------|------|-------------|
| `x` | array-like | Predictor values |
| `y` | array-like | Response values |
| `kernel` | str | `"gauss"`, `"epan"`, `"unif"`, `"biweight"`, `"triweight"`, or `"cosine"` |
| `h0` | float | Initial bandwidth (default: Silverman's rule) |
| `max_n` | int | Subsample size for large data |
| `seed` | int | Random seed |

**Returns:** `float` - optimal bandwidth

### `lscv(x, h, kernel="gauss")`

Compute LSCV score, gradient, and Hessian for KDE.

**Returns:** `tuple[float, float, float]` - (score, gradient, hessian)

### `loocv_mse(x, y, h, kernel="gauss")`

Compute LOOCV-MSE, gradient, and Hessian for NW regression.

**Returns:** `tuple[float, float, float]` - (loss, gradient, hessian)

### `kde_bandwidth_mv(data, kernel="gauss", h0=None, max_n=3000, seed=None, standardize=True)`

Select optimal multivariate KDE bandwidth via LSCV minimization with product kernel.

| Parameter | Type | Description |
|-----------|------|-------------|
| `data` | array-like | Sample data, shape (n, d) |
| `kernel` | str | `"gauss"`, `"epan"`, `"unif"`, `"biweight"`, `"triweight"`, or `"cosine"` |
| `h0` | float | Initial bandwidth (default: Scott's rule) |
| `max_n` | int | Subsample size for large data |
| `seed` | int | Random seed |
| `standardize` | bool | Standardize each dimension to unit variance |

**Returns:** `float` - optimal isotropic bandwidth

### `lscv_mv(data, h, kernel="gauss")`

Compute LSCV score, gradient, and Hessian for multivariate KDE.

**Returns:** `tuple[float, float, float]` - (score, gradient, hessian)

### `nw_bandwidth_mv(data, y, kernel="gauss", h0=None, max_n=3000, seed=None, standardize=True)`

Select optimal multivariate NW bandwidth via LOOCV-MSE minimization with product kernel.

| Parameter | Type | Description |
|-----------|------|-------------|
| `data` | array-like | Predictor values, shape (n, d) |
| `y` | array-like | Response values |
| `kernel` | str | `"gauss"`, `"epan"`, `"unif"`, `"biweight"`, `"triweight"`, or `"cosine"` |
| `h0` | float | Initial bandwidth (default: Scott's rule) |
| `max_n` | int | Subsample size for large data |
| `seed` | int | Random seed |
| `standardize` | bool | Standardize each predictor dimension to unit variance |

**Returns:** `float` - optimal isotropic bandwidth

### `loocv_mse_mv(data, y, h, kernel="gauss")`

Compute LOOCV-MSE, gradient, and Hessian for multivariate NW regression.

**Returns:** `tuple[float, float, float]` - (loss, gradient, hessian)

## How It Works

**Problem:** Cross-validation bandwidth selection requires O(n²) per evaluation. Grid search needs 50-100 evaluations.

**Solution:** We derive closed-form gradients *and* Hessians for the LSCV (KDE) and LOOCV-MSE (NW) objectives. The Newton search shares pairwise calculations across the objective and its derivatives. Each line search can try several bandwidths before accepting a step.

**Supported kernels:**
- Gaussian: `K(u) = exp(-u²/2) / √(2π)`
- Epanechnikov: `K(u) = 0.75(1-u²)` for |u| ≤ 1
- Uniform: `K(u) = 0.5` for |u| ≤ 1
- Biweight: `K(u) = (15/16)(1-u²)²` for |u| ≤ 1
- Triweight: `K(u) = (35/32)(1-u²)³` for |u| ≤ 1
- Cosine: `K(u) = (π/4)cos(πu/2)` for |u| ≤ 1

For full mathematical details, see the [paper](ms/).

## Results

In the [paper](ms/paper.pdf), Newton and a 50-point grid gave similar average errors for the Gaussian kernel at n = 200. The searches can settle on different bandwidths. Neither guarantees a global minimum. Use `return_result=True` to inspect the score and stopping reason. The iteration count records accepted steps and excludes rejected trials.

The [benchmark](benchmarks/benchmark_speedup.py) uses full samples. Its univariate examples cover 1,000 to 5,000 observations and use different data from the paper. The historical timings for 10,000 and 20,000 observations remain unreplicated. Univariate selectors use at most 5,000 observations by default.

## Limitations

- **Multivariate KDE/NW**: Isotropic bandwidth only (same h in all dimensions)
- **Not supported**: Anisotropic bandwidth (dimension-specific bandwidths), local/adaptive bandwidth selection

## Citation

```bibtex
@misc{hbw2025,
  author = {Sood, Gaurav},
  title = {Analytic-Hessian Bandwidth Selection for Kernel Density Estimation and Nadaraya-Watson Regression},
  year = {2025},
  url = {https://github.com/finite-sample/hbw}
}
```

## License

MIT
