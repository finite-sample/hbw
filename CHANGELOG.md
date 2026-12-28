# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

### Fixed

- Gaussian regression now measures each weight relative to the closest
  eligible observation. With narrow bandwidths or isolated observations,
  predictions could previously revert to the overall mean and cross-validation
  could use zero as the prediction. This fix applies to predictions, bandwidth
  selection and the derivatives of the leave-one-out error in one or more
  dimensions. This requires a finite squared distance to at least one
  eligible neighbor after dividing by the bandwidth. Distinct coordinates
  or differences that round to the same floating-point value can still tie.

## [0.6.1] - 2026-11-20

### Fixed

- `nw_bandwidth(x, y, kernel="unif")` now compares leave-one-out errors across
  different neighbor windows. The previous derivative-based search could return
  its starting bandwidth even when a narrower window gave zero error. The
  selector checks all attainable neighborhoods through 64 observations and a
  fixed grid on larger samples.
- Density and regression cross-validation now return corrected second derivatives
  in one and multiple dimensions. The cosine regression kernel also has a
  corrected first derivative. These fixes can change selected bandwidths
  relative to PyPI 0.6.0.
- Newton stopping criteria and line-search floors now scale with predictor units.
  Isolated observations contribute their squared response to regression
  cross-validation in the compiled kernels.

### Changed
- Adopted the py-canon fleet standard: reusable CI, docs and release workflows,
  `uv_build` as the build backend, and ruff/pyright in place of mypy and vulture.
- Docs now build under `sphinx-build -W`, with the theory notes reachable from
  the index and the docstring examples runnable as doctests.

## [0.5.0] - 2025-04-04

### Added
- Multivariate NW regression: `nw_bandwidth_mv()` and `loocv_mse_mv()`
- Numba-accelerated multivariate NW: `loocv_mv_numba_gauss()`
- Tests for multivariate NW (gradient accuracy, grid search comparison)
- Benchmarks for multivariate KDE and NW

### Changed
- Newton-Armijo optimization improved with step clipping for stability
- README updated with multivariate NW example and API docs
- Limitations section updated (removed "NW univariate only")

## [0.2.0] - 2025-04-01

### Added
- `lscv_score()` - Score-only LSCV computation for efficient grid search
- `loocv_mse_score()` - Score-only LOOCV-MSE for NW regression
- Multivariate KDE support via `kde_bandwidth_mv()` and `lscv_mv()`

### Changed
- Optimized `lscv()` with kernel value caching (no redundant computations)
- Optimized Newton-Armijo backtracking to use score-only function
- Improved timing comparisons in benchmarks

### Performance
- Newton backtracking ~2x faster (uses score-only instead of full objective)
- Grid search timing now uses score-only for fair comparison

## [0.1.0] - Initial Release

- Core bandwidth selection: `kde_bandwidth()`, `nw_bandwidth()`
- LSCV and LOOCV-MSE objective functions with analytic gradients/Hessians
- Gaussian, Epanechnikov, and Uniform kernel support
- Newton-Armijo optimization
