"""Fast kernel bandwidth selection via analytic Hessian Newton optimization.

This module provides optimal bandwidth selection for:
- Univariate kernel density estimation (KDE) via LSCV minimization
- Nadaraya-Watson regression via LOOCV-MSE minimization

Closed-form gradients and Hessians guide a local search. The line search
can evaluate the score several times per accepted step.
"""

from importlib.metadata import version

from ._kernels import _KERNELS
from .kde import (
    kde_bandwidth,
    kde_bandwidth_mv,
    kde_evaluate,
    kde_evaluate_mv,
    lscv,
    lscv_grad,
    lscv_mv,
    lscv_score,
)
from .nw import (
    loocv_mse,
    loocv_mse_grad,
    loocv_mse_mv,
    loocv_mse_score,
    nw_bandwidth,
    nw_bandwidth_mv,
    nw_predict,
    nw_predict_mv,
)
from .result import BandwidthResult

__all__ = [
    "_KERNELS",
    "BandwidthResult",
    "kde_bandwidth",
    "kde_bandwidth_mv",
    "kde_evaluate",
    "kde_evaluate_mv",
    "loocv_mse",
    "loocv_mse_grad",
    "loocv_mse_mv",
    "loocv_mse_score",
    "lscv",
    "lscv_grad",
    "lscv_mv",
    "lscv_score",
    "nw_bandwidth",
    "nw_bandwidth_mv",
    "nw_predict",
    "nw_predict_mv",
]
__version__ = version("hbw")
