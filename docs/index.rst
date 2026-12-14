hbw
===

Fast kernel bandwidth selection via analytic Hessian Newton optimization.

**hbw** provides optimal bandwidth selection for:

- Kernel density estimation (KDE) via LSCV minimization
- Nadaraya-Watson regression via LOOCV-MSE minimization

The key innovation is using closed-form analytic gradients and Hessians,
enabling Newton optimization that converges in 6-12 evaluations vs 50-100
for grid search. Univariate regression with a uniform kernel instead compares
neighbor windows directly. It checks every distinct neighborhood through 64
observations and a fixed bandwidth grid on larger samples.

Installation
------------

.. code-block:: bash

   pip install hbw

Quick Start
-----------

.. code-block:: python

   import numpy as np
   from hbw import kde_bandwidth, nw_bandwidth

   # KDE bandwidth selection
   x = np.random.randn(1000)
   h = kde_bandwidth(x)

   # Nadaraya-Watson bandwidth selection
   x = np.linspace(-2, 2, 200)
   y = np.sin(x) + 0.1 * np.random.randn(len(x))
   h = nw_bandwidth(x, y)

Inspecting the selected bandwidth
----------------------------------

Each of the four bandwidth selectors accepts ``return_result=True``. The
default remains a single number. For example, the following call uses
40 rows to choose the bandwidth. The score describes that sample.

.. code-block:: python

   x = np.linspace(-2, 2, 100)
   result = nw_bandwidth(x, np.sin(x), kernel="unif", max_n=40, seed=7,
                         return_result=True)
   print(result.summary())
   h = result.bandwidth
   diagnostics = result.to_dict()

For a multivariate search, ``result.scales`` gives the divisor used for
each predictor. When present, apply those same divisors to the training
and prediction data before using the bandwidth in scaled coordinates.
Resampling with a fixed seed requires the same input order.

API Reference
-------------

.. automodule:: hbw
   :members: kde_bandwidth, kde_bandwidth_mv, nw_bandwidth, nw_bandwidth_mv, lscv, loocv_mse
   :undoc-members:
   :show-inheritance:

.. autoclass:: hbw.BandwidthResult
   :members: summary, to_dict

Theory
------

The derivations behind the analytic gradient and Hessian.

.. toctree::
   :maxdepth: 2

   theory/analytic-kde-bw
   theory/analytic-nw-bw
