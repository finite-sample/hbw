# Gaussian regression timing check

Compare the implementation before the numerical fix with the current checkout
using the same inputs and Python environment. The one- and three-predictor
cases time the full leave-one-out calculation, score alone and complete
bandwidth search. Each pair uses the same data, reverses the order on the next
iteration and excludes compilation. The two median times are in milliseconds.
The last column is the median of current time divided by baseline time within
each pair. Run from the repository root with the baseline commit available.

```bash
export NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d) || exit 1
git archive --prefix=baseline/ fef7927c77df93266064268855421a2b09cdbf75 hbw | tar -xf - -C "$work"
PYTHONPATH="$PWD:$work" uv run --frozen python - <<'PY'
import time

import numpy as np

import hbw
from baseline import hbw as old

rng = np.random.default_rng(42)
n = 1000
x = rng.normal(size=n)
X = rng.normal(size=(n, 3))
y = np.sin(2 * x) + rng.normal(size=n)
z = np.sin(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(size=n)
for name, args in [
    ("loocv_numba_gauss", (x, y, 0.3)),
    ("loocv_score_numba_gauss", (x, y, 0.3)),
    ("loocv_mv_numba_gauss", (X, z, 0.4)),
    ("loocv_score_mv_numba_gauss", (X, z, 0.4)),
    ("nw_bandwidth", (x, y)),
    ("nw_bandwidth_mv", (X, z)),
]:
    modules = (old, hbw) if name.startswith("nw") else (old._numba_nw, hbw._numba_nw)
    fn = [getattr(module, name) for module in modules]
    np.testing.assert_allclose(fn[0](*args), fn[1](*args), rtol=1e-10)
    times = np.empty((20, 2))
    for j in range(len(times)):
        for k in (j % 2, 1 - j % 2):
            start = time.perf_counter()
            fn[k](*args)
            times[j, k] = 1e3 * (time.perf_counter() - start)
    print(name, np.median(times, axis=0), np.median(times[:, 1] / times[:, 0]))
PY
rm -r "$work/baseline"
rmdir "$work"
```

The experiment uses one seed and one sample size to check for changes in
runtime on a fixed workload. It does not measure the speedup over grid search.
