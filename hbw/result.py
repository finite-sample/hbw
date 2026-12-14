"""Structured results for kernel bandwidth selection."""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True, slots=True)
class _Search:
    """One winning search, before attaching sample metadata."""

    bandwidth: float
    score: float | None
    method: str
    stop_reason: str
    initial_bandwidth: float
    iterations: int | None = None
    candidates: int | None = None
    starts: int = 1


@dataclass(frozen=True, slots=True)
class BandwidthResult:
    """Describe a bandwidth and how it was selected.

    The score is measured on the rows used for selection, after any scaling.
    Lower scores are better. A missing score means the search was skipped
    or its value was outside the floating-point range. For multivariate
    selection, divide the original predictors by the reported scales to
    recover the units of the bandwidth. None means no scaling was applied.

    The initial bandwidth and iterations describe the winning start and
    its accepted Newton steps. The starts field counts all starts tried.
    Window searches count evaluated radii in candidates, including repeats.
    The supplied seed only affects subsampling.
    """

    bandwidth: float
    criterion: str
    score: float | None
    kernel: str
    method: str
    stop_reason: str
    initial_bandwidth: float
    iterations: int | None
    candidates: int | None
    starts: int
    n_input: int
    n_used: int
    n_features: int
    max_n: int | None
    seed: int | None
    scales: tuple[float, ...] | None

    def __str__(self) -> str:
        """Show the selected bandwidth and effective sample."""
        model = "KDE" if self.criterion == "lscv" else "NW"
        kernel = {"gauss": "Gaussian", "unif": "uniform"}.get(self.kernel, self.kernel)
        units = " (standardized)" if self.scales is not None else ""
        return (
            f"{model} bandwidth {self.bandwidth:.6g}{units} · {kernel} kernel · "
            f"{self.n_used} of {self.n_input} rows"
        )

    def summary(self) -> str:
        """Explain the objective, search and any subsampling."""
        method = {
            "newton_armijo": "Newton-Armijo",
            "exact": "Exact neighborhood search",
            "grid": "Grid search",
            "direct": "No search",
        }[self.method]
        criterion = "LSCV" if self.criterion == "lscv" else "leave-one-out MSE"
        score = "unavailable" if self.score is None else f"{self.score:.6g}"
        parts = [method, f"{criterion} {score}"]
        if self.n_used < self.n_input:
            parts.append(f"seed {self.seed}" if self.seed is not None else "unseeded")
        details = [self.stop_reason.replace("_", " ")]
        if self.iterations is not None:
            details.append(f"{self.iterations} accepted steps")
        if self.starts > 1:
            details.append(f"best of {self.starts} starts")
        if self.candidates is not None:
            details.append(f"{self.candidates} candidates")
        return "\n".join((str(self), " | ".join(parts), " | ".join(details)))

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary of full-precision values for downstream use."""
        return asdict(self)


def _selection(
    search: _Search,
    return_result: bool,
    criterion: str,
    kernel: str,
    n_input: int,
    n_used: int,
    max_n: int | None,
    seed: int | None,
    n_features: int = 1,
    scales: tuple[float, ...] | None = None,
) -> float | BandwidthResult:
    """Keep scalar callers independent of report formatting and serialization."""
    if not return_result:
        return search.bandwidth
    score = search.score
    return BandwidthResult(
        bandwidth=float(search.bandwidth),
        criterion=criterion,
        score=float(score) if score is not None and isfinite(score) else None,
        kernel=kernel,
        method=search.method,
        stop_reason=search.stop_reason,
        initial_bandwidth=float(search.initial_bandwidth),
        iterations=search.iterations,
        candidates=search.candidates,
        starts=search.starts,
        n_input=n_input,
        n_used=n_used,
        n_features=n_features,
        max_n=int(max_n) if max_n is not None else None,
        seed=int(seed) if seed is not None else None,
        scales=scales,
    )
