"""Gibbs sampling: cycle through full-conditional updates.

Gibbs is Metropolis-Hastings whose proposal for block i is the *exact* full
conditional pi(x_i | x_{-i}). Substituting that proposal into the Hastings
ratio makes it identically 1 (derivations.md, Sec. 3), so every proposal is
accepted. The price: you must be able to *sample* each full conditional in
closed form, which in practice means conjugate model structure. There is no
step size to tune, but nothing protects you from slow mixing when components
are strongly coupled -- coordinatewise moves fight the correlation (the
correlated-Gaussian experiment quantifies this).

The driver is model-agnostic: a model is a list of update functions, each
resampling one block of a state dict from its full conditional. Conditionals
live with their models (see ``make_gaussian_gibbs_updates`` below and the
eight-schools model in ``mcmc.models``), because full conditionals are a
property of the model, not of the algorithm.

Two scan orders are supported (``scan=``). *Systematic* (deterministic) scan
applies the updates in a fixed order every sweep; its transition kernel is the
*composition* K_d ... K_2 K_1 of the per-block kernels, which is not
reversible (the order matters) but leaves pi invariant. *Random* scan picks a
block uniformly at random at each sub-step; its kernel is the *mixture*
(1/d) sum_i K_i, which is reversible when each K_i is. Both are correct -- a
composition or a mixture of pi-invariant kernels is pi-invariant -- but they
mix at different rates, and which wins is target-dependent (Roberts & Sahu
1997). To keep the comparison fair, one recorded sweep does the same number of
block updates (``len(update_fns)``) under either scan, so effective sample
size *per unit work* is directly comparable; ``experiments/gibbs_scan.py``
measures it on the correlated Gaussian.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import SamplerResult

UpdateFn = Callable[[dict[str, np.ndarray], np.random.Generator], dict[str, np.ndarray]]


def gibbs(
    update_fns: Sequence[UpdateFn],
    init_state: dict[str, np.ndarray],
    n_samples: int,
    rng: np.random.Generator,
    n_warmup: int = 0,
    store: Sequence[str] | None = None,
    scan: str = "systematic",
) -> SamplerResult:
    """Run a Gibbs sampler over a batched state dict.

    Parameters
    ----------
    update_fns : sequence of callables ``f(state, rng) -> state``
        Each resamples one block from its full conditional given the rest.
        Each kernel leaves pi invariant, so any composition or mixture does too.
    init_state : dict[str, ndarray]
        Batched over chains in the leading axis, e.g. ``{"theta": (m, J), "tau2": (m,)}``.
    store : list[str] or None
        Keys to record (default: all).
    scan : {"systematic", "random"}
        Sweep order. ``"systematic"`` (default) applies the updates in the
        given fixed order each sweep (the composition kernel). ``"random"``
        draws ``len(update_fns)`` block indices uniformly *with replacement*
        each sweep and applies those (the mixture kernel, iterated). Both do
        ``len(update_fns)`` block updates per recorded sweep, so ESS per unit
        work is comparable; see the module docstring for correctness.

    Returns
    -------
    SamplerResult where ``samples`` stacks the stored (flattened) keys along
    the last axis, in the order given; ``extras["fields"]`` maps each key to
    its column slice, ``extras["unpack"]`` recovers a dict of arrays.

    Examples
    --------
    Sample a correlated 2D Gaussian by cycling its full conditionals:

    >>> import numpy as np
    >>> from mcmc.gibbs import make_gaussian_gibbs_updates
    >>> updates = make_gaussian_gibbs_updates(
    ...     mean=[2.0, -3.0], cov=[[1.0, 0.5], [0.5, 1.0]])
    >>> rng = np.random.default_rng(0)
    >>> res = gibbs(updates, {"x": np.zeros((4, 2))},
    ...             n_samples=2000, rng=rng, n_warmup=500)
    >>> res.samples.shape
    (4, 2000, 2)
    >>> bool(np.allclose(res.pooled().mean(axis=0), [2.0, -3.0], atol=0.2))
    True
    >>> res.accept_rate.tolist()   # Gibbs accepts every full-conditional proposal
    [1.0, 1.0, 1.0, 1.0]
    """
    if scan not in ("systematic", "random"):
        raise ValueError(f"scan must be 'systematic' or 'random', got {scan!r}")
    state = {k: np.array(v, dtype=float, copy=True) for k, v in init_state.items()}
    store = list(store) if store is not None else list(state.keys())
    n_chains = next(iter(state.values())).shape[0]
    n_updates = len(update_fns)

    # column layout for flattening the state dict into a samples matrix
    fields, start = {}, 0
    for k in store:
        width = int(np.prod(state[k].shape[1:])) if state[k].ndim > 1 else 1
        fields[k] = slice(start, start + width)
        start += width

    samples = np.empty((n_chains, n_samples, start))
    for it in range(n_warmup + n_samples):
        if scan == "systematic":
            for f in update_fns:
                state = f(state, rng)
        else:  # random scan: n_updates uniformly-chosen blocks, with replacement
            for j in rng.integers(0, n_updates, size=n_updates):
                state = update_fns[int(j)](state, rng)
        if it >= n_warmup:
            for k in store:
                samples[:, it - n_warmup, fields[k]] = state[k].reshape(n_chains, -1)

    def unpack(s: np.ndarray = samples) -> dict[str, np.ndarray]:
        return {k: s[..., sl] for k, sl in fields.items()}

    return SamplerResult(
        samples=samples,
        accept_rate=np.ones(n_chains),
        extras={"fields": fields, "unpack": unpack},
    )


def make_gaussian_gibbs_updates(
    mean: np.ndarray, cov: np.ndarray
) -> list[UpdateFn]:
    """Coordinatewise full-conditional updates for N(mean, cov).

    With precision P = Sigma^{-1}, the full conditional of coordinate i is

        x_i | x_{-i} ~ N( mu_i - (1/P_ii) * sum_{j != i} P_ij (x_j - mu_j),  1/P_ii )

    (complete the square in log pi as a quadratic in x_i; derivations.md
    Sec. 3.1). Sampling a Gaussian this way is deliberately redundant -- it
    exists to expose Gibbs mixing behavior where exact answers are known.
    State layout: ``{"x": (n_chains, dim)}``.
    """
    mean = np.asarray(mean, dtype=float)
    P = np.linalg.inv(np.atleast_2d(np.asarray(cov, dtype=float)))
    dim = mean.shape[0]
    cond_sd = 1.0 / np.sqrt(np.diag(P))

    def make_update(i: int) -> UpdateFn:
        others = [j for j in range(dim) if j != i]

        def update(
            state: dict[str, np.ndarray], rng: np.random.Generator
        ) -> dict[str, np.ndarray]:
            x = state["x"]
            delta = x[:, others] - mean[others]
            cond_mean = mean[i] - (delta @ P[others, i]) / P[i, i]
            x[:, i] = cond_mean + cond_sd[i] * rng.standard_normal(x.shape[0])
            return state

        return update

    return [make_update(i) for i in range(dim)]
