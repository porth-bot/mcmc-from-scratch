"""Riemannian manifold HMC: a mass matrix that is rebuilt at every point.

A global mass matrix cannot help Neal's funnel (Sec. 4.12 of
``theory/derivations.md``): moving along the funnel's spine is the same
operation as rescaling the metric, so any fixed M is right at one height and
wrong at the rest. Girolami & Calderhead (2011) let M depend on position,

    H(z, p) = -log pi(z) + log|G(z)| / 2 + p^T G(z)^{-1} p / 2,

where the log-determinant is the normalizer of p | z ~ N(0, G(z)); without it
the z-marginal of exp(-H) would be pi(z) |G(z)|^{1/2} rather than pi(z).

**The price is the integrator.** H is not separable, so plain leapfrog is
neither volume-preserving nor reversible on it. The *generalized* leapfrog is
both, and its first two stages are implicit (Leimkuhler & Reich 2004):

    p_half = p - (eps/2) dH/dz(z, p_half)                          (implicit)
    z'     = z + (eps/2) [G(z)^{-1} + G(z')^{-1}] p_half           (implicit)
    p'     = p_half - (eps/2) dH/dz(z', p_half)                    (explicit)

Both are solved by fixed-point iteration. Reversibility is therefore only as
good as the solve: a step whose iteration does not converge, or converges to a
different root going back, breaks the involution the accept step rests on
(Sec. 4.4). So a proposal is accepted only if both solves converged *and*
integrating back from the endpoint returns to the start. That check is itself
symmetric between the two endpoints, which is what makes rejecting on it valid;
it doubles the cost, and ``check_reverse=False`` turns it off to measure what
it buys.

Three metrics are provided:

- ``SoftAbsMetric`` (Betancourt 2013) works for any target exposing its
  Hessian and one third-derivative contraction. -Hess log pi is indefinite at
  essentially every point of the funnel, so it cannot be G directly; SoftAbs
  replaces each eigenvalue lam by lam * coth(alpha lam), a smooth |lam| floored
  at 1/alpha.
- ``FunnelConditionalMetric`` is specific to the funnel: E[-Hess | v], which is
  positive definite, diagonal, and shares the funnel's scaling symmetry
  exactly. It is what one can do knowing the target's structure.
- ``FisherMetric`` (Girolami & Calderhead's own choice) averages -Hess log pi
  over the data instead, which needs a target that is a posterior and says what
  that average is. Positive definite by construction, dense, no floor to set.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from .base import SamplerResult
from .hmc import DIVERGENCE_DELTA_H


class Geometry(Protocol):
    """The metric at a batch of positions: everything the integrator needs."""

    logdet: np.ndarray

    def velocity(self, p: np.ndarray) -> np.ndarray:
        """G^{-1} p."""

    def lower(self, dz: np.ndarray) -> np.ndarray:
        """G dz."""

    def momentum(self, xi: np.ndarray) -> np.ndarray:
        """G^{1/2} xi: a draw from N(0, G) when xi ~ N(0, I)."""

    def force(self, p: np.ndarray) -> np.ndarray:
        """d/dz [ log|G| / 2 + p^T G^{-1} p / 2 ] at fixed p."""

    def take(self, keep: np.ndarray) -> "Geometry":
        """The same geometry restricted to a subset of the batch."""


class PositionMetric(Protocol):
    def at(self, z: np.ndarray) -> Geometry:
        """Evaluate the metric at ``z`` of shape ``(n, dim)``."""


# -- SoftAbs ------------------------------------------------------------------

def softabs(lam: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """f(lam) = lam coth(alpha lam) and f'(lam), stable at 0 and at large |lam|.

    f is even, smooth, at least 1/alpha, and |lam| up to exponentially small
    terms once |alpha lam| is large. With u = alpha lam,

        f' = coth u - u / sinh^2 u,

    which needs its series 2u/3 near 0 (the two terms cancel there like 1/u)
    and its limit sign(u) where sinh overflows.

    >>> f, df = softabs(np.array([0.0, -3.0, 3.0]), alpha=1e6)
    >>> [float(v) for v in f], [float(v) for v in df]
    ([1e-06, 3.0, 3.0], [0.0, -1.0, 1.0])
    """
    u = alpha * np.asarray(lam, dtype=float)
    small = np.abs(u) < 1e-3
    uc = np.where(small, 1.0, np.clip(u, -300.0, 300.0))
    coth = 1.0 / np.tanh(uc)
    f = np.where(small, (1.0 + u * u / 3.0) / alpha, lam * coth)
    df = np.where(small, 2.0 * u / 3.0, coth - uc / np.sinh(uc) ** 2)
    return f, df


class _SoftAbsGeometry:
    def __init__(self, target: Any, z: np.ndarray, lam: np.ndarray, Q: np.ndarray,
                 alpha: float):
        self._target, self._z, self._lam, self._Q, self._alpha = target, z, lam, Q, alpha
        self._f, self._df = softabs(lam, alpha)
        self.logdet = np.sum(np.log(self._f), axis=1)
        # divided differences J_ij = (f_i - f_j) / (lam_i - lam_j), J_ii = f'_i
        gap = lam[:, :, None] - lam[:, None, :]
        scale = np.maximum(np.abs(lam[:, :, None]), np.abs(lam[:, None, :]))
        close = np.abs(gap) <= 1e-7 * scale + 1e-300
        mid = 0.5 * (self._df[:, :, None] + self._df[:, None, :])
        diff = self._f[:, :, None] - self._f[:, None, :]
        self._J = np.where(close, mid, diff / np.where(close, 1.0, gap))

    def _to(self, y: np.ndarray) -> np.ndarray:          # Q^T y
        return np.einsum("nji,nj->ni", self._Q, y)

    def _from(self, y: np.ndarray) -> np.ndarray:        # Q y
        return np.einsum("nij,nj->ni", self._Q, y)

    def velocity(self, p: np.ndarray) -> np.ndarray:
        return self._from(self._to(p) / self._f)

    def lower(self, dz: np.ndarray) -> np.ndarray:
        return self._from(self._to(dz) * self._f)

    def momentum(self, xi: np.ndarray) -> np.ndarray:
        # The symmetric root Q f^{1/2} Q^T, not Q f^{1/2}: both have the right
        # law, but eigh leaves the signs of Q's columns (and any rotation inside
        # a repeated eigenvalue) to the LAPACK build, and only this one gives
        # the same draw for the same xi on every machine.
        return self._from(np.sqrt(self._f) * self._to(xi))

    def force(self, p: np.ndarray) -> np.ndarray:
        # dG_k = Q [J o (Q^T dA_k Q)] Q^T (Daleckii-Krein), A = -Hess log pi, so
        # with w = G^{-1} p in the eigenbasis both terms are tr(W Q^T dA_k Q)
        # for one symmetric W, and a single third-derivative contraction
        # against Q W Q^T gives every component k at once.
        w = self._to(p) / self._f
        W = -0.5 * w[:, :, None] * w[:, None, :] * self._J
        idx = np.arange(W.shape[1])
        W[:, idx, idx] += 0.5 * self._df / self._f
        M = self._Q @ W @ np.swapaxes(self._Q, 1, 2)
        return -np.asarray(self._target.grad_hess_contraction(self._z, M))

    def take(self, keep: np.ndarray) -> "_SoftAbsGeometry":
        return _SoftAbsGeometry(self._target, self._z[keep], self._lam[keep],
                                self._Q[keep], self._alpha)


class SoftAbsMetric:
    """G(z) = Q diag(lam coth(alpha lam)) Q^T, from -Hess log pi = Q diag(lam) Q^T.

    ``target`` must provide ``hess_logpdf(z)`` and ``grad_hess_contraction(z,
    M)``, the gradient in z of sum_ij M_ij H_ij(z) at fixed symmetric M.
    ``alpha`` sets the floor 1/alpha on the metric's eigenvalues, i.e. how far
    a flat direction may be stretched; 1e6 is Betancourt's setting.
    """

    def __init__(self, target: Any, alpha: float = 1e6):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.target, self.alpha = target, float(alpha)

    def at(self, z: np.ndarray) -> _SoftAbsGeometry:
        A = -self.target.hess_logpdf(z)
        # eigh raises on inf/NaN. A chain that got there is lost, and NaN is
        # how it says so: nothing downstream converges and it is rejected.
        bad = ~np.isfinite(A).all(axis=(1, 2))
        A[bad] = 0.0
        lam, Q = np.linalg.eigh(A)
        lam[bad] = np.nan
        return _SoftAbsGeometry(self.target, z, lam, Q, self.alpha)


# -- the Fisher metric --------------------------------------------------------

class _DenseGeometry:
    """G = Q diag(lam) Q^T with lam > 0, and dG through one contraction."""

    def __init__(self, target: Any, z: np.ndarray, lam: np.ndarray, Q: np.ndarray):
        self._target, self._z, self._lam, self._Q = target, z, lam, Q
        self.logdet = np.sum(np.log(lam), axis=1)

    def _apply(self, d: np.ndarray, y: np.ndarray) -> np.ndarray:     # Q diag(d) Q^T y
        return np.einsum("nij,nj->ni", self._Q, d * np.einsum("nji,nj->ni", self._Q, y))

    def velocity(self, p: np.ndarray) -> np.ndarray:
        return self._apply(1.0 / self._lam, p)

    def lower(self, dz: np.ndarray) -> np.ndarray:
        return self._apply(self._lam, dz)

    def momentum(self, xi: np.ndarray) -> np.ndarray:
        return self._apply(np.sqrt(self._lam), xi)     # symmetric root, as above

    def force(self, p: np.ndarray) -> np.ndarray:
        # tr(G^{-1} dG_k) / 2 - v^T dG_k v / 2 with v = G^{-1} p: one
        # contraction of dG against (G^{-1} - v v^T) / 2 gives every k.
        v = self.velocity(p)
        inv = (self._Q / self._lam[:, None, :]) @ np.swapaxes(self._Q, 1, 2)
        M = 0.5 * (inv - v[:, :, None] * v[:, None, :])
        return np.asarray(self._target.grad_fisher_contraction(self._z, M))

    def take(self, keep: np.ndarray) -> "_DenseGeometry":
        return _DenseGeometry(self._target, self._z[keep], self._lam[keep], self._Q[keep])


class FisherMetric:
    """G(z) = E_y[-Hess log pi(z | y) | z], the expected Hessian over the data.

    ``target`` must provide ``fisher(z)`` and ``grad_fisher_contraction(z, M)``,
    the gradient in z of sum_ij M_ij G_ij(z) at fixed symmetric M.
    """

    def __init__(self, target: Any):
        self.target = target

    def at(self, z: np.ndarray) -> _DenseGeometry:
        G = self.target.fisher(z)
        bad = ~np.isfinite(G).all(axis=(1, 2))
        G[bad] = 0.0
        lam, Q = np.linalg.eigh(G)
        # rounding can cost definiteness at extreme z; NaN rejects, as above
        lam[bad | (lam[:, 0] <= 0)] = np.nan
        return _DenseGeometry(self.target, z, lam, Q)


# -- the funnel's own metric --------------------------------------------------

class _FunnelGeometry:
    def __init__(self, diag: np.ndarray):
        self._g = diag
        self.logdet = np.sum(np.log(diag), axis=1)

    def velocity(self, p: np.ndarray) -> np.ndarray:
        return p / self._g

    def lower(self, dz: np.ndarray) -> np.ndarray:
        return dz * self._g

    def momentum(self, xi: np.ndarray) -> np.ndarray:
        return np.sqrt(self._g) * xi

    def force(self, p: np.ndarray) -> np.ndarray:
        # log|G|/2 = const - k v / 2, and p_x^T G^{-1} p_x / 2 = e^v |p_x|^2 / 2
        out = np.zeros_like(p)
        k = p.shape[1] - 1
        out[:, 0] = 0.5 * np.sum(p[:, 1:] ** 2 / self._g[:, 1:], axis=1) - 0.5 * k
        return out

    def take(self, keep: np.ndarray) -> "_FunnelGeometry":
        return _FunnelGeometry(self._g[keep])


class FunnelConditionalMetric:
    """E[-Hess log pi(v, x) | v] = diag(1/sigma_v^2 + (dim-1)/2, e^{-v}, ...).

    Averaging the Hessian of ``NealsFunnel`` over x | v kills the off-diagonal
    (E[x | v] = 0) and replaces e^{-v} sum x_i^2 by its mean dim - 1. The result
    is positive definite everywhere, and under T_c(v, x) = (v + c, e^{c/2} x)
    it transforms by the same congruence D_c G D_c as the Hessian itself.
    """

    def __init__(self, target: Any):
        self.gvv = 1.0 / target.sigma_v**2 + 0.5 * (target.dim - 1)

    def at(self, z: np.ndarray) -> _FunnelGeometry:
        g = np.empty_like(z)
        g[:, 0] = self.gvv
        g[:, 1:] = np.exp(-z[:, :1])
        return _FunnelGeometry(g)


# -- the integrator -----------------------------------------------------------

def generalized_leapfrog(
    target: Any,
    metric: PositionMetric,
    z: np.ndarray,
    p: np.ndarray,
    step_size: float,
    n_steps: int,
    tol: float = 1e-9,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate H = -log pi + log|G|/2 + p^T G^{-1} p / 2, implicitly.

    Returns ``(z, p, ok, n_geom)``: the endpoints, a flag per chain that is
    False if any implicit solve failed to converge (that chain's endpoint is
    then meaningless and must be rejected), and the number of metric
    evaluations each chain used.

    Convergence is measured in the local metric, sqrt(dz^T G dz) and
    sqrt(dp^T G^{-1} dp), so ``tol`` means the same thing in the funnel's neck
    and in its mouth. Each chain leaves the iteration as soon as it has
    converged, so its path does not depend on which chains it is batched with.
    """
    z, p = np.array(z, dtype=float), np.array(p, dtype=float)
    n = z.shape[0]
    n_geom = np.zeros(n, dtype=int)
    half = 0.5 * step_size

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ok = _usable(z)
        live = np.flatnonzero(ok)
        geom = metric.at(z[live])
        n_geom[live] += 1
        for _ in range(n_steps):
            if live.size == 0:
                break
            z0, p0 = z[live], p[live]
            grad = target.grad_logpdf(z0)

            # implicit half kick: z fixed, so the geometry is evaluated once
            ph, conv = p0.copy(), np.zeros(live.size, dtype=bool)
            for _it in range(max_iter):
                a = np.flatnonzero(~conv)
                if a.size == 0:
                    break
                ga = geom.take(a) if a.size < live.size else geom
                new = p0[a] + half * (grad[a] - ga.force(ph[a]))
                dp = new - ph[a]
                ph[a] = new
                conv[a] = np.sum(dp * ga.velocity(dp), axis=1) < tol * tol
            geom, live = _drop(geom, live, conv, ok)
            if live.size == 0:
                break
            z0, ph = z0[conv], ph[conv]

            # implicit drift: a new geometry at every iterate
            v0 = geom.velocity(ph)
            z1, conv = z0 + step_size * v0, np.zeros(live.size, dtype=bool)
            alive = _usable(z1)
            for _it in range(max_iter):
                a = np.flatnonzero(~conv & alive)
                if a.size == 0:
                    break
                ga = metric.at(z1[a])
                n_geom[live[a]] += 1
                new = z0[a] + half * (v0[a] + ga.velocity(ph[a]))
                dz = new - z1[a]
                z1[a] = new
                alive[a] = _usable(new)
                conv[a] = np.sum(dz * ga.lower(dz), axis=1) < tol * tol
            conv &= alive
            ok[live[~conv]] = False
            live, z1, ph = live[conv], z1[conv], ph[conv]
            if live.size == 0:
                break

            # explicit half kick at the new point
            geom = metric.at(z1)
            n_geom[live] += 1
            z[live] = z1
            p[live] = ph + half * (target.grad_logpdf(z1) - geom.force(ph))
    return z, p, ok, n_geom


def _usable(z: np.ndarray) -> np.ndarray:
    return np.all(np.isfinite(z), axis=1)


def _drop(geom: Geometry, live: np.ndarray, conv: np.ndarray,
          ok: np.ndarray) -> tuple[Geometry, np.ndarray]:
    if conv.all():
        return geom, live
    ok[live[~conv]] = False
    return geom.take(np.flatnonzero(conv)), live[conv]


# -- the sampler --------------------------------------------------------------

def rmhmc(
    target: Any,
    metric: PositionMetric,
    x0: np.ndarray,
    n_samples: int,
    step_size: float,
    n_leapfrog: int,
    rng: np.random.Generator,
    n_warmup: int = 0,
    adapt_step_size: bool = False,
    target_accept: float = 0.8,
    jitter: float = 0.2,
    tol: float = 1e-9,
    max_iter: int = 50,
    check_reverse: bool = True,
    reverse_tol: float = 1e-6,
) -> SamplerResult:
    """Run batched Riemannian HMC chains with a position-dependent metric.

    The interface follows ``mcmc.hmc.hmc``: jittered trajectory length shared
    across chains, dual-averaged step size frozen at the end of warmup. There
    is no mass adaptation because there is nothing to adapt; the metric is
    recomputed from the target at every point.

    ``extras`` holds ``delta_H``, ``step_size``, ``n_divergent``,
    ``n_nonconverged`` (post-warmup proposals rejected because an implicit
    solve failed), ``n_irreversible`` (post-warmup proposals whose solves
    converged but whose reverse trajectory did not come back), and
    ``n_geom_evals``, the number of metric evaluations over the whole run,
    warmup and reverse checks included. For SoftAbs each one is a Hessian plus
    an O(dim^3) eigendecomposition, so it is not the same unit as ``hmc``'s
    ``n_grad_evals`` and a ratio between the two is not a speedup.

    Examples
    --------
    >>> from mcmc.targets import NealsFunnel
    >>> f = NealsFunnel(dim=3, sigma_v=1.0)
    >>> res = rmhmc(f, FunnelConditionalMetric(f), np.zeros((4, 3)), 500, 0.3, 8,
    ...             np.random.default_rng(0), n_warmup=50)
    >>> bool(abs(res.samples[:, :, 0].std() - 1.0) < 0.15)
    True
    """
    z = np.array(x0, dtype=float, copy=True)
    n_chains, dim = z.shape
    lp = np.asarray(target.logpdf(z), dtype=float)

    samples = np.empty((n_chains, n_samples, dim))
    delta_H = np.empty((n_chains, n_samples))
    n_accept = np.zeros(n_chains)
    n_divergent = n_nonconverged = n_irreversible = n_geom = 0

    eps = float(step_size)
    gamma, t0, kappa = 0.05, 10.0, 0.75
    mu, h_bar, log_eps_bar = np.log(10.0 * eps), 0.0, 0.0
    L_low = max(1, int(np.ceil((1.0 - jitter) * n_leapfrog)))

    for it in range(n_warmup + n_samples):
        g0 = metric.at(z)
        p0 = g0.momentum(rng.standard_normal((n_chains, dim)))   # p | z ~ N(0, G)
        L = int(rng.integers(L_low, n_leapfrog + 1))
        z1, p1, ok, used = generalized_leapfrog(
            target, metric, z, p0, eps, L, tol, max_iter)
        n_geom += n_chains + int(used.sum())
        converged = ok.copy()

        idx = np.flatnonzero(ok)
        if check_reverse and idx.size:
            zb, pb, okb, used = generalized_leapfrog(
                target, metric, z1[idx], -p1[idx], eps, L, tol, max_iter)
            n_geom += int(used.sum())
            dz, dp = zb - z[idx], -pb - p0[idx]      # both halves of the state
            g = g0.take(idx)
            with np.errstate(over="ignore", invalid="ignore"):
                miss = np.sum(dz * g.lower(dz) + dp * g.velocity(dp), axis=1)
                ok[idx] = okb & (miss < reverse_tol**2)

        # -Delta H, with log|G|/2 as part of H (it normalizes p | z)
        neg_dH = np.full(n_chains, -np.inf)
        lp1 = np.full(n_chains, -np.inf)
        idx = np.flatnonzero(ok)
        if idx.size:
            with np.errstate(over="ignore", invalid="ignore"):
                g1 = metric.at(z1[idx])
                n_geom += idx.size
                lp1[idx] = target.logpdf(z1[idx])
                h1 = -lp1[idx] + _kinetic(g1, p1[idx])
                h0 = -lp[idx] + _kinetic(g0.take(idx), p0[idx])
                neg_dH[idx] = h0 - h1
        neg_dH = np.where(np.isnan(neg_dH), -np.inf, neg_dH)
        accept = np.log(rng.uniform(size=n_chains)) < neg_dH
        z[accept] = z1[accept]
        lp[accept] = lp1[accept]

        if it < n_warmup:
            if adapt_step_size:
                t = it + 1.0
                alpha = float(np.mean(np.exp(np.minimum(0.0, neg_dH))))
                h_bar = (1 - 1 / (t + t0)) * h_bar + (target_accept - alpha) / (t + t0)
                log_eps = mu - np.sqrt(t) / gamma * h_bar
                w = t ** (-kappa)
                log_eps_bar = w * log_eps + (1 - w) * log_eps_bar
                eps = float(np.exp(log_eps_bar if it == n_warmup - 1 else log_eps))
        else:
            i = it - n_warmup
            samples[:, i, :] = z
            delta_H[:, i] = -neg_dH
            n_accept += accept
            n_nonconverged += int(np.sum(~converged))
            n_irreversible += int(np.sum(converged & ~ok))
            n_divergent += int(np.sum(ok & (-neg_dH > DIVERGENCE_DELTA_H)))

    return SamplerResult(
        samples=samples,
        accept_rate=n_accept / n_samples,
        extras={
            "delta_H": delta_H,
            "step_size": eps,
            "n_divergent": n_divergent,
            "n_nonconverged": n_nonconverged,
            "n_irreversible": n_irreversible,
            "n_geom_evals": n_geom,
        },
    )


def _kinetic(geom: Geometry, p: np.ndarray) -> np.ndarray:
    """log|G|/2 + p^T G^{-1} p / 2, the momentum part of H."""
    return 0.5 * geom.logdet + 0.5 * np.sum(p * geom.velocity(p), axis=1)
