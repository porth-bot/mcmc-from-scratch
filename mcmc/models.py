"""Bayesian models used in the experiments.

Two roles:

- ``ConjugateLinearRegression`` has a *closed-form* Gaussian posterior, so
  sampler output can be compared to exact answers on a real inference
  problem (not just a hand-picked density).
- ``EightSchools*`` is Rubin's (1981) SAT coaching study, the canonical
  hierarchical model: 8 schools, effect estimates y_j with known standard
  errors sigma_j. Partial pooling happens through the population level
  (mu, tau). No closed form exists; correctness is established by agreement
  between two independent inference routes (conjugate Gibbs on the centered
  parameterization vs HMC on the non-centered one) plus R-hat/ESS.
"""

from __future__ import annotations

import numpy as np

from .gibbs import UpdateFn
from .targets import Gaussian


class ConjugateLinearRegression:
    """Bayesian linear regression with known noise, Gaussian prior.

        y = X beta + eps,  eps ~ N(0, noise_var I),  beta ~ N(0, prior_var I)

    The log posterior (up to a constant) is

        log p(beta | y) = -||y - X beta||^2 / (2 noise_var)
                          - ||beta||^2 / (2 prior_var)

    which is quadratic in beta, so the posterior is Gaussian:

        Sigma_n = (X^T X / noise_var + I / prior_var)^{-1}
        mu_n    = Sigma_n X^T y / noise_var

    Samplers get only the unnormalized log posterior and its gradient
    (anything else would be circular); ``exact_posterior()`` is reserved
    for the comparison.
    """

    def __init__(
        self, X: np.ndarray, y: np.ndarray, noise_var: float, prior_var: float
    ):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.noise_var = float(noise_var)
        self.prior_var = float(prior_var)
        self.dim = self.X.shape[1]

    def logpdf(self, beta: np.ndarray) -> np.ndarray:
        beta = np.atleast_2d(beta)
        resid = self.y - beta @ self.X.T  # (n_chains, n_data)
        return (
            -0.5 * np.sum(resid**2, axis=1) / self.noise_var
            - 0.5 * np.sum(beta**2, axis=1) / self.prior_var
        )

    def grad_logpdf(self, beta: np.ndarray) -> np.ndarray:
        beta = np.atleast_2d(beta)
        resid = self.y - beta @ self.X.T
        return (resid @ self.X) / self.noise_var - beta / self.prior_var

    def exact_posterior(self) -> Gaussian:
        precision = self.X.T @ self.X / self.noise_var + np.eye(self.dim) / self.prior_var
        cov = np.linalg.inv(precision)
        mean = cov @ self.X.T @ self.y / self.noise_var
        return Gaussian(mean, cov)


# Rubin (1981), "Estimation in parallel randomized experiments": estimated
# SAT coaching effects and their standard errors for eight schools.
EIGHT_SCHOOLS_Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
EIGHT_SCHOOLS_SIGMA = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


class EightSchoolsNonCentered:
    """Non-centered parameterization for HMC.

    Model (centered form):
        y_j | theta_j ~ N(theta_j, sigma_j^2)     [sigma_j known]
        theta_j | mu, tau ~ N(mu, tau^2)
        p(mu) propto 1,   tau^2 ~ InvGamma(a, b)

    Centered posteriors have funnel geometry: when tau is small the theta_j
    are pinned to mu, and the scale of the theta-conditional varies with
    log tau exactly as in Neal's funnel. The non-centered change of variables

        theta_j = mu + tau * eta_j,   eta_j ~ N(0, 1),   t = log tau

    makes the latent coordinates (mu, t, eta) closer to unit scale.

    Unconstrained state z = (mu, t, eta_1..eta_J), dim = J + 2. Densities
    transform with a Jacobian: with u = tau^2 = e^{2t}, |du/dt| = 2 e^{2t},

        log p(t) = log p_InvGamma(e^{2t}; a, b) + log(2 e^{2t})
                 = -2 a t - b e^{-2t} + const.

    Log posterior (dropping constants), with r_j = y_j - mu - e^t eta_j:

        L(z) = sum_j [ -r_j^2 / (2 sigma_j^2) - eta_j^2 / 2 ] - 2 a t - b e^{-2t}

    Gradient (hand-derived; checked against finite differences in tests):

        dL/dmu   = sum_j r_j / sigma_j^2
        dL/dt    = e^t sum_j (r_j / sigma_j^2) eta_j - 2a + 2b e^{-2t}
        dL/deta_j = e^t r_j / sigma_j^2 - eta_j
    """

    def __init__(
        self,
        y: np.ndarray = EIGHT_SCHOOLS_Y,
        sigma: np.ndarray = EIGHT_SCHOOLS_SIGMA,
        a: float = 1.0,
        b: float = 1.0,
    ):
        self.y = np.asarray(y, dtype=float)
        self.sigma2 = np.asarray(sigma, dtype=float) ** 2
        self.a, self.b = float(a), float(b)
        self.n_schools = len(self.y)
        self.dim = self.n_schools + 2

    def _split(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.atleast_2d(z)
        return z[:, 0], z[:, 1], z[:, 2:]

    # Leapfrog trajectories that leave the typical set can push t far enough
    # that e^t / e^{-2t} overflow float64. That is not a bug to paper over:
    # the resulting -inf/NaN log-density makes the Metropolis step reject the
    # proposal (exactly what should happen to a diverged trajectory), so we
    # only silence the warning, not the mechanism.

    def logpdf(self, z: np.ndarray) -> np.ndarray:
        mu, t, eta = self._split(z)
        with np.errstate(over="ignore", invalid="ignore"):
            r = self.y - mu[:, None] - np.exp(t)[:, None] * eta
            return (
                -0.5 * np.sum(r**2 / self.sigma2, axis=1)
                - 0.5 * np.sum(eta**2, axis=1)
                - 2.0 * self.a * t
                - self.b * np.exp(-2.0 * t)
            )

    def grad_logpdf(self, z: np.ndarray) -> np.ndarray:
        mu, t, eta = self._split(z)
        with np.errstate(over="ignore", invalid="ignore"):
            e_t = np.exp(t)
            r = self.y - mu[:, None] - e_t[:, None] * eta
            w = r / self.sigma2  # r_j / sigma_j^2
            g = np.empty_like(np.atleast_2d(z))
            g[:, 0] = np.sum(w, axis=1)
            g[:, 1] = (
                e_t * np.sum(w * eta, axis=1)
                - 2.0 * self.a
                + 2.0 * self.b * np.exp(-2.0 * t)
            )
            g[:, 2:] = e_t[:, None] * w - eta
        return g

    def hess_logpdf(self, z: np.ndarray) -> np.ndarray:
        """Hessian of the log posterior, ``(batch, J+2, J+2)``, hand-derived.

        Differentiating the gradient above once more, with r_j = y_j - mu -
        e^t eta_j, s_j = sigma_j^2, and dr_j/dmu = -1, dr_j/dt = -e^t eta_j,
        dr_j/deta_j = -e^t:

            d2L/dmu2       = -sum_j 1/s_j
            d2L/dmu dt     = -e^t sum_j eta_j / s_j
            d2L/dmu deta_j = -e^t / s_j
            d2L/dt2        = e^t sum_j r_j eta_j / s_j
                             - e^{2t} sum_j eta_j^2 / s_j - 4 b e^{-2t}
            d2L/dt deta_j  = e^t r_j / s_j - e^{2t} eta_j / s_j
            d2L/deta_j deta_k = -delta_jk (1 + e^{2t} / s_j)

        The last line is the one worth reading: the eta block is *diagonal*
        with entries 1 + tau^2/sigma_j^2, so its curvature depends on where in
        the posterior it is evaluated. That position dependence -- not any
        rotation -- is what no single global mass matrix can absorb, and
        ``experiments/eight_schools_metric.py`` measures how much of it there
        is. Checked against ``finite_difference_hess`` in tests.

        This is a *dense* (J+2, J+2) per draw. Fixed-metric samplers only need
        it for diagnostics; ``mcmc/rmhmc.py`` evaluates it inside a trajectory,
        which is what that method costs.
        """
        z = np.atleast_2d(z)
        n, d = z.shape
        mu, t, eta = self._split(z)
        with np.errstate(over="ignore", invalid="ignore"):
            e_t = np.exp(t)
            r = self.y - mu[:, None] - e_t[:, None] * eta
            w = 1.0 / self.sigma2
            H = np.zeros((n, d, d))
            H[:, 0, 0] = -np.sum(w)
            mu_t = -e_t * np.sum(w * eta, axis=1)
            H[:, 0, 1] = H[:, 1, 0] = mu_t
            mu_eta = -e_t[:, None] * w
            H[:, 0, 2:] = mu_eta
            H[:, 2:, 0] = mu_eta
            H[:, 1, 1] = (
                e_t * np.sum(r * eta * w, axis=1)
                - e_t**2 * np.sum(eta**2 * w, axis=1)
                - 4.0 * self.b * np.exp(-2.0 * t)
            )
            t_eta = e_t[:, None] * r * w - (e_t**2)[:, None] * eta * w
            H[:, 1, 2:] = t_eta
            H[:, 2:, 1] = t_eta
            j = np.arange(self.n_schools) + 2
            H[:, j, j] = -((e_t**2)[:, None] * w + 1.0)
        return H

    def grad_hess_contraction(self, z: np.ndarray, M: np.ndarray) -> np.ndarray:
        """d/dz of sum_ij M_ij H_ij(z), with M symmetric and held fixed.

        Differentiates the blocks of ``hess_logpdf`` once more, using dr_j/dmu
        = -1, dr_j/dt = -e^t eta_j and dr_j/deta_j = -e^t. ``SoftAbsMetric``
        needs exactly this and no other third derivative.
        """
        z = np.atleast_2d(z)
        mu, t, eta = self._split(z)
        M01, M11, M0, M1 = M[:, 0, 1], M[:, 1, 1], M[:, 0, 2:], M[:, 1, 2:]
        j = np.arange(self.n_schools) + 2
        w = 1.0 / self.sigma2
        out = np.empty_like(z)
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.exp(t)[:, None]
            r = self.y - mu[:, None] - e * eta
            # d/dt and d/deta_j of H_tt and H_{t eta_j} share this shape
            k = e * r * w - 3.0 * e**2 * eta * w
            out[:, 0] = -np.sum(e * w * (M11[:, None] * eta + 2.0 * M1), axis=1)
            out[:, 1] = (
                np.sum(-2.0 * e * w * (M01[:, None] * eta + M0)
                       + k * (M11[:, None] * eta + 2.0 * M1)
                       - 2.0 * e**2 * w * M[:, j, j], axis=1)
                + 8.0 * self.b * M11 * np.exp(-2.0 * t)
            )
            out[:, 2:] = (-2.0 * e * w * M01[:, None] + k * M11[:, None]
                          - 4.0 * e**2 * w * M1)
        return out

    def fisher(self, z: np.ndarray) -> np.ndarray:
        """E_y[-Hess log pi | z], ``(batch, J+2, J+2)``: the Fisher metric.

        Under the model r_j has mean zero given z, so averaging over y deletes
        the terms of ``-hess_logpdf`` that are linear in r_j, which are the only
        ones that can make it indefinite. With m_j = mu + e^t eta_j and its
        Jacobian A = dm/dz = (1, e^t eta_j, e^t delta_jk), what is left is

            A^T diag(1/s) A + diag(0, 4 b e^{-2t}, 1, ..., 1),

        positive definite at every z.
        """
        z = np.atleast_2d(z)
        mu, t, eta = self._split(z)
        j = np.arange(self.n_schools)
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.exp(t)[:, None]
            A = np.zeros((len(z), self.n_schools, self.dim))
            A[:, :, 0] = 1.0
            A[:, :, 1] = e * eta
            A[:, j, j + 2] = e
            G = np.swapaxes(A, 1, 2) @ (A / self.sigma2[:, None])
            G[:, 1, 1] += 4.0 * self.b * np.exp(-2.0 * t)
            G[:, j + 2, j + 2] += 1.0
        return G

    def grad_fisher_contraction(self, z: np.ndarray, M: np.ndarray) -> np.ndarray:
        """d/dz of sum_ij M_ij G_ij(z) for G = ``fisher``, M symmetric and fixed.

        G does not depend on mu, so the first component is zero.
        """
        z = np.atleast_2d(z)
        _, t, eta = self._split(z)
        M01, M11, M0, M1 = M[:, 0, 1], M[:, 1, 1], M[:, 0, 2:], M[:, 1, 2:]
        j = np.arange(self.n_schools) + 2
        w = 1.0 / self.sigma2
        out = np.zeros_like(z)
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.exp(t)[:, None]
            a, b = 2.0 * e * w, 2.0 * e**2 * w
            out[:, 1] = (
                np.sum(a * (M01[:, None] * eta + M0)
                       + b * (M11[:, None] * eta**2 + 2.0 * M1 * eta + M[:, j, j]),
                       axis=1)
                - 8.0 * self.b * M11 * np.exp(-2.0 * t)
            )
            out[:, 2:] = a * M01[:, None] + b * (M11[:, None] * eta + M1)
        return out

    # Given t the model is linear-Gaussian, so everything but t integrates out
    # by hand and the 10-dim posterior reduces to one 1-D integral. That is the
    # answer key, and it needs no sampler.

    def log_tau_marginal(self, t: np.ndarray) -> np.ndarray:
        """log p(t | y) up to a constant, with mu and eta integrated out.

        y_j | mu, t ~ N(mu, s_j + e^{2t}) and mu is flat, so with
        v_j = 1 / (s_j + e^{2t}) and mu_hat = sum v_j y_j / sum v_j,

            log p(t | y) = -2 a t - b e^{-2t} + sum_j log(v_j) / 2
                           - sum_j v_j (y_j - mu_hat)^2 / 2 - log(sum_j v_j) / 2.
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        v = 1.0 / (self.sigma2 + np.exp(2.0 * t)[:, None])
        mu_hat = v @ self.y / v.sum(axis=1)
        return (-2.0 * self.a * t - self.b * np.exp(-2.0 * t)
                + 0.5 * np.log(v).sum(axis=1)
                - 0.5 * np.sum(v * (self.y - mu_hat[:, None]) ** 2, axis=1)
                - 0.5 * np.log(v.sum(axis=1)))

    def log_tau_grid(self, lo: float = -4.0, hi: float = 9.0,
                     n: int = 26_001) -> tuple[np.ndarray, np.ndarray]:
        """``(t, cdf)``: the exact marginal CDF of t on a grid (trapezoid rule).

        The default window loses nothing visible: the density falls like
        exp(-e^{-2t}) on the left and at least like e^{-2at} on the right.
        """
        t = np.linspace(lo, hi, n)
        lp = self.log_tau_marginal(t)
        f = np.exp(lp - lp.max())
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]))])
        return t, cdf / cdf[-1]

    def sample_posterior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Independent posterior draws: t by inverse CDF, then mu | t, eta | mu, t."""
        grid, cdf = self.log_tau_grid()
        t = np.interp(rng.uniform(size=n), cdf, grid)
        v = 1.0 / (self.sigma2 + np.exp(2.0 * t)[:, None])
        mu = v @ self.y / v.sum(axis=1) + rng.standard_normal(n) / np.sqrt(v.sum(axis=1))
        e = np.exp(t)[:, None]
        prec = 1.0 + e**2 / self.sigma2
        mean = e * (self.y - mu[:, None]) / self.sigma2 / prec
        eta = mean + rng.standard_normal(mean.shape) / np.sqrt(prec)
        return np.column_stack([mu, t, eta])

    def transform(self, z: np.ndarray) -> dict[str, np.ndarray]:
        """Map unconstrained draws to interpretable parameters.

        z : (..., J+2) -> dict with mu (...), tau (...), theta (..., J).
        """
        mu, t, eta = z[..., 0], z[..., 1], z[..., 2:]
        tau = np.exp(t)
        return {"mu": mu, "tau": tau, "theta": mu[..., None] + tau[..., None] * eta}


def make_eight_schools_gibbs_updates(
    y: np.ndarray = EIGHT_SCHOOLS_Y,
    sigma: np.ndarray = EIGHT_SCHOOLS_SIGMA,
    a: float = 1.0,
    b: float = 1.0,
) -> list[UpdateFn]:
    """Conjugate full conditionals for the *centered* eight-schools model.

    All three blocks are conjugate (derivations in theory/derivations.md,
    Sec. 5.2):

        theta_j | mu, tau2, y ~ N( (y_j/sigma_j^2 + mu/tau2) / P_j,  1/P_j ),
                                   P_j = 1/sigma_j^2 + 1/tau2
        mu | theta, tau2      ~ N( mean(theta), tau2 / J )
        tau2 | theta, mu      ~ InvGamma( a + J/2,  b + sum_j (theta_j - mu)^2 / 2 )

    State: {"theta": (m, J), "mu": (m,), "tau2": (m,)}. InvGamma is sampled
    as the reciprocal of a Gamma(shape, scale=1/rate) draw.
    """
    y = np.asarray(y, dtype=float)
    sigma2 = np.asarray(sigma, dtype=float) ** 2
    J = len(y)

    def update_theta(
        state: dict[str, np.ndarray], rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        prec = 1.0 / sigma2 + 1.0 / state["tau2"][:, None]
        mean = (y / sigma2 + state["mu"][:, None] / state["tau2"][:, None]) / prec
        state["theta"] = mean + rng.standard_normal(mean.shape) / np.sqrt(prec)
        return state

    def update_mu(
        state: dict[str, np.ndarray], rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        m = state["theta"].shape[0]
        state["mu"] = state["theta"].mean(axis=1) + np.sqrt(
            state["tau2"] / J
        ) * rng.standard_normal(m)
        return state

    def update_tau2(
        state: dict[str, np.ndarray], rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        rate = b + 0.5 * np.sum((state["theta"] - state["mu"][:, None]) ** 2, axis=1)
        state["tau2"] = 1.0 / rng.gamma(a + J / 2.0, scale=1.0 / rate)
        return state

    return [update_theta, update_mu, update_tau2]
