"""Riemannian HMC: the metric's derivatives, the implicit integrator, the law.

The failure mode that matters is a sampler that runs and is wrong, so the
checks are structural first: every derivative against central differences, the
integrator's reversibility and unit Jacobian (neither of which an implicit
scheme gets for free), then invariance started from *exact* draws, where a
biased kernel has nowhere to hide behind slow mixing.
"""

import numpy as np
import pytest

from mcmc.hmc import leapfrog
from mcmc.models import EightSchoolsNonCentered
from mcmc.rmhmc import (
    FisherMetric,
    FunnelConditionalMetric,
    SoftAbsMetric,
    generalized_leapfrog,
    rmhmc,
    softabs,
)
from mcmc.targets import NealsFunnel

F = NealsFunnel(dim=4, sigma_v=2.0)
METRICS = {
    "softabs": SoftAbsMetric(F),
    "softabs, soft": SoftAbsMetric(F, alpha=0.7),   # f' far from +-1
    "conditional": FunnelConditionalMetric(F),
}
each_metric = pytest.mark.parametrize("metric", METRICS.values(), ids=METRICS.keys())


def draws(n, seed=0):
    rng = np.random.default_rng(seed)
    return F.sample(n, rng), rng


def momenta(metric, z, rng):
    return metric.at(z).momentum(rng.standard_normal(z.shape))


def central(fn, z, h=1e-6):
    out = np.empty_like(z)
    for k in range(z.shape[1]):
        e = np.zeros(z.shape[1])
        e[k] = h
        out[:, k] = (fn(z + e) - fn(z - e)) / (2 * h)
    return out


class ConstantMetric:
    """G = diag(g): the generalized leapfrog must collapse to the ordinary one."""

    def __init__(self, g):
        self.g = np.asarray(g, dtype=float)

    def at(self, z):
        geom = type("G", (), {})()
        geom.logdet = np.full(len(z), np.log(self.g).sum())
        geom.velocity = lambda p: p / self.g
        geom.lower = lambda dz: dz * self.g
        geom.momentum = lambda xi: xi * np.sqrt(self.g)
        geom.force = lambda p: np.zeros_like(p)
        geom.take = lambda keep: self.at(z[keep])
        return geom


def test_third_derivative_contraction_matches_central_differences():
    z, rng = draws(20)
    B = rng.standard_normal((20, 4, 4))
    M = B + np.swapaxes(B, 1, 2)
    num = central(lambda y: np.sum(M * F.hess_logpdf(y), axis=(1, 2)), z)
    np.testing.assert_allclose(F.grad_hess_contraction(z, M), num, rtol=1e-5, atol=1e-5)


def test_softabs_value_and_derivative():
    lam = np.concatenate([np.linspace(-4, 4, 41), [1e-9, -1e-9, 2e-4, -2e-4, 1e5]])
    for alpha in (0.7, 3.0):
        f, df = softabs(lam, alpha)
        assert np.all(f >= 1 / alpha) and np.all(f >= np.abs(lam))
        h = 1e-6
        num = (softabs(lam + h, alpha)[0] - softabs(lam - h, alpha)[0]) / (2 * h)
        np.testing.assert_allclose(df[:-1], num[:-1], atol=1e-7)


@each_metric
def test_geometry_is_one_consistent_positive_definite_matrix(metric):
    """velocity, lower, momentum and logdet all describe the same G."""
    z, _ = draws(10)
    g = metric.at(z)
    d = z.shape[1]
    G = np.stack([g.lower(np.tile(e, (10, 1))) for e in np.eye(d)], axis=2)
    root = np.stack([g.momentum(np.tile(e, (10, 1))) for e in np.eye(d)], axis=2)
    inv = np.stack([g.velocity(np.tile(e, (10, 1))) for e in np.eye(d)], axis=2)
    np.testing.assert_allclose(root @ np.swapaxes(root, 1, 2), G, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(G @ inv, np.tile(np.eye(d), (10, 1, 1)), atol=1e-8)
    np.testing.assert_allclose(np.linalg.slogdet(G)[1], g.logdet, rtol=1e-9)
    assert np.all(np.linalg.eigvalsh(G) > 0)


@each_metric
def test_force_is_the_gradient_of_the_momentum_part_of_H(metric):
    z, rng = draws(20)
    p = momenta(metric, z, rng)

    def part(y):
        g = metric.at(y)
        return 0.5 * g.logdet + 0.5 * np.sum(p * g.velocity(p), axis=1)

    np.testing.assert_allclose(metric.at(z).force(p), central(part, z),
                               rtol=2e-5, atol=2e-5)


def test_softabs_is_the_absolute_hessian_where_the_hessian_is_indefinite():
    z, _ = draws(50)
    lam, Q = np.linalg.eigh(-F.hess_logpdf(z))
    assert np.mean(lam[:, 0] < 0) > 0.8
    G = np.einsum("nij,nj,nkj->nik", Q, np.abs(lam), Q)
    dz = np.ones_like(z)
    np.testing.assert_allclose(SoftAbsMetric(F).at(z).lower(dz),
                               np.einsum("nij,nj->ni", G, dz), rtol=1e-6, atol=1e-6)


def test_conditional_metric_is_the_conditional_mean_of_the_hessian():
    rng = np.random.default_rng(3)
    v = 1.3
    z = np.column_stack([np.full(400_000, v),
                         np.exp(v / 2) * rng.standard_normal((400_000, 3))])
    mean = (-F.hess_logpdf(z)).mean(axis=0)
    G = np.diag(METRICS["conditional"].at(z[:1]).lower(np.ones((1, 4)))[0])
    np.testing.assert_allclose(mean, G, atol=0.01)


def test_constant_metric_recovers_the_ordinary_leapfrog():
    z, rng = draws(6)
    g = np.array([2.0, 0.5, 1.0, 3.0])
    p = rng.standard_normal(z.shape)
    z1, p1, ok, _ = generalized_leapfrog(F, ConstantMetric(g), z, p, 0.05, 7)
    zr, pr = leapfrog(F.grad_logpdf, z, p, 0.05, 7, 1.0 / g)
    assert ok.all()
    np.testing.assert_allclose(z1, zr, atol=1e-11)
    np.testing.assert_allclose(p1, pr, atol=1e-11)


@each_metric
def test_integrator_is_reversible(metric):
    z, rng = draws(30)
    p = momenta(metric, z, rng)
    z1, p1, ok, _ = generalized_leapfrog(F, metric, z, p, 0.1, 10, tol=1e-12)
    zb, pb, okb, _ = generalized_leapfrog(F, metric, z1, -p1, 0.1, 10, tol=1e-12)
    good = ok & okb
    assert good.mean() > 0.7         # sharp SoftAbs loses the ones near det A = 0
    np.testing.assert_allclose(zb[good], z[good], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(-pb[good], p[good], rtol=1e-7, atol=1e-7)
    assert np.abs(z1 - z)[good].max() > 0.5          # it went somewhere


@each_metric
def test_integrator_preserves_phase_space_volume(metric):
    z, rng = draws(8, seed=2)
    p = momenta(metric, z, rng)
    y, d, h = np.hstack([z, p]), z.shape[1], 1e-5
    J = np.empty((8, 2 * d, 2 * d))
    ok = np.ones(8, dtype=bool)
    for k in range(2 * d):
        e = np.zeros(2 * d)
        e[k] = h
        ends = []
        for s in (1, -1):
            a = y + s * e
            z1, p1, o, _ = generalized_leapfrog(F, metric, a[:, :d], a[:, d:], 0.1, 3,
                                                tol=1e-13, max_iter=200)
            ok &= o
            ends.append(np.hstack([z1, p1]))
        J[:, :, k] = (ends[0] - ends[1]) / (2 * h)
    assert ok.sum() >= 6
    np.testing.assert_allclose(np.abs(np.linalg.det(J[ok])), 1.0, atol=1e-4)


@each_metric
def test_energy_error_is_second_order(metric):
    z, rng = draws(40, seed=4)
    p = momenta(metric, z, rng)

    def H(z, p):
        g = metric.at(z)
        return (-F.logpdf(z) + 0.5 * g.logdet
                + 0.5 * np.sum(p * g.velocity(p), axis=1))

    err, good = [], np.ones(40, dtype=bool)
    for eps, L in [(0.04, 10), (0.02, 20)]:
        z1, p1, ok, _ = generalized_leapfrog(F, metric, z, p, eps, L, tol=1e-12)
        good &= ok
        err.append(np.abs(H(z1, p1) - H(z, p)))
    ratio = np.median(err[0][good] / err[1][good])
    assert 3.5 < ratio < 4.5


def test_a_chain_does_not_depend_on_its_batch():
    metric = METRICS["softabs"]
    z, rng = draws(12)
    p = momenta(metric, z, rng)
    z1, p1, ok, used = generalized_leapfrog(F, metric, z, p, 0.3, 5)
    for i in range(12):
        a, b, o, u = generalized_leapfrog(F, metric, z[i:i+1], p[i:i+1], 0.3, 5)
        assert o[0] == ok[i] and u[0] == used[i]
        if o[0]:
            np.testing.assert_allclose(a[0], z1[i], rtol=1e-9)
            np.testing.assert_allclose(b[0], p1[i], rtol=1e-9)


def test_unusable_and_unconverged_chains_are_flagged_not_raised():
    z = np.array([[0.0, 1, 1, 1], [-800.0, 1, 1, 1], [np.nan, 0, 0, 0]])
    p = np.ones_like(z)
    for metric in METRICS.values():
        _, _, ok, _ = generalized_leapfrog(F, metric, z, p, 0.05, 2)
        assert ok.tolist() == [True, False, False]
    _, _, ok, _ = generalized_leapfrog(F, METRICS["softabs"], z[:1], p[:1], 50.0, 2)
    assert not ok[0]


@each_metric
def test_exact_draws_stay_exact(metric):
    """Invariance, tested where slow mixing cannot excuse a miss.

    Start 4000 chains at i.i.d. draws from the funnel; if the kernel leaves pi
    invariant, they are still i.i.d. draws from it after any number of steps.
    v ~ N(0, 4), so its first two moments and the neck's mass P(v < -4) are
    exact, with binomial/normal standard errors.
    """
    n = 4000
    z, rng = draws(n, seed=11)
    res = rmhmc(F, metric, z, 6, 0.35, 5, rng)
    v = res.samples[:, -1, 0]
    # it moved: sharp SoftAbs rejects near det A = 0, which in 4-D with
    # sigma_v = 2 is an ordinary place to be (P(chi^2_3 < 1/2) = 8%)
    assert np.mean(res.samples[:, -1, 0] != z[:, 0]) > 0.7
    assert abs(v.mean()) < 4 * 2 / np.sqrt(n)
    assert abs(v.var() - 4) < 4 * 4 * np.sqrt(2 / n)
    tail = 0.022750131948179195                                  # Phi(-2)
    assert abs(np.mean(v < -4) - tail) < 4 * np.sqrt(tail * (1 - tail) / n)
    # and x | v ~ N(0, e^v)
    s = np.exp(-v) * np.sum(res.samples[:, -1, 1:] ** 2, axis=1)
    assert abs(s.mean() - 3) < 4 * np.sqrt(6 / n)


def test_conditional_metric_shares_the_funnels_scaling_symmetry():
    """G(T_c z) = D_c G(z) D_c, and the whole Hamiltonian minus v^2 / 2 sigma_v^2
    is invariant: the reason acceptance does not depend on height (Sec. 4.13)."""
    metric = METRICS["conditional"]
    z, rng = draws(20)
    p = momenta(metric, z, rng)
    c = 3.7
    D = np.array([1.0] + [np.exp(-c / 2)] * 3)
    zc = np.hstack([z[:, :1] + c, z[:, 1:] * np.exp(c / 2)])

    def H0(z, p):
        g = metric.at(z)
        return (-F.logpdf(z) - z[:, 0] ** 2 / (2 * F.sigma_v**2) + 0.5 * g.logdet
                + 0.5 * np.sum(p * g.velocity(p), axis=1))

    dz = rng.standard_normal(z.shape)
    np.testing.assert_allclose(metric.at(zc).lower(dz), D * metric.at(z).lower(D * dz))
    np.testing.assert_allclose(H0(zc, D * p), H0(z, p), rtol=1e-10)


def test_sharp_softabs_cannot_leave_the_positive_definite_pocket_and_soft_can():
    f = NealsFunnel(dim=10, sigma_v=3.0)
    rng = np.random.default_rng(0)
    z = 0.1 * rng.standard_normal((50, 10))
    lam = np.linalg.eigvalsh(-f.hess_logpdf(z))
    z = z[lam[:, 0] > 0]
    assert len(z) > 40
    done = {}
    for alpha in (1e6, 1.0):
        m = SoftAbsMetric(f, alpha)
        p = m.at(z).momentum(np.random.default_rng(1).standard_normal(z.shape))
        done[alpha] = generalized_leapfrog(f, m, z, p, 0.2, 5)[2].mean()
    assert done[1e6] < 0.1 and done[1.0] > 0.9


def test_reverse_check_is_reported_and_can_be_disabled():
    z, _ = draws(8)
    m = METRICS["conditional"]
    on = rmhmc(F, m, z, 20, 0.2, 5, np.random.default_rng(0), n_warmup=5)
    off = rmhmc(F, m, z, 20, 0.2, 5, np.random.default_rng(0), n_warmup=5,
                check_reverse=False)
    assert on.extras["n_irreversible"] == 0
    np.testing.assert_array_equal(on.samples, off.samples)
    assert on.extras["n_geom_evals"] > 1.5 * off.extras["n_geom_evals"]


def test_a_solve_too_loose_to_be_reversible_is_caught():
    """With a sloppy tolerance the solves 'converge' but do not come back, and
    the check must turn those proposals into rejections."""
    z, _ = draws(200)
    res = rmhmc(F, METRICS["softabs, soft"], z, 3, 0.3, 5, np.random.default_rng(0),
                tol=0.05)
    assert res.extras["n_irreversible"] > 500
    assert res.accept_rate.mean() < 0.1


# -- eight schools and the Fisher metric --------------------------------------

E = EightSchoolsNonCentered()
E_METRICS = {"softabs": SoftAbsMetric(E, 1.0), "fisher": FisherMetric(E)}
each_e_metric = pytest.mark.parametrize("metric", E_METRICS.values(), ids=E_METRICS.keys())


def e_draws(n, seed=0):
    rng = np.random.default_rng(seed)
    return E.sample_posterior(n, rng), rng


@pytest.mark.parametrize("grad, matrix", [(E.grad_hess_contraction, E.hess_logpdf),
                                          (E.grad_fisher_contraction, E.fisher)],
                         ids=["hessian", "fisher"])
def test_eight_schools_contractions_match_central_differences(grad, matrix):
    z, rng = e_draws(30)
    B = rng.standard_normal((30, 10, 10))
    M = B + np.swapaxes(B, 1, 2)
    num = central(lambda y: np.sum(M * matrix(y), axis=(1, 2)), z, h=1e-5)
    np.testing.assert_allclose(grad(z, M), num, rtol=1e-6, atol=1e-6)


def test_fisher_is_the_hessian_averaged_over_data_drawn_at_z():
    z, rng = e_draws(1)
    theta = z[0, 0] + np.exp(z[0, 1]) * z[0, 2:]
    n = 20_000
    total = np.zeros((10, 10))
    for _ in range(n):
        y = theta + np.sqrt(E.sigma2) * rng.standard_normal(8)
        total -= EightSchoolsNonCentered(y=y).hess_logpdf(z)[0]
    np.testing.assert_allclose(total / n, E.fisher(z)[0], atol=0.03)


def test_fisher_is_positive_definite_where_the_hessian_is_not():
    z, _ = e_draws(20_000)
    bad = np.linalg.eigvalsh(-E.hess_logpdf(z))[:, 0] <= 0
    assert bad.sum() > 100
    assert np.linalg.eigvalsh(E.fisher(z[bad])).min() > 0


@each_e_metric
def test_eight_schools_geometry_is_consistent(metric):
    z, rng = e_draws(10)
    g, d = metric.at(z), 10
    cols = {k: np.stack([getattr(g, k)(np.tile(e, (10, 1))) for e in np.eye(d)], axis=2)
            for k in ("lower", "momentum", "velocity")}
    G = cols["lower"]
    if isinstance(metric, FisherMetric):
        np.testing.assert_allclose(G, E.fisher(z), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(cols["momentum"] @ np.swapaxes(cols["momentum"], 1, 2), G,
                               rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(G @ cols["velocity"], np.tile(np.eye(d), (10, 1, 1)),
                               atol=1e-8)
    np.testing.assert_allclose(np.linalg.slogdet(G)[1], g.logdet, rtol=1e-9, atol=1e-9)
    p = g.momentum(rng.standard_normal(z.shape))

    def part(y):
        h = metric.at(y)
        return 0.5 * h.logdet + 0.5 * np.sum(p * h.velocity(p), axis=1)

    np.testing.assert_allclose(g.force(p), central(part, z, h=1e-5), rtol=1e-5, atol=1e-5)


@each_e_metric
def test_eight_schools_exact_draws_stay_exact(metric):
    """Invariance again, now scored by the 1-D quadrature for log tau."""
    n = 2000
    z, rng = e_draws(n, seed=5)
    res = rmhmc(E, metric, z, 4, 0.3, 4, rng)
    t = res.samples[:, -1, 1]
    assert np.mean(t != z[:, 1]) > 0.9
    grid, cdf = E.log_tau_grid()
    u = np.sort(np.interp(t, grid, cdf))              # uniform if t is exact
    ks = np.max(np.abs(u - (np.arange(n) + 0.5) / n))
    assert ks < 1.63 / np.sqrt(n)                     # the 1% point


def test_fisher_flags_unusable_points():
    z = np.zeros((3, 10))
    z[1, 1], z[2, 0] = 800.0, np.nan
    _, _, ok, _ = generalized_leapfrog(E, FisherMetric(E), z, np.ones_like(z), 0.05, 2)
    assert ok.tolist() == [True, False, False]


@pytest.mark.parametrize("target, metric", [(F, METRICS["softabs"]),
                                            (E, E_METRICS["softabs"]),
                                            (E, E_METRICS["fisher"])],
                         ids=["funnel", "eight schools", "fisher"])
def test_geometry_does_not_depend_on_which_eigenvectors_lapack_returns(
        target, metric, monkeypatch):
    """eigh is unique only up to column signs and rotations inside a repeated
    eigenvalue (the funnel's Hessian has one), and builds differ. A seeded run
    must not: this once made two tests here pass or fail by CI runner."""
    rng = np.random.default_rng(0)
    z = F.sample(10, rng) if target is F else E.sample_posterior(10, rng)
    xi = rng.standard_normal(z.shape)

    def everything():
        g = metric.at(z)
        p = g.momentum(xi)
        return p, g.velocity(xi), g.lower(xi), g.force(p)

    before = everything()
    eigh = np.linalg.eigh

    def other_build(A):
        lam, Q = eigh(A)
        Q = Q * rng.choice([-1.0, 1.0], size=lam.shape)[:, None, :]
        for n in range(len(lam)):
            for i in range(lam.shape[1] - 1):
                if abs(lam[n, i + 1] - lam[n, i]) < 1e-12 * abs(lam[n]).max():
                    c, s = np.cos(1.0), np.sin(1.0)
                    Q[n][:, [i, i + 1]] = Q[n][:, [i, i + 1]] @ np.array([[c, -s], [s, c]])
        return lam, Q

    monkeypatch.setattr(np.linalg, "eigh", other_build)
    for a, b in zip(before, everything()):
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7)
