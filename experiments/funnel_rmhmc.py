"""Experiment 20: Riemannian HMC on the funnel, the metric Secs. 14-15 asked for.

Sec. 15 showed that no global metric can fix Neal's funnel and named the repair:
rebuild the metric at every point. This runs it, with two metrics
(``mcmc/rmhmc.py``, Sec. 4.13 of ``theory/derivations.md``): SoftAbs, built
from the Hessian of any target, and the funnel's own conditional-mean Hessian,
which needs to know the target is a funnel. Two studies:

  A. One trajectory, started from exact draws, at a single step size: how the
     acceptance probability depends on height v. This is where position
     dependence was visible in Sec. 15, and exact draws keep mixing out of it.
     Then the same trajectories started at chosen values of e^{-v} |x|^2, which
     is what decides whether -Hess is positive definite: how often the implicit
     solves converge on either side of that surface.
  B. Full runs against v ~ N(0, 9): sd[v], the neck mass P(v < -6), tau(v).
     Every arm runs from both starts, near the origin (as in Sec. 15) and from
     exact draws, because for one arm the start turns out to decide the answer.

Costs are in different units and are labelled that way. HMC's is a gradient; a
Riemannian step's is a metric evaluation, which for SoftAbs is a Hessian and an
O(d^3) eigendecomposition and which the implicit solves need many of per step.
The trajectory length of the Riemannian arms is one fixed value, not swept.

Runtime: ~2.5 min on 8 processes; the logged numbers do not depend on how many.
"""

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcmc.diagnostics import integrated_autocorr_time, split_rhat
from mcmc.hmc import hmc, leapfrog
from mcmc.rmhmc import (
    FunnelConditionalMetric,
    SoftAbsMetric,
    generalized_leapfrog,
    rmhmc,
)
from mcmc.targets import Gaussian, NealsFunnel

SEED = 20261228
DIM, SIGMA_V = 10, 3.0
N_CHAINS, N_SEEDS = 16, 4
L_RIEMANN = 10
EPS_A, L_A, N_A = 0.2, 5, 4000
NECK = -2.0 * SIGMA_V
ALPHAS = {"SoftAbs, alpha=1e6": 1e6, "SoftAbs, alpha=1": 1.0}
ARMS = ["HMC, identity", "HMC, non-centered", *ALPHAS, "conditional Hessian"]
STARTS = ["near origin", "exact draws"]


def make_metric(arm, target):
    return (SoftAbsMetric(target, ALPHAS[arm]) if arm in ALPHAS
            else FunnelConditionalMetric(target))


def start(kind, target, rng, n):
    if kind == "exact draws":
        return target.sample(n, rng)
    return 0.1 * rng.standard_normal((n, target.dim))


# -- A. one trajectory, by height ---------------------------------------------

def trajectory_acceptance(target, arm, z, rng, eps=EPS_A, L=L_A):
    """min(1, e^{-Delta H}) of one trajectory per row of z; 0 where the
    implicit solve failed. Also the convergence flags and metric evaluations."""
    xi = rng.standard_normal(z.shape)
    if arm == "HMC, identity":
        z1, p1 = leapfrog(target.grad_logpdf, z, xi, eps, L)
        with np.errstate(over="ignore", invalid="ignore"):
            dH = (target.logpdf(z) - 0.5 * np.sum(xi**2, axis=1)
                  - target.logpdf(z1) + 0.5 * np.sum(p1**2, axis=1))
        ok, used = np.ones(len(z), dtype=bool), np.zeros(len(z))
    else:
        metric = make_metric(arm, target)

        def energy(y, g, p):
            return (-target.logpdf(y) + 0.5 * g.logdet
                    + 0.5 * np.sum(p * g.velocity(p), axis=1))

        g0 = metric.at(z)
        p = g0.momentum(xi)
        z1, p1, ok, used = generalized_leapfrog(target, metric, z, p, eps, L)
        dH = np.full(len(z), np.inf)
        i = np.flatnonzero(ok)
        dH[i] = (energy(z1[i], metric.at(z1[i]), p1[i])
                 - energy(z[i], g0.take(i), p[i]))
    acc = np.exp(-np.maximum(np.where(np.isnan(dH), np.inf, dH), 0.0))
    return acc, ok, used


def study_a(target):
    z = target.sample(N_A, np.random.default_rng(SEED))
    edges = np.quantile(z[:, 0], np.linspace(0, 1, 6))
    which = np.clip(np.searchsorted(edges, z[:, 0], side="right") - 1, 0, 4)
    near = start("near origin", target, np.random.default_rng(SEED + 1), N_A)
    k = target.dim - 1

    # points at an exact height v and a prescribed s = e^{-v} |x|^2, isotropic
    # in x: only s differs between the three sets
    rng = np.random.default_rng(SEED + 3)
    u = rng.standard_normal((N_A, k))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    edge = 2.0 / target.sigma_v**2
    sets = {"inside": rng.uniform(0.1 * edge, 0.9 * edge, N_A),
            "just outside": rng.uniform(1.1 * edge, 2.0 * edge, N_A),
            "typical": rng.chisquare(k, N_A)}
    sets = {name: np.column_stack([z[:, 0], u * np.exp(0.5 * z[:, :1]) * np.sqrt(s)[:, None]])
            for name, s in sets.items()}
    rows = []
    for arm in ["HMC, identity", *ALPHAS, "conditional Hessian"]:
        acc, ok, used = trajectory_acceptance(target, arm, z, np.random.default_rng(SEED + 2))
        conv = {name: float(trajectory_acceptance(
                    target, arm, y, np.random.default_rng(SEED + 4))[1].mean())
                for name, y in sets.items()} if arm != "HMC, identity" else {}
        rows.append({
            "arm": arm,
            "by v": [float(acc[which == b].mean()) for b in range(5)],
            "all": float(acc.mean()),
            "converged": float(ok.mean()),
            "converged by s": conv,
            "evals/step": float(used.mean() / L_A),
        })

    def definite(y):          # -Hess > 0 iff e^{-v} |x|^2 < 2 / sigma_v^2
        s = np.exp(-y[:, 0]) * np.sum(y[:, 1:] ** 2, axis=1)
        return s < edge

    # P(chi^2_k < c), odd k: the finite series for the regularized gamma
    c = edge
    term, total = math.sqrt(2 * c / math.pi) * math.exp(-c / 2), 0.0
    for j in range(1, k, 2):
        total += term
        term *= c / (j + 2)
    pocket = math.erf(math.sqrt(c / 2)) - total
    return {"rows": rows, "edges": edges, "pocket_mass": pocket,
            "near_origin_in_pocket": float(definite(near).mean())}


# -- B. full runs -------------------------------------------------------------

def run(job):
    arm, kind, s = job
    target = NealsFunnel(dim=DIM, sigma_v=SIGMA_V)
    rng = np.random.default_rng([SEED, s, STARTS.index(kind)])
    z0 = start(kind, target, rng, N_CHAINS)
    common = dict(rng=rng, adapt_step_size=True, target_accept=0.9)
    if arm.startswith("HMC"):
        if arm == "HMC, identity":
            model, L = target, 40                      # Sec. 2's fixed L
        else:
            model, L = Gaussian(np.zeros(DIM), np.diag([SIGMA_V**2] + [1.0] * (DIM - 1))), 20
            z0[:, 1:] *= np.exp(-0.5 * z0[:, :1])      # the same points, whitened
        res = hmc(model, z0, n_samples=5000, step_size=0.05, n_leapfrog=L,
                  n_warmup=1000, **common)
        cost = res.extras["n_grad_evals"]
    else:
        res = rmhmc(target, make_metric(arm, target), z0, n_samples=600, step_size=0.1,
                    n_leapfrog=L_RIEMANN, n_warmup=200, **common)
        cost = res.extras["n_geom_evals"]
    v = res.samples[:, :, 0]
    tau = integrated_autocorr_time(v)
    return {
        "sd_v": float(v.std(ddof=1)),
        "neck": float(np.mean(v < NECK)),
        "tau": float(tau),
        "rhat": float(split_rhat(v)),
        "ess_kcost": 1000.0 * v.size / tau / cost,
        "eps": float(res.extras["step_size"]),
        "accept": float(res.accept_rate.mean()),
        "draws": int(v.size),
        "nonconverged": int(res.extras.get("n_nonconverged", 0)),
        "irreversible": int(res.extras.get("n_irreversible", 0)),
        "hist": np.histogram(v, bins=np.linspace(-12, 12, 49))[0],
    }


def study_b():
    jobs = [(a, k, s) for a in ARMS for k in STARTS for s in range(N_SEEDS)]
    # slow arms first, so the pool does not end on one straggler
    order = sorted(jobs, key=lambda j: j[0] not in ALPHAS)
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        out = dict(zip(order, pool.map(run, order)))
    return {f"{a} | {k}": [out[(a, k, s)] for s in range(N_SEEDS)]
            for a in ARMS for k in STARTS}


def summarize(runs):
    rows = []
    for name, cell in runs.items():
        arm, kind = name.split(" | ")
        row = {"arm": arm, "start": kind}
        for key in ("sd_v", "neck", "tau", "rhat", "ess_kcost", "eps"):
            row[key] = float(np.median([c[key] for c in cell]))
        row["sd_lo"] = min(c["sd_v"] for c in cell)
        row["sd_hi"] = max(c["sd_v"] for c in cell)
        n = sum(c["draws"] for c in cell)
        row["nonconverged"] = sum(c["nonconverged"] for c in cell) / n
        row["irreversible"] = sum(c["irreversible"] for c in cell) / n
        rows.append(row)
    return rows


# -- figure -------------------------------------------------------------------

def make_figure(a, runs, rows):
    from common import plt, savefig

    color = dict(zip(ARMS, ["0.45", "#2a7", "#a11", "#e90", "#1f77b4"]))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))

    ax = axes[0]
    for r in a["rows"]:
        ax.plot(range(1, 6), r["by v"], "o-", ms=4, lw=1.3, color=color[r["arm"]],
                label=r["arm"])
    ax.set_xticks(range(1, 6), ["neck", "2", "3", "4", "mouth"])
    ax.set_xlabel("quintile of $v$ (exact draws)")
    ax.set_ylabel("mean acceptance probability")
    ax.set_ylim(0, 1.03)
    ax.set_title(rf"A. one trajectory at $\varepsilon = {EPS_A}$", fontsize=9)

    ax = axes[1]
    grid = np.linspace(-12, 12, 400)
    ax.plot(grid, np.exp(-grid**2 / 18) / np.sqrt(18 * np.pi), "k", lw=1.5,
            label="true $N(0, 3^2)$")
    mids = np.linspace(-12, 12, 49)
    for arm in ARMS:
        h = np.sum([c["hist"] for c in runs[f"{arm} | near origin"]], axis=0)
        ax.stairs(h / h.sum() / 0.5, mids, color=color[arm], lw=1.1, label=arm)
    ax.set_ylim(0, 0.32)
    ax.set_xlabel("$v$")
    ax.set_ylabel("density")
    ax.set_title("B. marginal of $v$, started near the origin", fontsize=9)

    ax = axes[2]
    for i, arm in enumerate(ARMS):
        for kind, dx, mk in [("near origin", -0.12, "o"), ("exact draws", 0.12, "s")]:
            y = [c["sd_v"] for c in runs[f"{arm} | {kind}"]]
            ax.plot([i + dx] * len(y), y, mk, ms=4, color=color[arm],
                    mfc=color[arm] if mk == "o" else "none")
    ax.axhline(SIGMA_V, color="k", lw=1)
    ax.set_xticks(range(len(ARMS)), [n.replace(", ", ",\n").replace(" H", "\nH")
                                     for n in ARMS], fontsize=6.5)
    ax.set_ylim(0, None)
    ax.set_ylabel(r"$\mathrm{sd}[v]$ (true 3)")
    ax.set_title("C. four seeds; filled = near origin,\nopen = exact draws", fontsize=9)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=6,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    savefig(fig, "funnel_rmhmc.png")


def main():
    from common import print_table, save_results

    target = NealsFunnel(dim=DIM, sigma_v=SIGMA_V)
    print("=== A. one trajectory at eps = %.1f, L = %d ===" % (EPS_A, L_A))
    a = study_a(target)
    print_table([{**r, **{f"v{i+1}": q for i, q in enumerate(r["by v"])}}
                 for r in a["rows"]],
                ["arm", "v1", "v2", "v3", "v4", "v5", "all", "converged", "evals/step"])
    print("\nimplicit solves that converge, by s = e^{-v} |x|^2 at the start "
          "(-Hess > 0 iff s < 2/9):")
    print_table([{"arm": r["arm"], **r["converged by s"]} for r in a["rows"][1:]],
                ["arm", "inside", "just outside", "typical"])
    print(f"-Hess is positive definite with probability {a['pocket_mass']:.2e} under the "
          f"funnel,\nand at {a['near_origin_in_pocket']:.1%} of near-origin starts.")

    print("\n=== B. full runs, medians over %d seeds ===" % N_SEEDS)
    runs = study_b()
    rows = summarize(runs)
    print_table(rows, list(rows[0]))
    neck_true = 0.5 * math.erfc(2.0 / math.sqrt(2.0))
    print(f"true sd[v] = {SIGMA_V}, true P(v < {NECK:.0f}) = {neck_true:.4f}. "
          "ess_kcost is per 1000 gradients\nfor HMC and per 1000 metric evaluations "
          "for the Riemannian arms: not one unit.")
    make_figure(a, runs, rows)
    for cell in runs.values():
        for c in cell:
            del c["hist"]
    save_results("funnel_rmhmc", {
        "seed": SEED, "dim": DIM, "sigma_v": SIGMA_V, "n_chains": N_CHAINS,
        "n_seeds": N_SEEDS, "L_riemann": L_RIEMANN, "eps_a": EPS_A, "L_a": L_A,
        "n_a": N_A, "neck_true": neck_true,
        "trajectory": a, "summary": rows, "per_seed": runs,
    })


if __name__ == "__main__":
    main()
