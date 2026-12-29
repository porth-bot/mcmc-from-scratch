"""Experiment 21: Riemannian HMC on eight schools, the run Sec. 14 left open.

Sec. 14 measured the local conditioning an adapted diagonal metric achieves on
the non-centered eight-schools posterior, found that it swings 4x with log tau,
and named the repair: a metric that varies with position. This runs three of
them (``mcmc/rmhmc.py``): SoftAbs at alpha = 1e6 and at alpha = 1, and the
Fisher metric, the Hessian averaged over the data, which is positive definite
everywhere on this model.

Given tau the model is linear-Gaussian, so p(log tau | y) is a 1-D integral and
the posterior can be sampled exactly (``EightSchoolsNonCentered.sample_posterior``).
Every arm starts from such draws, so nothing here is about burn-in.

  A. Does the metric do what it was asked to? Local conditioning of the
     whitened Hessian by quintile of log tau.
  B. Does that make a better trajectory? One trajectory of fixed length per
     exact draw, at four step sizes: how often the implicit solves converge,
     and the acceptance probability with and without the ones that do not.
  C. Full runs, trajectory length swept, against the diagonal metric.

Costs are a gradient for HMC and a metric evaluation for the Riemannian arms.
A metric evaluation contains at least a (10, 10) Hessian and its
eigendecomposition, so counting it as one gradient favours the Riemannian arms.

Runtime: ~1.5 min on 8 processes; the logged numbers do not depend on how many.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcmc.adapt import whitened_condition_numbers
from mcmc.diagnostics import integrated_autocorr_time, split_rhat
from mcmc.hmc import hmc, leapfrog
from mcmc.models import EightSchoolsNonCentered
from mcmc.rmhmc import FisherMetric, SoftAbsMetric, generalized_leapfrog, rmhmc

SEED = 20261229
N_CHAINS, N_SEEDS = 16, 3
HMC_ARM = "HMC, diagonal"
METRICS = {
    "SoftAbs, alpha=1e6": lambda m: SoftAbsMetric(m, 1e6),
    "SoftAbs, alpha=1": lambda m: SoftAbsMetric(m, 1.0),
    "Fisher": FisherMetric,
}
ARMS = [HMC_ARM, *METRICS]
COORDS = {"mu": 0, "log tau": 1, "eta_1": 2}
N_A, N_B = 40_000, 4000
STEPS, TRAJECTORY = (0.1, 0.2, 0.4, 0.8), 1.6
MAX_ITER = 50                        # mcmc/rmhmc.py's default
LENGTHS = {arm: (2, 5, 10) for arm in METRICS} | {HMC_ARM: (1, 2, 3, 5, 10)}


def exact_moments(model):
    """Mean and sd of log tau from the 1-D marginal: no sampler involved."""
    t, cdf = model.log_tau_grid()
    p, mid = np.diff(cdf), 0.5 * (t[1:] + t[:-1])
    mean = float(p @ mid)
    return mean, float(np.sqrt(p @ (mid - mean) ** 2))


def posterior_variances(model):
    """Marginal variances for study A and B's diagonal, from exact draws."""
    return model.sample_posterior(200_000, np.random.default_rng(SEED)).var(axis=0)


def quintiles(t):
    edges = np.quantile(t, np.linspace(0, 1, 6))
    return edges, np.clip(np.searchsorted(edges, t, side="right") - 1, 0, 4)


# -- A. conditioning ----------------------------------------------------------

def conditioning(model, var):
    z = model.sample_posterior(N_A, np.random.default_rng(SEED + 1))
    A = -model.hess_logpdf(z)
    pd = np.linalg.eigvalsh(A)[:, 0] > 0
    z, A = z[pd], A[pd]
    edges, which = quintiles(z[:, 1])
    lam = np.linalg.eigvals(np.linalg.solve(model.fisher(z), A)).real
    kappa = {HMC_ARM: whitened_condition_numbers(np.diag(var), A),
             "Fisher": lam.max(axis=1) / lam.min(axis=1)}
    # SoftAbs at alpha = 1e6 is the Hessian itself wherever that is positive
    # definite, so its kappa is 1 by construction; alpha = 1 is not
    G = SoftAbsMetric(model, 1.0).at(z)
    ident = np.eye(model.dim)
    inv = np.stack([G.velocity(np.tile(e, (len(z), 1))) for e in ident], axis=2)
    lam = np.linalg.eigvals(inv @ A).real
    kappa["SoftAbs, alpha=1"] = lam.max(axis=1) / lam.min(axis=1)
    return {"edges": edges, "indefinite": float(1 - pd.mean()),
            "rows": [{"arm": a, "all": float(np.median(k)),
                      "by log tau": [float(np.median(k[which == b])) for b in range(5)]}
                     for a, k in kappa.items()]}


# -- B. one trajectory --------------------------------------------------------

def trajectory(job):
    arm, eps, var, max_iter = job
    model = EightSchoolsNonCentered()
    rng = np.random.default_rng(SEED + 2)          # same draws and noise per arm
    z = model.sample_posterior(N_B, rng)
    xi = rng.standard_normal(z.shape)
    L = round(TRAJECTORY / eps)
    if arm == HMC_ARM:
        p = xi / np.sqrt(var)
        z1, p1 = leapfrog(model.grad_logpdf, z, p, eps, L, var)
        dH = (model.logpdf(z) - 0.5 * np.sum(var * p**2, axis=1)
              - model.logpdf(z1) + 0.5 * np.sum(var * p1**2, axis=1))
        ok, evals = np.ones(N_B, dtype=bool), 0.0
    else:
        metric = METRICS[arm](model)

        def energy(y, g, p):
            return (-model.logpdf(y) + 0.5 * g.logdet
                    + 0.5 * np.sum(p * g.velocity(p), axis=1))

        g0 = metric.at(z)
        p = g0.momentum(xi)
        z1, p1, ok, used = generalized_leapfrog(model, metric, z, p, eps, L,
                                               max_iter=max_iter)
        i = np.flatnonzero(ok)
        dH = np.full(N_B, np.inf)
        dH[i] = energy(z1[i], metric.at(z1[i]), p1[i]) - energy(z[i], g0.take(i), p[i])
        evals = float(used.mean() / L)
    acc = np.exp(-np.maximum(np.where(np.isnan(dH), np.inf, dH), 0.0))
    _, which = quintiles(z[:, 1])
    return {"arm": arm, "eps": eps, "L": L, "max_iter": max_iter,
            "converged": float(ok.mean()),
            "accept": float(acc.mean()), "accept if converged": float(acc[ok].mean()),
            "evals/step": evals,
            "accept by log tau": [float(acc[which == b].mean()) for b in range(5)],
            "converged by log tau": [float(ok[which == b].mean()) for b in range(5)]}


# -- C. full runs -------------------------------------------------------------

def run(job):
    arm, L, s = job
    model = EightSchoolsNonCentered()
    rng = np.random.default_rng([SEED, s])
    z0 = model.sample_posterior(N_CHAINS, rng)
    common = dict(rng=rng, adapt_step_size=True, target_accept=0.9,
                  step_size=0.1, n_leapfrog=L)
    if arm == HMC_ARM:
        res = hmc(model, z0, n_samples=4000, n_warmup=1000, adapt_mass="diag", **common)
        cost = res.extras["n_grad_evals"]
    else:
        res = rmhmc(model, METRICS[arm](model), z0, n_samples=300, n_warmup=100, **common)
        cost = res.extras["n_geom_evals"]
    t = res.samples[:, :, 1]
    tau = {c: float(integrated_autocorr_time(res.samples[:, :, d]))
           for c, d in COORDS.items()}
    return {"tau": tau, "ess_kcost": 1000.0 * t.size / max(tau.values()) / cost,
            "eps": float(res.extras["step_size"]), "sd_t": float(t.std(ddof=1)),
            "mean_t": float(t.mean()), "rhat_t": float(split_rhat(t)),
            "accept": float(res.accept_rate.mean()), "draws": int(t.size),
            "nonconverged": int(res.extras.get("n_nonconverged", 0)),
            "irreversible": int(res.extras.get("n_irreversible", 0))}


def summarize(runs):
    rows = []
    for (arm, L), cell in runs.items():
        n = sum(c["draws"] for c in cell)
        row = {"arm": arm, "L": L}
        for c in COORDS:
            row["tau " + c] = float(np.median([x["tau"][c] for x in cell]))
        for k in ("ess_kcost", "eps", "sd_t", "rhat_t"):
            row[k] = float(np.median([x[k] for x in cell]))
        row["ess_lo"] = min(x["ess_kcost"] for x in cell)
        row["ess_hi"] = max(x["ess_kcost"] for x in cell)
        row["nonconverged"] = sum(x["nonconverged"] for x in cell) / n
        row["irreversible"] = sum(x["irreversible"] for x in cell) / n
        rows.append(row)
    return rows


def best_rows(rows):
    return [max((r for r in rows if r["arm"] == a), key=lambda r: r["ess_kcost"])
            for a in ARMS]


# -- figure -------------------------------------------------------------------

def make_figure(a, b, rows):
    from common import plt, savefig

    color = dict(zip(ARMS, ["0.35", "#a11", "#e90", "#1f77b4"]))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))

    ax = axes[0]
    for r in a["rows"]:
        ax.plot(range(1, 6), r["by log tau"], "o-", ms=4, lw=1.3, color=color[r["arm"]])
    ax.axhline(1.0, color=color["SoftAbs, alpha=1e6"], lw=1.3)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_xticks(range(1, 6), ["low", "2", "3", "4", "high"])
    ax.set_xlabel(r"quintile of $\log\tau$")
    ax.set_ylabel(r"median local $\kappa$")
    ax.set_title("A. local conditioning", fontsize=9)

    ax = axes[1]
    for arm in ARMS:
        sel = [r for r in b if r["arm"] == arm]
        ax.semilogx(STEPS, [r["accept"] for r in sel], "o-", ms=4, lw=1.3,
                    color=color[arm], label=arm)
        ax.semilogx(STEPS, [r["accept if converged"] for r in sel], ":", lw=1.3,
                    color=color[arm])
    ax.set_xticks(STEPS, [str(e) for e in STEPS])
    ax.minorticks_off()
    ax.set_ylim(0, 1.03)
    ax.set_xlabel(r"step size $\varepsilon$ (trajectory length 1.6)")
    ax.set_ylabel("mean acceptance probability")
    ax.set_title("B. one trajectory; dotted = only those\nwhose solves converged",
                 fontsize=9)

    ax = axes[2]
    for arm in ARMS:
        sel = [r for r in rows if r["arm"] == arm]
        y = np.array([r["ess_kcost"] for r in sel])
        err = [y - [r["ess_lo"] for r in sel], [r["ess_hi"] for r in sel] - y]
        ax.errorbar([r["L"] for r in sel], y, err, fmt="o-", ms=4, lw=1.3,
                    capsize=2, color=color[arm])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 3, 5, 10], ["1", "2", "3", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("leapfrog steps $L$")
    ax.set_ylabel("worst-coordinate ESS per 1000\ngradients or metric evaluations")
    ax.set_title("C. full runs, median and range of 3 seeds", fontsize=9)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=4,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    savefig(fig, "eight_schools_rmhmc.png")


def main():
    from common import print_table, save_results

    model = EightSchoolsNonCentered()
    mean_t, sd_t = exact_moments(model)
    var = posterior_variances(model)
    print(f"exact log tau (quadrature): mean {mean_t:.4f}, sd {sd_t:.4f}")

    print("\n=== A. local conditioning by quintile of log tau ===")
    a = conditioning(model, var)
    print_table([{"arm": r["arm"], "all": r["all"],
                  **{f"q{i+1}": k for i, k in enumerate(r["by log tau"])}}
                 for r in a["rows"]], ["arm", "all", "q1", "q2", "q3", "q4", "q5"])
    print(f"-Hess indefinite at {a['indefinite']:.2%} of exact draws (left out above)")

    # the last three ask whether the solver's iteration cap is what fails
    b_jobs = ([(arm, eps, var, MAX_ITER) for arm in ARMS for eps in STEPS]
              + [(arm, 0.4, var, 10 * MAX_ITER) for arm in METRICS])
    c_jobs = [(arm, L, s) for arm in ARMS for L in LENGTHS[arm] for s in range(N_SEEDS)]
    order = sorted(c_jobs, key=lambda j: -j[1] * (j[0] != HMC_ARM))   # longest first
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        fut = {j: pool.submit(run, j) for j in order}
        b = list(pool.map(trajectory, b_jobs))
        b, patient = b[:-len(METRICS)], b[-len(METRICS):]
        runs = {(arm, L): [fut[(arm, L, s)].result() for s in range(N_SEEDS)]
                for arm in ARMS for L in LENGTHS[arm]}

    print("\n=== B. one trajectory of length 1.6 from each exact draw ===")
    print_table(b, ["arm", "eps", "L", "converged", "accept", "accept if converged",
                    "evals/step"])
    print(f"eps = 0.4 with {10 * MAX_ITER} solver iterations allowed instead of {MAX_ITER}:")
    print_table(patient, ["arm", "converged", "accept", "accept if converged"])
    print("acceptance by quintile of log tau at eps = 0.4:")
    print_table([{"arm": r["arm"], **{f"q{i+1}": k for i, k in
                                      enumerate(r["accept by log tau"])}}
                 for r in b if r["eps"] == 0.4], ["arm", "q1", "q2", "q3", "q4", "q5"])

    print(f"\n=== C. full runs, medians over {N_SEEDS} seeds ===")
    rows = summarize(runs)
    print_table(rows, list(rows[0]))
    make_figure(a, b, rows)
    save_results("eight_schools_rmhmc", {
        "seed": SEED, "n_chains": N_CHAINS, "n_seeds": N_SEEDS, "n_a": N_A,
        "n_b": N_B, "trajectory_length": TRAJECTORY,
        "exact": {"mean_t": mean_t, "sd_t": sd_t},
        "conditioning": a, "trajectories": b, "patient": patient, "summary": rows,
        "best": best_rows(rows),
        "per_seed": {f"{arm} | L={L}": cell for (arm, L), cell in runs.items()},
    })


if __name__ == "__main__":
    main()
