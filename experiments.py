"""
Sweep experiments for the cut-vs-full Bayes simulation study.

Reuses the Gibbs samplers from proposal.py without modifying that file.
Saves results to a single .npz file and produces figures used in the report.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from proposal import (
    PARAMS,
    full_bayes_gibbs,
    cut_bayes_gibbs,
    generate_data,
)


# Faster settings for sweeps. The base run in proposal.py uses larger numbers,
# but the relative comparison between full and cut Bayes is already stable here.
SWEEP_DEFAULTS = {
    "seed": 7,
    "R": 200,
    "n_iter": 1500,
    "burn_in": 500,
    "n": 100,
    "phi0": 1.0,
    "psi0": 1.0,
    "sigma_x": 1.0,
    "sigma_z": 1.0,
    "sigma_y": 1.0,
    "tau_phi": 10.0,
    "tau_psi": 10.0,
    "gamma": 0.0,
}


def run_setting(params):
    """Run R replications under one parameter setting and return phi MSE/bias."""
    rng = np.random.default_rng(params["seed"])

    full_means, cut_means = [], []
    full_psi, cut_psi = [], []

    for _r in range(params["R"]):
        _x, z, y = generate_data(
            n=params["n"],
            phi0=params["phi0"],
            psi0=params["psi0"],
            sigma_x=params["sigma_x"],
            sigma_z=params["sigma_z"],
            sigma_y=params["sigma_y"],
            gamma=params["gamma"],
            rng=rng,
        )

        full = full_bayes_gibbs(
            z=z, y=y,
            sigma_x=params["sigma_x"], sigma_z=params["sigma_z"],
            sigma_y=params["sigma_y"],
            tau_phi=params["tau_phi"], tau_psi=params["tau_psi"],
            n_iter=params["n_iter"], burn_in=params["burn_in"],
            rng=rng,
        )
        cut = cut_bayes_gibbs(
            z=z, y=y,
            sigma_x=params["sigma_x"], sigma_z=params["sigma_z"],
            sigma_y=params["sigma_y"],
            tau_phi=params["tau_phi"], tau_psi=params["tau_psi"],
            n_iter=params["n_iter"], burn_in=params["burn_in"],
            rng=rng,
        )

        full_means.append(np.mean(full["phi_draws"]))
        cut_means.append(np.mean(cut["phi_draws"]))
        full_psi.append(np.mean(full["psi_draws"]))
        cut_psi.append(np.mean(cut["psi_draws"]))

    full_means = np.array(full_means)
    cut_means = np.array(cut_means)
    full_psi = np.array(full_psi)
    cut_psi = np.array(cut_psi)

    phi0 = params["phi0"]
    return {
        "full_phi_bias": np.mean(full_means - phi0),
        "cut_phi_bias": np.mean(cut_means - phi0),
        "full_phi_mse": np.mean((full_means - phi0) ** 2),
        "cut_phi_mse": np.mean((cut_means - phi0) ** 2),
        "full_phi_var": np.var(full_means, ddof=1),
        "cut_phi_var": np.var(cut_means, ddof=1),
        "full_psi_mean": np.mean(full_psi),
        "cut_psi_mean": np.mean(cut_psi),
    }


def sweep(varname, values, base=None):
    """Run run_setting for a sequence of parameter values."""
    if base is None:
        base = SWEEP_DEFAULTS
    out = {"var": varname, "values": np.array(values, dtype=float)}
    keys = ["full_phi_bias", "cut_phi_bias", "full_phi_mse", "cut_phi_mse",
            "full_phi_var", "cut_phi_var", "full_psi_mean", "cut_psi_mean"]
    for k in keys:
        out[k] = []
    for v in values:
        params = dict(base)
        params[varname] = v if not isinstance(v, np.generic) else v.item()
        # Use a different RNG seed per setting so sweeps are not systematically
        # correlated, but keep it deterministic.
        params["seed"] = int(base["seed"] + 1000 * abs(hash((varname, float(v)))) % 9973)
        params["n"] = int(params["n"])
        res = run_setting(params)
        for k in keys:
            out[k].append(res[k])
        print(f"  {varname} = {v}: full MSE = {res['full_phi_mse']:.4f},  "
              f"cut MSE = {res['cut_phi_mse']:.4f}")
    for k in keys:
        out[k] = np.array(out[k])
    return out


def kappa(gamma, psi0, sigma_y, sigma_x, sigma_z):
    """Effective contamination index proposed in the paper.

    Heuristic derivation: under full Bayes, the linear fit absorbs part of the
    quadratic bias and the y-likelihood pulls x_i with precision psi_0^2 / sigma_y^2,
    while the upstream module supplies precision 1/sigma_x^2 + 1/sigma_z^2 to x_i.
    We use the squared misspecification scaled by the relative information ratio.
    """
    down = (psi0 ** 2) / (sigma_y ** 2)
    up = 1.0 / (sigma_x ** 2) + 1.0 / (sigma_z ** 2)
    return (gamma ** 2) * down / up


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # ---- Sweep 1: gamma ----
    # Extended range so the bias-variance crossover (where cut starts to win) is visible.
    print("Sweep over gamma at default settings")
    gamma_values = np.array([0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5])
    sweep_gamma = sweep("gamma", gamma_values)

    # ---- Sweep 2: sigma_y at gamma = 0.5 ----
    print("\nSweep over sigma_y at gamma = 0.5")
    sigma_y_values = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    base_y = dict(SWEEP_DEFAULTS); base_y["gamma"] = 0.5
    sweep_sigma_y = sweep("sigma_y", sigma_y_values, base=base_y)

    # ---- Sweep 3: sigma_z at gamma = 0.5 ----
    print("\nSweep over sigma_z at gamma = 0.5")
    sigma_z_values = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0])
    base_z = dict(SWEEP_DEFAULTS); base_z["gamma"] = 0.5
    sweep_sigma_z = sweep("sigma_z", sigma_z_values, base=base_z)

    # ---- Sweep 4: n at gamma = 0.5 ----
    print("\nSweep over n at gamma = 0.5")
    n_values = np.array([25, 50, 100, 200, 400, 800])
    base_n = dict(SWEEP_DEFAULTS); base_n["gamma"] = 0.5
    sweep_n = sweep("n", n_values, base=base_n)

    # ---- Joint sweep over (gamma, sigma_y) for collapse plot ----
    # We extend gamma high enough that cut becomes preferable for some sigma_y.
    print("\nJoint (gamma, sigma_y) grid for the collapse plot")
    g_grid = np.array([0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5])
    sy_grid = np.array([0.75, 1.0, 1.5, 2.5])
    grid_rows = []
    for sy in sy_grid:
        base = dict(SWEEP_DEFAULTS); base["sigma_y"] = sy
        for g in g_grid:
            params = dict(base); params["gamma"] = float(g)
            params["seed"] = int(SWEEP_DEFAULTS["seed"]
                                 + 1000 * abs(hash(("grid", float(g), float(sy)))) % 9973)
            res = run_setting(params)
            grid_rows.append({
                "gamma": float(g),
                "sigma_y": float(sy),
                "full_phi_mse": res["full_phi_mse"],
                "cut_phi_mse": res["cut_phi_mse"],
                "full_phi_bias": res["full_phi_bias"],
                "cut_phi_bias": res["cut_phi_bias"],
            })
            print(f"  gamma={g}, sigma_y={sy}: full {res['full_phi_mse']:.4f}, "
                  f"cut {res['cut_phi_mse']:.4f}")

    # Save raw results.
    np.savez(os.path.join(out_dir, "sweep_results.npz"),
             sweep_gamma=sweep_gamma, sweep_sigma_y=sweep_sigma_y,
             sweep_sigma_z=sweep_sigma_z, sweep_n=sweep_n,
             grid_rows=np.array(grid_rows, dtype=object))

    # ============================================================
    #  Figures
    # ============================================================

    # ----- Figure 1: bias and MSE of phi vs gamma (3 panels) -----
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2))
    g = sweep_gamma["values"]
    axes[0].plot(g, sweep_gamma["full_phi_bias"], "o-", label="full Bayes")
    axes[0].plot(g, sweep_gamma["cut_phi_bias"], "s-", label="cut Bayes")
    axes[0].axhline(0.0, color="k", lw=0.6, ls=":")
    axes[0].set_xlabel(r"misspecification $\gamma$")
    axes[0].set_ylabel(r"bias of $\hat\phi$")
    axes[0].set_title(r"(a) bias")
    axes[0].legend(frameon=False)

    axes[1].plot(g, sweep_gamma["full_phi_var"], "o-", label="full Bayes")
    axes[1].plot(g, sweep_gamma["cut_phi_var"], "s-", label="cut Bayes")
    axes[1].set_xlabel(r"misspecification $\gamma$")
    axes[1].set_ylabel(r"variance of $\hat\phi$ across replications")
    axes[1].set_title(r"(b) variance")
    axes[1].legend(frameon=False)

    axes[2].plot(g, sweep_gamma["full_phi_mse"], "o-", label="full Bayes")
    axes[2].plot(g, sweep_gamma["cut_phi_mse"], "s-", label="cut Bayes")
    axes[2].set_xlabel(r"misspecification $\gamma$")
    axes[2].set_ylabel(r"MSE of $\hat\phi$")
    axes[2].set_title(r"(c) MSE")
    axes[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_gamma.pdf"))
    plt.close(fig)

    # ----- Figure 2: ΔMSE = MSE_full - MSE_cut for sigma_y, sigma_z, n -----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))

    diff_y = sweep_sigma_y["full_phi_mse"] - sweep_sigma_y["cut_phi_mse"]
    axes[0].plot(sweep_sigma_y["values"], diff_y, "o-")
    axes[0].axhline(0.0, color="k", lw=0.6, ls=":")
    axes[0].set_xlabel(r"$\sigma_y$ (downstream noise)")
    axes[0].set_ylabel(r"$\mathrm{MSE}_{\mathrm{full}} - \mathrm{MSE}_{\mathrm{cut}}$")
    axes[0].set_title(r"(a) effect of $\sigma_y$ at $\gamma=0.5$")

    diff_z = sweep_sigma_z["full_phi_mse"] - sweep_sigma_z["cut_phi_mse"]
    axes[1].plot(sweep_sigma_z["values"], diff_z, "o-")
    axes[1].axhline(0.0, color="k", lw=0.6, ls=":")
    axes[1].set_xlabel(r"$\sigma_z$ (upstream noise)")
    axes[1].set_title(r"(b) effect of $\sigma_z$ at $\gamma=0.5$")

    diff_n = sweep_n["full_phi_mse"] - sweep_n["cut_phi_mse"]
    axes[2].plot(sweep_n["values"], diff_n, "o-")
    axes[2].axhline(0.0, color="k", lw=0.6, ls=":")
    axes[2].set_xscale("log")
    axes[2].set_xlabel(r"sample size $n$")
    axes[2].set_title(r"(c) effect of $n$ at $\gamma=0.5$")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_sweeps.pdf"))
    plt.close(fig)

    # ----- Figure 3: contamination-index collapse -----
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    markers = ["o", "s", "^", "D"]
    base = SWEEP_DEFAULTS
    for k_sy, sy in enumerate(sy_grid):
        rows = [r for r in grid_rows if r["sigma_y"] == sy]
        gam = np.array([r["gamma"] for r in rows])
        diff = np.array([r["full_phi_mse"] - r["cut_phi_mse"] for r in rows])
        kap = kappa(gam, base["psi0"], sy, base["sigma_x"], base["sigma_z"])
        ax.plot(kap, diff, markers[k_sy] + "-",
                label=fr"$\sigma_y={sy}$")
    ax.axhline(0.0, color="k", lw=0.6, ls=":")
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel(r"effective contamination index $\kappa$")
    ax.set_ylabel(r"$\mathrm{MSE}_{\mathrm{full}} - \mathrm{MSE}_{\mathrm{cut}}$")
    ax.set_title("collapse across downstream noise levels")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_kappa.pdf"))
    plt.close(fig)

    print("\nDone. Figures written to", fig_dir)


if __name__ == "__main__":
    main()
