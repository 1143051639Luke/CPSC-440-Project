import numpy as np


# All settings are collected here so that you can manually change one parameter
# at a time and rerun the simulation.
PARAMS = {
    # Random seed for reproducibility.
    "seed": 123,

    # Number of independent simulated datasets.
    # Larger R gives more stable Monte Carlo averages but takes longer.
    "R": 100,

    # Number of Gibbs iterations for each simulated dataset.
    "n_iter": 3000,

    # Number of initial Gibbs iterations discarded as burn-in.
    "burn_in": 1000,

    # Sample size in each simulated dataset.
    "n": 100,

    # True upstream global parameter.
    "phi0": 1.0,

    # True linear coefficient in the downstream data-generating process.
    "psi0": 1.0,

    # Standard deviation of latent states x_i around phi.
    "sigma_x": 1.0,

    # Standard deviation of upstream measurement noise z_i | x_i.
    "sigma_z": 1.0,

    # Standard deviation of downstream observation noise y_i | x_i.
    "sigma_y": 1.0,

    # Prior standard deviation for phi.
    "tau_phi": 10.0,

    # Prior standard deviation for psi.
    "tau_psi": 10.0,

    # Strength of downstream misspecification.
    # gamma = 0 means the fitted downstream linear model is correctly specified.
    # Larger |gamma| means stronger nonlinear misspecification.
    "gamma": 1.0,
}


def generate_data(n, phi0, psi0, sigma_x, sigma_z, sigma_y, gamma, rng):
    # Generate latent upstream states from the true upstream model.
    x = rng.normal(phi0, sigma_x, size=n)

    # Generate reliable upstream measurements.
    z = rng.normal(x, sigma_z)

    # Generate downstream observations from the true misspecified model.
    # The fitted model will ignore the nonlinear gamma * x^2 term.
    y = psi0 * x + gamma * x ** 2 + rng.normal(0.0, sigma_y, size=n)

    return x, z, y


def sample_normal(mean, var, rng):
    # Draw from N(mean, var).
    return rng.normal(mean, np.sqrt(var))


def full_bayes_gibbs(
    z,
    y,
    sigma_x,
    sigma_z,
    sigma_y,
    tau_phi,
    tau_psi,
    n_iter,
    burn_in,
    rng,
):
    # Full Bayes samples from p(phi, x_1:n, psi | z_1:n, y_1:n).
    # Downstream y is allowed to update x, and x then updates phi.

    n = len(z)

    # Initialize the chain.
    phi = np.mean(z)
    x = z.copy()
    psi = 0.0

    # Store posterior draws after burn-in.
    phi_draws = []
    psi_draws = []
    x_draws = []

    for it in range(n_iter):
        # Sample phi | x.
        # Prior: phi ~ N(0, tau_phi^2)
        # Latent states: x_i | phi ~ N(phi, sigma_x^2)
        var_phi = 1.0 / (1.0 / tau_phi ** 2 + n / sigma_x ** 2)
        mean_phi = var_phi * np.sum(x) / sigma_x ** 2
        phi = sample_normal(mean_phi, var_phi, rng)

        # Sample psi | x, y under the fitted linear downstream model.
        # Prior: psi ~ N(0, tau_psi^2)
        # Fitted model: y_i | x_i, psi ~ N(psi * x_i, sigma_y^2)
        var_psi = 1.0 / (1.0 / tau_psi ** 2 + np.sum(x ** 2) / sigma_y ** 2)
        mean_psi = var_psi * np.sum(x * y) / sigma_y ** 2
        psi = sample_normal(mean_psi, var_psi, rng)

        # Sample each x_i | phi, psi, z_i, y_i.
        # This is the step where downstream feedback enters upstream inference.
        var_x = 1.0 / (
            1.0 / sigma_x ** 2
            + 1.0 / sigma_z ** 2
            + psi ** 2 / sigma_y ** 2
        )
        mean_x = var_x * (
            phi / sigma_x ** 2
            + z / sigma_z ** 2
            + psi * y / sigma_y ** 2
        )
        x = rng.normal(mean_x, np.sqrt(var_x))

        # Save draws only after burn-in.
        if it >= burn_in:
            phi_draws.append(phi)
            psi_draws.append(psi)
            x_draws.append(x.copy())

    return {
        "phi_draws": np.array(phi_draws),
        "psi_draws": np.array(psi_draws),
        "x_draws": np.array(x_draws),
    }


def cut_bayes_gibbs(
    z,
    y,
    sigma_x,
    sigma_z,
    sigma_y,
    tau_phi,
    tau_psi,
    n_iter,
    burn_in,
    rng,
):
    # Cut Bayes samples the upstream posterior p(phi, x_1:n | z_1:n)
    # without allowing y to affect phi or x.
    # Then it samples psi | x, y conditionally on the upstream draws.

    n = len(z)

    # Initialize the chain.
    phi = np.mean(z)
    x = z.copy()

    # Store posterior draws after burn-in.
    phi_draws = []
    psi_draws = []
    x_draws = []

    for it in range(n_iter):
        # Sample phi | x.
        # This is the same update as in full Bayes.
        var_phi = 1.0 / (1.0 / tau_phi ** 2 + n / sigma_x ** 2)
        mean_phi = var_phi * np.sum(x) / sigma_x ** 2
        phi = sample_normal(mean_phi, var_phi, rng)

        # Sample each x_i | phi, z_i using only the upstream module.
        # Notice that y_i does not appear here.
        var_x = 1.0 / (
            1.0 / sigma_x ** 2
            + 1.0 / sigma_z ** 2
        )
        mean_x = var_x * (
            phi / sigma_x ** 2
            + z / sigma_z ** 2
        )
        x = rng.normal(mean_x, np.sqrt(var_x))

        # Sample psi | x, y after the upstream draw has been generated.
        # This lets upstream information flow downstream, but not backward.
        var_psi = 1.0 / (1.0 / tau_psi ** 2 + np.sum(x ** 2) / sigma_y ** 2)
        mean_psi = var_psi * np.sum(x * y) / sigma_y ** 2
        psi = sample_normal(mean_psi, var_psi, rng)

        # Save draws only after burn-in.
        if it >= burn_in:
            phi_draws.append(phi)
            psi_draws.append(psi)
            x_draws.append(x.copy())

    return {
        "phi_draws": np.array(phi_draws),
        "psi_draws": np.array(psi_draws),
        "x_draws": np.array(x_draws),
    }


def summarize_posterior(draws):
    # Compute basic posterior summaries for a scalar parameter.
    return {
        "mean": np.mean(draws),
        "sd": np.std(draws, ddof=1),
        "q025": np.quantile(draws, 0.025),
        "q975": np.quantile(draws, 0.975),
    }


def y_prediction_error(y, x_draws, psi_draws):
    # Use posterior means of x and psi to form fitted downstream predictions.
    x_mean = np.mean(x_draws, axis=0)
    psi_mean = np.mean(psi_draws)

    # Fitted downstream model is linear: y_hat_i = psi_hat * x_hat_i.
    y_hat = psi_mean * x_mean

    # Return mean squared prediction error for y.
    return np.mean((y - y_hat) ** 2)


def run_one_replication(params, rng):
    # Generate one synthetic dataset.
    x_true, z, y = generate_data(
        n=params["n"],
        phi0=params["phi0"],
        psi0=params["psi0"],
        sigma_x=params["sigma_x"],
        sigma_z=params["sigma_z"],
        sigma_y=params["sigma_y"],
        gamma=params["gamma"],
        rng=rng,
    )

    # Run full Bayes on this dataset.
    full = full_bayes_gibbs(
        z=z,
        y=y,
        sigma_x=params["sigma_x"],
        sigma_z=params["sigma_z"],
        sigma_y=params["sigma_y"],
        tau_phi=params["tau_phi"],
        tau_psi=params["tau_psi"],
        n_iter=params["n_iter"],
        burn_in=params["burn_in"],
        rng=rng,
    )

    # Run cut Bayes on this dataset.
    cut = cut_bayes_gibbs(
        z=z,
        y=y,
        sigma_x=params["sigma_x"],
        sigma_z=params["sigma_z"],
        sigma_y=params["sigma_y"],
        tau_phi=params["tau_phi"],
        tau_psi=params["tau_psi"],
        n_iter=params["n_iter"],
        burn_in=params["burn_in"],
        rng=rng,
    )

    # Summarize posterior draws for phi.
    full_phi = summarize_posterior(full["phi_draws"])
    cut_phi = summarize_posterior(cut["phi_draws"])

    # Summarize posterior draws for psi.
    full_psi = summarize_posterior(full["psi_draws"])
    cut_psi = summarize_posterior(cut["psi_draws"])

    # Compute downstream prediction error.
    full_y_mse = y_prediction_error(y, full["x_draws"], full["psi_draws"])
    cut_y_mse = y_prediction_error(y, cut["x_draws"], cut["psi_draws"])

    return {
        "full_phi_mean": full_phi["mean"],
        "full_phi_sd": full_phi["sd"],
        "full_phi_q025": full_phi["q025"],
        "full_phi_q975": full_phi["q975"],

        "cut_phi_mean": cut_phi["mean"],
        "cut_phi_sd": cut_phi["sd"],
        "cut_phi_q025": cut_phi["q025"],
        "cut_phi_q975": cut_phi["q975"],

        "full_psi_mean": full_psi["mean"],
        "full_psi_sd": full_psi["sd"],

        "cut_psi_mean": cut_psi["mean"],
        "cut_psi_sd": cut_psi["sd"],

        "full_y_mse": full_y_mse,
        "cut_y_mse": cut_y_mse,
    }


def run_simulation(params):
    # Create one random number generator for the whole simulation.
    rng = np.random.default_rng(params["seed"])

    results = []

    # Repeat the experiment over independently generated datasets.
    for r in range(params["R"]):
        result = run_one_replication(params, rng)
        results.append(result)

        # Print progress.
        if (r + 1) % 10 == 0 or r == 0:
            print(f"finished replication {r + 1}/{params['R']}")

    return results


def summarize_simulation(results, params):
    # True value of the upstream target parameter.
    phi0 = params["phi0"]

    # Collect posterior means across repeated datasets.
    full_phi_means = np.array([r["full_phi_mean"] for r in results])
    cut_phi_means = np.array([r["cut_phi_mean"] for r in results])

    full_psi_means = np.array([r["full_psi_mean"] for r in results])
    cut_psi_means = np.array([r["cut_psi_mean"] for r in results])

    full_y_mse = np.array([r["full_y_mse"] for r in results])
    cut_y_mse = np.array([r["cut_y_mse"] for r in results])

    # Bias of posterior mean estimator for phi.
    full_phi_bias = np.mean(full_phi_means - phi0)
    cut_phi_bias = np.mean(cut_phi_means - phi0)

    # Mean squared error of posterior mean estimator for phi.
    full_phi_mse = np.mean((full_phi_means - phi0) ** 2)
    cut_phi_mse = np.mean((cut_phi_means - phi0) ** 2)

    # Absolute bias is easier to interpret when the signs vary across replications.
    full_phi_abs_bias = np.mean(np.abs(full_phi_means - phi0))
    cut_phi_abs_bias = np.mean(np.abs(cut_phi_means - phi0))

    return {
        "full_phi_bias": full_phi_bias,
        "cut_phi_bias": cut_phi_bias,

        "full_phi_abs_bias": full_phi_abs_bias,
        "cut_phi_abs_bias": cut_phi_abs_bias,

        "full_phi_mse": full_phi_mse,
        "cut_phi_mse": cut_phi_mse,

        # Positive value means cut Bayes has smaller phi MSE.
        # Negative value means full Bayes has smaller phi MSE.
        "mse_full_minus_cut": full_phi_mse - cut_phi_mse,

        "full_psi_mean_avg": np.mean(full_psi_means),
        "cut_psi_mean_avg": np.mean(cut_psi_means),

        "full_y_mse_avg": np.mean(full_y_mse),
        "cut_y_mse_avg": np.mean(cut_y_mse),
    }


def print_summary(summary, params):
    # Print all parameters used in this run.
    print("\nParameters")
    print("-" * 60)
    for key, value in params.items():
        print(f"{key:>12}: {value}")

    # Print the main comparison for the upstream parameter phi.
    print("\nMain results for phi")
    print("-" * 60)
    print(f"{'method':<12}{'bias':>14}{'abs bias':>14}{'mse':>14}")
    print(
        f"{'full Bayes':<12}"
        f"{summary['full_phi_bias']:>14.6f}"
        f"{summary['full_phi_abs_bias']:>14.6f}"
        f"{summary['full_phi_mse']:>14.6f}"
    )
    print(
        f"{'cut Bayes':<12}"
        f"{summary['cut_phi_bias']:>14.6f}"
        f"{summary['cut_phi_abs_bias']:>14.6f}"
        f"{summary['cut_phi_mse']:>14.6f}"
    )

    # Print which method performs better for phi MSE.
    print("\nComparison")
    print("-" * 60)
    print(f"full MSE - cut MSE: {summary['mse_full_minus_cut']:.6f}")

    if summary["mse_full_minus_cut"] > 0:
        print("cut Bayes has lower phi MSE in this simulation.")
    else:
        print("full Bayes has lower phi MSE in this simulation.")

    # Print auxiliary downstream results.
    print("\nAuxiliary results")
    print("-" * 60)
    print(f"average posterior mean of psi, full Bayes: {summary['full_psi_mean_avg']:.6f}")
    print(f"average posterior mean of psi, cut Bayes:  {summary['cut_psi_mean_avg']:.6f}")
    print(f"average y prediction MSE, full Bayes:       {summary['full_y_mse_avg']:.6f}")
    print(f"average y prediction MSE, cut Bayes:        {summary['cut_y_mse_avg']:.6f}")


def main():
    # Run all simulation replications.
    results = run_simulation(PARAMS)

    # Aggregate results over replications.
    summary = summarize_simulation(results, PARAMS)

    # Print final summary.
    print_summary(summary, PARAMS)


if __name__ == "__main__":
    main()