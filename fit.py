""" This file finds the radius parameter r0 three ways:
  1. bisection: the r0 that reproduces ONE nucleus's measured half-life,
      i.e. the root of log10(t_pred(r0)) - log10(t_meas) = 0   (lecture 8)
  2. golden_section: the r0 that minimizes the sum of squared residuals
      S(r0) = sum_i [log10 t_pred,i(r0) - log10 t_meas,i]^2 over all 53 nuclei
      (lecture 8, minimization)
  3. metropolis: Markov-chain Monte Carlo for r0 AND sigma, the typical model
      error in log10(t_half), with
      ln L = -S(r0)/(2 sigma^2) - N ln(sigma)        (lectures 10 and 13)

Why 53 nuclei: one half-life fixes r0 exactly (bisection) but says nothing
about how far the model typically misses, so sigma needs many nuclei.
Here, sigma is how far a typical single nucleus is from the model, in log10(t½)
The exact G from physics.py is used everywhere here, for speed."""

import numpy as np
import matplotlib.pyplot as plt
import physics

# flat prior limits (the region we believe r0 and sigma must lie in)
R0_MIN = 0.9
R0_MAX = 1.6
SIGMA_MIN = 0.01
SIGMA_MAX = 3.0


def bisection(f, a, b, tol=1e-8, max_iter=200):
    """Root of f(x) = 0 between a and b by repeated halving.

    Inputs: f = function of one variable, a and b = ends of the bracket,
            tol = stop when the bracket is narrower than this
    Output: the root, or None if f(a) and f(b) have the same sign
    """
    f_a = f(a)
    if f_a * f(b) > 0:
        # no sign change, so the root is not guaranteed to be inside
        return None
    for _ in range(max_iter):
        middle = 0.5 * (a + b)
        f_middle = f(middle)
        # keep the half whose ends still have opposite signs
        if f_a * f_middle <= 0:
            b = middle
        else:
            a = middle
            f_a = f_middle
        if b - a < tol:
            break
    return 0.5 * (a + b)


def r0_from_half_life(Z_parent, A_parent, Q, t_measured):
    """The r0 (fm) that makes the model reproduce one measured half-life (s).

    Solves log10 t_pred(r0) - log10 t_measured = 0 with bisection on 0.9-1.6 fm.
    Output: r0 in fm, or None if no r0 in that range works
    """
    def mismatch(r0):
        # a larger r0 means a thinner barrier and a shorter half-life,
        # so this is a decreasing function of r0 with one root
        return physics.log10_half_life(Z_parent, A_parent, Q, r0) - np.log10(t_measured)
    return bisection(mismatch, R0_MIN, R0_MAX)


def golden_section(f, x1, x4, tol=1e-6):
    """Minimum of f(x) between x1 and x4 by golden ratio search 
    (go back to lecture 8 / newman for reference on how this works).

    bracket by 1/phi = 0.618 and reuses one old interior point.
    Inputs: f = function of one variable, x1 and x4 = bracket, tol = final width
    Output: x at the minimum
    """
    inv_phi = (np.sqrt(5.0) - 1.0) / 2.0     # 1/phi = 0.618...
    x2 = x4 - inv_phi * (x4 - x1)
    x3 = x1 + inv_phi * (x4 - x1)
    f2 = f(x2)
    f3 = f(x3)
    while x4 - x1 > tol:
        if f2 < f3:
            # minimum lies between x1 and x3: x3 -> x4, x2 -> x3, new x2
            x4 = x3
            x3 = x2
            f3 = f2
            x2 = x4 - inv_phi * (x4 - x1)
            f2 = f(x2)
        else:
            # minimum lies between x2 and x4: x2 -> x1, x3 -> x2, new x3
            x1 = x2
            x2 = x3
            f2 = f3
            x3 = x1 + inv_phi * (x4 - x1)
            f3 = f(x3)
    return 0.5 * (x2 + x3)


def sum_squared_residuals(r0, Z, A, Q, t_measured):
    """S(r0) = sum over nuclei of [log10 t_pred - log10 t_meas]^2.

    Inputs: r0 in fm; arrays Z, A (parents), Q in MeV, t_measured in s
    """
    # numpy does all nuclei at once, since physics.py works on arrays
    residuals = physics.log10_half_life(Z, A, Q, r0) - np.log10(t_measured)
    return np.sum(residuals ** 2)


def log_posterior(r0, sigma, Z, A, Q, t_measured):
    """ln L + ln prior for the MCMC.

    ln L = -S(r0)/(2 sigma^2) - N ln(sigma) (Gaussian errors of width sigma
    in log10 t_half). The flat prior adds 0 inside the box and -infinity outside.
    """
    if r0 <= R0_MIN or r0 >= R0_MAX or sigma <= SIGMA_MIN or sigma >= SIGMA_MAX:
        return -np.inf
    N = len(Z)
    # -N ln(sigma) comes from the 1/sigma in front of each Gaussian; without it
    # a huge sigma would always look best
    return -sum_squared_residuals(r0, Z, A, Q, t_measured) / (2.0 * sigma ** 2) - N * np.log(sigma)


def metropolis(Z, A, Q, t_measured, r0_start, sigma_start, n_steps=20000,
               r0_step=0.004, sigma_step=0.05, seed=None):
    """Metropolis MCMC for (r0, sigma).

    Inputs: data arrays; starting point; number of steps; Gaussian step sizes
            (fm and dimensionless); seed for a repeatable run (None = random)
    Output: chain_r0, chain_sigma (arrays of length n_steps) and the acceptance rate
    """
    rng = np.random.default_rng(seed)
    chain_r0 = np.zeros(n_steps)
    chain_sigma = np.zeros(n_steps)
    r0 = r0_start
    sigma = sigma_start
    # work with ln L: L itself is exp(-big number) and would underflow
    log_p = log_posterior(r0, sigma, Z, A, Q, t_measured)
    accepted = 0
    for i in range(n_steps):
        # propose a random Gaussian step from the current point
        r0_new = r0 + r0_step * rng.normal()
        sigma_new = sigma + sigma_step * rng.normal()
        log_p_new = log_posterior(r0_new, sigma_new, Z, A, Q, t_measured)
        # accept with probability min(1, L_new/L_old), done in logs
        if np.log(rng.random()) < log_p_new - log_p:
            r0 = r0_new
            sigma = sigma_new
            log_p = log_p_new
            accepted += 1
        # a rejected step repeats the old point; that is part of the method
        chain_r0[i] = r0
        chain_sigma[i] = sigma
    return chain_r0, chain_sigma, accepted / n_steps


def mcmc_plots(chain_r0, chain_sigma, burn_in, r0_golden):
    """Trace, histograms and r0-sigma scatter of the chain. Returns figure."""
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    steps = np.arange(len(chain_r0))
    # trace: shows the burn-in and whether the chain wanders freely
    axs[0, 0].plot(steps, chain_r0, lw=0.5, color="tab:blue")
    axs[0, 0].axvline(burn_in, color="black", ls="--", label="end of burn-in")
    axs[0, 0].set_xlabel("step")
    axs[0, 0].set_ylabel("r0 (fm)")
    axs[0, 0].legend()
    axs[0, 1].plot(steps, chain_sigma, lw=0.5, color="tab:orange")
    axs[0, 1].axvline(burn_in, color="black", ls="--")
    axs[0, 1].set_xlabel("step")
    axs[0, 1].set_ylabel("sigma in log10(t_half)")
    # histograms of the kept samples approximate the posterior of each parameter
    kept_r0 = chain_r0[burn_in:]
    kept_sigma = chain_sigma[burn_in:]
    axs[1, 0].hist(kept_r0, bins=40, color="tab:blue", alpha=0.7)
    axs[1, 0].axvline(r0_golden, color="red", label="golden section")
    axs[1, 0].set_xlabel("r0 (fm)")
    axs[1, 0].legend()
    axs[1, 1].scatter(kept_r0, kept_sigma, s=1, alpha=0.3)
    axs[1, 1].set_xlabel("r0 (fm)")
    axs[1, 1].set_ylabel("sigma")
    # the sigma histogram goes in an inset so all four views fit
    inset = axs[1, 1].inset_axes([0.65, 0.65, 0.33, 0.33])
    inset.hist(kept_sigma, bins=30, color="tab:orange")
    inset.set_title("sigma", fontsize=8)
    inset.tick_params(labelsize=6)
    fig.suptitle("Metropolis MCMC for r0 and sigma (53 nuclei)")
    fig.tight_layout()
    return fig
