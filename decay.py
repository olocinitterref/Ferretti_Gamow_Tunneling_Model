""" This file solves the time-dependent radial Schrodinger equation
       i hbar du/dt = H u,   H = -hbar^2/(2 mu) d^2/dr^2 + V(r)
   (u = r * psi, zero angular momentum) with the Crank-Nicolson method, and
   watches an alpha particle leak out through a TOY BARRIER.

 Why a toy barrier:
   For real U-238 the alpha bounces once every ~1e-21 s but decays after ~1e17 s; nobody can take 1e38 time steps. 
   So we keep U-238's radius R and reduced mass mu, but use V = 2 Z_toy e^2 / r outside R with Z_toy = 3, which
   gives a barrier thin enough to decay within ~1e-18 s.

 Methods:
   - starting state: lowest eigenvector of the tridiagonal H with a wall inside the barrier (lecture 7, eigenvalues),
     with E found by relaxation (lecture 8 notes), because the wall position depends on E.
   - time steps: Crank-Nicolson (lecture 11-PDE notes), tridiagonal solve (lecture 7).
   - decay rate: straight-line least-squares fit of ln P vs t (lecture 13 notes)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.linalg import eigh_tridiagonal, solve_banded
import physics

# U-238 values that the toy model keeps: daughter Th-234, r0 = 1.2 fm
A_DAUGHTER = 234
MU = physics.reduced_mass(A_DAUGHTER)              # MeV
R_NUCLEUS = physics.nuclear_radius(A_DAUGHTER, 1.2)  # 9.30 fm
HBAR_C_SQUARED = physics.HBAR_C ** 2                # MeV^2 fm^2


def toy_potential(r, Z_toy, dr):
    """V(r) = 0 inside R, 2 Z_toy e^2 / r outside, half the barrier at r = R.
    This uses a toy potential because the real potential of Z_d = 90 would exceed machine precision.
    Inputs: r = grid in fm, Z_toy = toy charge, dr = grid step in fm
    Output: V in MeV on the grid
    """
    V = np.zeros(len(r))
    outside = r > R_NUCLEUS
    V[outside] = physics.coulomb_potential(r[outside], Z_toy)
    # the wall falls between grid points; the point nearest R gets half the
    # step height, the usual way to put a jump on a grid
    index_R = int(round(R_NUCLEUS / dr)) - 1    # -1 because the grid starts at r = dr
    V[index_R] = 0.5 * physics.coulomb_potential(R_NUCLEUS, Z_toy)
    return V


def kinetic_constant(dr):
    """K = hbar^2 / (2 mu dr^2) in MeV, the size of the finite-difference terms."""
    # (hbar c)^2 / (2 mu c^2) has units MeV fm^2; dividing by dr^2 leaves MeV
    return HBAR_C_SQUARED / (2.0 * MU * dr ** 2)



def starting_state(r, V, Z_toy, dr, n_relax=4):
    """Quasi-bound starting state, found by relaxation on the energy E.

    For a guess of E, put a hard wall at (R + b)/2 with b = 2 Z_toy e^2 / E and
    take the lowest eigenvector of the tridiagonal H inside it. Its eigenvalue
    is the new E. Start from E = 0.5 MeV and repeat n_relax times.
    Output: u (normalized, zero beyond the wall) and E in MeV
    """
    K = kinetic_constant(dr)
    # second derivative: [u(r+dr) - 2u(r) + u(r-dr)]/dr^2, so H has
    # 2K + V on the diagonal and -K next to it
    diagonal = 2.0 * K + V
    E = 0.5
    for _ in range(n_relax):
        b = physics.outer_turning_point(Z_toy, E)
        inside = r < 0.5 * (R_NUCLEUS + b)
        n_inside = np.sum(inside)
        # cutting the matrix off at the wall is the same as setting u = 0 there
        values, vectors = eigh_tridiagonal(diagonal[inside], -K * np.ones(n_inside - 1),
                                           select="i", select_range=(0, 0))
        E = values[0]
    u = np.zeros(len(r), dtype=complex)
    u[inside] = vectors[:, 0]
    # normalize so that the integral of |u|^2 dr is 1
    u = u / np.sqrt(np.sum(np.abs(u) ** 2) * dr)
    return u, E


def wkb_rate(Z_toy, E):
    """lambda_WKB = v/(2R) exp(-2G), using E as Q (per second)."""
    # the exact G from physics.py, with Z_toy as the daughter charge and E as Q;
    # A_DAUGHTER and r0 = 1.2 give the same R_NUCLEUS and MU as above
    G = physics.gamow_exact(Z_toy, A_DAUGHTER, E, 1.2)
    v = physics.C_LIGHT * np.sqrt(2.0 * E / MU)
    return v / (2.0 * R_NUCLEUS) * np.exp(-2.0 * G), G


def fit_line(x, y):
    """Least-squares straight line y = slope * x + intercept (lecture 13)."""
    N = len(x)
    # normal equations for two parameters, written out by hand
    Sx = np.sum(x)
    Sy = np.sum(y)
    Sxx = np.sum(x * x)
    Sxy = np.sum(x * y)
    slope = (N * Sxy - Sx * Sy) / (N * Sxx - Sx ** 2)
    intercept = (Sy - slope * Sx) / N
    return slope, intercept


def simulate(Z_toy=3.0, dr=0.1, dt=1e-22, r_max=200.0, absorber=True, n_frames=150):
    """Crank-Nicolson evolution of the toy alpha decay.

    Inputs: Z_toy, grid step dr (fm), time step dt (s), grid end r_max (fm),
            absorber on/off, number of snapshots to keep for the animation
    Output: a dictionary with the grid, potential, times, P(t), norm(t),
            snapshots of |u|^2, E, the fitted and WKB rates and G
    """
    # interior points r = dr, 2dr, ..., r_max - dr; u = 0 at r = 0 and r_max
    n_points = int(round(r_max / dr)) - 1
    r = dr * np.arange(1, n_points + 1)
    V = toy_potential(r, Z_toy, dr)
    u, E = starting_state(r, V, Z_toy, dr)

    # P(t) counts probability inside the middle of the barrier
    b = physics.outer_turning_point(Z_toy, E)
    inside = r < 0.5 * (R_NUCLEUS + b)
    lambda_wkb, G = wkb_rate(Z_toy, E)

    # absorber: -i W(r) eats the outgoing wave over the last 30% of the grid
    # instead of letting it bounce back off the edge at r_max
    W = np.zeros(n_points)
    if absorber:
        r_start = 0.7 * r_max
        edge = r > r_start
        W[edge] = 1.0 * ((r[edge] - r_start) / (r_max - r_start)) ** 2   # MeV
    K = kinetic_constant(dr)
    H_diagonal = 2.0 * K + V - 1j * W
    H_off = -K

    """In lecture 11, Crank-Nicolson averages the explicit (FTCS)
       and implicit steps for the wave equation. I do the same here, 
       evaluating H u half at the old time and half at the new time:
       i hbar (u_new - u_old)/dt = H (u_new + u_old)/2
       which rearranges to (1 + i dt H/(2 hbar)) u_new = (1 - i dt H/(2 hbar)) u_old.
       Both matrices have |eigenvalue| ratio exactly 1, so the norm is kept.
       Below, alpha = i dt/(2 hbar).
       solve_banded wants the three diagonals of the left matrix in rows:
      row 0 = upper diagonal (first entry unused), row 1 = main diagonal,
      row 2 = lower diagonal (last entry unused)"""
    alpha = 1j * dt / (2.0 * physics.HBAR)
    banded = np.zeros((3, n_points), dtype=complex)
    banded[0, 1:] = alpha * H_off
    banded[1, :] = 1.0 + alpha * H_diagonal
    banded[2, :-1] = alpha * H_off

    # run for two WKB lifetimes: long enough for a clean exponential
    n_steps = int(round(2.0 / lambda_wkb / dt))
    frame_every = max(1, n_steps // n_frames)
    times = dt * np.arange(n_steps + 1)
    P = np.zeros(n_steps + 1)
    norm = np.zeros(n_steps + 1)
    snapshots = []
    snapshot_times = []
    for step in range(n_steps + 1):
        density = np.abs(u) ** 2
        P[step] = np.sum(density[inside]) * dr
        norm[step] = np.sum(density) * dr
        if step % frame_every == 0:
            snapshots.append(density)
            snapshot_times.append(times[step])
        if step == n_steps:
            break
        # right-hand side (1 - i dt H/(2 hbar)) u_old, written out for a tridiagonal H
        rhs = (1.0 - alpha * H_diagonal) * u
        rhs[1:] -= alpha * H_off * u[:-1]     # neighbor below
        rhs[:-1] -= alpha * H_off * u[1:]     # neighbor above
        u = solve_banded((1, 1), banded, rhs)

    # skip the first quarter: the wall-bound start state needs time to settle
    # into the decaying (quasi-bound) state
    keep = times > 0.25 * times[-1]
    slope, intercept = fit_line(times[keep], np.log(P[keep]))
    return {"r": r, "V": V, "times": times, "P": P, "norm": norm, "E": E, "G": G,
            "snapshots": snapshots, "snapshot_times": snapshot_times,
            "lambda_fit": -slope, "intercept": intercept, "lambda_wkb": lambda_wkb,
            "n_steps": n_steps, "Z_toy": Z_toy}


def animate_decay(result, save=None):
    """Animation: |u|^2 with the barrier, and ln P(t). Follows the HW5 pattern."""
    r = result["r"]
    fig, (ax_wave, ax_P) = plt.subplots(2, 1, figsize=(8, 7))
    # barrier on a second y axis, since |u|^2 and V have different units
    ax_V = ax_wave.twinx()
    ax_V.plot(r, result["V"], color="gray", label="toy barrier V(r)")
    # red dashed, the same style as Q in the barrier plot of main.py
    ax_V.axhline(result["E"], color="red", ls="--", lw=2, label="E, alpha energy")
    ax_V.set_ylabel("V (MeV)")
    ax_wave.set_xlim(0, r[-1])
    ax_wave.set_ylim(0, 1.1 * np.max(result["snapshots"][0]))
    ax_wave.set_xlabel("r (fm)")
    ax_wave.set_ylabel("|u|^2 (1/fm)")
    ax_wave.set_title(f"Toy barrier, Z_toy = {result['Z_toy']:g}: alpha tunneling out")
    ax_P.plot(result["times"], np.log(result["P"]), color="lightgray")
    fit_times = result["times"]
    ax_P.plot(fit_times, result["intercept"] - result["lambda_fit"] * fit_times, "k--",
              lw=0.8, label=f"fit: lambda = {result['lambda_fit']:.3g} /s")
    ax_P.set_xlabel("t (s)")
    ax_P.set_ylabel("ln P(t)")
    ax_P.legend()

    line, = ax_wave.plot([], [], color="tab:blue", label="|u|^2, probability density of the alpha")
    # one legend for both y axes: |u|^2 (left axis) plus the barrier and E (right axis);
    # it goes on ax_V because the twin axis is drawn on top and would hide it otherwise
    ax_V.legend(handles=[line] + ax_V.get_lines(), loc="upper right")
    dot, = ax_P.plot([], [], "o", color="red")

    def init():
        line.set_data([], [])
        dot.set_data([], [])
        return line, dot

    def update(i):
        t = result["snapshot_times"][i]
        step = int(round(t / (result["times"][1] - result["times"][0])))
        line.set_data(r, result["snapshots"][i])     # wave at this frame
        dot.set_data([t], [np.log(result["P"][step])])  # where we are on ln P
        return line, dot

    fig.tight_layout()
    anim = animation.FuncAnimation(fig, update, init_func=init,
                                   frames=len(result["snapshots"]), interval=40, blit=True)
    if save:
        anim.save(save, writer=animation.PillowWriter(fps=25))
        print(f"Saved animation to {save}")
    return anim
