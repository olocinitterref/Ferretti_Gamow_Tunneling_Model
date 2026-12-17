"""Command-line front end for the project that reads the options, checks them, and calls physics.py,
   fit.py and decay.py.

 Equations: the Gamow model in physics.py,
   t_half = ln2 / [ v/(2R) exp(-2G) ],  G = integral_R^b sqrt(2 mu (V - Q))/hbar dr
 Users can call the program to either 
    1. SINGLE ISOTOPE: provide the half-life and Coulomb barrier for a single isotope (which doesn't really use numerical methods), 
    2. ALL: apply the formula to all 53 nuclei to generate the Geiger-Nuttall plot, showing the relation between
       half-life and energy of the emitted alpha particle from a radioactive isotope. Uses a single r0 to show that the
       greatly varying half-lives of radioactive isotopes can be predicted by this model.
    3. FIT: uses golden section + MCMC to calculate the best-fit r0 of all radioactive isotopes in the dataset
    4. DECAY: a simulation of an alpha particle escaping U-238 using a toy barrier to test the WKB approximation. 
 Examples:
   py -3.12 main.py                        U-238: inputs, G, half-life, barrier plot
   py -3.12 main.py --isotope Ra-226       any isotope in the CSV
   py -3.12 main.py --Z 84 --A 210 --Q 5.4075 --half-life 1.1956e7
   py -3.12 main.py --all | --fit | --decay   [--save]"""

import os
import numpy as np
import matplotlib.pyplot as plt
import argparse as ap
import physics
import fit
import decay

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alpha_emitters.csv")
FIGURE_FOLDER = "figures"


def parse_args():
    # the epilog shows example commands at the bottom of --help;
    # RawDescriptionHelpFormatter keeps its line breaks
    examples = ("examples:\n"
                "  py -3.12 main.py                       U-238 (default)\n"
                "  py -3.12 main.py --list                show the isotopes in the CSV\n"
                "  py -3.12 main.py --isotope Ra-226      any isotope in the CSV\n"
                "  py -3.12 main.py --Z 84 --A 210 --Q 5.4075 --half-life 1.1956e7\n"
                "  py -3.12 main.py --r0 1.17             change the radius parameter\n"
                "  py -3.12 main.py --all                 all 53 nuclei, Geiger-Nuttall\n"
                "  py -3.12 main.py --fit                 golden section, then MCMC\n"
                "  py -3.12 main.py --decay               toy-barrier simulation\n"
                "  py -3.12 main.py --all --save          also save figures to figures/")
    p = ap.ArgumentParser(description="Alpha-decay half-lives from Gamow tunneling through a Coulomb barrier.",
                          epilog=examples, formatter_class=ap.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true",
                   help="list the isotopes in alpha_emitters.csv (Z, A, Q, half-life) and stop")
    p.add_argument("--isotope", type=str, default=None,
                   help="isotope from alpha_emitters.csv, e.g. Ra-226 (default: U-238)")
    p.add_argument("--Z", type=int, default=None, help="proton number of the PARENT (custom isotope)")
    p.add_argument("--A", type=int, default=None, help="mass number of the PARENT (custom isotope)")
    p.add_argument("--Q", type=float, default=None, help="total decay energy in MeV (custom isotope)")
    p.add_argument("--half-life", type=float, default=None,
                   help="measured ALPHA half-life in s, only for a custom isotope (optional)")
    p.add_argument("--r0", type=float, default=1.2, help="radius parameter in fm (default 1.2)")
    p.add_argument("--all", action="store_true", help="all 53 nuclei: predicted vs measured, Geiger-Nuttall")
    p.add_argument("--fit", action="store_true", help="fit r0 (golden section) and r0, sigma (MCMC)")
    p.add_argument("--decay", action="store_true", help="toy-barrier Crank-Nicolson simulation and animation")
    p.add_argument("--save", action="store_true", help="also save the figures to figures/")
    args = p.parse_args()

    custom = [args.Z is not None, args.A is not None, args.Q is not None]
    if any(custom) and not all(custom):
        p.error("--Z, --A and --Q describe the parent nucleus and must be given together")
    if all(custom) and args.isotope is not None:
        p.error("give either --isotope or --Z --A --Q, not both")
    if args.half_life is not None and not all(custom):
        p.error("--half-life is only for custom isotopes (--Z --A --Q); CSV isotopes already have one")
    if not (0.9 <= args.r0 <= 1.6):
        p.error("--r0 must be between 0.9 and 1.6 fm")
    if all(custom):
        if args.Z <= 2:
            p.error("--Z must be larger than 2 (the alpha itself takes 2 protons)")
        if args.A <= 4:
            p.error("--A must be larger than 4 (the alpha itself takes 4 nucleons)")
        if args.A < args.Z:
            p.error("--A cannot be smaller than --Z")
        if args.Q <= 0:
            p.error("--Q must be positive, otherwise the decay cannot happen")
        if args.half_life is not None and args.half_life <= 0:
            p.error("--half-life must be positive")
        # tunneling only makes sense if the alpha starts below the barrier top
        A_d = args.A - 4
        barrier_top = physics.coulomb_potential(physics.nuclear_radius(A_d, args.r0), args.Z - 2)
        if args.Q >= barrier_top:
            p.error(f"--Q = {args.Q} MeV is above the barrier height V(R) = {barrier_top:.2f} MeV; "
                    "there is nothing to tunnel through")
    return args, p


def list_isotopes(names, Z, A, Q, t_meas):
    """Print every isotope in alpha_emitters.csv, so users know what --isotope accepts.

    Inputs: names, parent Z and A, Q in MeV, measured alpha half-life in s
    Output: none (prints a table)
    """
    print(f"{len(names)} isotopes in alpha_emitters.csv (use the name with --isotope):")
    print(f"{'isotope':>8} {'Z':>4} {'A':>4} {'Q (MeV)':>8} {'alpha half-life (s)':>20}")
    for i in range(len(names)):
        print(f"{names[i]:>8} {Z[i]:4d} {A[i]:4d} {Q[i]:8.4f} {t_meas[i]:20.4g}")


def choose_isotope(args, p, names, Z, A, Q, t_meas):
    """Returns name, Z_parent, A_parent, Q, measured alpha half-life (or None)."""
    if args.Z is not None:
        return f"custom (Z={args.Z}, A={args.A})", args.Z, args.A, args.Q, args.half_life
    wanted = "U-238" if args.isotope is None else args.isotope
    for i in range(len(names)):
        if names[i].lower() == wanted.lower():    # ignore case
            return names[i], Z[i], A[i], Q[i], t_meas[i]
    p.error(f"isotope '{wanted}' is not in alpha_emitters.csv (py -3.12 main.py --list shows the table).\n"
            "Available: " + ", ".join(names) +
            "\nFor any other isotope use --Z --A --Q (parent Z, parent A, Q in MeV), "
            "optionally with --half-life in seconds, e.g.\n"
            "  py -3.12 main.py --Z 84 --A 210 --Q 5.4075 --half-life 1.1956e7")


def isotope_summary(name, Z, A, Q, t_measured, r0):
    """Print inputs, G and the half-life for one isotope; return the barrier plot."""
    Z_d = Z - 2
    A_d = A - 4
    mu = physics.reduced_mass(A_d)
    R = physics.nuclear_radius(A_d, r0)
    b = physics.outer_turning_point(Z_d, Q)
    G = physics.gamow_exact(Z_d, A_d, Q, r0)
    log_t = physics.log10_half_life_from_G(G, Q, mu, R)

    print(f"\n=== {name}: parent Z = {Z}, A = {A};  daughter Z_d = {Z_d}, A_d = {A_d} ===")
    if Z % 2 == 1 or (A - Z) % 2 == 1:
        print("WARNING: odd Z or N. The model assumes zero angular momentum, "
              "so the real half-life may be much longer.")
    print(f"Decay Energy, Q = {Q} MeV,  Effective radius parameter, r0 = {r0} fm")
    print(f"Reduced mass-energy of the daughter and the alpha, mu c^2 = {mu:.2f} MeV")
    print(f"distance where alpha leaves the nucleus, R = {R:.2f} fm")
    print(f"outer turning point, b = {b:.1f} fm")
    print(f"potential barrier height, V(R) = {physics.coulomb_potential(R, Z_d):.2f} MeV")
    print(f"Gamow factor, G = {G:.4f}")
    print(f"exp(-2G) = 10^{-2 * G / np.log(10):.2f}")
    print(f"predicted half-life = {10 ** log_t:.3g} s  (log10 = {log_t:.3f})")
    if t_measured is not None:
        print(f"measured alpha half-life = {t_measured:.3g} s;  predicted/measured = {10 ** log_t / t_measured:.3g}")
        r0_match = fit.r0_from_half_life(Z, A, Q, t_measured)
        if r0_match is None:
            print("no r0 between 0.9 and 1.6 fm reproduces the measured half-life")
        else:
            print(f"r0 that reproduces it (bisection) = {r0_match:.4f} fm")

    # barrier plot: flat bottom inside R, Coulomb tail outside
    r = np.linspace(0.01, 1.3 * b, 1000)
    V = physics.coulomb_potential(r, Z_d)
    V[r < R] = 0.0
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(r, V, color="black", label="V(r)")
    # thick line: Q sits in the bottom eighth of the axis and is easy to miss
    ax.axhline(Q, color="red", ls="--", lw=2.5, label=f"Q = {Q} MeV")
    # label beyond b, where the barrier has dropped below Q and the space is empty
    ax.text(b + 1.0, Q + 0.6, "alpha energy Q", color="red")
    ax.fill_between(r, Q, V, where=(r > R) & (r < b), color="red", alpha=0.2, label="tunneling region")
    ax.axvline(R, color="gray", ls=":")
    ax.axvline(b, color="gray", ls=":")
    ax.text(R, 0.5, " R", color="gray")
    ax.text(b, 0.5, " b", color="gray")
    ax.set_ylim(0, 1.2 * physics.coulomb_potential(R, Z_d))
    ax.set_xlabel("r (fm)")
    ax.set_ylabel("V (MeV)")
    ax.set_title(f"Coulomb barrier for {name}, r0 = {r0} fm")
    ax.legend()
    fig.tight_layout()
    return fig


def all_nuclei(names, Z, A, Q, t_meas, r0):
    """Predicted vs measured for all nuclei, and the Geiger-Nuttall plot."""
    log_pred = physics.log10_half_life(Z, A, Q, r0)
    log_meas = np.log10(t_meas)
    print(f"\n=== all {len(names)} nuclei, r0 = {r0} fm ===")
    print(f"{'isotope':>8} {'Q (MeV)':>8} {'log10 t_meas':>13} {'log10 t_pred':>13} {'pred/meas':>10}")
    for i in range(len(names)):
        print(f"{names[i]:>8} {Q[i]:8.4f} {log_meas[i]:13.3f} {log_pred[i]:13.3f} {10 ** (log_pred[i] - log_meas[i]):10.3g}")
    rms = np.sqrt(np.mean((log_pred - log_meas) ** 2))
    print(f"rms residual in log10(t_half) = {rms:.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].plot(log_meas, log_pred, "o", ms=4)
    line = np.array([log_meas.min() - 1, log_meas.max() + 1])
    axs[0].plot(line, line, "k--", label="predicted = measured")
    axs[0].set_xlabel("measured log10(t_half / s)")
    axs[0].set_ylabel("predicted log10(t_half / s)")
    axs[0].set_title(f"{len(names)} even-even alpha emitters, r0 = {r0} fm")
    axs[0].legend()
    # Geiger-Nuttall: log10 t is nearly a straight line in Z_d/sqrt(Q)
    x = (Z - 2) / np.sqrt(Q)
    axs[1].plot(x, log_meas, "o", ms=4, label="measured")
    axs[1].plot(x, log_pred, "x", ms=5, label="predicted")
    axs[1].set_xlabel("Z_d / sqrt(Q / MeV)")
    axs[1].set_ylabel("log10(t_half / s)")
    axs[1].set_title("Geiger-Nuttall plot")
    axs[1].legend()
    fig.tight_layout()
    return fig


def run_fit(Z, A, Q, t_meas):
    """Golden section for r0, then MCMC for r0 and sigma. Returns the MCMC figure."""
    print(f"\n=== fit to all {len(Z)} nuclei ===")

    def S(r0):
        return fit.sum_squared_residuals(r0, Z, A, Q, t_meas)

    r0_best = fit.golden_section(S, fit.R0_MIN, fit.R0_MAX)
    print(f"golden section: r0 = {r0_best:.4f} fm, rms residual = {np.sqrt(S(r0_best) / len(Z)):.3f}")
    burn_in = 2000
    # fixed seed so the numbers are the same each time I present them
    chain_r0, chain_sigma, acceptance = fit.metropolis(Z, A, Q, t_meas, 1.35, 0.5, seed=781)
    kept_r0 = chain_r0[burn_in:]
    kept_sigma = chain_sigma[burn_in:]
    print(f"MCMC (start r0 = 1.35, 20000 steps, burn-in {burn_in}):")
    print(f"  r0    = {np.mean(kept_r0):.4f} +/- {np.std(kept_r0):.4f} fm")
    print(f"  sigma = {np.mean(kept_sigma):.3f} +/- {np.std(kept_sigma):.3f} in log10(t_half)")
    print(f"  acceptance = {100 * acceptance:.1f}%")
    return fit.mcmc_plots(chain_r0, chain_sigma, burn_in, r0_best)


def main():
    args, p = parse_args()
    names, Z, A, Q, t_meas = physics.read_data(DATA_FILE)
    if args.list:
        list_isotopes(names, Z, A, Q, t_meas)
        return     # --list only shows the table; nothing else runs
    name, Z_iso, A_iso, Q_iso, t_iso = choose_isotope(args, p, names, Z, A, Q, t_meas)
    isotope_given = args.isotope is not None or args.Z is not None
    figures = {}     # name -> figure, so --save can write them all at the end
    animations = []  # keep a reference, or the animation is deleted before it plays

    single = not (args.all or args.fit or args.decay)
    if single:
        figures["barrier"] = isotope_summary(name, Z_iso, A_iso, Q_iso, t_iso, args.r0)
    if isotope_given and not single:
        print("Note: --all and --fit always use the whole CSV and --decay the toy barrier; "
              "the isotope given is not used.")
    if args.all:
        figures["all_nuclei"] = all_nuclei(names, Z, A, Q, t_meas, args.r0)
    if args.fit:
        figures["mcmc"] = run_fit(Z, A, Q, t_meas)
    if args.decay:
        print("\n=== toy barrier: U-238's R and mu, Z_toy = 3 (not real U-238) ===")
        result = decay.simulate()
        print(f"{result['n_steps']} Crank-Nicolson steps of dt = 1e-22 s")
        print(f"E = {result['E']:.4f} MeV,  G = {result['G']:.3f}")
        print(f"lambda simulated = {result['lambda_fit']:.4g} /s,  lambda WKB = {result['lambda_wkb']:.4g} /s,"
              f"  WKB/simulated = {result['lambda_wkb'] / result['lambda_fit']:.3f}")
        gif = os.path.join(FIGURE_FOLDER, "decay.gif") if args.save else None
        if args.save:
            os.makedirs(FIGURE_FOLDER, exist_ok=True)
        animations.append(decay.animate_decay(result, save=gif))

    if args.save:
        os.makedirs(FIGURE_FOLDER, exist_ok=True)
        for key in figures:
            figures[key].savefig(os.path.join(FIGURE_FOLDER, key + ".png"), dpi=150)
            print(f"Saved {FIGURE_FOLDER}/{key}.png")
    plt.show()


if __name__ == "__main__":
    main()
