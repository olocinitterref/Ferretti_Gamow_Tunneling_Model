""" This file contains physical constants and the Gamow model of alpha decay, plus read_data()
for alpha_emitters.csv. Every other file imports from here.

 Equations:
   The alpha moves freely inside radius R and meets a pure Coulomb barrier V(r) = 2 Z_d e^2 / r (potential due to Coulomb) outside R (zero angular momentum).
   Gamow factor  G = integral_R^b sqrt(2 mu (V(r) - Q)) / hbar dr (probability factor for two nuclear particles' chance of overcoming the Coulomb barrier in order to undergo nuclear reactions, for example in nuclear fusion.)
   Exact value   G = sqrt(2 mu Q)/hbar * b * [arccos(sqrt x) - sqrt(x(1-x))], x = R/b
   Decay rate:
       lambda = v/(2R) * exp(-2G) --> speed divided by the diameter the alpha particle travels within the nucleus is 
                                      the number of encounters with the wall
       v = sqrt(2Q/mu) --> V=0 in the nucleus so all energy is kinetic, so we get this. 
       t_half = ln2/lambda --> constant decay rate

 Method:
   No numerical method here, only formulas. G comes only from the exact
   formula in gamow_exact(), derived there with the substitution r = b cos^2(theta).

Units: MeV, fm, seconds. Masses are written as energies (m c^2 in MeV)."""

import numpy as np

# ---------------- constants ----------------
HBAR_C = 197.327          # hbar*c in MeV fm
HBAR = 6.5821e-22         # hbar in MeV s
E2 = 1.43996              # e^2/(4 pi eps0) in MeV fm
M_ALPHA = 3727.38         # alpha-particle rest energy m_alpha c^2 in MeV
C_LIGHT = 2.998e23        # speed of light in fm/s


def reduced_mass(A_d):
    """Reduced mass of the alpha + daughter system.

    mu = m_alpha * A_d / (A_d + 4)
    Input:  A_d = mass number of the daughter nucleus
    Output: mu c^2 in MeV
    """
    # mass numbers stand in for the masses (4 for the alpha, A_d for the daughter)
    return M_ALPHA * A_d / (A_d + 4.0)


def nuclear_radius(A_d, r0):
    """Radius where the alpha leaves the nucleus.

    R = r0 * (A_d^(1/3) + 4^(1/3))
    Inputs: A_d = daughter mass number, r0 = radius parameter in fm
    Output: R in fm
    """
    # touching-spheres radius: daughter radius plus alpha radius
    return r0 * (A_d ** (1.0 / 3.0) + 4.0 ** (1.0 / 3.0))


def coulomb_potential(r, Z_d):
    """Coulomb barrier between the alpha (charge 2) and the daughter.

    V(r) = 2 Z_d e^2 / r
    Inputs: r in fm (number or array), Z_d = daughter charge number
    Output: V in MeV
    """
    # factor 2 because the alpha particle carries two protons
    return 2.0 * Z_d * E2 / r


def outer_turning_point(Z_d, Q):
    """Outer classical turning point b, where V(b) = Q.

    b = 2 Z_d e^2 / Q
    Inputs: Z_d = daughter charge number, Q = decay energy in MeV
    Output: b in fm
    """
    # solve 2 Z_d e^2 / b = Q for b
    return 2.0 * Z_d * E2 / Q


def gamow_exact(Z_d, A_d, Q, r0):
    """Exact Gamow factor for a pure Coulomb barrier.

    G = sqrt(2 mu Q)/hbar * b * [arccos(sqrt x) - sqrt(x (1 - x))],  x = R/b
    Inputs: Z_d, A_d (daughter), Q in MeV, r0 in fm. Arrays work too.
    Output: G (dimensionless)
    """
    # Derivation (pure Coulomb barrier, so the integral can be done by hand):
    #   Q = V(b) = 2 Z_d e^2 / b, so V(r) - Q = Q (b/r - 1) and
    #       G = sqrt(2 mu Q)/hbar * integral_R^b sqrt(b/r - 1) dr
    #   Substitute r = b cos^2(theta), dr = -2 b cos(theta) sin(theta) dtheta:
    #       sqrt(b/r - 1) = sqrt(1/cos^2 - 1) = tan(theta)
    #       r = b  ->  theta = 0;   r = R  ->  theta_0 = arccos(sqrt(R/b))
    #       integral = 2b * integral_0^theta_0 sin^2(theta) dtheta
    #                = b [theta_0 - sin(theta_0) cos(theta_0)]
    #   With x = R/b: cos(theta_0) = sqrt(x), sin(theta_0) = sqrt(1 - x), so
    #       G = sqrt(2 mu Q)/hbar * b * [arccos(sqrt x) - sqrt(x (1 - x))]
    mu = reduced_mass(A_d)
    R = nuclear_radius(A_d, r0)
    b = outer_turning_point(Z_d, Q)
    x = R / b
    # sqrt(2 mu Q)/hbar is the wave number the alpha would have with kinetic energy Q
    k = np.sqrt(2.0 * mu * Q) / HBAR_C
    return k * b * (np.arccos(np.sqrt(x)) - np.sqrt(x * (1.0 - x)))


def log10_half_life_from_G(G, Q, mu, R):
    """log10 of the half-life in seconds, given the Gamow factor.

    lambda = v/(2R) exp(-2G), v = sqrt(2Q/mu), t_half = ln2/lambda, so
    log10(t_half) = log10(ln2) - log10(v/(2R)) + 2G/ln(10)
    Inputs: G, Q in MeV, mu = mu c^2 in MeV, R in fm
    Output: log10(t_half / 1 s)
    """
    # speed inside the nucleus: v = c sqrt(2 Q / (mu c^2)), in fm/s
    v = C_LIGHT * np.sqrt(2.0 * Q / mu)
    # assault frequency: the alpha hits the wall once per round trip 2R
    hit_rate = v / (2.0 * R)
    # exp(-2G) is ~1e-38 for U-238, so add logarithms instead of multiplying;
    # 2*G because the probability is |amplitude|^2; /ln(10) turns ln into log10
    return np.log10(np.log(2.0)) - np.log10(hit_rate) + 2.0 * G / np.log(10.0)


def log10_half_life(Z_parent, A_parent, Q, r0):
    """Predicted log10(t_half / 1 s) for a parent nucleus, using the exact G.

    Inputs: Z_parent, A_parent (numbers or arrays), Q in MeV, r0 in fm
    Output: log10 of the half-life in seconds
    """
    # the alpha takes 2 protons and 4 nucleons away from the parent
    Z_d = Z_parent - 2
    A_d = A_parent - 4
    G = gamow_exact(Z_d, A_d, Q, r0)
    return log10_half_life_from_G(G, Q, reduced_mass(A_d), nuclear_radius(A_d, r0))


def read_data(filename="alpha_emitters.csv"):
    """Read the table of alpha emitters.

    Input:  filename of the CSV (header line, then one nucleus per line)
    Output: names (list of strings), Z_parent, A_parent, Q in MeV and
            the measured alpha half-life in s (numpy arrays)
    """
    names = []
    Z_list = []
    A_list = []
    Q_list = []
    t_list = []
    data_file = open(filename, "r")
    lines = data_file.readlines()
    data_file.close()
    # skip line 0, which holds the column names
    for line in lines[1:]:
        line = line.strip()
        if line == "":
            continue
        columns = line.split(",")
        names.append(columns[0])
        Z_list.append(int(columns[1]))
        A_list.append(int(columns[2]))
        Q_list.append(float(columns[3]))
        # column 6 is alpha_half_life_s: the half-life divided by the alpha
        # branch, which is what a pure alpha-decay model should predict
        t_list.append(float(columns[6]))
    return names, np.array(Z_list), np.array(A_list), np.array(Q_list), np.array(t_list)
