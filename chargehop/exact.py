"""Deterministic solutions of the same model, used to check the Monte Carlo.

Both solve for the steady state of
    dp_i/dt = sum_j (p_j k_ji - p_i k_ij) = 0
on a given landscape, with no random numbers.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .model import KB, M2_TO_CM2, NEIGHBOURS, Lattice, Material


def master_equation(lattice, T, field, mat=Material()):
    """Exact mobility at any field, by sparse LU. Practical up to about 20^3 sites.

    Returns (mobility in cm^2/(V s), site occupations p).
    """
    n = lattice.n_sites
    k = lattice.rates(T, field, mat)
    g = lattice.boltzmann(T)
    # Unknown x = p / g is of order one even when p spans many decades.
    i = np.repeat(np.arange(n), 6)
    j = lattice.neighbours.ravel()
    flow = (g[:, None] * k).ravel()
    A = sp.csr_matrix((flow, (j, i)), shape=(n, n)) \
        - sp.diags(np.bincount(i, flow, minlength=n))
    A = sp.diags(1 / np.abs(A.diagonal())) @ A
    # The equations are linearly dependent: fix x_0 = 1, then normalise p.
    A = A.tocsc()
    x = np.ones(n)
    x[1:] = spla.spsolve(A[1:, 1:], -A[1:, 0].toarray().ravel())
    p = x * g
    p /= p.sum()
    v = mat.a * np.sum(p[:, None] * k * NEIGHBOURS[:, 0])
    return v / field * M2_TO_CM2, p


def low_field_mobility(lattice, T, mat=Material(), rtol=1e-8, return_currents=False):
    """Zero-field mobility from the equivalent random resistor network.

    Detailed balance makes g_i k_ij = g_j k_ji, so to first order in the field
    the hopping problem is a network of resistors with conductance
    G_ij = g_i k_ij (Miller and Abrahams, 1960). Solving Kirchhoff's laws gives
    the diffusion constant D, and mu = e D / kT. The matrix is symmetric, so
    conjugate gradients handles millions of bonds.
    """
    n = lattice.n_sites
    G = lattice.boltzmann(T)[:, None] * lattice.rates(T, 0.0, mat)
    i = np.repeat(np.arange(n), 6)
    j = lattice.neighbours.ravel()
    diag = G.sum(axis=1)
    L = sp.diags(diag) - sp.csr_matrix((G.ravel(), (i, j)), shape=(n, n))
    b = (G * NEIGHBOURS[:, 0]).sum(axis=1)
    s = 1 / np.sqrt(diag)                    # symmetric Jacobi scaling
    S = sp.diags(s)
    y, info = spla.cg(S @ L @ S, s * b, rtol=rtol, maxiter=50_000)
    if info != 0:
        raise RuntimeError("conjugate gradients did not converge")
    u = s * y
    drop = NEIGHBOURS[:, 0] + u[lattice.neighbours] - u[:, None]
    D = 0.5 * np.sum(G * drop**2) * mat.a**2
    mu = D / (KB * T) * M2_TO_CM2
    return (mu, G * drop) if return_currents else mu


def density_correction(lattice, T):
    """Factor that removes most of the finite-size error from a low-field mobility.

    mobility = conductivity / (e * density). The conductivity is controlled by
    a percolating path through the lattice and is accurate even in a small box.
    The density, proportional to <exp(-E/kT)>, is dominated by rare deep traps
    that a small box usually lacks, so mobility comes out too high. For a
    Gaussian the average is known exactly, exp[(sigma/kT)^2 / 2], so we multiply
    by (average in this box) / (exact average). Only valid at low field, where
    the occupations are still close to equilibrium.
    """
    kT = KB * T
    in_box = np.mean(np.exp(-lattice.energy / kT))
    return in_box / np.exp(0.5 * (lattice.sigma / kT)**2)


def macroscopic_mobility(sigma, T, mat=Material(), L=20, n_landscapes=10, seed=0):
    """Low-field mobility of a large sample: (mean, standard error), cm^2/(V s)."""
    mu = []
    for s in range(n_landscapes):
        lat = Lattice(L, sigma, seed=seed + s)
        mu.append(low_field_mobility(lat, T, mat) * density_correction(lat, T))
    return np.mean(mu), np.std(mu, ddof=1) / np.sqrt(n_landscapes)


def derrida_velocity_1d(k_right, k_left):
    """Derrida's (1983) exact velocity on a periodic 1D chain, in sites/s.

    k_right[n] is the rate n -> n+1 and k_left[n] is the rate n -> n-1.
    """
    N = len(k_right)
    ratio = k_left / k_right
    total = 0.0
    for n in range(N):
        products = np.cumprod(ratio[(n + 1 + np.arange(N - 1)) % N])
        total += (1 + products.sum()) / k_right[n]
    return N * (1 - np.prod(ratio)) / total
