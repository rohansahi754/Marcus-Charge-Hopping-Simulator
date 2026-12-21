"""Physics of the model: Marcus rates on a cubic lattice with Gaussian disorder.

Units: energies in eV, lengths in m, times in s, fields in V/m.
Mobility is returned in cm^2/(V s), the unit used in the organic-electronics
literature. The carrier is a hole (charge +e), so it drifts along +x.
"""
from dataclasses import dataclass

import numpy as np

KB = 8.617333262e-5    # Boltzmann constant, eV/K
HBAR = 6.582119569e-16  # reduced Planck constant, eV s
M2_TO_CM2 = 1e4

# The six nearest neighbours of a simple cubic lattice, in units of a.
# Opposite directions are paired: 0/1 = +x/-x, 2/3 = +y/-y, 4/5 = +z/-z.
NEIGHBOURS = np.array([[1, 0, 0], [-1, 0, 0],
                       [0, 1, 0], [0, -1, 0],
                       [0, 0, 1], [0, 0, -1]], dtype=np.int64)


@dataclass(frozen=True)
class Material:
    """Generic amorphous small-molecule semiconductor (not a fit to one)."""
    J: float = 5e-3       # transfer integral between neighbours, eV
    lam: float = 0.20     # reorganisation energy, eV
    a: float = 1e-9       # distance between neighbouring molecules, m

    @property
    def activation_energy(self):
        """Marcus barrier for a hop between equal-energy sites, eV."""
        return self.lam / 4


def marcus_rate(dE, T, mat=Material()):
    """Marcus hopping rate (1/s) for a site-energy change dE = E_final - E_initial.

    k = (2 pi / hbar) J^2 (4 pi lam kT)^(-1/2) exp[-(lam + dE)^2 / (4 lam kT)]
    """
    kT = KB * T
    prefactor = 2 * np.pi / HBAR * mat.J**2 / np.sqrt(4 * np.pi * mat.lam * kT)
    return prefactor * np.exp(-(mat.lam + np.asarray(dE))**2 / (4 * mat.lam * kT))


def zero_disorder_mobility(T, mat=Material(), field=0.0):
    """Exact mobility of the perfectly ordered lattice, cm^2/(V s)."""
    kT = KB * T
    if field == 0:
        return mat.a**2 * marcus_rate(0.0, T, mat) / kT * M2_TO_CM2
    drop = field * mat.a
    v = mat.a * (marcus_rate(-drop, T, mat) - marcus_rate(drop, T, mat))
    return v / field * M2_TO_CM2


class Lattice:
    """One random energy landscape with periodic boundaries.

    Site energies are drawn from a Gaussian of standard deviation sigma (eV).
    They are stored as sigma * xi, where xi depends only on the seed, so the
    same landscape can be re-used at a different disorder strength.
    """

    def __init__(self, shape, sigma, seed=0):
        self.shape = (shape,) * 3 if np.isscalar(shape) else tuple(shape)
        self.sigma = sigma
        self.n_sites = int(np.prod(self.shape))
        xi = np.random.default_rng(seed).standard_normal(self.n_sites)
        self.energy = sigma * xi
        ijk = np.stack(np.unravel_index(np.arange(self.n_sites), self.shape))
        self.neighbours = np.stack(
            [np.ravel_multi_index(ijk + d[:, None], self.shape, mode="wrap")
             for d in NEIGHBOURS], axis=1)

    def rates(self, T, field=0.0, mat=Material()):
        """(n_sites, 6) table of rates out of every site to each neighbour."""
        dE = self.energy[self.neighbours] - self.energy[:, None]
        return marcus_rate(dE - field * mat.a * NEIGHBOURS[:, 0], T, mat)

    def boltzmann(self, T):
        """Equilibrium occupation probability of each site (low density)."""
        w = np.exp(-(self.energy - self.energy.min()) / (KB * T))
        return w / w.sum()
