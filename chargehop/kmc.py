"""Kinetic Monte Carlo (Gillespie / BKL algorithm) for independent carriers.

At every step a carrier on site i
  1. waits an exponentially distributed time with mean 1 / sum_j k_ij,
  2. hops to neighbour j with probability k_ij / sum_j k_ij.
No move is ever rejected, and the clock advances by real physical time.

Carriers do not interact, which is the low-density limit: relevant to
time-of-flight experiments and lightly loaded diodes, not to a transistor
channel. The loops are compiled and run in parallel with Numba. Each carrier
has its own seed, so results do not depend on the number of threads.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .model import KB, M2_TO_CM2, NEIGHBOURS, Material


@njit(cache=True)
def _hop(site, cumulative):
    """Draw (waiting time, direction) for a carrier sitting on `site`."""
    total = cumulative[site, 5]
    wait = -np.log(1.0 - np.random.random()) / total
    u = np.random.random() * total
    k = 0
    while k < 5 and u >= cumulative[site, k]:
        k += 1
    return wait, k


@njit(parallel=True, cache=True)
def _run_drift(start, cumulative, neighbours, energy, n_burn, n_hops, seed):
    n = start.size
    dx = np.zeros(n)
    time = np.zeros(n)
    energy_time = np.zeros(n)
    for w in prange(n):
        np.random.seed(seed + w)
        site = start[w]
        for _ in range(n_burn):
            _, k = _hop(site, cumulative)
            site = neighbours[site, k]
        x, t, et = 0, 0.0, 0.0
        for _ in range(n_hops):
            wait, k = _hop(site, cumulative)
            t += wait
            et += wait * energy[site]
            if k == 0:
                x += 1
            elif k == 1:
                x -= 1
            site = neighbours[site, k]
        dx[w], time[w], energy_time[w] = x, t, et
    return dx, time, energy_time


@njit(parallel=True, cache=True)
def _run_transient(start, cumulative, neighbours, energy, directions, times, seed):
    n, m = start.size, times.size
    pos = np.zeros((n, m, 3))
    en = np.zeros((n, m))
    for w in prange(n):
        np.random.seed(seed + w)
        site = start[w]
        r = np.zeros(3)
        t, i = 0.0, 0
        while i < m:
            wait, k = _hop(site, cumulative)
            t += wait
            while i < m and times[i] < t:   # carrier was still on `site`
                pos[w, i] = r
                en[w, i] = energy[site]
                i += 1
            for c in range(3):
                r[c] += directions[k, c]
            site = neighbours[site, k]
    return pos, en


@dataclass
class DriftResult:
    mobility: float         # cm^2/(V s)
    mobility_err: float     # standard error over carriers, one landscape
    mean_energy: float      # time-averaged site energy, eV


def drift_mobility(lattice, T, field, mat=Material(), n_carriers=500,
                   n_hops=20_000, n_burn=5_000, seed=1):
    """Steady-state drift mobility from kinetic Monte Carlo.

    v = (total displacement of all carriers) / (total elapsed time). Averaging
    each carrier's own velocity instead would over-count carriers that happened
    to avoid deep traps.

    Every carrier makes the same number of hops, so the right starting
    distribution is the one seen hop by hop, (occupation) x (total exit rate),
    not the Boltzmann occupation itself. Starting from plain Boltzmann biases
    the result by about 10 % at strong disorder, even after thousands of hops.
    """
    rng = np.random.default_rng(seed)
    cumulative = np.cumsum(lattice.rates(T, field, mat), axis=1)
    weight = lattice.boltzmann(T) * cumulative[:, -1]
    start = rng.choice(lattice.n_sites, size=n_carriers, p=weight / weight.sum())
    dx, time, et = _run_drift(start, cumulative, lattice.neighbours,
                              lattice.energy, n_burn, n_hops, seed * 1_000_003)
    v = dx.sum() / time.sum()
    # Standard error of a ratio of sums (delta method).
    v_err = np.sqrt(np.sum((dx - v * time)**2) * n_carriers / (n_carriers - 1)) / time.sum()
    scale = mat.a / field * M2_TO_CM2
    return DriftResult(v * scale, v_err * scale, et.sum() / time.sum())


def transient(lattice, T, times, field=0.0, mat=Material(), n_carriers=2000,
              start="random", seed=1):
    """Follow carriers in time.

    start="random":    carriers created on random sites, as by a light pulse
    start="boltzmann": carriers already in thermal equilibrium
    Returns displacements (carriers, times, 3) in units of a, and the site
    energies (carriers, times) in eV.
    """
    rng = np.random.default_rng(seed)
    p = lattice.boltzmann(T) if start == "boltzmann" else None
    sites = rng.choice(lattice.n_sites, size=n_carriers, p=p)
    cumulative = np.cumsum(lattice.rates(T, field, mat), axis=1)
    return _run_transient(sites, cumulative, lattice.neighbours, lattice.energy,
                          NEIGHBOURS.astype(float), np.asarray(times, float),
                          seed * 1_000_003)


def einstein_mobility(pos, times, T, mat=Material()):
    """mu = e D / kT, with D from the slope of <r^2> = 6 D t (late half)."""
    msd = (pos**2).sum(axis=2).mean(axis=0) * mat.a**2
    late = slice(len(times) // 2, None)
    D = np.polyfit(np.asarray(times)[late], msd[late], 1)[0] / 6
    return D / (KB * T) * M2_TO_CM2
