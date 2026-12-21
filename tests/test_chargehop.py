"""Each test compares the code with something known independently of it."""
import numpy as np
import pytest

from chargehop import (Lattice, Material, drift_mobility, low_field_mobility,
                       macroscopic_mobility, marcus_rate, master_equation, transient,
                       zero_disorder_mobility)
from chargehop.exact import derrida_velocity_1d
from chargehop.kmc import einstein_mobility
from chargehop.model import KB

T = 300.0
KT = KB * T


# --- rates -----------------------------------------------------------------
def test_marcus_rate_by_hand():
    # J = 5 meV, lam = 0.2 eV, 300 K, equal-energy sites, worked out by hand
    assert marcus_rate(0.0, T) == pytest.approx(1.354e11, rel=2e-3)


def test_marcus_detailed_balance():
    dE = np.linspace(-0.3, 0.3, 13)
    assert np.allclose(marcus_rate(dE, T) / marcus_rate(-dE, T), np.exp(-dE / KT))


def test_marcus_maximum_and_inverted_region():
    dE = np.linspace(-0.6, 0.2, 8001)
    k = marcus_rate(dE, T)
    assert dE[np.argmax(k)] == pytest.approx(-Material().lam, abs=1e-3)
    assert marcus_rate(-0.5, T) < marcus_rate(-0.2, T)


# --- lattice ---------------------------------------------------------------
def test_neighbour_table_is_reciprocal():
    lat = Lattice((4, 5, 6), 0.05)
    here = np.arange(lat.n_sites)
    for k in range(6):
        assert np.array_equal(lat.neighbours[lat.neighbours[:, k], k ^ 1], here)


def test_disorder_has_requested_width():
    assert Lattice(40, 0.08).energy.std() == pytest.approx(0.08, rel=0.02)


# --- exact solvers ---------------------------------------------------------
@pytest.mark.parametrize("field", [1e7, 1e8])
def test_master_equation_ordered_lattice(field):
    mu, _ = master_equation(Lattice(6, 0.0), T, field)
    assert mu == pytest.approx(zero_disorder_mobility(T, field=field), rel=1e-9)


def test_resistor_network_ordered_lattice():
    assert low_field_mobility(Lattice(6, 0.0), T) == pytest.approx(
        zero_disorder_mobility(T), rel=1e-9)


def test_master_equation_matches_derrida_in_1d():
    lat, F, mat = Lattice((60, 1, 1), 0.07, seed=3), 3e7, Material()
    k = lat.rates(T, F, mat)
    exact = derrida_velocity_1d(k[:, 0], k[:, 1]) * mat.a / F * 1e4
    assert master_equation(lat, T, F, mat)[0] == pytest.approx(exact, rel=1e-8)


def test_resistor_network_is_low_field_limit():
    lat = Lattice(10, 0.08, seed=2)
    assert low_field_mobility(lat, T) == pytest.approx(
        master_equation(lat, T, 1e4)[0], rel=2e-3)


def test_density_correction_removes_size_dependence():
    small, small_err = macroscopic_mobility(0.10, T, L=12, n_landscapes=30)
    large, large_err = macroscopic_mobility(0.10, T, L=30, n_landscapes=5)
    assert abs(small - large) < 4 * np.hypot(small_err, large_err)
    assert small == pytest.approx(large, rel=0.1)


# --- kinetic Monte Carlo ---------------------------------------------------
@pytest.mark.parametrize("sigma", [0.0, 0.05, 0.09])
def test_kmc_matches_master_equation(sigma):
    lat, F = Lattice(12, sigma, seed=5), 3e7
    r = drift_mobility(lat, T, F, n_carriers=400, n_hops=50_000)
    exact, p = master_equation(lat, T, F)
    assert abs(r.mobility - exact) < 4 * r.mobility_err
    assert r.mobility_err < 0.05 * exact
    assert r.mean_energy == pytest.approx(p @ lat.energy, abs=0.002)


def test_kmc_is_unbiased_at_strong_disorder():
    """Regression test: starting carriers from plain Boltzmann gave +10 % here."""
    lat, F = Lattice(14, 0.10, seed=5), 1e7
    runs = [drift_mobility(lat, 250, F, n_carriers=1000, n_hops=20_000, seed=s).mobility
            for s in range(1, 11)]
    assert np.mean(runs) == pytest.approx(master_equation(lat, 250, F)[0], rel=0.03)


def test_einstein_relation():
    lat = Lattice(16, 0.05, seed=4)
    times = np.linspace(0, 4e-9, 21)
    pos, _ = transient(lat, T, times, n_carriers=20_000, start="boltzmann")
    assert einstein_mobility(pos, times, T) == pytest.approx(
        low_field_mobility(lat, T), rel=0.05)


def test_carriers_relax_to_equilibrium_energy():
    sigma = 0.06
    _, e = transient(Lattice(40, sigma), T, [1e-7], n_carriers=20_000)
    assert e.mean() == pytest.approx(-sigma**2 / KT, rel=0.03)


def test_kmc_is_reproducible():
    lat = Lattice(10, 0.05)
    a, b = (drift_mobility(lat, T, 1e7, n_carriers=20, n_hops=500, seed=9) for _ in range(2))
    assert a == b
