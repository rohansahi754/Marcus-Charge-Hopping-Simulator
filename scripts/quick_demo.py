"""Shortest useful run: one landscape, Monte Carlo against the exact answer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chargehop import Lattice, drift_mobility, master_equation, zero_disorder_mobility

T = 300        # temperature, K
SIGMA = 0.08   # energetic disorder, eV
FIELD = 1e7    # electric field, V/m

lattice = Lattice(16, SIGMA, seed=0)
kmc = drift_mobility(lattice, T, FIELD)
exact, _ = master_equation(lattice, T, FIELD)

print(f"No disorder (theory)   {zero_disorder_mobility(T):.3e} cm^2/Vs")
print(f"Kinetic Monte Carlo    {kmc.mobility:.3e} +/- {kmc.mobility_err:.1e} cm^2/Vs")
print(f"Exact master equation  {exact:.3e} cm^2/Vs")
