# Marcus Charge-Hopping Simulator

A kinetic Monte Carlo model of how charge moves through a disordered organic semiconductor, the kind of material used in OLED displays. It shows how mobility depends on energetic disorder, temperature and electric field, and checks every Monte Carlo result against an exact solution of the same model.

![Where the current flows](figures/2_current_paths.png)

With little disorder the current spreads over the whole material. With strong disorder it squeezes into a few winding paths, which is a percolation problem.

## Main results

- **Disorder:** at 300 K, raising the disorder σ from 0 to 100 meV cuts the mobility about 740-fold, from 5.2 × 10⁻² to 7.1 × 10⁻⁵ cm² V⁻¹ s⁻¹. It follows exp[−C(σ/kT)²] with C = 0.44.
- **Validation:** Monte Carlo and the exact master equation agree on 54 combinations of disorder, field and temperature. The median difference is 0.2 % and the largest is 2.7 %, consistent with the statistical error bars.
- **Temperature:** the raw data look almost Arrhenius (R² = 0.988 at σ = 80 meV). The straight-line fit gives an activation energy of 252 meV, five times the actual Marcus barrier of 50 meV. Most of it comes from disorder.
- **Finite size:** at σ = 120 meV an 8³ box overestimates mobility 18-fold and a 50³ box still about 2-fold. Using the exact density of states removes this error, and all box sizes then agree within about 3 %.
- **C is not universal:** it falls from 0.55 to 0.39 as the reorganisation energy rises from 0.05 to 0.8 eV.

## The physics

In an ordered crystal such as silicon, electrons spread over many atoms. In an amorphous organic film each charge sits on one molecule and moves by hopping to a neighbour. The rate depends on three energies.

**Transfer integral J** is how strongly neighbouring molecules couple.

**Reorganisation energy λ** is the cost of distorting a molecule when a charge arrives. The charge must overcome a barrier, equal to λ/4 between two identical molecules.

**Disorder σ** is the spread in site energies, because every molecule has slightly different surroundings. The energies are drawn from a Gaussian.

Marcus theory combines them into a rate for a hop that changes the energy by ΔE:

$$k = \frac{2\pi}{\hbar}\,\frac{J^2}{\sqrt{4\pi\lambda kT}}\,\exp\left[-\frac{(\lambda+\Delta E)^2}{4\lambda kT}\right]$$

![Marcus rate](figures/1_marcus_rate.png)

The rate peaks when the energy released equals λ. Releasing more makes the hop slower, which is the Marcus inverted region.

Default values are J = 5 meV, λ = 0.2 eV and 1 nm spacing. They represent a generic amorphous small-molecule film, not a fit to one compound.

## Method

**Kinetic Monte Carlo** (`chargehop/kmc.py`). A carrier waits for an exponentially distributed time set by its total hopping rate, then picks a neighbour with probability proportional to each rate. No move is rejected and the clock runs in real seconds. The loops are compiled and parallelised with Numba.

**Master equation** (`chargehop/exact.py`). The steady-state occupation of every site is solved directly as a sparse linear system, with no random numbers.

**Resistor network** (`chargehop/exact.py`). At low field the problem is equivalent to a network of resistors, so Kirchhoff's laws give the mobility. This handles larger boxes.

**Finite-size correction.** Mobility is conductivity divided by carrier density. The conductivity depends on a percolating path and is accurate in a small box. The density depends on rare deep traps that a small box usually lacks. For a Gaussian the density average is known exactly, so the code uses that value.

## Results

### Disorder

![Mobility against disorder](figures/4_mobility_vs_disorder.png)

### Temperature

![Mobility against temperature](figures/5_mobility_vs_temperature.png)

Dividing by the zero-disorder mobility leaves only the effect of disorder, which is straight against 1/T².

### Energy relaxation

![Energy relaxation](figures/3_energy_relaxation.png)

Carriers created on random sites sink towards the predicted equilibrium energy −σ²/kT. At σ = 80 meV they are still sinking after 0.3 µs. While that happens the mobility is not constant, which is called dispersive transport.

### Electric field

![Mobility against field](figures/6_mobility_vs_field.png)

A field helps carriers climb out of traps, so mobility rises in disordered samples. Once the energy gained per hop passes λ, forward hops enter the inverted region and mobility falls. These are Monte Carlo results without the finite-size correction, which only applies at low field.

### Validation

![Validation](figures/7_validation.png)

The tests also check the ordered lattice against its analytic mobility, a 1D chain against Derrida's exact formula, detailed balance, and the Einstein relation between diffusion and mobility.

This comparison caught a real error. Carriers were first started from the Boltzmann distribution, but the simulation runs for a fixed number of hops, so the start should be weighted by each site's exit rate too. The mistake raised the mobility by about 10 % at strong disorder. A regression test now covers it.

### Is the disorder factor universal?

![C factor](figures/8_c_factor.png)

Whether C depends on the reorganisation energy has been debated (Seki and Wojcik 2016; Saxena et al. 2021). In this model it does, in line with Saxena et al.

## Running it

```
pip install -r requirements.txt
python scripts/quick_demo.py
python scripts/make_figures.py
python -m pytest
```

The first run takes longer while Numba compiles. `make_figures.py` took 5 minutes on two CPU cores.

## Limitations

- Carriers do not interact, so this is the low-density limit. It does not describe a transistor channel, where many carriers fill the traps.
- Molecules sit on a cubic lattice, hop only to nearest neighbours and all share the same J.
- Site energies are uncorrelated. Real films often have correlated energies, which strengthen the field dependence at low field.
- Marcus theory needs weak coupling and temperatures high enough to treat molecular vibrations classically.
- The parameters are typical values. Nothing here has been fitted to measured data.

## References

- H. Bässler, *Phys. Status Solidi B* 175, 15 (1993): Gaussian disorder model
- A. Miller and E. Abrahams, *Phys. Rev.* 120, 745 (1960): resistor network
- B. Derrida, *J. Stat. Phys.* 31, 433 (1983): exact 1D velocity
- A. Lukyanov and D. Andrienko, *Phys. Rev. B* 82, 193202 (2010): finite-size effects
- I. I. Fishchuk et al., *Phys. Rev. B* 88, 125202 (2013): Marcus hopping with disorder
- K. Seki and M. Wojcik, *J. Chem. Phys.* 145, 034106 (2016)
- R. Saxena et al., *Phys. Rev. B* 103, 165202 (2021)
