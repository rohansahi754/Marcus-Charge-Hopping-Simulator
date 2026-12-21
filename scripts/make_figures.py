"""Reproduce every figure in figures/ and every number in results/."""
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chargehop import (Lattice, Material, density_correction, drift_mobility,
                       low_field_mobility, macroscopic_mobility, marcus_rate,
                       master_equation, transient, zero_disorder_mobility)
from chargehop.model import KB

MAT = Material()
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
SHADES = ["#8fc0f5", "#5a9fec", "#257de0", "#1a5cab", "#103a6e"]   # low -> high
plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 11,
    "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8})
MU_LABEL = "Mobility (cm$^2$ V$^{-1}$ s$^{-1}$)"
summary = {}


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.png")
    plt.close(fig)


def write_csv(name, header, rows):
    with open(ROOT / "results" / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{v:.6g}" for v in row] for row in rows])


def kmc_low_field(sigma, T, n_landscapes=6, L=20, field=3e6):
    """Monte Carlo estimate of the large-sample, low-field mobility."""
    mu = []
    for s in range(n_landscapes):
        lat = Lattice(L, sigma, seed=s)
        r = drift_mobility(lat, T, field, MAT, n_carriers=1000, n_hops=40_000, seed=s + 1)
        mu.append(r.mobility * density_correction(lat, T))
    return np.mean(mu), np.std(mu, ddof=1) / np.sqrt(n_landscapes)


def fig_rate():
    gain = np.linspace(-0.2, 0.6, 400)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for T, c in zip((200, 300, 400), (SHADES[0], SHADES[2], SHADES[4])):
        ax.semilogy(gain, marcus_rate(-gain, T, MAT), color=c, label=f"{T} K")
    ax.axvline(MAT.lam, color=MUTED, lw=1, ls="--")
    ax.text(MAT.lam + 0.012, 3e5, "energy drop = λ", color=MUTED)
    ax.set(xlabel="Energy lost in the hop, −ΔE (eV)", ylabel="Hopping rate (s$^{-1}$)",
           ylim=(1e5, 1e13), title="Marcus rate: fastest at −ΔE = λ, then inverted")
    ax.legend(loc="lower left", bbox_to_anchor=(0.2, 0))
    save(fig, "1_marcus_rate")


def fig_paths():
    N, T = 60, 300
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, sigma in zip(axes, (0.02, 0.10)):
        lat = Lattice((N, N, 1), sigma, seed=7)
        _, current = low_field_mobility(lat, T, MAT, return_currents=True)
        x, y, _ = np.unravel_index(np.arange(lat.n_sites), lat.shape)
        seg, val = [], []
        for k, (dx, dy) in ((0, (1, 0)), (2, (0, 1))):
            seg.append(np.stack([np.stack([x, y], 1), np.stack([x + dx, y + dy], 1)], 1))
            val.append(np.abs(current[:, k]))
        seg, val = np.concatenate(seg), np.concatenate(val)
        rel = val / val.max()
        order = np.argsort(rel)
        ax.add_collection(LineCollection(seg[order], linewidths=0.2 + 3 * rel[order],
                                         colors=plt.cm.Blues(0.15 + 0.85 * rel[order])))
        power = np.sort(val**2)[::-1]
        share = power[:len(power) // 20].sum() / power.sum()
        summary[f"share_of_squared_current_in_top_5pct_bonds_sigma{int(sigma*1e3)}"] = share
        ax.set(xlim=(0, N), ylim=(0, N), aspect="equal", xticks=[], yticks=[],
               title=f"σ = {sigma*1e3:.0f} meV")
        ax.grid(False)
        ax.set_xlabel("field direction →")
    fig.suptitle("Where the current flows (2D slab, 300 K; line width ∝ bond current)",
                 x=0.13, ha="left", fontsize=11)
    save(fig, "2_current_paths")


def fig_relaxation():
    T, times = 300, np.logspace(-13, -6.5, 53)
    fig, ax = plt.subplots(figsize=(5.8, 4))
    rows = [times]
    for sigma, c in zip((0.04, 0.06, 0.08), (SHADES[0], SHADES[2], SHADES[4])):
        _, e = transient(Lattice(80, sigma, seed=1), T, times, n_carriers=2500)
        e, eq = e.mean(axis=0) * 1e3, -sigma**2 / (KB * T) * 1e3
        rows.append(e)
        ax.semilogx(times, e, color=c)
        ax.axhline(eq, color=c, lw=1, ls="--")
        ax.text(1.01, eq, f"σ = {sigma*1e3:.0f} meV", va="center", color=INK, fontsize=9,
                transform=ax.get_yaxis_transform())
        summary[f"relaxed_energy_meV_sigma{int(sigma*1e3)}"] = [e[-8:].mean(), eq]
    ax.set(xlabel="Time after the carrier is created (s)", ylabel="Mean carrier energy (meV)",
           title="Carriers sink into the tail of the density of states")
    ax.plot([], [], color=MUTED, label="Kinetic Monte Carlo")
    ax.plot([], [], color=MUTED, lw=1, ls="--", label="Theory, −σ²/kT")
    ax.legend()
    write_csv("relaxation", ["time_s", "E_meV_40", "E_meV_60", "E_meV_80"], np.transpose(rows))
    save(fig, "3_energy_relaxation")


def fig_disorder():
    T = 300
    fine = np.arange(0, 0.1201, 0.01)
    line = np.array([macroscopic_mobility(s, T, MAT, n_landscapes=10)[0] for s in fine])
    coarse = np.arange(0, 0.1201, 0.02)
    pts = np.array([kmc_low_field(s, T) for s in coarse])
    x2 = (fine / (KB * T))**2
    C = -np.sum(x2 * np.log(line / line[0])) / np.sum(x2**2)
    summary["C_factor_300K_fit_0_to_120meV"] = C
    fig, ax = plt.subplots(figsize=(5.8, 4))
    ax.semilogy(fine * 1e3, line, color=BLUE, label="Resistor network (exact)")
    ax.errorbar(coarse * 1e3, pts[:, 0], pts[:, 1], fmt="o", color=ORANGE, ms=6,
                mec="white", capsize=2, label="Kinetic Monte Carlo", zorder=3)
    ax.semilogy(fine * 1e3, line[0] * np.exp(-C * x2), color=INK, lw=1, ls=":",
                label=f"$\\exp[-{C:.2f}\\,(σ/kT)^2]$")
    ax.set(xlabel="Energetic disorder σ (meV)", ylabel=MU_LABEL,
           title="Mobility against disorder, 300 K")
    ax.legend()
    ref = np.interp(coarse, fine, line)
    write_csv("mobility_vs_disorder",
              ["sigma_meV", "mu_kmc", "mu_kmc_err", "mu_network"],
              np.column_stack([coarse * 1e3, pts, ref]))
    summary["mu_300K_cm2_per_Vs"] = {f"{s*1e3:.0f}meV": m for s, m in zip(coarse, ref)}
    save(fig, "4_mobility_vs_disorder")


def fig_temperature():
    sigmas = (0.0, 0.04, 0.06, 0.08, 0.10)
    temps = np.arange(200, 401, 20)
    kmc_t = np.array([240, 300, 400])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rows = []
    for sigma, c in zip(sigmas, SHADES):
        mu = np.array([macroscopic_mobility(sigma, T, MAT, n_landscapes=6)[0] for T in temps])
        pts = np.array([kmc_low_field(sigma, T, 4) for T in kmc_t])
        ratio = mu / zero_disorder_mobility(temps, MAT)
        axes[0].semilogy(1000 / temps, mu, color=c)
        axes[0].plot(1000 / kmc_t, pts[:, 0], "o", color=c, mec="white", ms=6)
        axes[1].semilogy((1000 / temps)**2, ratio, color=c)
        axes[1].plot((1000 / kmc_t)**2, pts[:, 0] / zero_disorder_mobility(kmc_t, MAT),
                     "o", color=c, mec="white", ms=6)
        name = f"{sigma*1e3:.0f} meV"
        axes[0].text(5.05, mu[0], name, va="center", fontsize=9)
        axes[1].text(25.4, ratio[0], name, va="center", fontsize=9)
        fit = np.polyfit(1 / (KB * temps), np.log(mu), 1)
        resid = np.log(mu) - np.polyval(fit, 1 / (KB * temps))
        r2 = 1 - resid.var() / np.log(mu).var()
        summary[f"arrhenius_sigma{int(round(sigma*1e3))}"] = {
            "apparent_Ea_meV": -fit[0] * 1e3, "R2": r2}
        rows += [[sigma * 1e3, T, m, r] for T, m, r in zip(temps, mu, ratio)]
    axes[0].set(xlabel="1000 / T (K$^{-1}$)", ylabel=MU_LABEL, xlim=(2.4, 5.6),
                title="Raw mobility: looks almost Arrhenius")
    axes[1].set(xlabel="(1000 / T)$^2$ (K$^{-2}$)", ylabel="Mobility / zero-disorder mobility",
                xlim=(5.5, 29), title="Disorder part alone: straight in 1/T²")
    axes[0].plot([], [], "o", color=MUTED, mec="white", label="Kinetic Monte Carlo")
    axes[0].plot([], [], color=MUTED, label="Resistor network (exact)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    write_csv("mobility_vs_temperature", ["sigma_meV", "T_K", "mu", "mu_over_mu0"], rows)
    save(fig, "5_mobility_vs_temperature")


def fig_field():
    T, fields = 300, np.logspace(6.75, 8.6, 14)
    fig, ax = plt.subplots(figsize=(5.8, 4))
    rows = []
    for sigma, c in zip((0.0, 0.04, 0.08), (SHADES[0], SHADES[2], SHADES[4])):
        mu = []
        for F in fields:
            r = [drift_mobility(Lattice(40, sigma, seed=s), T, F, MAT, n_carriers=1000,
                                n_hops=10_000, seed=s + 1).mobility for s in range(4)]
            mu.append(np.mean(r))
            rows.append([sigma * 1e3, F, mu[-1], np.std(r, ddof=1) / 2])
        ax.loglog(fields, mu, "o-", color=c, mec="white", ms=6)
        ax.text(fields[0], mu[0] * 1.25, f"σ = {sigma*1e3:.0f} meV", fontsize=9)
    ax.axvline(MAT.lam / MAT.a, color=MUTED, lw=1, ls="--")
    ax.text(MAT.lam / MAT.a * 0.93, 1.3e-4, "eFa = λ", color=MUTED, ha="right")
    ax.set(xlabel="Electric field (V m$^{-1}$)", ylabel=MU_LABEL, ylim=(1e-4, 0.15),
           title="Field dependence, 300 K (Monte Carlo)")
    write_csv("mobility_vs_field", ["sigma_meV", "F_V_per_m", "mu", "mu_err"], rows)
    save(fig, "6_mobility_vs_field")


def fig_validation():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rows = []
    for i, sigma in enumerate((0, 0.02, 0.04, 0.06, 0.08, 0.10)):
        for F in (1e7, 3e7, 1e8):
            for T in (250, 300, 400):
                lat = Lattice(14, sigma, seed=i)
                r = drift_mobility(lat, T, F, MAT, n_carriers=1000, n_hops=20_000)
                rows.append([sigma * 1e3, F, T, r.mobility, r.mobility_err,
                             master_equation(lat, T, F, MAT)[0]])
    d = np.array(rows)
    dev, z = d[:, 3] / d[:, 5] - 1, (d[:, 3] - d[:, 5]) / d[:, 4]
    summary["kmc_vs_master_equation"] = {
        "cases": len(d), "median_abs_deviation": np.median(abs(dev)),
        "max_abs_deviation": abs(dev).max(), "rms_z_score": np.sqrt(np.mean(z**2))}
    axes[0].loglog(d[:, 5], d[:, 3], "o", color=BLUE, mec="white", mew=0.5, ms=5)
    lim = [d[:, 5].min() / 2, d[:, 5].max() * 2]
    axes[0].plot(lim, lim, color=INK, lw=1)
    axes[0].set(xlabel="Exact master equation (cm$^2$ V$^{-1}$ s$^{-1}$)",
                ylabel="Kinetic Monte Carlo", title=f"{len(d)} cases on identical landscapes")
    write_csv("validation", ["sigma_meV", "F_V_per_m", "T_K", "mu_kmc", "mu_kmc_err", "mu_exact"], rows)

    size_rows, sigma, T = [], 0.12, 300
    for L, n in ((8, 60), (12, 40), (20, 20), (30, 10), (50, 5)):
        raw, corr = [], []
        for s in range(n):
            lat = Lattice(L, sigma, seed=1000 + s)
            raw.append(low_field_mobility(lat, T, MAT))
            corr.append(raw[-1] * density_correction(lat, T))
        size_rows.append([L] + [f(v) for v in (raw, corr) for f in
                                (np.mean, lambda q: np.std(q, ddof=1) / np.sqrt(n))])
    s = np.array(size_rows)
    for col, c, label in ((1, ORANGE, "Raw"), (3, BLUE, "With exact density of states")):
        axes[1].errorbar(s[:, 0], s[:, col], s[:, col + 1], fmt="o-", color=c, ms=6,
                         mec="white", capsize=2, label=label)
    axes[1].set(yscale="log", xlabel="Box length L (sites)", ylabel=MU_LABEL,
                title="Finite-size error at σ = 120 meV, 300 K")
    axes[1].legend()
    summary["finite_size_sigma120"] = {f"L{int(r[0])}": {"raw": r[1], "corrected": r[3]} for r in s}
    write_csv("finite_size", ["L", "mu_raw", "err", "mu_corrected", "err"], size_rows)
    fig.tight_layout()
    save(fig, "7_validation")


def fig_c_factor():
    T, lams = 300, np.array([0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8])
    fig, ax = plt.subplots(figsize=(5.8, 4))
    rows = []
    for sigma, c in zip((0.05, 0.08, 0.12), (SHADES[0], SHADES[2], SHADES[4])):
        C, err = [], []
        for lam in lams:
            m = Material(lam=lam)
            mu, e = macroscopic_mobility(sigma, T, m, L=30, n_landscapes=6)
            x2 = (sigma / (KB * T))**2
            C.append(-np.log(mu / zero_disorder_mobility(T, m)) / x2)
            err.append(e / mu / x2)
            rows.append([sigma * 1e3, lam, C[-1], err[-1]])
        ax.errorbar(lams, C, err, fmt="o-", color=c, mec="white", ms=6, label=f"σ = {sigma*1e3:.0f} meV")
    ax.axhline(4 / 9, color=MUTED, lw=1, ls="--")
    ax.text(0.8, 4 / 9 + 0.003, "4/9 (Bässler)", color=MUTED, ha="right")
    ax.set(xlabel="Reorganisation energy λ (eV)", ylabel="C in μ ∝ exp[−λ/4kT − C(σ/kT)²]",
           title="The disorder factor C is not universal")
    ax.legend()
    write_csv("c_factor", ["sigma_meV", "lambda_eV", "C", "C_err"], rows)
    summary["C_range"] = [min(r[2] for r in rows), max(r[2] for r in rows)]
    save(fig, "8_c_factor")


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for f in (fig_rate, fig_paths, fig_relaxation, fig_disorder, fig_temperature,
              fig_field, fig_validation, fig_c_factor):
        t = time.time()
        f()
        print(f"{f.__name__:16s} {time.time() - t:6.1f} s", flush=True)
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
