#!/usr/bin/env python3
"""
Post-processing and Landau polynomial fit for the polar-mode energy landscape
of cubic AgNbO3 (Sections 2.3(a)-(d) and 3).
Exports vector figures in both PDF and SVG formats.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HA_TO_MEV = 27.211386245988 * 1000.0
DIRS = ["[100]", "[110]", "[111]"]
COLORS = {"[100]": "#1f77b4", "[110]": "#ff7f0e", "[111]": "#2ca02c"}

# 1. Load datasets
df_ab = pd.read_csv("energy_landscape.csv")
df_c = pd.read_csv("constrained_energy.csv")
df_d_sum = pd.read_csv("relaxation_summary.csv")
df_d_pos = pd.read_csv("relaxed_atomic_coordinates.csv")

# Signed Euclidean amplitude of the reduced Nb displacement vector
for df in (df_ab, df_c):
    df["eta_norm"] = np.sign(df["eta_Nb_reduced"]) * np.sqrt(
        df["Nb_dx_reduced"]**2 + df["Nb_dy_reduced"]**2 + df["Nb_dz_reduced"]**2
    )

# 2. Fourth-order Landau polynomial fit in the low-energy regime (|eta_norm| <= 0.025)
sub_fit = df_ab[df_ab["eta_norm"].abs() <= 0.025].copy()
ref_ha = sub_fit["energy_Ha"].min()
y_fit = (sub_fit["energy_Ha"].values - ref_ha) * HA_TO_MEV

X = np.zeros((len(sub_fit), 1 + 2 * len(DIRS)))
X[:, 0] = 1.0
u = sub_fit["eta_norm"].values / 0.02
for i, d in enumerate(DIRS):
    m = sub_fit["direction"].values == d
    X[m, 1 + 2*i] = u[m]**2
    X[m, 1 + 2*i + 1] = u[m]**4

coeffs, _, _, _ = np.linalg.lstsq(X, y_fit, rcond=None)
E0_ha = ref_ha + coeffs[0] / HA_TO_MEV
rmse = np.sqrt(np.mean((y_fit - X @ coeffs)**2))

print(f"Landau Fit (|eta_norm| <= 0.025): E0 = {E0_ha:.8f} Ha | RMSE = {rmse:.3f} meV")
for i, d in enumerate(DIRS):
    a2, a4 = coeffs[1 + 2*i], coeffs[1 + 2*i + 1]
    u_min = np.sqrt(-a2 / (2 * a4))
    eta_min = u_min * 0.02
    depth_meV = a2 * u_min**2 + a4 * u_min**4
    alpha2 = a2 / (0.02**2)
    alpha4 = a4 / (0.02**4)
    print(
        f"  {d}: alpha2 = {alpha2:+.4e} meV, alpha4 = {alpha4:+.4e} meV | "
        f"|eta_min| = {eta_min:.5f} | E_min - E0 = {depth_meV:.2f} meV"
    )

# 3. Figure 1: Fixed-cell double wells (2a-b & 3)
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

for i, d in enumerate(DIRS):
    sub = df_ab[(df_ab["direction"] == d) & (df_ab["eta_norm"].abs() <= 0.025)].sort_values("eta_norm")
    y_rel = (sub["energy_Ha"].values - E0_ha) * HA_TO_MEV
    ax1.scatter(sub["eta_norm"], y_rel, color=COLORS[d], s=32, zorder=3, label=f"{d} DFT data")

    grid = np.linspace(-0.022, 0.022, 400)
    ug = grid / 0.02
    a2, a4 = coeffs[1 + 2*i], coeffs[1 + 2*i + 1]
    yg = a2 * ug**2 + a4 * ug**4
    ax1.plot(grid, yg, color=COLORS[d], lw=1.8, label=f"{d} Landau fit")

ax1.axhline(0, color="k", ls="--", lw=0.8, alpha=0.6)
ax1.set_ylim(-28, 60)
ax1.set_title("(a) Double-well potential (Landau regime)")
ax1.set_xlabel(r"Signed polar mode amplitude $\eta_{\mathrm{Nb}}$ (reduced coordinates)")
ax1.set_ylabel(r"$E - E_0$ (meV)")
ax1.grid(True, alpha=0.25)
ax1.legend(fontsize=8, ncol=2)

for d in DIRS:
    sub = df_ab[df_ab["direction"] == d].sort_values("eta_norm")
    y_rel = (sub["energy_Ha"].values - E0_ha) * HA_TO_MEV
    ax2.plot(sub["eta_norm"], y_rel, "o-", color=COLORS[d], ms=4, lw=1.3, label=d)

ax2.set_title("(b) Full condensation scan (fixed cubic cell)")
ax2.set_xlabel(r"Signed polar mode amplitude $\eta_{\mathrm{Nb}}$ (reduced coordinates)")
ax2.set_ylabel(r"$E - E_0$ (meV)")
ax2.grid(True, alpha=0.25)
ax2.legend(fontsize=9)

fig1.tight_layout()
fig1.savefig("AgNbO3_fixed_cell_wells.pdf")
fig1.savefig("AgNbO3_fixed_cell_wells.svg")
plt.close(fig1)

# 4. Figure 2: Cell relaxation at fixed amplitude (2c) vs Full relaxation (2d)
fig2, ax3 = plt.subplots(figsize=(6.4, 4.6))
df_c_ok = df_c[df_c["status"].str.upper() == "OK"].copy()

for d in DIRS:
    sub = df_c_ok[df_c_ok["direction"] == d].sort_values("eta_norm")
    y_rel = (sub["energy_Ha"].values - E0_ha) * HA_TO_MEV
    ax3.plot(sub["eta_norm"], y_rel, "o-", color=COLORS[d], ms=4.5, lw=1.3, alpha=0.88, label=f"{d} cell-relaxed (2.3c)")

    e_ds2 = df_d_sum[(df_d_sum["direction"] == d) & (df_d_sum["dataset"] == "DS2")]["energy_Ha"].values[0]
    ax3.axhline((e_ds2 - E0_ha) * HA_TO_MEV, color=COLORS[d], ls=":", lw=1.5, label=f"{d} full relax DS2 (2.3d)")

ax3.axhline(0, color="k", ls="--", lw=0.8, alpha=0.6)
ax3.set_title("Effect of lattice relaxation: 2.3(c) vs. 2.3(d)")
ax3.set_xlabel(r"Signed initial polar amplitude $\eta_{\mathrm{Nb}}$ (reduced coordinates)")
ax3.set_ylabel(r"$E - E_0$ (meV)")
ax3.grid(True, alpha=0.25)
ax3.legend(fontsize=8, ncol=2, loc="center right")

fig2.tight_layout()
fig2.savefig("AgNbO3_relaxed_cell_comparison.pdf")
fig2.savefig("AgNbO3_relaxed_cell_comparison.svg")
plt.close(fig2)