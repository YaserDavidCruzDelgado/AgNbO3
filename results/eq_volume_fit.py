
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("cellparam_data.csv")
df = df.sort_values("volume_bohr3").reset_index(drop=True)

V = df["volume_bohr3"].to_numpy()
E = df["etotal_Ha"].to_numpy()
P = df["pressure_GPa"].to_numpy()

# ============================================================
# 1. Energy vs volume: local parabolic fit
# ============================================================

# Find energy minimum
imin = np.argmin(E)

# Select 5 points around the minimum
start = max(0, imin - 2)
end = min(len(V), imin + 3)

V_fit = V[start:end]
E_fit = E[start:end]

# Fit a second-degree polynomial
coeff = np.polyfit(V_fit, E_fit, 2)
energy_curve = np.poly1d(coeff)

# Equilibrium volume from the parabola minimum
V0_energy = -coeff[1] / (2 * coeff[0])
a0_energy = V0_energy**(1/3)

# ============================================================
# 2. Pressure vs volume: linear interpolation
# ============================================================

# Find consecutive pressure values with opposite signs
crossings = np.where(P[:-1] * P[1:] < 0)[0]

if len(crossings) > 0:
    # Use crossing closest to the energy minimum
    i = crossings[np.argmin(np.abs(V[crossings] - V[imin]))]

    V1, V2 = V[i], V[i+1]
    P1, P2 = P[i], P[i+1]

    V0_pressure = V1 - P1 * (V2 - V1) / (P2 - P1)
    a0_pressure = V0_pressure**(1/3)

else:
    V0_pressure = np.nan
    a0_pressure = np.nan
    print("No pressure sign change found.")

# ============================================================
# 3. Print results
# ============================================================

print("\n========== EQUILIBRIUM RESULTS ==========")

print("\nEnergy parabolic fit:")
print(f"V0 = {V0_energy:.5f} Bohr^3")
print(f"a0 = {a0_energy:.5f} Bohr")
print(f"a0 = {a0_energy * 0.5291772109:.5f} Angstrom")

print("\nPressure interpolation:")
if not np.isnan(V0_pressure):
    print(f"V0 = {V0_pressure:.5f} Bohr^3")
    print(f"a0 = {a0_pressure:.5f} Bohr")
    print(f"a0 = {a0_pressure * 0.5291772109:.5f} Angstrom")

# ============================================================
# 4. Plot energy and pressure fits
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.linewidth": 0.9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

fig, axes = plt.subplots(2, 1, figsize=(8, 8))

# Energy plot
axes[0].plot(V, E, "o", color="steelblue",
             markersize=6, label="ABINIT data")

V_smooth = np.linspace(V_fit.min(), V_fit.max(), 200)

axes[0].plot(V_smooth, energy_curve(V_smooth),
             color="darkorange", linewidth=1.8,
             label="Local parabolic fit")

axes[0].axvline(V0_energy, color="black",
                linestyle="--", linewidth=1,
                label=fr"$V_0={V0_energy:.2f}$ Bohr$^3$")

axes[0].set_xlabel(r"Volume (Bohr$^3$)")
axes[0].set_ylabel("Total energy (Ha)")
axes[0].set_title("(a) Energy vs Volume", loc="left")
axes[0].legend(loc='upper right')

# Pressure plot
axes[1].plot(V, P, "o-", color="indianred",
             markersize=5, linewidth=1.5,
             label="ABINIT data")

axes[1].axhline(0, color="black", linestyle="--",
                linewidth=0.8)

if not np.isnan(V0_pressure):
    axes[1].axvline(V0_pressure, color="darkorange",
                    linestyle="--", linewidth=1,
                    label=fr"$V_0={V0_pressure:.2f}$ Bohr$^3$")

axes[1].set_xlabel(r"Volume (Bohr$^3$)")
axes[1].set_ylabel("Pressure (GPa)")
axes[1].set_title("(b) Pressure vs Volume", loc="left")
axes[1].legend(frameon=False)

for ax in axes:
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.tick_params(direction="in", top=True, right=True)

fig.tight_layout()

fig.savefig("equilibrium_volume_fit.pdf", bbox_inches="tight")
fig.savefig("equilibrium_volume_fit.svg", bbox_inches="tight")

plt.show()
