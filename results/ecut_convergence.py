
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("ecut_convergence.csv")
df = df.sort_values("ecut_Ha")


# Highest cutoff as reference
E_ref = df.loc[df["ecut_Ha"].idxmax(), "energy_eV"]


# Plot style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "axes.linewidth": 0.9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

fig, axes = plt.subplots(2, 2, figsize=(10, 7))

# (a) Total energy vs cutoff
ax = axes[0, 0]
ax.plot(df["ecut_Ha"], df["energy_eV"],
        marker="o", linewidth=1.6, markersize=5)

ax.set_xlabel(r"Plane-wave cutoff, $E_{\mathrm{cut}}$ (Ha)")
ax.set_ylabel("Total energy (eV)")
ax.set_title("(a) Total energy convergence")

# (b) Energy difference vs basis size
ax = axes[0, 1]
ax.plot(df["npw"], df["energy_eV"],
        marker="^", linewidth=1.6, markersize=5)
ax.set_xlabel("Number of plane waves")
ax.set_ylabel("Total energy (eV)")
ax.set_title("(d) Energy convergence vs basis size")



# (c) Energy difference vs cutoff
ax = axes[1, 0]
ax.plot(df["ecut_Ha"], df["delta_E_meV"],
        marker="o", linewidth=1.6, markersize=5)

ax.set_yscale("symlog", linthresh=1)
ax.set_xlabel(r"Plane-wave cutoff, $E_{\mathrm{cut}}$ (Ha)")
ax.set_ylabel(r"$\Delta E$ (eV)")
ax.set_title("(c) Energy convergence relative to 40 Ha")
ax.legend()

# (d) Pressure vs cutoff
ax = axes[1, 1]
ax.plot(df["ecut_Ha"], df["pressure_Gpa"],
        marker="s", linewidth=1.6, markersize=5)

ax.set_xlabel(r"Plane-wave cutoff, $E_{\mathrm{cut}}$ (Ha)")
ax.set_ylabel("Pressure (GPa)")
ax.set_title("(b) Pressure convergence")



# Formatting
for ax in axes.flat:
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.tick_params(direction="in", top=True, right=True)

fig.tight_layout()

# Export
fig.savefig("ecut_convergence.pdf", bbox_inches="tight")
fig.savefig("ecut_convergence.svg", bbox_inches="tight")

plt.show()
