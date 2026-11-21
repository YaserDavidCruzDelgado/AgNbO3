
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("cellparam_data.csv")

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

fig, axes = plt.subplots(2, 1, figsize=(8, 10))

# (a) Total energy vs cell parameter
ax = axes[0]
ax.plot(df["acell_bohr"], df["etotal_Ha"],
        color="steelblue", marker="o",
        markeredgecolor="white", markeredgewidth=0.8,
        linewidth=1.7, markersize=6)

ax.set_xlabel(r"cell parameter (Bohr)")
ax.set_ylabel("Total energy (Ha)")
ax.set_title("(a) Total Energy vs Unit Cell Parameter", loc="left")
ax.margins(x=0.04)

# (b) Pressure vs volume
ax = axes[1]
ax.plot(df["acell_bohr"], df["pressure_GPa"],
        color="indianred", marker="o",
        markeredgecolor="white", markeredgewidth=0.8,
        linewidth=1.7, markersize=6)

ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.7)

ax.set_xlabel(r"Cell Parameter (Bohr)")
ax.set_ylabel("Pressure (GPa)")
ax.set_title("(b) Pressure vs Unit Cell Parameter", loc="left")
ax.margins(x=0.04)

# Formatting
for ax in axes:
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.tick_params(direction="in", top=True, right=True)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

fig.tight_layout(h_pad=2.0)

# Export
fig.savefig("cell_parameter.pdf", bbox_inches="tight")
fig.savefig("cell_parameter.svg", bbox_inches="tight")

plt.show()
