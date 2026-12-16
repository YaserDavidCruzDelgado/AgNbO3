import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("constrained_energy.csv")

df = df[
    (df["status"] == "OK") &
    (df["deltaE_meV"].notna())
]

fig, ax = plt.subplots(figsize=(9, 6))

for direction, group in df.groupby("direction"):
    group = group.sort_values("eta_Nb_reduced")

    ax.plot(
        group["eta_Nb_reduced"],
        group["deltaE_meV"],
        marker="o",
        markersize=4,
        linewidth=1.2,
        label=direction
    )

ax.set_xlabel(r"Nb displacement $\eta$ (reduced coordinates)")
ax.set_ylabel(r"$E-E_{\mathrm{min}}$ (meV)")
ax.set_title("AgNbO3: Energy landscape with relaxed lattice")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

plt.savefig("energy_landscape_point_c.png", dpi=300)
plt.show()