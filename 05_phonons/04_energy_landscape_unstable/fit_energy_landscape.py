#!/usr/bin/env python3
"""
Landau energy-well fitting for cubic AgNbO3.

Fits independent even polynomials for [100], [110] and [111].
Uses linear least squares instead of scipy.optimize.curve_fit.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

CSV_FILE = "energy_landscape.csv"
ETA_COLUMN = "eta_Nb_reduced"
DIRECTION_COLUMN = "direction"
ENERGY_COLUMN = "energy_Ha"
ETA_SCALE = 0.05
POLYNOMIAL_ORDER = 4       # Start with quartic; use 6 to test sextic.

HA_TO_MEV = 27211.386245988

# Set this to the cubic reference energy if there is
# no eta = 0 configuration in the CSV.
#
# Example:
# CUBIC_REFERENCE_HA = -266.123456789
#
CUBIC_REFERENCE_HA = None

ZERO_TOL = 1e-7


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

df = pd.read_csv(CSV_FILE)

print("CSV columns:", df.columns.tolist())

required = [
    ETA_COLUMN,
    ENERGY_COLUMN,
    DIRECTION_COLUMN
]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

# Convert numeric columns.
df[ETA_COLUMN] = pd.to_numeric(
    df[ETA_COLUMN], errors="coerce"
)

df[ENERGY_COLUMN] = pd.to_numeric(
    df[ENERGY_COLUMN], errors="coerce"
)

# Remove configurations without a valid energy or eta.
initial_count = len(df)

df = df.dropna(
    subset=[ETA_COLUMN, ENERGY_COLUMN]
).copy()

print(f"Valid configurations: {len(df)}/{initial_count}")

# Identify polarization directions.
source = df[DIRECTION_COLUMN].astype(str)

df["direction_fit"] = source.str.extract(
    r"(100|110|111)", expand=False
)

df = df.dropna(subset=["direction_fit"]).copy()

# ---------------------------------------------------------
# Determine cubic reference energy
# ---------------------------------------------------------

if CUBIC_REFERENCE_HA is not None:

    E_reference = float(CUBIC_REFERENCE_HA)

else:

    zero_rows = df[
        np.abs(df[ETA_COLUMN]) < ZERO_TOL
    ]

    if zero_rows.empty:

        raise ValueError(
            "No undistorted cubic configuration (eta=0) "
            "was found in the CSV.\n"
            "Set CUBIC_REFERENCE_HA to the energy of "
            "the cubic reference SCF calculation."
        )

    E_reference = zero_rows[ENERGY_COLUMN].median()

print("\n========== ENERGY REFERENCE ==========")
print(f"Cubic reference energy = {E_reference:.12f} Ha")

# ---------------------------------------------------------
# Calculate relative energies
# ---------------------------------------------------------

df["E0_Ha"] = E_reference

df["deltaE_meV"] = (
    df[ENERGY_COLUMN] - E_reference
) * HA_TO_MEV

df["energy_relative"] = df["deltaE_meV"]

print("\nRelative energy range:")
print(
    f"{df['deltaE_meV'].min():.6f} to "
    f"{df['deltaE_meV'].max():.6f} meV"
)

# Save a new CSV with the missing columns filled.
df.to_csv(
    "energy_landscape_processed.csv",
    index=False
)

print("\nSaved: energy_landscape_processed.csv")
# ---------------------------------------------------------
# Least-squares polynomial fitting
# ---------------------------------------------------------

def fit_landau(eta, energy, order=4):

    x = np.asarray(eta, dtype=float) / ETA_SCALE
    y = np.asarray(energy, dtype=float)

    powers = [0, 2, 4]

    if order == 6:
        powers.append(6)

    # Matrix of the linear least-squares problem.
    A = np.column_stack([x**p for p in powers])

    coefficients, residuals, rank, singular_values = (
        np.linalg.lstsq(A, y, rcond=None)
    )

    fitted = A @ coefficients

    rmse = np.sqrt(np.mean((y - fitted)**2))

    ss_res = np.sum((y - fitted)**2)
    ss_tot = np.sum((y - np.mean(y))**2)

    r_squared = (
        1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    )

    # Fill coefficients.
    c0, c2, c4 = coefficients[:3]
    c6 = coefficients[3] if order == 6 else 0.0

    # Convert coefficients from scaled x to physical eta.
    a2 = c2 / ETA_SCALE**2
    a4 = c4 / ETA_SCALE**4
    a6 = c6 / ETA_SCALE**6

    return {
        "coefficients": (c0, c2, c4, c6),
        "a_coefficients": (c0, a2, a4, a6),
        "fitted": fitted,
        "rmse": rmse,
        "r2": r_squared,
        "condition": np.linalg.cond(A),
        "powers": powers,
    }


# ---------------------------------------------------------
# Find stationary points
# ---------------------------------------------------------

def find_minima(fit, eta_min, eta_max):

    c0, c2, c4, c6 = fit["coefficients"]

    # dE/dx = 0, excluding the trivial x = 0 root:
    # c2 + 2*c4*x^2 + 3*c6*x^4 = 0

    polynomial = [3*c6, 2*c4, c2]

    # Remove leading zero coefficients.
    while len(polynomial) > 1 and abs(polynomial[0]) < 1e-14:
        polynomial.pop(0)

    roots = np.roots(polynomial)

    minima = []

    for root in roots:

        if abs(root.imag) > 1e-9:
            continue

        z = root.real

        if z <= 0:
            continue

        x = np.sqrt(z)
        eta = x * ETA_SCALE

        # Check that the minimum lies inside the sampled range.
        if not (eta_min <= eta <= eta_max):
            continue

        second_derivative = (
            2*c2 + 12*c4*x**2 + 30*c6*x**4
        )

        if second_derivative <= 0:
            continue

        energy_min = (
            c0 + c2*x**2 + c4*x**4 + c6*x**6
        )

        minima.extend([
            (-eta, energy_min),
            (+eta, energy_min)
        ])

    return sorted(minima, key=lambda item: item[1])


# ---------------------------------------------------------
# Fit each direction
# ---------------------------------------------------------

results = {}
summary = []

for direction in ["100", "110", "111"]:

    subset = df[df["direction_fit"] == direction].copy()

    if len(subset) < (3 if POLYNOMIAL_ORDER == 4 else 4):
        print(f"Skipping [{direction}]: insufficient data.")
        continue

    subset = subset.sort_values(ETA_COLUMN)

    eta = subset[ETA_COLUMN].to_numpy(dtype=float)
    energy = subset["energy_relative"].to_numpy(dtype=float)

    fit = fit_landau(
        eta,
        energy,
        order=POLYNOMIAL_ORDER
    )

    minima = find_minima(
        fit,
        eta.min(),
        eta.max()
    )

    results[direction] = {
        "data": subset,
        "fit": fit,
        "minima": minima,
    }

    E0, a2, a4, a6 = fit["a_coefficients"]

    print(f"\n========== Direction [{direction}] ==========")
    print(f"Number of configurations: {len(eta)}")
    print(f"E0  = {E0:.8f} meV")
    print(f"a2  = {a2:.8e} meV")
    print(f"a4  = {a4:.8e} meV")
    print(f"a6  = {a6:.8e} meV")
    print(f"RMSE = {fit['rmse']:.6e} meV")
    print(f"R²   = {fit['r2']:.8f}")
    print(f"Condition number = {fit['condition']:.4e}")

    if minima:
        for eta_minimum, energy_minimum in minima:
            print(
                f"Minimum: eta = {eta_minimum:+.6f}, "
                f"Delta E = {energy_minimum:.6f} meV"
            )

        best = minima[0]

        summary.append({
            "direction": f"[{direction}]",
            "eta_min": best[0],
            "DeltaE_min_meV": best[1],
            "RMSE_meV": fit["rmse"],
            "R2": fit["r2"],
        })

    else:
        print(
            "No nonzero minimum found inside the "
            "sampled amplitude range."
        )


# ---------------------------------------------------------
# Plot all three energy wells
# ---------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

for direction, result in results.items():

    data = result["data"]
    fit = result["fit"]

    eta = data[ETA_COLUMN].to_numpy(dtype=float)
    energy = data["energy_relative"].to_numpy(dtype=float)

    x_plot = np.linspace(eta.min(), eta.max(), 500)
    x_scaled = x_plot / ETA_SCALE

    c0, c2, c4, c6 = fit["coefficients"]

    energy_plot = (
        c0
        + c2*x_scaled**2
        + c4*x_scaled**4
        + c6*x_scaled**6
    )

    ax.scatter(
        eta, energy,
        label=f"[{direction}] DFT",
        marker="o"
    )

    ax.plot(
        x_plot, energy_plot,
        label=f"[{direction}] Landau fit"
    )

ax.axhline(0, linestyle="--", linewidth=0.8)

ax.set_xlabel(r"Nb displacement $\eta_{\mathrm{Nb}}$ (reduced)")
ax.set_ylabel(r"$\Delta E$ (meV)")
ax.set_title("AgNbO$_3$ polar-mode energy landscape")

ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("energy_landscape_fitted.pdf")
fig.savefig("energy_landscape_fitted.png", dpi=300)

plt.show()


# ---------------------------------------------------------
# Export summary
# ---------------------------------------------------------

if summary:

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(
        "landau_minima_summary.csv",
        index=False
    )

    print("\n========== COMPARISON OF POLAR MINIMA ==========")
    print(summary_df.to_string(index=False))
