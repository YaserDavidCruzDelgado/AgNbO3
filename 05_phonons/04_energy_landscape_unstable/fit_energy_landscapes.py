#!/usr/bin/env python3
"""Fit the fixed-cell and relaxed-cell AgNbO3 energy landscapes.

Expected input files in the current directory:
  - energy_landscape.csv       (sections 2.3(a)-(b), fixed cell)
  - constrained_energy.csv     (section 2.3(c), relaxed cell at fixed Nb amplitude)

The script fits an even Landau-type polynomial to each condition. For each
condition, the three polarization directions share a common fitted intercept
(the extrapolated eta=0 energy), while each direction has its own even-order
coefficients. Quartic and sixth-order models are compared using BIC.

IMPORTANT:
  * The sampled global minimum used for numerical conditioning is NOT E(0).
  * The plot is re-zeroed at the fitted intercept E_fit(0), an extrapolation
    to eta=0, not a direct ABINIT calculation of the cubic reference energy.
  * Section 2.3(d) complete-relaxation results are intentionally NOT added as
    points to these amplitude-dependent curves.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HA_TO_MEV = 27.211386245988 * 1000.0
DIRECTIONS = ["[100]", "[110]", "[111]"]
X_SCALE = 0.05  # dimensionless scaled coordinate u = eta / 0.05


def detect_separator(path: Path) -> str:
    """Detect comma, tab, semicolon, or pipe-separated input."""
    sample = path.read_text(encoding="utf-8-sig", errors="replace")[:12000]
    lines = [line for line in sample.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"El archivo está vacío: {path}")
    candidates = [",", "\t", ";", "|"]
    counts = {sep: lines[0].count(sep) for sep in candidates}
    sep = max(counts, key=counts.get)
    if counts[sep] == 0:
        raise ValueError(
            f"No pude detectar el separador de {path}. "
            "Comprueba que sea un CSV/TSV con encabezados."
        )
    return sep


def read_landscape(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró {path}")

    sep = detect_separator(path)
    df = pd.read_csv(path, sep=sep, engine="python", encoding="utf-8-sig")
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]

    required = {"direction", "eta_Nb_reduced", "energy_Ha"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{path}: faltan columnas {sorted(missing)}. "
            f"Columnas encontradas: {list(df.columns)}"
        )

    df["direction"] = df["direction"].astype(str).str.strip()
    df["eta_Nb_reduced"] = pd.to_numeric(df["eta_Nb_reduced"], errors="coerce")
    df["energy_Ha"] = pd.to_numeric(df["energy_Ha"], errors="coerce")

    if "status" in df.columns:
        status = df["status"].astype(str).str.strip().str.upper()
        good = status.eq("OK")
        excluded = int((~good).sum())
        df = df.loc[good].copy()
    else:
        excluded = 0

    df = df.dropna(subset=["eta_Nb_reduced", "energy_Ha"])
    df = df[df["direction"].isin(DIRECTIONS)].copy()
    if df.empty:
        raise ValueError(f"{path}: no quedan filas válidas para ajustar.")

    present = set(df["direction"])
    missing_dirs = [d for d in DIRECTIONS if d not in present]
    if missing_dirs:
        raise ValueError(f"{path}: faltan datos de las direcciones {missing_dirs}")

    df["condition"] = label
    print(f"{path}: {len(df)} puntos válidos; {excluded} filas excluidas por status.")
    for direction in DIRECTIONS:
        sub = df[df["direction"] == direction]
        print(
            f"  {direction}: n={len(sub)}, "
            f"eta=[{sub['eta_Nb_reduced'].min():+.6f}, "
            f"{sub['eta_Nb_reduced'].max():+.6f}]"
        )
    return df


def design_matrix(df: pd.DataFrame, order: int) -> Tuple[np.ndarray, List[str]]:
    """Common intercept plus direction-specific eta^2, eta^4[, eta^6]."""
    powers = list(range(2, order + 1, 2))
    n_params = 1 + len(DIRECTIONS) * len(powers)
    X = np.zeros((len(df), n_params), dtype=float)
    X[:, 0] = 1.0
    u = df["eta_Nb_reduced"].to_numpy(dtype=float) / X_SCALE
    directions = df["direction"].to_numpy()

    names = ["E0_fit_relative_meV"]
    for direction_index, direction in enumerate(DIRECTIONS):
        for p_index, power in enumerate(powers):
            names.append(f"{direction}_a{power}_meV")
            column = 1 + direction_index * len(powers) + p_index
            mask = directions == direction
            X[mask, column] = u[mask] ** power
    return X, names


def fit_condition(df: pd.DataFrame, order: int) -> dict:
    """Fit one condition jointly across all directions with common intercept."""
    # Use one common sampled minimum as the vertical zero for all directions.
    reference_ha = float(df["energy_Ha"].min())
    y = (df["energy_Ha"].to_numpy(dtype=float) - reference_ha) * HA_TO_MEV

    X, names = design_matrix(df, order)
    coeffs, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        raise RuntimeError(
            f"Ajuste de orden {order} singular o insuficientemente determinado "
            f"(rango {rank}/{X.shape[1]})."
        )

    y_fit = X @ coeffs
    residuals = y - y_fit
    rss = float(np.sum(residuals**2))
    n = len(y)
    k = X.shape[1]
    rmse = math.sqrt(rss / n)
    # BIC; tiny floor protects log(0) in exact/synthetic cases.
    bic = n * math.log(max(rss / n, 1e-30)) + k * math.log(n)

    return {
        "order": order,
        "reference_energy_Ha": reference_ha,
        "coefficients": coeffs,
        "coefficient_names": names,
        "rmse_meV": rmse,
        "rss": rss,
        "bic": bic,
        "n_points": n,
        "n_parameters": k,
        "residuals": residuals,
    }


def evaluate_fit(coeffs: np.ndarray, direction: str, eta: np.ndarray, order: int) -> np.ndarray:
    powers = list(range(2, order + 1, 2))
    d_index = DIRECTIONS.index(direction)
    n_powers = len(powers)
    y = np.full_like(np.asarray(eta, dtype=float), coeffs[0], dtype=float)
    u = np.asarray(eta, dtype=float) / X_SCALE
    for p_index, power in enumerate(powers):
        coefficient_index = 1 + d_index * n_powers + p_index
        y += coeffs[coefficient_index] * u**power
    return y


def find_fitted_minimum(
    fit: dict, df: pd.DataFrame, direction: str
) -> Tuple[float, float]:
    sub = df[df["direction"] == direction]
    lo = float(sub["eta_Nb_reduced"].min())
    hi = float(sub["eta_Nb_reduced"].max())
    grid = np.linspace(lo, hi, 50001)
    values = evaluate_fit(fit["coefficients"], direction, grid, fit["order"])
    i = int(np.argmin(values))
    return float(grid[i]), float(values[i])


def sampled_minimum(df: pd.DataFrame, direction: str, reference_ha: float) -> dict:
    sub = df[df["direction"] == direction].copy()
    idx = sub["energy_Ha"].idxmin()
    row = sub.loc[idx]
    return {
        "sample_eta_min": float(row["eta_Nb_reduced"]),
        "sample_energy_Ha": float(row["energy_Ha"]),
        "sample_deltaE_meV": float((row["energy_Ha"] - reference_ha) * HA_TO_MEV),
        "sample_input": str(row.get("input", "")),
    }


def save_outputs(datasets: Dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    selected_fits = {}

    # Fit quartic and sixth-order models independently for each landscape.
    all_fits = {}
    for condition, df in datasets.items():
        fits = [fit_condition(df, order) for order in (4, 6)]
        all_fits[condition] = {fit["order"]: fit for fit in fits}
        for fit in fits:
            comparison_rows.append({
                "condition": condition,
                "polynomial_order": fit["order"],
                "n_points": fit["n_points"],
                "n_parameters": fit["n_parameters"],
                "reference_energy_Ha_sampled_min": fit["reference_energy_Ha"],
                "RMSE_meV": fit["rmse_meV"],
                "BIC": fit["bic"],
            })
        best = min(fits, key=lambda fit: fit["bic"])
        selected_fits[condition] = best
        print(
            f"\n{condition}: seleccionado orden {best['order']} por BIC; "
            f"RMSE={best['rmse_meV']:.4f} meV, BIC={best['bic']:.3f}."
        )

    pd.DataFrame(comparison_rows).to_csv(
        output_dir / "polynomial_model_comparison.csv", index=False
    )

    coefficient_rows = []
    minimum_rows = []
    for condition, df in datasets.items():
        fit = selected_fits[condition]
        powers = list(range(2, fit["order"] + 1, 2))
        for direction in DIRECTIONS:
            d_idx = DIRECTIONS.index(direction)
            n_powers = len(powers)
            row = {
                "condition": condition,
                "direction": direction,
                "selected_order": fit["order"],
                "reference_energy_Ha_sampled_min": fit["reference_energy_Ha"],
                "E0_fit_relative_meV": float(fit["coefficients"][0]),
                "E0_fit_Ha_extrapolated": float(fit["reference_energy_Ha"] + fit["coefficients"][0] / HA_TO_MEV),
                "RMSE_global_meV": fit["rmse_meV"],
                "BIC_global": fit["bic"],
                "eta_scale": X_SCALE,
            }
            for p_index, power in enumerate(powers):
                c_index = 1 + d_idx * n_powers + p_index
                row[f"a{power}_meV_for_u=eta_over_0p05"] = float(fit["coefficients"][c_index])
            coefficient_rows.append(row)

            eta_fit, energy_fit = find_fitted_minimum(fit, df, direction)
            sample = sampled_minimum(df, direction, fit["reference_energy_Ha"])
            minimum_rows.append({
                "condition": condition,
                "direction": direction,
                "selected_order": fit["order"],
                **sample,
                "fitted_eta_min_within_scan": eta_fit,
                "fitted_deltaE_min_meV_from_sampled_global_min": energy_fit,
                "fitted_deltaE_min_meV_from_fitted_E0": energy_fit - float(fit["coefficients"][0]),
                "fitted_well_depth_below_fitted_E0_meV": float(fit["coefficients"][0]) - energy_fit,
                "sampled_min_deltaE_meV_from_fitted_E0": sample["sample_deltaE_meV"] - float(fit["coefficients"][0]),
                "fitted_min_abs_eta": abs(eta_fit),
            })

    pd.DataFrame(coefficient_rows).to_csv(
        output_dir / "polynomial_fit_coefficients.csv", index=False
    )
    pd.DataFrame(minimum_rows).to_csv(
        output_dir / "polynomial_minima.csv", index=False
    )

    # Plot measured data and the selected fit for each condition.
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=False)
    for ax, (condition, df) in zip(axes, datasets.items()):
        fit = selected_fits[condition]
        ref = fit["reference_energy_Ha"]
        for direction in DIRECTIONS:
            sub = df[df["direction"] == direction].sort_values("eta_Nb_reduced")
            y = (sub["energy_Ha"].to_numpy() - ref) * HA_TO_MEV - float(fit["coefficients"][0])
            ax.scatter(
                sub["eta_Nb_reduced"], y,
                s=25, alpha=0.82, label=f"{direction} data"
            )
            eta_grid = np.linspace(
                float(sub["eta_Nb_reduced"].min()),
                float(sub["eta_Nb_reduced"].max()),
                600,
            )
            y_grid = evaluate_fit(fit["coefficients"], direction, eta_grid, fit["order"]) - float(fit["coefficients"][0])
            ax.plot(eta_grid, y_grid, linewidth=1.8, label=f"{direction} fit")
            eta_min, y_min = find_fitted_minimum(fit, df, direction)
            ax.scatter([eta_min], [y_min - float(fit["coefficients"][0])], marker="x", s=70, linewidths=2)

        title = (
            "Fixed cell: 2.3(a)-(b)"
            if condition == "fixed_cell"
            else "Relaxed cell at fixed amplitude: 2.3(c)"
        )
        ax.set_title(f"{title}\nEven polynomial, order {fit['order']}")
        ax.set_xlabel(r"Nb displacement, $\eta_{Nb}$ (reduced coordinates)")
        ax.set_ylabel(r"Relative energy, $E-E_{fit}(0)$ (meV)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, ncol=2)

    fig.suptitle("AgNbO3 polar-mode energy landscapes", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "energy_landscape_polynomial_fits.png", dpi=300)
    fig.savefig(output_dir / "energy_landscape_polynomial_fits.pdf")
    plt.close(fig)

    print("\nArchivos generados:")
    for name in (
        "polynomial_model_comparison.csv",
        "polynomial_fit_coefficients.csv",
        "polynomial_minima.csv",
        "energy_landscape_polynomial_fits.png",
        "energy_landscape_polynomial_fits.pdf",
    ):
        print(f"  {output_dir / name}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit fixed-cell and relaxed-cell AgNbO3 polar energy landscapes."
    )
    parser.add_argument("--fixed", default="energy_landscape.csv", help="CSV for 2.3(a)-(b)")
    parser.add_argument("--relaxed", default="constrained_energy.csv", help="CSV/TSV for 2.3(c)")
    parser.add_argument("--output-dir", default="landscape_fit_results", help="Output directory")
    args = parser.parse_args()

    try:
        fixed_df = read_landscape(Path(args.fixed), "fixed_cell")
        relaxed_df = read_landscape(Path(args.relaxed), "relaxed_cell")
        save_outputs(
            {"fixed_cell": fixed_df, "relaxed_cell": relaxed_df},
            Path(args.output_dir),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
