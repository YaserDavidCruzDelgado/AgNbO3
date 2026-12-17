#!/usr/bin/env python3
"""
Post-processing of the AgNbO3 polar-mode energy landscape (assignment 2.3).

Inputs (place this script in the same directory):
    energy_landscape.csv                 Sections 2.3(a)-(b), fixed cell
    constrained_energy.csv               Section 2.3(c), cell relaxed at fixed Nb amplitude
    relaxation_summary.csv               Section 2.3(d), DS1 and DS2 energies/cell data
    relaxed_atomic_coordinates.csv       Section 2.3(d), optional coordinate table

The script:
  * reads comma- or tab-delimited tables;
  * filters unsuccessful/incomplete rows;
  * defines the signed Nb displacement magnitude from the three displacement
    components (the sign is taken from eta_Nb_reduced);
  * fits a fourth-order even Landau polynomial with a common E(0) intercept
    across the three directions, separately for fixed-cell and cell-relaxed scans;
  * compares DS1 and DS2 complete-relaxation energies;
  * writes CSV summaries and PDF/SVG figures.

The fitted intercepts are extrapolated E0_fit values, not direct ABINIT E(0)
calculations. The two fit conditions have separate intercepts because their
cell constraints differ. All absolute-energy comparisons in the second figure
use the fixed-cell fitted intercept as a common plotting reference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# User-adjustable settings
# -----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "AgNbO3_landscape_results"

DIRS = ["[100]", "[110]", "[111]"]
COLORS = {"[100]": "#1f77b4", "[110]": "#ff7f0e", "[111]": "#2ca02c"}

HA_TO_MEV = 27.211386245988 * 1000.0

# Preserve the low-amplitude Landau fit used in the original working script.
# For (c), the Nb displacement-vector magnitudes are larger for [110]/[111],
# so a wider window is needed to include their relaxed-cell wells.
FIXED_CELL_FIT_MAX_ABS_ETA = 0.025
RELAXED_CELL_FIT_MAX_ABS_ETA = 0.055
FIXED_CELL_ETA_SCALE = 0.020
RELAXED_CELL_ETA_SCALE = 0.040

# Fourth-order even Landau expansion: E = E0 + A2*u^2 + A4*u^4,
# where u = eta_norm / ETA_SCALE.

FILES = {
    "fixed": "energy_landscape.csv",
    "strained": "constrained_energy.csv",
    "summary": "relaxation_summary.csv",
    "coordinates": "relaxed_atomic_coordinates.csv",
}


# -----------------------------------------------------------------------------
# Input handling
# -----------------------------------------------------------------------------

def read_table(path: Path, required: bool = True) -> pd.DataFrame | None:
    """Read comma- or tab-delimited text using delimiter sniffing."""
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required input file not found: {path}")
        return None

    try:
        frame = pd.read_csv(path, sep=None, engine="python", comment="#")
    except Exception as exc:
        raise RuntimeError(f"Could not read {path.name}: {exc}") from exc

    # Handle a file whose delimiter-sniffing fell back to a single column.
    if len(frame.columns) == 1:
        for sep in ("\t", ",", ";"):
            try:
                candidate = pd.read_csv(path, sep=sep, comment="#")
                if len(candidate.columns) > 1:
                    frame = candidate
                    break
            except Exception:
                pass

    frame.columns = [str(c).strip().lstrip("\ufeff") for c in frame.columns]
    if len(frame.columns) == 1:
        raise ValueError(
            f"{path.name} was read as one column. Check whether it is comma- or tab-delimited."
        )
    return frame


def require_columns(df: pd.DataFrame, columns: list[str], filename: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{filename} is missing required column(s): {', '.join(missing)}\n"
            f"Available columns: {', '.join(df.columns)}"
        )


def clean_status(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """Keep successful rows only; if no status column exists, retain all rows."""
    result = df.copy()
    if "status" in result.columns:
        status = result["status"].astype(str).str.strip().str.upper()
        result = result[status.eq("OK")].copy()
    if result.empty:
        raise ValueError(f"No rows with status='OK' were found in {filename}.")
    return result


def add_eta_norm(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """Build signed Euclidean Nb displacement magnitude from dx,dy,dz."""
    required = [
        "direction",
        "eta_Nb_reduced",
        "Nb_dx_reduced",
        "Nb_dy_reduced",
        "Nb_dz_reduced",
        "energy_Ha",
    ]
    require_columns(df, required, filename)
    result = clean_status(df, filename)

    numeric = [
        "eta_Nb_reduced",
        "Nb_dx_reduced",
        "Nb_dy_reduced",
        "Nb_dz_reduced",
        "energy_Ha",
    ]
    for col in numeric:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result = result.dropna(subset=numeric).copy()

    result["direction"] = result["direction"].astype(str).str.strip()
    result = result[result["direction"].isin(DIRS)].copy()
    if result.empty:
        raise ValueError(f"No valid [100]/[110]/[111] rows found in {filename}.")

    displacement_norm = np.sqrt(
        result["Nb_dx_reduced"] ** 2
        + result["Nb_dy_reduced"] ** 2
        + result["Nb_dz_reduced"] ** 2
    )
    result["eta_norm"] = np.sign(result["eta_Nb_reduced"]) * displacement_norm

    # A missing/zero sign with a nonzero displacement cannot define a signed path.
    bad_sign = (result["eta_Nb_reduced"] == 0) & (displacement_norm > 1e-14)
    if bad_sign.any():
        raise ValueError(
            f"{filename}: eta_Nb_reduced is zero for a nonzero Nb displacement; "
            "cannot assign the sign of eta_norm."
        )

    return result.sort_values(["direction", "eta_norm"]).reset_index(drop=True)


# -----------------------------------------------------------------------------
# Shared-intercept fourth-order Landau fit
# -----------------------------------------------------------------------------

def fit_landau_shared_intercept(
    df: pd.DataFrame,
    label: str,
    max_abs_eta: float,
    eta_scale: float,
) -> dict:
    """Fit E0 plus direction-dependent A2*u^2 + A4*u^4 by least squares."""
    fit_df = df[df["eta_norm"].abs() <= max_abs_eta].copy()
    if fit_df.empty:
        raise ValueError(f"No {label} points lie within |eta| <= {max_abs_eta}.")

    counts = fit_df.groupby("direction").size().to_dict()
    missing = [d for d in DIRS if counts.get(d, 0) < 3]
    if missing:
        raise ValueError(
            f"Insufficient {label} points for fit in {', '.join(missing)}. "
            f"Points per direction: {counts}"
        )

    # Shift energies before fitting to improve numerical conditioning.
    reference_ha = float(fit_df["energy_Ha"].min())
    y = (fit_df["energy_Ha"].to_numpy(dtype=float) - reference_ha) * HA_TO_MEV
    u = fit_df["eta_norm"].to_numpy(dtype=float) / eta_scale
    directions = fit_df["direction"].to_numpy()

    # Parameters: common intercept + (A2,A4) for each polar direction.
    n_params = 1 + 2 * len(DIRS)
    design = np.zeros((len(fit_df), n_params), dtype=float)
    design[:, 0] = 1.0
    for i, direction in enumerate(DIRS):
        mask = directions == direction
        design[mask, 1 + 2 * i] = u[mask] ** 2
        design[mask, 1 + 2 * i + 1] = u[mask] ** 4

    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < n_params:
        raise RuntimeError(
            f"The {label} polynomial fit is rank deficient ({rank}/{n_params}). "
            "Check the fit window and sampled amplitudes."
        )

    residuals = y - design @ coefficients
    rmse = float(np.sqrt(np.mean(residuals**2)))
    dof = max(1, len(y) - n_params)
    rss = float(np.sum(residuals**2))
    # BIC is included as a descriptive fit diagnostic, not as a universal
    # decision criterion for a physically motivated Landau truncation.
    bic = float(len(y) * np.log(max(rss / len(y), np.finfo(float).tiny)) + n_params * np.log(len(y)))
    e0_fit_ha = reference_ha + float(coefficients[0]) / HA_TO_MEV

    return {
        "label": label,
        "fit_df": fit_df,
        "reference_ha": reference_ha,
        "e0_fit_ha": e0_fit_ha,
        "coefficients": coefficients,
        "rmse_mev": rmse,
        "bic": bic,
        "n_points": int(len(fit_df)),
        "counts": counts,
        "max_abs_eta": float(max_abs_eta),
        "eta_scale": float(eta_scale),
        "residuals_mev": residuals,
        "rss": rss,
    }


def polynomial_energy_mev(fit: dict, direction: str, eta: np.ndarray) -> np.ndarray:
    """Return fitted E(eta)-E0 in meV."""
    i = DIRS.index(direction)
    a2 = fit["coefficients"][1 + 2 * i]
    a4 = fit["coefficients"][1 + 2 * i + 1]
    u = np.asarray(eta, dtype=float) / fit["eta_scale"]
    return a2 * u**2 + a4 * u**4


def get_direction_coefficients(fit: dict, direction: str) -> tuple[float, float]:
    i = DIRS.index(direction)
    return (
        float(fit["coefficients"][1 + 2 * i]),
        float(fit["coefficients"][1 + 2 * i + 1]),
    )


def find_fit_minimum(fit: dict, direction: str, observed_df: pd.DataFrame) -> dict:
    """Find the lowest fitted stationary point inside the actual fit interval."""
    a2, a4 = get_direction_coefficients(fit, direction)
    scale = fit["eta_scale"]
    limit = min(
        fit["max_abs_eta"],
        float(observed_df.loc[observed_df["direction"] == direction, "eta_norm"].abs().max()),
    )

    # E(u)=E0+A2*u^2+A4*u^4. Candidate stationary points are u=0 and,
    # when valid, u=+/-sqrt(-A2/(2*A4)). Include interval boundaries as checks.
    candidates_eta = [0.0, -limit, limit]
    if abs(a4) > 1e-14:
        ratio = -a2 / (2.0 * a4)
        if ratio > 0:
            root_u = np.sqrt(ratio)
            root_eta = root_u * scale
            if root_eta <= limit:
                candidates_eta.extend([-root_eta, root_eta])

    candidates_eta = np.asarray(candidates_eta, dtype=float)
    energies = polynomial_energy_mev(fit, direction, candidates_eta)
    j = int(np.argmin(energies))
    eta_min = float(candidates_eta[j])
    depth = float(energies[j])
    # The polynomial is even, so +|eta| is a representative domain variant.
    return {
        "direction": direction,
        "eta_min_signed": eta_min,
        "eta_min_abs": abs(eta_min),
        "Emin_minus_E0_meV": depth,
        "Emin_fit_Ha": fit["e0_fit_ha"] + depth / HA_TO_MEV,
        "A2_scaled_meV": a2,
        "A4_scaled_meV": a4,
        "alpha2_meV_per_eta2": a2 / (scale**2),
        "alpha4_meV_per_eta4": a4 / (scale**4),
        "fit_window_abs_eta": limit,
        "minimum_at_boundary": bool(np.isclose(abs(eta_min), limit, rtol=0, atol=1e-10)),
    }


# -----------------------------------------------------------------------------
# Section 2.3(d) energy comparisons
# -----------------------------------------------------------------------------

def build_relaxation_comparison(df_summary: pd.DataFrame) -> pd.DataFrame:
    required = ["direction", "dataset", "energy_Ha"]
    require_columns(df_summary, required, FILES["summary"])
    df = df_summary.copy()
    df["direction"] = df["direction"].astype(str).str.strip()
    df["dataset"] = df["dataset"].astype(str).str.strip().str.upper()
    numeric_columns = [
        "energy_Ha", "volume_A3", "a_A", "b_A", "c_A",
        "alpha_deg", "beta_deg", "gamma_deg",
        "max_force_component_HaBohr", "max_force_atom_norm_HaBohr",
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["direction"].isin(DIRS) & df["dataset"].isin(["DS1", "DS2"])].copy()

    rows = []
    for direction in DIRS:
        subset = df[df["direction"] == direction]
        ds1 = subset[subset["dataset"] == "DS1"]
        ds2 = subset[subset["dataset"] == "DS2"]
        e1_values = ds1["energy_Ha"].dropna().unique()
        e2_values = ds2["energy_Ha"].dropna().unique()
        if len(e1_values) != 1 or len(e2_values) != 1:
            raise ValueError(
                f"Expected exactly one DS1 and one DS2 energy for {direction}; "
                f"found DS1={len(e1_values)}, DS2={len(e2_values)}."
            )
        e1, e2 = float(e1_values[0]), float(e2_values[0])
        row = {
            "direction": direction,
            "E_DS1_Ha": e1,
            "E_DS2_Ha": e2,
            "E_DS2_minus_DS1_meV": (e2 - e1) * HA_TO_MEV,
            "E_DS1_eV": e1 * 27.211386245988,
            "E_DS2_eV": e2 * 27.211386245988,
        }

        # Include the homogeneous-strain response when these cell quantities
        # are available in relaxation_summary.csv.
        for col in ("volume_A3", "a_A", "b_A", "c_A", "alpha_deg", "beta_deg", "gamma_deg"):
            if col in df.columns:
                v1 = ds1[col].dropna().unique()
                v2 = ds2[col].dropna().unique()
                if len(v1) == 1 and len(v2) == 1:
                    row[f"{col}_DS1"] = float(v1[0])
                    row[f"{col}_DS2"] = float(v2[0])
                    row[f"delta_{col}_DS2_minus_DS1"] = float(v2[0] - v1[0])
                    if col == "volume_A3" and float(v1[0]) != 0:
                        row["delta_volume_percent"] = 100.0 * float(v2[0] - v1[0]) / float(v1[0])

        for col in ("max_force_component_HaBohr", "max_force_atom_norm_HaBohr"):
            if col in df.columns:
                v1 = ds1[col].dropna().unique()
                v2 = ds2[col].dropna().unique()
                if len(v1) == 1:
                    row[f"{col}_DS1"] = float(v1[0])
                if len(v2) == 1:
                    row[f"{col}_DS2"] = float(v2[0])

        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Output tables and figures
# -----------------------------------------------------------------------------

def save_fit_tables(fits: list[dict], fixed_df: pd.DataFrame, strained_df: pd.DataFrame) -> None:
    coefficient_rows = []
    minima_rows = []
    fit_summary_rows = []

    for fit, observed_df in ((fits[0], fixed_df), (fits[1], strained_df)):
        label = fit["label"]
        for direction in DIRS:
            a2, a4 = get_direction_coefficients(fit, direction)
            coefficient_rows.append(
                {
                    "condition": label,
                    "direction": direction,
                    "E0_fit_Ha_common_to_three_directions": fit["e0_fit_ha"],
                    "A2_scaled_meV": a2,
                    "A4_scaled_meV": a4,
                    "eta_scale": fit["eta_scale"],
                    "alpha2_meV_per_eta2": a2 / fit["eta_scale"]**2,
                    "alpha4_meV_per_eta4": a4 / fit["eta_scale"]**4,
                }
            )
            minima_rows.append({"condition": label, **find_fit_minimum(fit, direction, observed_df)})

        fit_summary_rows.append(
            {
                "condition": label,
                "E0_fit_Ha": fit["e0_fit_ha"],
                "fit_window_abs_eta": fit["max_abs_eta"],
                "eta_scale": fit["eta_scale"],
                "n_points": fit["n_points"],
                "points_100": fit["counts"].get("[100]", 0),
                "points_110": fit["counts"].get("[110]", 0),
                "points_111": fit["counts"].get("[111]", 0),
                "RMSE_meV": fit["rmse_mev"],
                "BIC": fit["bic"],
            }
        )

    pd.DataFrame(coefficient_rows).to_csv(OUTPUT_DIR / "landau_fit_coefficients.csv", index=False)
    pd.DataFrame(minima_rows).to_csv(OUTPUT_DIR / "landau_fit_minima.csv", index=False)
    pd.DataFrame(fit_summary_rows).to_csv(OUTPUT_DIR / "landau_fit_diagnostics.csv", index=False)


def make_fixed_cell_figure(df_fixed: pd.DataFrame, fit: dict) -> None:
    fig, (ax_low, ax_full) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    e0 = fit["e0_fit_ha"]

    for direction in DIRS:
        color = COLORS[direction]
        sub_all = df_fixed[df_fixed["direction"] == direction].sort_values("eta_norm")
        sub_fit = sub_all[sub_all["eta_norm"].abs() <= fit["max_abs_eta"]]

        y_all = (sub_all["energy_Ha"].to_numpy() - e0) * HA_TO_MEV
        y_fit = (sub_fit["energy_Ha"].to_numpy() - e0) * HA_TO_MEV

        ax_low.scatter(
            sub_fit["eta_norm"], y_fit, color=color, s=30, zorder=3,
            label=f"{direction} DFT"
        )
        grid = np.linspace(-fit["max_abs_eta"], fit["max_abs_eta"], 500)
        y_model = polynomial_energy_mev(fit, direction, grid)
        ax_low.plot(grid, y_model, color=color, lw=1.8, label=f"{direction} quartic fit")

        ax_full.plot(
            sub_all["eta_norm"], y_all, "o-", color=color,
            ms=3.5, lw=1.2, label=direction
        )

    for ax in (ax_low, ax_full):
        ax.axhline(0, color="black", ls="--", lw=0.8, alpha=0.6)
        ax.set_xlabel(r"Signed Nb displacement magnitude $\eta_{\rm Nb}$ (reduced coordinates)")
        ax.set_ylabel(r"$E-E_{0,\mathrm{fit}}^{\mathrm{fixed}}$ (meV)")
        ax.grid(True, alpha=0.25)

    ax_low.set_title("Low-amplitude Landau fit (fixed cell)")
    ax_low.legend(fontsize=7.5, ncol=2)
    ax_full.set_title("Full fixed-cell condensation scan")
    ax_full.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "AgNbO3_fixed_cell_wells.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "AgNbO3_fixed_cell_wells.svg", bbox_inches="tight")
    plt.close(fig)


def make_strained_cell_figure(
    df_strained: pd.DataFrame,
    fit_strained: dict,
    df_summary: pd.DataFrame,
    e0_fixed_ha: float,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    for direction in DIRS:
        color = COLORS[direction]
        sub = df_strained[df_strained["direction"] == direction].sort_values("eta_norm")
        y_rel = (sub["energy_Ha"].to_numpy() - e0_fixed_ha) * HA_TO_MEV
        ax.plot(
            sub["eta_norm"], y_rel, "o", color=color, ms=4.0,
            alpha=0.78, label=f"{direction} constrained-cell DFT (2.3c)"
        )

        # Display the polynomial only inside the fit interval, not as an
        # extrapolation over the entire scan.
        grid = np.linspace(-fit_strained["max_abs_eta"], fit_strained["max_abs_eta"], 500)
        y_model = (
            fit_strained["e0_fit_ha"]
            + polynomial_energy_mev(fit_strained, direction, grid) / HA_TO_MEV
            - e0_fixed_ha
        ) * HA_TO_MEV
        ax.plot(grid, y_model, color=color, lw=1.8, alpha=0.95,
                label=f"{direction} constrained-cell quartic fit")

    # DS1 and DS2 are fully relaxed structures, not points along the constrained
    # one-dimensional eta scan. Plot their energies as horizontal reference lines.
    for direction in DIRS:
        color = COLORS[direction]
        for dataset, linestyle in (("DS1", "--"), ("DS2", ":")):
            row = df_summary[
                (df_summary["direction"].astype(str).str.strip() == direction)
                & (df_summary["dataset"].astype(str).str.strip().str.upper() == dataset)
            ]
            if len(row) != 1:
                raise ValueError(f"Expected one {dataset} row for {direction} in relaxation_summary.csv")
            energy = float(pd.to_numeric(row.iloc[0]["energy_Ha"], errors="raise"))
            y_line = (energy - e0_fixed_ha) * HA_TO_MEV
            ax.axhline(
                y_line, color=color, ls=linestyle, lw=1.35,
                label=f"{direction} full relax {dataset} (2.3d)"
            )

    ax.axhline(0, color="black", ls="--", lw=0.8, alpha=0.6,
               label="Fixed-cell fitted E0 reference")
    ax.set_title("Effect of homogeneous strain: constrained and complete relaxations")
    ax.set_xlabel(r"Signed initial Nb displacement magnitude $\eta_{\rm Nb}$ (reduced coordinates)")
    ax.set_ylabel(r"$E-E_{0,\mathrm{fit}}^{\mathrm{fixed}}$ (meV)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.1, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "AgNbO3_relaxed_cell_comparison.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "AgNbO3_relaxed_cell_comparison.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading input CSV/TSV files...")
    df_fixed_raw = read_table(BASE_DIR / FILES["fixed"])
    df_strained_raw = read_table(BASE_DIR / FILES["strained"])
    df_summary = read_table(BASE_DIR / FILES["summary"])
    df_coordinates = read_table(BASE_DIR / FILES["coordinates"], required=False)

    df_fixed = add_eta_norm(df_fixed_raw, FILES["fixed"])
    df_strained = add_eta_norm(df_strained_raw, FILES["strained"])

    # Relaxation summary is needed for plotting DS1/DS2 energy levels.
    require_columns(df_summary, ["direction", "dataset", "energy_Ha"], FILES["summary"])

    print(f"  Fixed-cell points kept: {len(df_fixed)}")
    print(f"  Cell-relaxed points kept: {len(df_strained)}")
    if df_coordinates is not None:
        print(f"  Atomic-coordinate rows loaded: {len(df_coordinates)}")
        if "dataset" in df_coordinates.columns:
            ds2_coordinates = df_coordinates[
                df_coordinates["dataset"].astype(str).str.strip().str.upper() == "DS2"
            ].copy()
            if "direction" in ds2_coordinates.columns:
                ds2_coordinates["direction"] = ds2_coordinates["direction"].astype(str).str.strip()
                ds2_coordinates = ds2_coordinates[ds2_coordinates["direction"].isin(DIRS)]
            if "atom_index" in ds2_coordinates.columns:
                ds2_coordinates = ds2_coordinates.sort_values(["direction", "atom_index"])
            if len(ds2_coordinates) != 15:
                print(f"  NOTE: expected 15 DS2 coordinate rows (3 structures x 5 atoms); found {len(ds2_coordinates)}.")
            ds2_coordinates.to_csv(OUTPUT_DIR / "DS2_relaxed_atomic_coordinates_for_symmetry.csv", index=False)

    print("\nFitting fourth-order even Landau polynomials...")
    fit_fixed = fit_landau_shared_intercept(
        df_fixed, "fixed_cell", FIXED_CELL_FIT_MAX_ABS_ETA, FIXED_CELL_ETA_SCALE
    )
    fit_strained = fit_landau_shared_intercept(
        df_strained, "cell_relaxed", RELAXED_CELL_FIT_MAX_ABS_ETA, RELAXED_CELL_ETA_SCALE
    )

    for fit in (fit_fixed, fit_strained):
        print(
            f"  {fit['label']}: E0_fit = {fit['e0_fit_ha']:.10f} Ha | "
            f"RMSE = {fit['rmse_mev']:.4f} meV | "
            f"BIC = {fit['bic']:.2f} | N = {fit['n_points']}"
        )
        if fit["rmse_mev"] > 1.0:
            print(
                f"    WARNING: {fit['label']} fit RMSE exceeds 1 meV. "
                "Inspect the fit window and data before interpreting the polynomial."
            )

    print("\nFitted minima (within each fit window):")
    minima_frames = []
    for fit, source_df in ((fit_fixed, df_fixed), (fit_strained, df_strained)):
        print(f"  {fit['label']}:")
        for direction in DIRS:
            result = find_fit_minimum(fit, direction, source_df)
            minima_frames.append({"condition": fit["label"], **result})
            boundary_note = " [at fit-window boundary]" if result["minimum_at_boundary"] else ""
            print(
                f"    {direction}: |eta_min|={result['eta_min_abs']:.6f}; "
                f"Emin-E0_fit={result['Emin_minus_E0_meV']:.4f} meV; "
                f"Emin={result['Emin_fit_Ha']:.10f} Ha{boundary_note}"
            )

    save_fit_tables([fit_fixed, fit_strained], df_fixed, df_strained)

    df_relax_comparison = build_relaxation_comparison(df_summary)
    ds2_min = df_relax_comparison["E_DS2_Ha"].min()
    df_relax_comparison["E_DS2_relative_to_best_DS2_meV"] = (
        df_relax_comparison["E_DS2_Ha"] - ds2_min
    ) * HA_TO_MEV
    df_relax_comparison.to_csv(OUTPUT_DIR / "complete_relaxation_energy_comparison.csv", index=False)
    pd.DataFrame(minima_frames).to_csv(OUTPUT_DIR / "landau_fit_minima.csv", index=False)

    print("\nComplete-relaxation energy comparison:")
    for _, row in df_relax_comparison.iterrows():
        print(
            f"  {row['direction']}: DS2-DS1 = {row['E_DS2_minus_DS1_meV']:+.5f} meV; "
            f"DS2 above lowest DS2 = {row['E_DS2_relative_to_best_DS2_meV']:.5f} meV"
        )

    make_fixed_cell_figure(df_fixed, fit_fixed)
    make_strained_cell_figure(df_strained, fit_strained, df_summary, fit_fixed["e0_fit_ha"])

    print(f"\nDone. Results saved in: {OUTPUT_DIR}")
    print("Generated:")
    for name in (
        "landau_fit_coefficients.csv",
        "landau_fit_minima.csv",
        "landau_fit_diagnostics.csv",
        "complete_relaxation_energy_comparison.csv",
        "DS2_relaxed_atomic_coordinates_for_symmetry.csv (if coordinate file supplied)",
        "AgNbO3_fixed_cell_wells.pdf / .svg",
        "AgNbO3_relaxed_cell_comparison.pdf / .svg",
    ):
        print(f"  - {name}")

    print(
        "\nReminder: E0_fit values are polynomial extrapolations, not direct ABINIT "
        "calculations at exactly zero displacement. The constrained-cell and "
        "fixed-cell fits have separate intercepts."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
