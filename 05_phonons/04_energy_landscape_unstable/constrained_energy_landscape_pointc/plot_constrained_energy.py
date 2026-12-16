#!/usr/bin/env python3
"""Plot the constrained AgNbO3 energy scan for [100], [110], and [111].

The script reads a comma- or tab-separated file containing the columns
'direction', 'eta_Nb_reduced', 'deltaE_meV', and 'status'. Rows whose status
is not OK (or whose numerical data are missing) are excluded.

IMPORTANT: deltaE_meV is plotted exactly as supplied in the input file.
In the CSV shown by the user, Eref_Ha is the lowest sampled energy, not a
separately calculated cubic E(0). Therefore the y-axis is labelled E - E_min.
"""

from pathlib import Path
import argparse
import sys

import pandas as pd
import matplotlib.pyplot as plt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot constrained Nb-displacement energy curves."
    )
    parser.add_argument(
        "csv_file",
        nargs="?",
        default="constrained_energy.csv",
        help="Input CSV/TSV file (default: constrained_energy.csv)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_file).expanduser()
    if not csv_path.is_file():
        print(f"Error: no encuentro el archivo: {csv_path}", file=sys.stderr)
        print(
            "Uso: python plot_constrained_energy.py constrained_energy.csv",
            file=sys.stderr,
        )
        return 1

    # sep=None lets pandas detect whether the file is comma- or tab-separated.
    try:
        data = pd.read_csv(csv_path, sep=None, engine="python")
    except Exception as exc:
        print(f"Error leyendo {csv_path}: {exc}", file=sys.stderr)
        return 1

    required = {"direction", "eta_Nb_reduced", "deltaE_meV", "status"}
    missing = required.difference(data.columns)
    if missing:
        print(
            "Faltan columnas requeridas: " + ", ".join(sorted(missing)),
            file=sys.stderr,
        )
        print("Columnas encontradas:", list(data.columns), file=sys.stderr)
        return 1

    # Clean column values and retain only completed, usable calculations.
    data["direction"] = data["direction"].astype(str).str.strip()
    data["status"] = data["status"].astype(str).str.strip().str.upper()
    data["eta_Nb_reduced"] = pd.to_numeric(
        data["eta_Nb_reduced"], errors="coerce"
    )
    data["deltaE_meV"] = pd.to_numeric(data["deltaE_meV"], errors="coerce")

    data = data.loc[
        (data["status"] == "OK")
        & data["eta_Nb_reduced"].notna()
        & data["deltaE_meV"].notna()
    ].copy()

    directions = ["[100]", "[110]", "[111]"]
    available = [direction for direction in directions if direction in set(data["direction"])]
    if not available:
        print("No hay filas válidas con status=OK para [100], [110] o [111].", file=sys.stderr)
        return 1

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    # Plot the raw sampled points, connected in increasing displacement order.
    for direction in available:
        subset = data.loc[data["direction"] == direction].sort_values(
            "eta_Nb_reduced"
        )
        ax.plot(
            subset["eta_Nb_reduced"],
            subset["deltaE_meV"],
            marker="o",
            markersize=4,
            linewidth=1.6,
            label=direction,
        )

        # Mark and report the lowest-energy sampled point for this direction.
        minimum = subset.loc[subset["deltaE_meV"].idxmin()]
        x_min = float(minimum["eta_Nb_reduced"])
        y_min = float(minimum["deltaE_meV"])
        ax.scatter(x_min, y_min, marker="*", s=130, zorder=5)
        ax.annotate(
            f"{direction} min",
            xy=(x_min, y_min),
            xytext=(6, 8),
            textcoords="offset points",
            fontsize=8,
        )

    ax.axvline(0, linewidth=0.9, linestyle="--", alpha=0.6)
    ax.axhline(0, linewidth=0.9, linestyle=":", alpha=0.7)
    ax.set_xlabel(r"Nb displacement amplitude, $\eta_{\mathrm{Nb}}$ (reduced)")
    ax.set_ylabel(r"Relative energy, $E - E_{\min}$ (meV)")
    ax.set_title(r"Constrained energy landscape of AgNbO$_3$")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Displacement direction")
    fig.tight_layout()

    output_base = csv_path.with_name(csv_path.stem + "_energy_landscape")
    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")
    svg_path = output_base.with_suffix(".svg")

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")

    print("Lowest sampled point in each direction:")
    for direction in available:
        subset = data.loc[data["direction"] == direction]
        minimum = subset.loc[subset["deltaE_meV"].idxmin()]
        print(
            f"  {direction}: input={minimum.get('input', 'N/A')}, "
            f"eta={minimum['eta_Nb_reduced']:.8f}, "
            f"deltaE={minimum['deltaE_meV']:.6f} meV"
        )

    print("\nArchivos guardados:")
    print(f"  {png_path}")
    print(f"  {pdf_path}")
    print(f"  {svg_path}")

    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
