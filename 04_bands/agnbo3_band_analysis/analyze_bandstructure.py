#!/usr/bin/env python3
"""Post-process an existing ABINIT band-structure calculation.

Reads ABINIT *_EIG.nc (preferred) or *_GSR.nc through netCDF4/h5py/SciPy,
with an optional Grace *.agr fallback. It does NOT run ABINIT.

Outputs CSV/LaTeX tables, a band plot referenced to the VBM, and a text
summary. The VBM/CBM and directness are evaluated only on the supplied
k-point path, not over a dense 3D Brillouin-zone mesh.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HARTREE_TO_EV = 27.211386245988


# ------------------------------ NetCDF I/O ------------------------------

def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _decode(value.item())
    return str(value)


def read_netcdf(path: Path) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Read NetCDF variables using netCDF4, h5py, or SciPy, in that order."""
    errors: list[str] = []

    try:
        from netCDF4 import Dataset  # type: ignore
        with Dataset(path, "r") as ds:
            data: dict[str, np.ndarray] = {}
            attrs: dict[str, dict[str, Any]] = {}
            for name, var in ds.variables.items():
                data[name.lower()] = np.asarray(var[:])
                attrs[name.lower()] = {a: var.getncattr(a) for a in var.ncattrs()}
            return data, attrs
    except Exception as exc:
        errors.append(f"netCDF4: {exc}")

    try:
        import h5py  # type: ignore
        data = {}
        attrs = {}
        with h5py.File(path, "r") as h5:
            def visitor(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    key = name.split("/")[-1].lower()
                    data[key] = np.asarray(obj[()])
                    attrs[key] = {k: v for k, v in obj.attrs.items()}
            h5.visititems(visitor)
        if data:
            return data, attrs
    except Exception as exc:
        errors.append(f"h5py: {exc}")

    try:
        from scipy.io import netcdf_file  # type: ignore
        with netcdf_file(path, "r", mmap=False) as ds:
            data = {}
            attrs = {}
            for name, var in ds.variables.items():
                data[name.lower()] = np.asarray(var.data).copy()
                attrs[name.lower()] = dict(getattr(var, "_attributes", {}))
            return data, attrs
    except Exception as exc:
        errors.append(f"SciPy: {exc}")

    raise RuntimeError(
        f"Could not read {path} as NetCDF. Install netCDF4 (recommended) or h5py.\n"
        + "\n".join(errors)
    )


def find_var(data: dict[str, np.ndarray], candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name.lower() in data:
            return name.lower()
    return None


def normalize_eigenvalues(arr: np.ndarray) -> np.ndarray:
    """Return eigenvalues with shape (nspin, nkpt, nband)."""
    arr = np.asarray(arr, dtype=float)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D eigenvalues; got shape {arr.shape}.")
    # ABINIT EIG/GSR convention is (spin, k-point, band).
    return arr


def normalize_kpoints(arr: np.ndarray, nkpt: int) -> np.ndarray | None:
    if arr is None:
        return None
    arr = np.asarray(arr, dtype=float).squeeze()
    if arr.ndim != 2:
        return None
    if arr.shape == (nkpt, 3):
        return arr
    if arr.shape == (3, nkpt):
        return arr.T
    return None


def get_occupation_counts(data: dict[str, np.ndarray], nspin: int) -> list[int] | None:
    key = find_var(data, ("occupations", "occupation_numbers", "occupancy"))
    if key is None:
        return None
    occ = normalize_eigenvalues(data[key])
    if occ.shape[0] == 1 and nspin > 1:
        occ = np.repeat(occ, nspin, axis=0)
    if occ.shape[0] != nspin:
        return None
    counts: list[int] = []
    for s in range(nspin):
        # An insulating band is occupied if it has non-negligible occupancy
        # at at least one sampled k-point. Occupied bands must be contiguous.
        max_occ = np.nanmax(occ[s], axis=0)
        filled = np.where(max_occ > 1.0e-5)[0]
        if filled.size == 0:
            return None
        count = int(filled.max()) + 1
        if np.any(max_occ[:count] <= 1.0e-5):
            return None
        counts.append(count)
    return counts


def parse_nelect(input_abi: Path | None) -> float | None:
    if input_abi is None or not input_abi.exists():
        return None
    text = input_abi.read_text(errors="replace")
    # Strip comments before searching, to avoid picking up commented examples.
    cleaned = "\n".join(re.split(r"[#!]", line, maxsplit=1)[0] for line in text.splitlines())
    match = re.search(r"(?im)^\s*nelect\s*(?:=\s*)?([-+]?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?)", cleaned)
    if not match:
        return None
    return float(match.group(1).replace("D", "E").replace("d", "e"))


def read_eigen_data(path: Path) -> tuple[np.ndarray, np.ndarray | None, str]:
    data, attrs = read_netcdf(path)
    eig_key = find_var(data, ("eigenvalues", "eigenvalue", "eigenvalues_kpoints"))
    if eig_key is None:
        keys = ", ".join(sorted(data.keys()))
        raise KeyError(f"No eigenvalues variable found in {path}. Variables found: {keys}")
    eig = normalize_eigenvalues(data[eig_key])
    unit_value = attrs.get(eig_key, {}).get("units", "Hartree")
    units = _decode(unit_value).lower()
    if "ev" in units and "hartree" not in units:
        eig_ev = eig
        unit_note = f"Input eigenvalue units: {units}; no conversion applied."
    elif "hartree" in units or "ha" == units.strip():
        eig_ev = eig * HARTREE_TO_EV
        unit_note = f"Input eigenvalues converted from {units} to eV."
    elif "rydberg" in units or units.strip() in {"ry", "ryd"}:
        eig_ev = eig * (HARTREE_TO_EV / 2.0)
        unit_note = f"Input eigenvalues converted from {units} to eV."
    else:
        # ABINIT EIG.nc eigenvalues are conventionally stored in Hartree.
        eig_ev = eig * HARTREE_TO_EV
        unit_note = (
            f"WARNING: units attribute '{units}' not recognized; assumed Hartree. "
            "Verify against the ABINIT output."
        )

    kp_key = find_var(data, (
        "reduced_coordinates_of_kpoints", "reduced_coordinates_of_kpoints",
        "kptns", "kpoints", "reduced_kpoint_coordinates"
    ))
    kpoints = normalize_kpoints(data[kp_key], eig_ev.shape[1]) if kp_key else None
    return eig_ev, kpoints, unit_note


def read_agr(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read simple xmgrace XY datasets (one band per dataset)."""
    datasets: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    def flush() -> None:
        nonlocal current
        if len(current) >= 2:
            datasets.append(current)
        current = []

    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("@type xy"):
            flush()
            continue
        if line == "&":
            flush()
            continue
        if line.startswith(("@", "#")):
            continue
        fields = line.split()
        if len(fields) >= 2:
            try:
                x, y = float(fields[0]), float(fields[1])
                current.append((x, y))
            except ValueError:
                continue
    flush()
    if not datasets:
        raise ValueError(f"No numeric XY datasets could be extracted from {path}.")

    x_ref = np.asarray([p[0] for p in datasets[0]], dtype=float)
    bands = []
    for i, ds in enumerate(datasets):
        x = np.asarray([p[0] for p in ds], dtype=float)
        y = np.asarray([p[1] for p in ds], dtype=float)
        if len(x) != len(x_ref) or not np.allclose(x, x_ref, atol=1e-6, rtol=1e-6):
            raise ValueError(
                f"AGR datasets do not share an identical k-path grid (dataset {i}). "
                "Use the NetCDF EIG/GSR file instead."
            )
        bands.append(y)
    return np.asarray(bands, dtype=float)[np.newaxis, :, :].transpose(0, 2, 1), x_ref


# ----------------------------- K-path helpers ----------------------------

def classify_cubic_kpoint(k: np.ndarray, tol: float = 2.0e-4) -> str | None:
    """Classify cubic reciprocal-space vertices using 0 and +/-1/2 coords."""
    wrapped = k - np.round(k)
    half = np.abs(np.abs(wrapped) - 0.5) < tol
    zero = np.abs(wrapped) < tol
    if not np.all(half | zero):
        return None
    nhalf = int(np.count_nonzero(half))
    return {0: r"$\Gamma$", 1: "X", 2: "M", 3: "R"}.get(nhalf)


def path_ticks(kpoints: np.ndarray | None, nkpt: int) -> tuple[np.ndarray, list[str]]:
    if kpoints is None:
        return np.array([0.0, float(nkpt - 1)]), ["k start", "k end"]
    indices: list[int] = []
    labels: list[str] = []
    for i, k in enumerate(kpoints):
        label = classify_cubic_kpoint(k)
        if label is not None:
            if indices and i == indices[-1]:
                continue
            indices.append(i)
            labels.append(label)
    # Remove accidental consecutive duplicates (e.g. duplicated endpoint).
    compact_i: list[int] = []
    compact_l: list[str] = []
    for ix, lab in zip(indices, labels):
        if compact_l and compact_l[-1] == lab:
            compact_i[-1] = ix
        else:
            compact_i.append(ix)
            compact_l.append(lab)
    if len(compact_i) >= 2:
        return np.asarray(compact_i, dtype=float), compact_l
    return np.array([0.0, float(nkpt - 1)]), ["k start", "k end"]


def path_distance(kpoints: np.ndarray | None, structure_nc: Path | None, nkpt: int) -> np.ndarray:
    if kpoints is None:
        return np.arange(nkpt, dtype=float)
    lattice = None
    if structure_nc is not None and structure_nc.exists():
        try:
            data, attrs = read_netcdf(structure_nc)
            key = find_var(data, ("primitive_vectors", "rprimd", "lattice_vectors"))
            if key:
                candidate = np.asarray(data[key], dtype=float).squeeze()
                if candidate.shape == (3, 3) and abs(np.linalg.det(candidate)) > 1e-10:
                    lattice = candidate
        except Exception:
            lattice = None
    if lattice is None:
        return np.arange(nkpt, dtype=float)
    # ABINIT primitive_vectors are direct lattice vectors stored row-wise.
    reciprocal_rows = 2.0 * np.pi * np.linalg.inv(lattice)
    cart = kpoints @ reciprocal_rows
    dk = np.diff(cart, axis=0)
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(dk, axis=1))))


def label_at_index(index: int, tick_indices: np.ndarray, tick_labels: list[str]) -> str:
    exact = np.where(np.abs(tick_indices - index) < 0.51)[0]
    if exact.size:
        return tick_labels[int(exact[0])]
    left = np.where(tick_indices < index)[0]
    right = np.where(tick_indices > index)[0]
    if left.size and right.size:
        return f"between {tick_labels[int(left[-1])]} and {tick_labels[int(right[0])]}"
    return f"k-point {index + 1}"


# ------------------------------- Analysis --------------------------------

def determine_nocc(
    data_path: Path | None,
    eig: np.ndarray,
    input_abi: Path | None,
    override: int | None,
) -> tuple[list[int], str]:
    if override is not None:
        if not 0 < override < eig.shape[2]:
            raise ValueError(f"--nocc must be between 1 and {eig.shape[2]-1}.")
        return [override] * eig.shape[0], f"Occupied-band count supplied explicitly: {override} per spin channel."

    if data_path and data_path.exists():
        try:
            data, _ = read_netcdf(data_path)
            occ_counts = get_occupation_counts(data, eig.shape[0])
            if occ_counts:
                return occ_counts, "Occupied bands inferred from the NetCDF occupation numbers."
        except Exception:
            pass

    nelect = parse_nelect(input_abi)
    if nelect is not None:
        nocc = int(round(nelect / 2.0))
        if 0 < nocc < eig.shape[2]:
            return [nocc] * eig.shape[0], (
                f"Occupied-band count inferred from nelect={nelect:g}: {nocc} per spin channel "
                "(assuming a non-magnetic insulating calculation with paired spin states)."
            )
    # User's AgNbO3 setup has 50 electrons and therefore 25 occupied bands
    # in the non-spin-polarized calculation. This is a fallback, not an inference.
    if eig.shape[2] > 25:
        return [25] * eig.shape[0], "WARNING: defaulted to 25 occupied bands; verify against the ABINIT input/output."
    raise ValueError(
        "Could not determine the number of occupied bands. Provide --nocc N or an input ABI with nelect."
    )


def calculate_edges(eig: np.ndarray, nocc_by_spin: list[int]) -> dict[str, Any]:
    vbm_candidates: list[tuple[float, int, int, int]] = []
    cbm_candidates: list[tuple[float, int, int, int]] = []
    direct_gaps: list[tuple[float, int, int, int]] = []
    for s in range(eig.shape[0]):
        nocc = nocc_by_spin[s]
        val = eig[s, :, :nocc]
        cond = eig[s, :, nocc:]
        iv, bv = np.unravel_index(np.nanargmax(val), val.shape)
        ic, bc_local = np.unravel_index(np.nanargmin(cond), cond.shape)
        vbm_candidates.append((float(val[iv, bv]), s, int(iv), int(bv)))
        cbm_candidates.append((float(cond[ic, bc_local]), s, int(ic), int(bc_local + nocc)))
        v_by_k = np.nanmax(val, axis=1)
        c_by_k = np.nanmin(cond, axis=1)
        dg = c_by_k - v_by_k
        ik = int(np.nanargmin(dg))
        direct_gaps.append((float(dg[ik]), s, ik, int(np.nanargmax(val[ik]))))

    vbm = max(vbm_candidates, key=lambda x: x[0])
    cbm = min(cbm_candidates, key=lambda x: x[0])
    gap = cbm[0] - vbm[0]
    is_direct = (vbm[2] == cbm[2])
    best_direct = min(direct_gaps, key=lambda x: x[0])
    return {
        "vbm": vbm,
        "cbm": cbm,
        "gap": float(gap),
        "is_direct": bool(is_direct),
        "direct_gap_min": best_direct[0],
        "direct_gap_k": best_direct[2],
    }


def find_band_groups(eig: np.ndarray, nocc_by_spin: list[int], gap_tol: float) -> list[dict[str, Any]]:
    nband = eig.shape[2]
    band_min = np.nanmin(eig, axis=(0, 1))
    band_max = np.nanmax(eig, axis=(0, 1))
    boundaries = [0]
    separation_after: dict[int, float] = {}
    for b in range(nband - 1):
        sep = float(band_min[b + 1] - band_max[b])
        separation_after[b] = sep
        if sep > gap_tol:
            boundaries.append(b + 1)
    boundaries.append(nband)

    # If spin channels have differing occupations, mark a group as mixed where needed.
    groups: list[dict[str, Any]] = []
    for g, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
        lo = float(np.nanmin(eig[:, :, start:stop]))
        hi = float(np.nanmax(eig[:, :, start:stop]))
        if all(stop <= n for n in nocc_by_spin):
            status = "Valence"
        elif all(start >= n for n in nocc_by_spin):
            status = "Conduction"
        else:
            status = "Mixed/edge"
        next_gap = separation_after.get(stop - 1)
        groups.append({
            "group": g,
            "first_band": start + 1,
            "last_band": stop,
            "bands": f"{start+1}-{stop}" if stop - start > 1 else str(start + 1),
            "emin_ev": lo,
            "emax_ev": hi,
            "width_ev": hi - lo,
            "status": status,
            "gap_to_next_ev": next_gap,
        })
    return groups


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_group_tex(path: Path, groups: list[dict[str, Any]], vbm: float) -> None:
    lines = [
        r"\begin{tabular}{clrrrr}", r"\hline",
        "Group & Bands & Sector & $E_{\\min}$ (eV) & $E_{\\max}$ (eV) & Width (eV) " + r"\\",
        r"\hline",
    ]
    for g in groups:
        emin, emax = g["emin_ev"] - vbm, g["emax_ev"] - vbm
        lines.append(
            f"{g['group']} & {g['bands']} & {g['status']} & {emin:.4f} & {emax:.4f} & {g['width_ev']:.4f} \\\\" 
        )
    lines += [r"\hline", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def write_edge_tex(path: Path, edges: dict[str, Any], kpoints: np.ndarray | None,
                   tick_indices: np.ndarray, tick_labels: list[str], vbm: float) -> None:
    rows = []
    for name, key in (("VBM", "vbm"), ("CBM", "cbm")):
        value, spin, ik, ib = edges[key]
        kp = "n/a" if kpoints is None else "(" + ", ".join(f"{v:.4f}" for v in kpoints[ik]) + ")"
        rows.append((name, value - vbm, f"{ik+1}", label_at_index(ik, tick_indices, tick_labels), kp, ib + 1, spin + 1))
    gap_type = "direct" if edges["is_direct"] else "indirect"
    lines = [
        r"\begin{tabular}{lrrllrr}", r"\hline",
        "Edge & Energy relative to VBM (eV) & $k$ index & Path location & Reduced $k$ & Band & Spin " + r"\\",
        r"\hline",
    ]
    for row in rows:
        lines.append(f"{row[0]} & {row[1]:.5f} & {row[2]} & {row[3]} & {row[4]} & {row[5]} & {row[6]} \\\\" )
    lines += [r"\hline", r"\end{tabular}", "", f"Gap on sampled path: {edges['gap']:.5f} eV ({gap_type})."]
    path.write_text("\n".join(lines) + "\n")


def make_plot(path: Path, eig: np.ndarray, vbm: float, x: np.ndarray,
              tick_indices: np.ndarray, tick_labels: list[str], edges: dict[str, Any],
              nocc_by_spin: list[int], plot_max: float, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    nspin, nkpt, nband = eig.shape
    for s in range(nspin):
        for b in range(nband):
            ax.plot(x, eig[s, :, b] - vbm, linewidth=0.85)
    ax.axhline(0.0, linewidth=0.9, linestyle="--")
    ax.axhline(edges["gap"], linewidth=0.9, linestyle=":")
    for xt in tick_indices:
        ax.axvline(x[int(round(xt))], linewidth=0.55, alpha=0.45)
    ax.set_xticks([x[int(round(t))] for t in tick_indices])
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel(r"Energy relative to VBM (eV)")
    ax.set_xlabel(r"Wave vector along the high-symmetry path")
    ymin = float(np.nanmin(eig[:, :, :max(nocc_by_spin)]) - vbm - 0.5)
    ax.set_ylim(ymin, plot_max)
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.18)
    ax.text(0.015, 0.97, f"Path gap = {edges['gap']:.3f} eV ({'direct' if edges['is_direct'] else 'indirect'})",
            transform=ax.transAxes, ha="left", va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def analyse(args: argparse.Namespace) -> None:
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.eig:
        eig_path = Path(args.eig)
    else:
        eig_path = Path("agnbo3_bandstructureo_DS2_EIG.nc")
    if args.agr and (not eig_path.exists()):
        eig_path = Path(args.agr)

    kpoints: np.ndarray | None = None
    x_agr: np.ndarray | None = None
    unit_note = ""
    source_note = ""
    netcdf_error = None
    if eig_path.exists() and eig_path.suffix.lower() == ".nc":
        try:
            eig, kpoints, unit_note = read_eigen_data(eig_path)
            source_note = f"Eigenvalues read from {eig_path}."
        except Exception as exc:
            netcdf_error = exc
            if not (args.agr and Path(args.agr).exists()):
                raise
            eig, x_agr = read_agr(Path(args.agr))
            unit_note = "AGR energies are assumed to be in eV, as in the plotted ABINIT EBANDS output."
            source_note = f"NetCDF reading failed ({netcdf_error}); eigenvalues read from Grace file {args.agr}."
    elif args.agr and Path(args.agr).exists():
        eig, x_agr = read_agr(Path(args.agr))
        unit_note = "AGR energies are assumed to be in eV, as in the plotted ABINIT EBANDS output."
        source_note = f"Eigenvalues read from Grace file {args.agr}; k-point coordinates are unavailable."
    else:
        raise FileNotFoundError(
            f"Could not find NetCDF eigenvalue file: {eig_path}\n"
            "Pass --eig path/to/*_EIG.nc or --agr path/to/*_EBANDS.agr."
        )

    if eig.shape[1] < 2 or eig.shape[2] < 2:
        raise ValueError(f"Unexpected eigenvalue array shape {eig.shape}.")

    nocc_by_spin, occ_note = determine_nocc(
        Path(args.gsr) if args.gsr else eig_path,
        eig,
        Path(args.abi) if args.abi else None,
        args.nocc,
    )
    if any(n >= eig.shape[2] for n in nocc_by_spin):
        raise ValueError("At least one occupied-band count is >= total bands; check --nocc.")

    edges = calculate_edges(eig, nocc_by_spin)
    vbm_energy = edges["vbm"][0]
    groups = find_band_groups(eig, nocc_by_spin, args.group_gap_tol)

    if x_agr is not None:
        x = x_agr
        tick_indices = np.array([0.0, float(len(x) - 1)])
        tick_labels = ["k start", "k end"]
    else:
        tick_indices, tick_labels = path_ticks(kpoints, eig.shape[1])
        x = path_distance(kpoints, Path(args.gsr) if args.gsr else None, eig.shape[1])

    # Add VBM-referenced values for the output group table.
    group_rows = []
    for g in groups:
        row = dict(g)
        row["emin_relative_to_vbm_ev"] = row["emin_ev"] - vbm_energy
        row["emax_relative_to_vbm_ev"] = row["emax_ev"] - vbm_energy
        group_rows.append(row)
    write_csv(outdir / "band_groups.csv", group_rows)
    write_group_tex(outdir / "band_groups.tex", groups, vbm_energy)

    edge_rows = []
    for edge_name, key in (("VBM", "vbm"), ("CBM", "cbm")):
        energy, spin, ik, ib = edges[key]
        coordinate = "" if kpoints is None else ";".join(f"{v:.8f}" for v in kpoints[ik])
        edge_rows.append({
            "edge": edge_name,
            "energy_absolute_eV": energy,
            "energy_relative_to_VBM_eV": energy - vbm_energy,
            "spin_channel_1based": spin + 1,
            "kpoint_index_1based": ik + 1,
            "path_location": label_at_index(ik, tick_indices, tick_labels),
            "reduced_k_coordinates": coordinate,
            "band_index_1based": ib + 1,
        })
    write_csv(outdir / "band_edges.csv", edge_rows)
    write_edge_tex(outdir / "band_edges.tex", edges, kpoints, tick_indices, tick_labels, vbm_energy)

    # Save the eigenvalues as a portable table (one row per spin/k/band).
    with (outdir / "band_energies_relative_to_vbm.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["spin_channel_1based", "kpoint_index_1based", "band_index_1based", "energy_relative_to_vbm_eV"])
        for s in range(eig.shape[0]):
            for ik in range(eig.shape[1]):
                for b in range(eig.shape[2]):
                    writer.writerow([s + 1, ik + 1, b + 1, f"{eig[s, ik, b] - vbm_energy:.10f}"])

    vbm = edges["vbm"]
    cbm = edges["cbm"]
    gap_type = "direct" if edges["is_direct"] else "indirect"
    vbm_loc = label_at_index(vbm[2], tick_indices, tick_labels)
    cbm_loc = label_at_index(cbm[2], tick_indices, tick_labels)
    direct_loc = label_at_index(edges["direct_gap_k"], tick_indices, tick_labels)
    vbm_coord = "not available" if kpoints is None else np.array2string(kpoints[vbm[2]], precision=6)
    cbm_coord = "not available" if kpoints is None else np.array2string(kpoints[cbm[2]], precision=6)

    summary = [
        "AgNbO3 band-structure post-processing",
        "======================================",
        source_note,
        unit_note,
        occ_note,
        "",
        f"Number of spin channels: {eig.shape[0]}",
        f"Number of k-points on path: {eig.shape[1]}",
        f"Number of bands: {eig.shape[2]}",
        f"Occupied bands per spin channel: {nocc_by_spin}",
        "",
        f"VBM: {vbm[0]:.8f} eV (absolute eigenvalue)",
        f"  band: {vbm[3] + 1}; spin: {vbm[1] + 1}; k-point index: {vbm[2] + 1}",
        f"  path position: {vbm_loc}; reduced k: {vbm_coord}",
        f"CBM: {cbm[0]:.8f} eV (absolute eigenvalue)",
        f"  band: {cbm[3] + 1}; spin: {cbm[1] + 1}; k-point index: {cbm[2] + 1}",
        f"  path position: {cbm_loc}; reduced k: {cbm_coord}",
        f"Bandgap along sampled path: {edges['gap']:.8f} eV ({gap_type})",
        f"Minimum direct gap along sampled path: {edges['direct_gap_min']:.8f} eV at {direct_loc}",
        "",
        f"Band-group threshold: {args.group_gap_tol:.4f} eV between adjacent band manifolds.",
        "Groups are separated when min(E[n+1,k]) - max(E[n,k]) exceeds this threshold.",
        "Group widths are global max-minus-min energy ranges over all sampled k-points.",
        "",
        "IMPORTANT LIMITATIONS",
        "- The extrema are determined on the supplied high-symmetry k-path only.",
        "  This does not prove that these are the global extrema in the full Brillouin zone.",
        "- The direct/indirect label is therefore the classification on this sampled path.",
        "- No PDOS/orbital projections can be reconstructed from eigenvalues or DEN alone.",
        "  The listed files do not include the wavefunction/projection output needed for Ag 4d,",
        "  Nb 4d and O 2p contributions. Do not assign orbital characters from this script.",
        "- The number of occupied bands must be checked against the ABINIT input/output.",
    ]
    (outdir / "bandgap_summary.txt").write_text("\n".join(summary) + "\n")

    make_plot(
        outdir / "band_structure_vbm_zero.pdf", eig, vbm_energy, x,
        tick_indices, tick_labels, edges, nocc_by_spin, args.plot_max,
        "AgNbO$_3$ band structure (VBM = 0 eV)"
    )

    limitations = [
        "PDOS / orbital character: not available from the files listed in the request.",
        "The EIG/EIG.nc files contain eigenvalues, not the Kohn-Sham wavefunctions.",
        "The DEN files contain the total charge density, not atom- and orbital-resolved projections.",
        "Consequently, Ag 4d / Nb 4d / O 2p contributions cannot be extracted reliably from these files.",
        "A qualitative chemical-bond discussion can be written from established literature, but it must be "
        "clearly identified as literature-based rather than a result of this calculation.",
    ]
    (outdir / "pdos_limitation.txt").write_text("\n".join(limitations) + "\n")

    print("\n".join(summary))
    print(f"\nOutputs written to: {outdir.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eig", default="agnbo3_bandstructureo_DS2_EIG.nc",
                   help="ABINIT *_EIG.nc or *_GSR.nc file (default: project EIG.nc).")
    p.add_argument("--agr", default=None, help="Optional *_EBANDS.agr fallback if NetCDF is unavailable.")
    p.add_argument("--gsr", default="agnbo3_bandstructureo_DS2_GSR.nc",
                   help="GSR.nc used to obtain reciprocal-lattice vectors and occupations (if present).")
    p.add_argument("--abi", default="agnbo3_bandstructure.abi", help="Original ABINIT input for nelect fallback.")
    p.add_argument("--nocc", type=int, default=25,
                   help="Occupied bands per spin. Default 25 for this 50-electron non-spin-polarized setup.")
    p.add_argument("--group-gap-tol", type=float, default=0.05,
                   help="Split consecutive band groups only if their global separation exceeds this eV value.")
    p.add_argument("--plot-max", type=float, default=5.0,
                   help="Upper y-axis limit relative to VBM, in eV (default: 5).")
    p.add_argument("--output", default="band_analysis_results", help="Output directory.")
    return p


if __name__ == "__main__":
    try:
        analyse(build_parser().parse_args())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
