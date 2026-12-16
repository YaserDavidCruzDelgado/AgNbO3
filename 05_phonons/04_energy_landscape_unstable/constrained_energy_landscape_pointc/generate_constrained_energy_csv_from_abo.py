#!/usr/bin/env python3
"""Build constrained_energy.csv directly from ABINIT .abo outputs.

Expected run names:
    condens100_00.abo, condens110_02.abo, condens111_48.abo
The files may be in the project root or in per-run subdirectories.

The script reads:
  * final Nb reduced coordinates from the last xred block in each .abo;
  * final total energy (Hartree) from the last ABINIT total-energy record;
  * completion/abort/convergence information from the .abo and abort marker.

Eref_Ha is set to the lowest energy among rows whose status is OK.
This is a common plotting reference, not necessarily the cubic E(0).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Optional

HA_TO_EV = 27.211386245988
HA_TO_MEV = HA_TO_EV * 1000.0
NATOM = 5
NB_INDEX = 1  # zero-based: atom 2 is Nb (Ag=1, Nb=2, O=3..5)

FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?")
RUN_RE = re.compile(r"^(condens(100|110|111)_\d+)\.abo$", re.IGNORECASE)

ENERGY_PATTERNS = [
    # Standard ABINIT human-readable output, e.g.
    # Total energy (etotal) [Ha]= -2.6669955E+02
    re.compile(
        r"Total\s+energy\s*\(\s*etotal\s*\)\s*\[\s*Ha\s*\]\s*=\s*(" + FLOAT_RE.pattern + r")",
        re.IGNORECASE,
    ),
    # Structured ABINIT output, e.g. "etotal    : -2.666..."
    re.compile(r"^\s*etotal\s*:\s*(" + FLOAT_RE.pattern + r")", re.IGNORECASE | re.MULTILINE),
    # Fallbacks seen in some ABINIT output variants.
    re.compile(r"\btotal_energy\s*:\s*(" + FLOAT_RE.pattern + r")", re.IGNORECASE),
    re.compile(
        r"Total\s+energy\s*\(\s*hartree\s*\)\s*=\s*(" + FLOAT_RE.pattern + r")",
        re.IGNORECASE,
    ),
    re.compile(
        r"Total\s+energy\s*\(\s*ha\s*\)\s*=\s*(" + FLOAT_RE.pattern + r")",
        re.IGNORECASE,
    ),
]

# Captures the dataset id from ABINIT's structured iteration state.
DTSET_RE = re.compile(r"iteration_state:\s*\{[^}]*\bdtset:\s*(\d+)", re.IGNORECASE)
DATASET_RE = re.compile(r"\bDATASET\s+(\d+)\b", re.IGNORECASE)

# Example: max grad (force/stress) = 1.6869E-07 < tolmxf= 1.0000E-05 ha/bohr
MAX_GRAD_RE = re.compile(
    r"max\s+grad\s*\(\s*force/stress\s*\)\s*=\s*("
    + FLOAT_RE.pattern
    + r")\s*([<>])\s*tolmxf\s*=\s*("
    + FLOAT_RE.pattern
    + r")",
    re.IGNORECASE,
)


def as_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def read_last_energy(text: str) -> Optional[float]:
    """Return the last matching total energy in Hartree."""
    matches: list[tuple[int, float]] = []
    for pattern in ENERGY_PATTERNS:
        for match in pattern.finditer(text):
            matches.append((match.start(), as_float(match.group(1))))
    if not matches:
        return None
    # Multiple formats can describe the same energy; select the last record in file.
    return max(matches, key=lambda item: item[0])[1]


def extract_triplet(line: str) -> Optional[list[float]]:
    """Extract the first three floating-point numbers from a coordinate row."""
    values = FLOAT_RE.findall(line)
    if len(values) < 3:
        return None
    try:
        return [as_float(v) for v in values[:3]]
    except ValueError:
        return None


def read_last_xred(text: str, natom: int = NATOM) -> Optional[list[list[float]]]:
    """Read the last complete xred block (supports classic and YAML-style ABINIT output)."""
    lines = text.splitlines()
    blocks: list[tuple[int, list[list[float]]]] = []

    for i, line in enumerate(lines):
        classic = re.search(r"Reduced\s+coordinates\s*\(\s*xred\s*\)", line, re.IGNORECASE)
        yaml_style = re.match(r"^\s*xred\s*:\s*$", line, re.IGNORECASE)
        if not (classic or yaml_style):
            continue

        coords: list[list[float]] = []
        for candidate in lines[i + 1 :]:
            stripped = candidate.strip()
            if not stripped:
                # Blank lines inside/after the coordinate block are harmless.
                if coords:
                    continue
                continue

            # Stop if a new named output section begins before all atoms were read.
            if re.match(
                r"^(Cartesian|Reduced|Gradient|Total\s+energy|cartesian_|lattice_|pressure_|entropy|fermie|---|===)",
                stripped,
                re.IGNORECASE,
            ):
                break

            triplet = extract_triplet(stripped)
            if triplet is None:
                if coords:
                    break
                continue

            coords.append(triplet)
            if len(coords) == natom:
                blocks.append((i, coords))
                break

    if not blocks:
        return None
    return max(blocks, key=lambda item: item[0])[1]


def last_dataset_gradients(text: str) -> dict[int, tuple[float, str, float]]:
    """Return last parsed max-grad comparison for each dataset (1 and 2)."""
    active_dataset: Optional[int] = None
    result: dict[int, tuple[float, str, float]] = {}

    for line in text.splitlines():
        dtset_match = DTSET_RE.search(line)
        if dtset_match:
            active_dataset = int(dtset_match.group(1))
        else:
            dataset_match = DATASET_RE.search(line)
            if dataset_match:
                active_dataset = int(dataset_match.group(1))

        grad_match = MAX_GRAD_RE.search(line)
        if grad_match and active_dataset in (1, 2):
            result[active_dataset] = (
                as_float(grad_match.group(1)),
                grad_match.group(2),
                as_float(grad_match.group(3)),
            )

    return result


def wrap_reduced_displacement(value: float) -> float:
    """Wrap fractional displacement relative to the reference 0.5 into [-0.5, 0.5)."""
    return (value + 0.5) % 1.0 - 0.5


def find_abort_marker(abo_path: Path) -> Optional[Path]:
    candidates = [abo_path.parent / "__ABI_MPIABORTFILE__"]
    # Some workflows place the marker in the parent run folder.
    candidates.append(abo_path.parent.parent / "__ABI_MPIABORTFILE__")
    for candidate in candidates:
        if candidate.exists():
            # If .abo was modified after an old marker, consider that marker stale.
            try:
                if candidate.stat().st_mtime >= abo_path.stat().st_mtime:
                    return candidate
            except OSError:
                return candidate
    return None


def discover_abo_files(root: Path) -> list[Path]:
    """Recursively find one .abo per condens direction/index, preferring matching run dirs."""
    found: dict[str, list[Path]] = {}
    for path in root.rglob("*.abo"):
        match = RUN_RE.match(path.name)
        if not match:
            continue
        base = match.group(1)
        found.setdefault(base, []).append(path)

    selected: list[Path] = []
    for base, paths in found.items():
        # Prefer .../<base>/<base>.abo; otherwise choose the most recently modified.
        exact = [p for p in paths if p.parent.name == base]
        pool = exact if exact else paths
        selected.append(max(pool, key=lambda p: p.stat().st_mtime))
    return sorted(selected, key=lambda p: p.name)


def process_abo(abo_path: Path, root: Path, natom: int) -> dict:
    match = RUN_RE.match(abo_path.name)
    assert match is not None
    base, direction = match.group(1), match.group(2)

    text = abo_path.read_text(errors="replace")
    abort_marker = find_abort_marker(abo_path)
    completed = re.search(r"Calculation\s+completed\.", text, re.IGNORECASE) is not None

    energy = read_last_energy(text)
    xred = read_last_xred(text, natom=natom)
    gradients = last_dataset_gradients(text)

    delta = [None, None, None]
    eta = None
    if xred is not None and len(xred) > NB_INDEX:
        nb = xred[NB_INDEX]
        delta = [wrap_reduced_displacement(nb[j] - 0.5) for j in range(3)]
        if direction == "100":
            eta = delta[0]
        elif direction == "110":
            eta = (delta[0] + delta[1]) / (2.0 ** 0.5)
        elif direction == "111":
            eta = sum(delta) / (3.0 ** 0.5)

    # Conservative status: only mark OK when the .abo completed, no current abort
    # marker exists, coordinates and energy were parsed, and both datasets' final
    # max-gradient comparisons explicitly satisfy tolmxf.
    if abort_marker is not None:
        status = "ABINIT_ABORT"
    elif not completed:
        status = "INCOMPLETE"
    elif energy is None:
        status = "ENERGY_NOT_PARSED"
    elif xred is None:
        status = "XRED_NOT_PARSED"
    else:
        failed_ds = [ds for ds in (1, 2) if ds in gradients and gradients[ds][1] == ">"]
        missing_ds = [ds for ds in (1, 2) if ds not in gradients]
        if failed_ds:
            status = "NOT_CONVERGED_DS" + "_".join(map(str, failed_ds))
        elif missing_ds:
            status = "CONVERGENCE_NOT_VERIFIED_DS" + "_".join(map(str, missing_ds))
        else:
            status = "OK"

    rel_abo = str(abo_path.relative_to(root)) if abo_path.is_relative_to(root) else str(abo_path)
    return {
        "direction": f"[{direction}]",
        "input": f"{base}.abi",
        "eta_Nb_reduced": eta,
        "Nb_dx_reduced": delta[0],
        "Nb_dy_reduced": delta[1],
        "Nb_dz_reduced": delta[2],
        "energy_Ha": energy if status == "OK" else None,
        "energy_eV": (energy * HA_TO_EV) if status == "OK" and energy is not None else None,
        "Eref_Ha": None,
        "deltaE_meV": None,
        "status": status,
        "source_abo": rel_abo,
        "max_grad_ds1_HaBohr": gradients.get(1, (None, None, None))[0],
        "max_grad_ds1_comparison": gradients.get(1, (None, None, None))[1],
        "max_grad_ds2_HaBohr": gradients.get(2, (None, None, None))[0],
        "max_grad_ds2_comparison": gradients.get(2, (None, None, None))[1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the constrained energy CSV directly from ABINIT .abo files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project directory to search recursively (default: script directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: <root>/constrained_energy.csv).",
    )
    parser.add_argument(
        "--natom",
        type=int,
        default=NATOM,
        help="Number of atoms in the primitive cell (default: 5).",
    )
    parser.add_argument(
        "--reference-energy-ha",
        type=float,
        default=None,
        help="Optional explicit reference energy in Hartree. Default: minimum valid energy in this CSV.",
    )
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"ERROR: root directory does not exist: {root}", file=sys.stderr)
        return 2

    output = args.output.expanduser().resolve() if args.output else root / "constrained_energy.csv"
    abo_files = discover_abo_files(root)
    if not abo_files:
        print(f"No condens100/110/111 .abo files found recursively under: {root}", file=sys.stderr)
        print("Check with: find . -type f -name 'condens*.abo'", file=sys.stderr)
        return 1

    rows = [process_abo(path, root, args.natom) for path in abo_files]

    valid_energies = [
        row["energy_Ha"] for row in rows
        if row["status"] == "OK" and row["energy_Ha"] is not None
    ]

    if args.reference_energy_ha is not None:
        reference_energy = args.reference_energy_ha
        reference_description = "user-supplied reference energy"
    elif valid_energies:
        reference_energy = min(valid_energies)
        reference_description = "minimum energy among rows with status OK"
    else:
        reference_energy = None
        reference_description = "unavailable (no valid energies)"

    for row in rows:
        row["Eref_Ha"] = reference_energy
        if row["status"] == "OK" and reference_energy is not None:
            row["deltaE_meV"] = (row["energy_Ha"] - reference_energy) * HA_TO_MEV

    fields = [
        "direction", "input", "eta_Nb_reduced",
        "Nb_dx_reduced", "Nb_dy_reduced", "Nb_dz_reduced",
        "energy_Ha", "energy_eV", "Eref_Ha", "deltaE_meV", "status",
        "source_abo", "max_grad_ds1_HaBohr", "max_grad_ds1_comparison",
        "max_grad_ds2_HaBohr", "max_grad_ds2_comparison",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter
    counts = Counter(row["status"] for row in rows)
    print(f"Found {len(rows)} ABINIT output files under {root}")
    print(f"Wrote CSV: {output}")
    print(f"Eref_Ha = {reference_energy} ({reference_description})")
    print("\nStatus summary:")
    for status, count in sorted(counts.items()):
        print(f"  {status:38s} {count}")

    not_ok = [row for row in rows if row["status"] != "OK"]
    if not_ok:
        print("\nRows not marked OK (review before fitting):")
        for row in not_ok:
            print(f"  {row['input']}: {row['status']}  [{row['source_abo']}]")

    print("\nNote: Eref_Ha defaults to the lowest valid energy found in these .abo files.")
    print("It is a common plotting zero, not automatically the cubic E(0) energy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
