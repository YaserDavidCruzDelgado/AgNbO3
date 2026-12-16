#!/usr/bin/env python3
"""Generate constrained_energy.csv for the AgNbO3 2.3(c) scan.

Place this script in constrained_energy_landscape_pointc and run:
    python3 generate_constrained_energy_csv.py

By default, the script expects input files condens*.in (or .abi) in the
same directory and output folders named condens*/ containing condens*.abo.
Optional arguments:
    python3 generate_constrained_energy_csv.py --runs-dir runs --output results.csv
    python3 generate_constrained_energy_csv.py --reference-energy-ha -266.7

Without an explicit reference energy, deltaE_meV is measured from the lowest
energy among all valid scan points. This is a COMMON plotting offset, not E(0).
It preserves all energy differences and does not require an extra DFT run.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

HA_TO_EV = 27.211386245988
HA_TO_MEV = HA_TO_EV * 1000.0

# This calculation was manually stopped after its atomic coordinates diverged.
MANUALLY_EXCLUDED = {"condens111_32"}

NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)"
ENERGY_PATTERNS = [
    re.compile(r"\btotal_energy\s*:\s*" + NUMBER, re.IGNORECASE),
    re.compile(
        r"\btotal\s+energy\s*\(\s*etotal\s*\)\s*\[\s*ha\s*\]\s*=\s*" + NUMBER,
        re.IGNORECASE,
    ),
    re.compile(
        r"\btotal\s+energy\s*\(\s*hartree\s*\)\s*=\s*" + NUMBER,
        re.IGNORECASE,
    ),
    re.compile(
        r"\btotal\s+energy\s*\(\s*ha\s*\)\s*=\s*" + NUMBER,
        re.IGNORECASE,
    ),
]


def to_float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def read_nb_xred(input_path: Path) -> tuple[float, float, float]:
    """Read reduced coordinates of atom 2 (Nb) from the input xred block."""
    lines = input_path.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\s*xred(?:\s|$)", line, re.IGNORECASE):
            coords = []
            for candidate in lines[i + 1 :]:
                s = candidate.strip()
                if not s or s.startswith(("#", "!")):
                    continue
                fields = s.split()
                try:
                    xyz = tuple(to_float(v) for v in fields[:3])
                except (ValueError, IndexError):
                    if coords:
                        break
                    continue
                if len(xyz) == 3:
                    coords.append(xyz)
                if len(coords) == 2:
                    return coords[1]
    raise ValueError(f"Could not read the second atom (Nb) from xred in {input_path}")


def minimum_image(x: float) -> float:
    return (x + 0.5) % 1.0 - 0.5


def locate_input(root: Path, base: str) -> Path | None:
    # Search the project root and its subfolders. This supports layouts such as:
    #   root/condens100_00.in
    #   root/condens100_00/condens100_00.abi
    #   root/inputs/condens100_00.in
    for suffix in (".in", ".abi"):
        direct = root / f"{base}{suffix}"
        if direct.is_file():
            return direct
    for suffix in (".in", ".abi"):
        for candidate in root.rglob(f"{base}{suffix}"):
            if candidate.is_file():
                return candidate
    return None


def locate_run_folder(root: Path, runs_dir: Path, base: str) -> Path:
    candidates = [runs_dir / base, root / base]
    # Also support a one-level container such as root/runs/condens100_00.
    if root.is_dir():
        candidates.extend(p / base for p in root.iterdir() if p.is_dir())
    for folder in candidates:
        if folder.is_dir() and (folder / f"{base}.abo").is_file():
            return folder
    # Last resort: search recursively in both root and runs_dir.
    searched = set()
    for parent in (runs_dir, root):
        if parent.is_dir() and parent not in searched:
            searched.add(parent)
            for abo in parent.rglob(f"{base}.abo"):
                if abo.is_file():
                    return abo.parent
    # Return expected primary location for clear missing-output reporting.
    return runs_dir / base


def read_final_energy(abo_path: Path) -> float | None:
    """Read the last explicit total-energy record from the ABINIT .abo file."""
    if not abo_path.is_file():
        return None
    content = abo_path.read_text(errors="replace")
    found: list[tuple[int, float]] = []
    for pattern in ENERGY_PATTERNS:
        for match in pattern.finditer(content):
            found.append((match.start(), to_float(match.group(1))))
    if not found:
        return None
    return max(found, key=lambda item: item[0])[1]


def current_abort_marker(abort_path: Path, abo_path: Path) -> bool:
    """Ignore an old abort marker if a newer .abo was produced after the retry."""
    if not abort_path.exists():
        return False
    if abo_path.exists():
        try:
            return abort_path.stat().st_mtime >= abo_path.stat().st_mtime
        except OSError:
            pass
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the AgNbO3 constrained energy CSV.")
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent,
        help="Project directory containing condens*.in/.abi (default: script directory).",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=None,
        help="Directory containing condens*/ output folders (default: --root).",
    )
    parser.add_argument(
        "--output", type=str, default="constrained_energy.csv",
        help="Output CSV filename (default: constrained_energy.csv).",
    )
    parser.add_argument(
        "--reference-energy-ha", type=str, default=None,
        help="Optional explicit reference energy in Hartree, e.g. cubic E(0).",
    )
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    runs_dir = (args.runs_dir.expanduser().resolve() if args.runs_dir else root)
    csv_path = Path(args.output).expanduser()
    if not csv_path.is_absolute():
        csv_path = root / csv_path

    if not root.is_dir():
        raise SystemExit(f"ERROR: project directory does not exist: {root}")

    # Discover inputs recursively. Input names identify the scan points.
    # Files may be directly under root or inside per-calculation/input folders.
    bases: set[str] = set()
    for pattern in ("condens*.in", "condens*.abi"):
        for path in root.rglob(pattern):
            if re.fullmatch(r"condens(?:100|110|111)_\d+", path.stem):
                bases.add(path.stem)

    if not bases:
        raise SystemExit(
            f"No condens100/110/111 .in/.abi files found anywhere under {root}.\n"
            "Check where the input files are stored, then pass that folder with --root.\n"
            "Diagnostic command: find . -type f \\( -name 'condens*.in' -o -name 'condens*.abi' \\)"
        )

    rows: list[dict] = []
    for base in sorted(bases):
        m = re.match(r"^condens(100|110|111)_", base)
        assert m is not None
        direction = m.group(1)
        input_path = locate_input(root, base)
        run_folder = locate_run_folder(root, runs_dir, base)
        abo_path = run_folder / f"{base}.abo"
        abort_path = run_folder / "__ABI_MPIABORTFILE__"

        eta = dx = dy = dz = None
        energy = None
        status = "UNKNOWN"

        try:
            if input_path is None:
                raise FileNotFoundError(f"Input file not found for {base}")

            nb = read_nb_xred(input_path)
            displacement = [minimum_image(nb[j] - 0.5) for j in range(3)]
            dx, dy, dz = displacement

            if direction == "100":
                eta = dx
            elif direction == "110":
                eta = (dx + dy) / math.sqrt(2.0)
            else:
                eta = (dx + dy + dz) / math.sqrt(3.0)

            if base in MANUALLY_EXCLUDED:
                status = "SKIPPED_MANUAL"
            elif current_abort_marker(abort_path, abo_path):
                status = "ABINIT_ABORT"
            elif not abo_path.is_file():
                status = "MISSING_ABO"
            else:
                output_text = abo_path.read_text(errors="replace")
                completed = re.search(
                    r"Calculation completed\.", output_text, re.IGNORECASE
                ) is not None
                if not completed:
                    status = "INCOMPLETE"
                else:
                    energy = read_final_energy(abo_path)
                    status = "OK" if energy is not None else "ENERGY_NOT_PARSED"
        except Exception as exc:
            status = f"INPUT_ERROR: {exc}"

        # Keep failed rows for traceability, but never let their energies
        # enter the relative-energy calculation.
        if status != "OK":
            energy = None

        rows.append({
            "direction": f"[{direction}]",
            "input": input_path.name if input_path else f"{base}.in",
            "eta_Nb_reduced": eta,
            "Nb_dx_reduced": dx,
            "Nb_dy_reduced": dy,
            "Nb_dz_reduced": dz,
            "energy_Ha": energy,
            "energy_eV": None if energy is None else energy * HA_TO_EV,
            "Eref_Ha": None,
            "deltaE_meV": None,
            "status": status,
        })

    valid_rows = [r for r in rows if r["status"] == "OK" and r["energy_Ha"] is not None]
    if not valid_rows:
        raise SystemExit("No valid completed calculations were found; CSV was not written.")

    if args.reference_energy_ha is not None:
        reference_energy = to_float(args.reference_energy_ha)
        reference_description = "user-supplied reference energy"
    else:
        # A common offset from the lowest valid calculated point. It is NOT E(0).
        reference_energy = min(r["energy_Ha"] for r in valid_rows)
        reference_description = "minimum energy among valid scan points (not E(0))"

    for row in rows:
        row["Eref_Ha"] = reference_energy
        if row["status"] == "OK" and row["energy_Ha"] is not None:
            row["deltaE_meV"] = (row["energy_Ha"] - reference_energy) * HA_TO_MEV

    fields = [
        "direction", "input", "eta_Nb_reduced",
        "Nb_dx_reduced", "Nb_dy_reduced", "Nb_dz_reduced",
        "energy_Ha", "energy_eV", "Eref_Ha", "deltaE_meV", "status",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    print(f"\nCSV written: {csv_path}")
    print(f"Inputs found: {len(rows)}")
    for key in sorted(counts):
        print(f"  {key:22s} {counts[key]:3d}")
    print(f"\nReference: {reference_energy:.12f} Ha")
    print(f"Reference meaning: {reference_description}")
    print("Only rows with status == OK should be used in plots/fits.")
    print("Note: OK means a normal ABINIT completion marker was found; it is not an independent force-convergence audit.")

    # Flag suspiciously large energy outliers for the user to inspect.
    # The scan should have a smooth, small energy variation; threshold is a warning only.
    for direction in ("[100]", "[110]", "[111]"):
        vals = [r["energy_Ha"] for r in valid_rows if r["direction"] == direction]
        if len(vals) >= 3:
            med = statistics.median(vals)
            outliers = [r for r in valid_rows if r["direction"] == direction and abs(r["energy_Ha"] - med) > 0.1]
            for r in outliers:
                print(
                    f"WARNING: {r['input']} is >0.1 Ha from the {direction} median; "
                    "inspect its .abo before using it."
                )


if __name__ == "__main__":
    main()
