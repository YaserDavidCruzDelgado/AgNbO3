#!/usr/bin/env python3
"""Extract the two-dataset ABINIT relaxation results from [100], [110], [111].

Expected layout:
    project/
      extract_relaxation_summary.py
      [100]/relax100.abo
      [110]/relax110.abo
      [111]/relax111.abo

Outputs:
    relaxation_summary.csv          6 rows (3 directions x 2 datasets)
    relaxed_atomic_coordinates.csv  30 rows (5 atoms x 3 directions x 2 datasets)

The parser supports the ABINIT output format where the initial/final cell and
final xred are printed WITHOUT dataset suffixes, while energies, forces and
stresses are printed as etotal1/2, fcart1/2 and strten1/2.

For DS1, optcell=0 means the cell is fixed: the script uses the initial cell
from the first preprocessed-input outvars block. DS2 uses the final cell from
the last post-computation outvars block. DS1 final atomic coordinates are read
from the first "reduced coordinates (array xred) for 5 atoms" block; DS2 uses
the final xred from the post-computation outvars block.

Only Python's standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BOHR_TO_ANG = 0.529177210903
HA_TO_EV = 27.211386245988
DIRECTIONS = ("[100]", "[110]", "[111]")
SPECIES_BY_TYPE = {1: "Ag", 2: "Nb", 3: "O"}
TYPAT = (1, 2, 3, 3, 3)
NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?")


class ParseError(RuntimeError):
    pass


def as_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def find_abo_file(folder: Path, explicit_name: Optional[str]) -> Path:
    if not folder.is_dir():
        raise ParseError(f"No existe la carpeta {folder}")
    if explicit_name:
        candidate = folder / explicit_name
        if not candidate.is_file():
            raise ParseError(f"No encuentro el archivo indicado: {candidate}")
        return candidate
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".abo")
    if not files:
        raise ParseError(f"No encontré ningún archivo .abo dentro de {folder}")
    if len(files) == 1:
        return files[0]
    preferred = [p for p in files if "relax" in p.stem.lower()]
    if len(preferred) == 1:
        return preferred[0]
    listing = "\n".join(f"  - {p}" for p in files)
    raise ParseError(
        f"Hay varios .abo en {folder}; no voy a elegir uno arbitrariamente:\n{listing}\n"
        "Indica el nombre con --file-100, --file-110 o --file-111."
    )


def starts_new_variable(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return re.match(r"^[A-Za-z_][A-Za-z0-9_]*\b", s) is not None


def get_values(lines: Sequence[str], key: str, expected: int, which: str = "last") -> List[float]:
    """Read exact variable key from an outvars block, including numeric continuation lines."""
    key_re = re.compile(r"^\s*" + re.escape(key) + r"\s+(.*)$", re.IGNORECASE)
    occurrences: List[Tuple[int, str]] = []
    for i, line in enumerate(lines):
        m = key_re.match(line)
        if m:
            occurrences.append((i, m.group(1)))
    if not occurrences:
        raise ParseError(f"No se encontró la variable '{key}' en el .abo")
    start, first_part = occurrences[0] if which == "first" else occurrences[-1]
    values = [as_float(x) for x in NUMBER_RE.findall(first_part)]
    for line in lines[start + 1:]:
        if len(values) >= expected:
            break
        if starts_new_variable(line):
            break
        values.extend(as_float(x) for x in NUMBER_RE.findall(line))
    if len(values) < expected:
        raise ParseError(f"'{key}': esperaba {expected} valores y encontré {len(values)}")
    return values[:expected]


def parse_xred_array_blocks(lines: Sequence[str]) -> List[List[float]]:
    """Parse ABINIT detailed blocks labelled 'reduced coordinates (array xred) for 5 atoms'."""
    anchors = [i for i, line in enumerate(lines)
               if re.search(r"reduced coordinates\s*\(array\s+xred\)\s+for\s+5\s+atoms", line, re.I)]
    blocks: List[List[float]] = []
    for anchor in anchors:
        coords: List[float] = []
        for line in lines[anchor + 1: anchor + 14]:
            nums = [as_float(x) for x in NUMBER_RE.findall(line)]
            # ABINIT may print an atom index before the three reduced coordinates.
            if len(nums) >= 3:
                coords.extend(nums[-3:])
            if len(coords) >= 15:
                break
        if len(coords) >= 15:
            blocks.append(coords[:15])
    return blocks


def cell_metrics(acell_bohr: Sequence[float], rprim: Sequence[float]) -> Dict[str, float]:
    if len(acell_bohr) != 3 or len(rprim) != 9:
        raise ParseError("La celda necesita 3 valores de acell y 9 de rprim")
    vectors = [[acell_bohr[i] * rprim[3*i+j] * BOHR_TO_ANG for j in range(3)] for i in range(3)]

    def norm(v: Sequence[float]) -> float:
        return math.sqrt(sum(x*x for x in v))

    def angle(u: Sequence[float], v: Sequence[float]) -> float:
        den = norm(u) * norm(v)
        if den == 0:
            raise ParseError("Vector de celda de longitud cero")
        cosv = sum(u[i]*v[i] for i in range(3)) / den
        return math.degrees(math.acos(max(-1.0, min(1.0, cosv))))

    av, bv, cv = vectors
    cross = (bv[1]*cv[2]-bv[2]*cv[1], bv[2]*cv[0]-bv[0]*cv[2], bv[0]*cv[1]-bv[1]*cv[0])
    volume = abs(sum(av[i]*cross[i] for i in range(3)))
    return {
        "a_A": norm(av), "b_A": norm(bv), "c_A": norm(cv),
        "alpha_deg": angle(bv, cv), "beta_deg": angle(av, cv), "gamma_deg": angle(av, bv),
        "volume_A3": volume,
    }


def forces_metrics(fcart: Sequence[float]) -> Tuple[float, float]:
    if len(fcart) != 15:
        raise ParseError("fcart debe contener 15 componentes (5 átomos x 3)")
    atom_norms = [math.sqrt(sum(fcart[j+k]**2 for k in range(3))) for j in range(0, 15, 3)]
    return max(abs(v) for v in fcart), max(atom_norms)


def optional_values(lines: Sequence[str], key: str, n: int) -> List[Optional[float]]:
    try:
        return list(get_values(lines, key, n, "last"))
    except ParseError:
        return [None] * n


def parse_one_abo(path: Path, direction: str) -> Tuple[List[dict], List[dict]]:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ParseError(f"No pude leer {path}: {exc}") from exc
    lines = content.splitlines()

    # In the user's ABINIT .abo format these variables are unindexed:
    # first occurrence = preprocessed input geometry; last = final DS2 geometry.
    initial_acell = get_values(lines, "acell", 3, "first")
    initial_rprim = get_values(lines, "rprim", 9, "first")
    final_acell = get_values(lines, "acell", 3, "last")
    final_rprim = get_values(lines, "rprim", 9, "last")
    final_xred = get_values(lines, "xred", 15, "last")

    # DS1 final xred is printed in the detailed per-dataset section.
    # The final outvars xred belongs to DS2.
    xred_blocks = parse_xred_array_blocks(lines)
    if xred_blocks:
        ds1_xred = xred_blocks[0]
    else:
        raise ParseError(
            "No encontré el bloque detallado 'reduced coordinates (array xred) for 5 atoms' "
            "para recuperar las coordenadas finales de DS1."
        )
    ds2_xred = final_xred

    dataset_data = []
    for ds in (1, 2):
        energy = get_values(lines, f"etotal{ds}", 1, "last")[0]
        fcart = optional_values(lines, f"fcart{ds}", 15)
        stress = optional_values(lines, f"strten{ds}", 6)
        if all(v is not None for v in fcart):
            max_component, max_atom_norm = forces_metrics([float(v) for v in fcart])
        else:
            max_component, max_atom_norm = None, None

        if ds == 1:
            acell, rprim, xred = initial_acell, initial_rprim, ds1_xred
            cell_source = "initial_input_cell (optcell=0)"
        else:
            acell, rprim, xred = final_acell, final_rprim, ds2_xred
            cell_source = "final_output_cell"

        completed = "calculation completed" in content.lower()
        row = {
            "direction": direction, "dataset": f"DS{ds}", "source_abo": str(path),
            "energy_Ha": energy, "energy_eV": energy * HA_TO_EV,
            "acell_1_Bohr": acell[0], "acell_2_Bohr": acell[1], "acell_3_Bohr": acell[2],
            **cell_metrics(acell, rprim),
            "cell_source": cell_source,
            "max_force_component_HaBohr": max_component,
            "max_force_atom_norm_HaBohr": max_atom_norm,
            "calculation_completed_marker": "YES" if completed else "NOT_FOUND",
        }
        for i, value in enumerate(stress, start=1):
            row[f"strten_component_{i}"] = value
        dataset_data.append((row, xred))

    summary_rows: List[dict] = []
    atom_rows: List[dict] = []
    for row, xred in dataset_data:
        summary_rows.append(row)
        for atom_i in range(5):
            x, y, z = xred[3*atom_i:3*atom_i+3]
            atom_rows.append({
                "direction": direction, "dataset": row["dataset"], "source_abo": str(path),
                "atom_index": atom_i + 1, "species": SPECIES_BY_TYPE[TYPAT[atom_i]],
                "xred_x": x, "xred_y": y, "xred_z": z,
            })
    return summary_rows, atom_rows


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ParseError(f"No hay datos para escribir en {path}")
    columns: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extrae resultados de relajaciones ABINIT 2.3(d).")
    parser.add_argument("--root", type=Path, default=Path("."), help="Directorio que contiene [100], [110], [111]")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Directorio para los CSV")
    parser.add_argument("--file-100", help="Nombre/ruta relativa del .abo dentro de [100], si hay varios")
    parser.add_argument("--file-110", help="Nombre/ruta relativa del .abo dentro de [110], si hay varios")
    parser.add_argument("--file-111", help="Nombre/ruta relativa del .abo dentro de [111], si hay varios")
    args = parser.parse_args()

    explicit = {"[100]": args.file_100, "[110]": args.file_110, "[111]": args.file_111}
    summary_all: List[dict] = []
    atoms_all: List[dict] = []
    errors: List[str] = []
    for direction in DIRECTIONS:
        try:
            file_path = find_abo_file(args.root / direction, explicit[direction])
            summary, atoms = parse_one_abo(file_path, direction)
            summary_all.extend(summary)
            atoms_all.extend(atoms)
            print(f"OK  {direction}: {file_path}")
        except ParseError as exc:
            errors.append(f"{direction}: {exc}")

    if errors:
        print("\nNo se generaron los CSV porque hubo errores:", file=sys.stderr)
        for err in errors:
            print(f"- {err}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "relaxation_summary.csv"
    atoms_path = args.output_dir / "relaxed_atomic_coordinates.csv"
    write_csv(summary_path, summary_all)
    write_csv(atoms_path, atoms_all)
    print("\nCSV generados:")
    print(f"  {summary_path} (6 filas)")
    print(f"  {atoms_path} (30 filas)")
    print("\nNota: DS1 usa la celda inicial del input (optcell=0) y las coordenadas finales DS1.")
    print("      DS2 usa la celda y coordenadas finales del último bloque outvars.")
    print("      El marcador de finalización no sustituye la verificación de convergencia.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
