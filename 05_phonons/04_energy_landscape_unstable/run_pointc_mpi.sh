#!/usr/bin/env bash
# Run fixed-geometry SCF calculations for qAgate-condensed AgNbO3 structures.
# Expected input names: condens100_*.in, condens110_*.in, condens111_*.in
# Original qAgate .in files are never modified.

set -uo pipefail
shopt -s nullglob

# ---------------- User settings ----------------
PSEUDO_DIR="/packages/pseudos/NC/PBEsol_SR_standard"
ECUT="40.0"
NBAND="26"
NGKPT="6 6 6"
TOLVRS="1.0d-9"
NSTEP="100"
ECUTSM="0.5"     # Keep consistent with the reference calculation; comment out below if not used there.
RUNS_DIR="constrained_energy_landscape_pointc"
CSV_FILE="constrained_energy_landscape_pointc.csv"
REFERENCE_ENERGY_HA="${REFERENCE_ENERGY_HA:-}" # Optional: cubic reference energy in Hartree
SKIP_ABINIT="${SKIP_ABINIT:-0}"             # Set to 1 to only rebuild the CSV from existing .abo files

# Each ABINIT calculation uses 8 MPI ranks.
ABINIT_CMD=(mpirun -np 8 abinit)
# ------------------------------------------------

inputs=(condens100_*.in condens110_*.in condens111_*.in)
if ((${#inputs[@]} == 0)); then
    echo "ERROR: No inputs found matching condens100_*.in, condens110_*.in or condens111_*.in" >&2
    echo "Run this script from the directory containing the qAgate .in files." >&2
    exit 1
fi

if ! command -v "${ABINIT_CMD[0]}" >/dev/null 2>&1; then
    echo "ERROR: Cannot find executable: ${ABINIT_CMD[0]}" >&2
    echo "Edit ABINIT_CMD in this script to match your ABINIT command." >&2
    exit 1
fi

MAX_JOBS="${1:-1}"
if [[ ! "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 [number_of_simultaneous_files]" >&2
    exit 1
fi

mkdir -p "$RUNS_DIR"
failures=0
running=0

printf 'Found %d input files. Running up to %d files simultaneously (%d MPI ranks each).\n' \
    "${#inputs[@]}" "$MAX_JOBS" 8

run_one() (
    src="$1"
    base=${src##*/}
    base=${base%.in}

    case "$base" in
        condens100_*) direction="100" ;;
        condens110_*) direction="110" ;;
        condens111_*) direction="111" ;;
        *) exit 0 ;;
    esac

    run_dir="$RUNS_DIR/$base"
    mkdir -p "$run_dir"
    run_input="$run_dir/$base.abi"
    cp -- "$src" "$run_input"

    # Append the common electronic-structure settings to the qAgate geometry.
    {
        cat <<ABINIT_INPUT

# ============================================================
# SCF settings appended by run_energy_landscape.sh
# Frozen qAgate geometry: no ionic or cell relaxation
# ============================================================

pp_dirpath "$PSEUDO_DIR"
pseudos "Ag.psp8, Nb.psp8, O.psp8"

ecut $ECUT
nband $NBAND
occopt 1
iscf 7
nstep $NSTEP
tolvrs $TOLVRS

ngkpt $NGKPT
nshiftk 1
shiftk 0.0 0.0 0.0

# Keep the cutoff treatment consistent with the equilibrium reference.
ABINIT_INPUT
        if [[ -n "$ECUTSM" ]]; then
            printf 'ecutsm %s\n' "$ECUTSM"
        fi
        cat <<ABINIT_INPUT


# ============================================================
# Constrained relaxation: 2(c)
# Two sequential datasets
# ============================================================

ndtset 2

# ------------------------------------------------------------
# DATASET 1: Relax atomic positions, fixed cell
# ------------------------------------------------------------

ionmov1 2
optcell1 0

ntime1 100
tolmxf1 5.0d-4

# Keep Nb (atom 2) fixed
natfix1 1
iatfix1 2


# ------------------------------------------------------------
# DATASET 2: Relax atomic positions AND cell
# ------------------------------------------------------------

getxred2 -1

ionmov2 2
optcell2 2

ntime2 100
tolmxf2 5.0d-4

# Keep Nb fixed at the imposed qAgate displacement
natfix2 1
iatfix2 2

# Cell optimization parameters
dilatmx2 1.05
strprecon2 0.1
strfact2 100




# Unique output names for this structure
output_file "$base.abo"
outdata_prefix "$base"
tmpdata_prefix "$base"

# No density, potential or wavefunction files are needed for energy curves.
prtden 0
prtpot 0
prtwf 0
ABINIT_INPUT
    } >> "$run_input"

    echo "[$direction] $src — starting (workdir: $run_dir)"

    if [[ "$SKIP_ABINIT" == "1" ]]; then
        echo "[$direction] $src — SKIP_ABINIT=1; keeping existing result."
        exit 0
    elif (cd "$run_dir" && "${ABINIT_CMD[@]}" "$base.abi" > "$base.log" 2>&1); then
        if [[ -s "$run_dir/$base.abo" ]]; then
            echo "[$direction] $src — DONE"
            exit 0
        else
            echo "[$direction] $src — ERROR: .abo missing/empty; inspect $run_dir/$base.log" >&2
            exit 1
        fi
    else
        status=$?
        echo "[$direction] $src — FAILED (exit status $status); inspect $run_dir/$base.log" >&2
        exit "$status"
    fi
)

for src in "${inputs[@]}"; do
    run_one "$src" &
    running=$((running + 1))

    if (( running >= MAX_JOBS )); then
        if ! wait -n; then
            failures=$((failures + 1))
        fi
        running=$((running - 1))
    fi
done

while (( running > 0 )); do
    if ! wait -n; then
        failures=$((failures + 1))
    fi
    running=$((running - 1))
done

# Parse the Nb displacement along the requested polar direction from each
# original qAgate xred block, and extract the final total energy from each .abo.
python3 - "$PWD" "$RUNS_DIR" "$CSV_FILE" "$REFERENCE_ENERGY_HA" <<'PY'
import csv
import math
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
runs_dir = root / sys.argv[2]
csv_path = root / sys.argv[3]
reference_energy_env = sys.argv[4].strip()
num = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?)"
energy_patterns = [
    re.compile(r"\btotal_energy\s*:\s*" + num, re.IGNORECASE),
    re.compile(r"\btotal\s+energy\s*\(\s*hartree\s*\)\s*=\s*" + num, re.IGNORECASE),
    re.compile(r"\btotal\s+energy\s*\(\s*ha\s*\)\s*=\s*" + num, re.IGNORECASE),
]

def read_nb_xred(path):
    lines = path.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\s*xred(?:\s|$)", line, re.IGNORECASE):
            rows = []
            for row in lines[i + 1:]:
                s = row.strip()
                if not s or s.startswith("#"):
                    continue
                fields = s.split()
                try:
                    xyz = [float(v.replace("D", "E").replace("d", "e")) for v in fields[:3]]
                except (ValueError, IndexError):
                    if rows:
                        break
                    continue
                if len(xyz) == 3:
                    rows.append(xyz)
                if len(rows) == 2:  # atom 2 is Nb (Ag is atom 1)
                    return rows[1]
    raise ValueError(f"Could not read the second atom (Nb) from xred in {path}")

def read_energy(path):
    if not path.exists():
        return None
    text = path.read_text(errors="replace")
    # Prefer the structured final total_energy entry when present.
    for pattern in energy_patterns:
        matches = pattern.findall(text)
        if matches:
            value = matches[-1].replace("D", "E").replace("d", "e")
            return float(value)
    return None

def minimum_image(x):
    return (x + 0.5) % 1.0 - 0.5

rows = []
for src in sorted(root.glob("condens*.in")):
    name = src.name
    m = re.match(r"condens(100|110|111)_", name)
    if not m:
        continue
    direction = m.group(1)
    base = src.stem
    result_dir = runs_dir / base
    abo = result_dir / f"{base}.abo"
    try:
        nb = read_nb_xred(src)
        delta = [minimum_image(nb[j] - 0.5) for j in range(3)]
        if direction == "100":
            eta = delta[0]
        elif direction == "110":
            eta = (delta[0] + delta[1]) / math.sqrt(2.0)
        else:
            eta = (delta[0] + delta[1] + delta[2]) / math.sqrt(3.0)
        energy = read_energy(abo)
        rows.append({
            "direction": f"[{direction}]",
            "input": name,
            "eta_Nb_reduced": eta,
            "Nb_dx_reduced": delta[0],
            "Nb_dy_reduced": delta[1],
            "Nb_dz_reduced": delta[2],
            "energy_Ha": energy,
            "energy_eV": None if energy is None else energy * 27.211386245988,
            "status": "OK" if energy is not None else "ENERGY_NOT_PARSED",
        })
    except Exception as exc:
        rows.append({
            "direction": f"[{direction}]",
            "input": name,
            "eta_Nb_reduced": None,
            "Nb_dx_reduced": None,
            "Nb_dy_reduced": None,
            "Nb_dz_reduced": None,
            "energy_Ha": None,
            "energy_eV": None,
            "status": f"PARSE_ERROR: {exc}",
        })

# Use an exact zero-amplitude structure as E(0), if one is among the dumps.
# Alternatively, supply REFERENCE_ENERGY_HA from a separate cubic SCF run.
if reference_energy_env:
    reference_energy = float(reference_energy_env.replace("D", "E").replace("d", "e"))
else:
    zero_energies = [
        r["energy_Ha"] for r in rows
        if r["energy_Ha"] is not None
        and r["eta_Nb_reduced"] is not None
        and abs(r["eta_Nb_reduced"]) < 1.0e-8
    ]
    reference_energy = sum(zero_energies) / len(zero_energies) if zero_energies else None

for row in rows:
    row["E0_Ha"] = reference_energy
    row["deltaE_meV"] = (
        None if row["energy_Ha"] is None or reference_energy is None
        else (row["energy_Ha"] - reference_energy) * 27.211386245988 * 1000.0
    )

fields = [
    "direction", "input", "eta_Nb_reduced",
    "Nb_dx_reduced", "Nb_dy_reduced", "Nb_dz_reduced",
    "energy_Ha", "energy_eV", "E0_Ha", "deltaE_meV", "status"
]
with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nWrote summary: {csv_path}")
print("The eta_Nb_reduced column is the projection of Nb's reduced displacement")
print("onto [100], [110], or [111], respectively.")
if reference_energy is None:
    print("No exact zero-amplitude dump was found. deltaE_meV is blank.")
    print("Run the cubic reference SCF with identical settings, then rebuild the CSV (without rerunning ABINIT) as:")
    print("  REFERENCE_ENERGY_HA=<E0_in_Hartree> SKIP_ABINIT=1 ./run_energy_landscape.sh")
else:
    print(f"Using E(0) = {reference_energy:.12f} Ha for deltaE_meV.")
if any(r["status"] != "OK" for r in rows):
    print("WARNING: Some energies were not parsed or some inputs could not be read.")
    print("Inspect each run's .abo/.log and the status column in the CSV.")
PY

if ((failures > 0)); then
    echo
    echo "Finished with $failures failed or incomplete calculation(s)." >&2
    exit 1
fi

echo
echo "All ABINIT jobs completed. Summary: $CSV_FILE"
echo "Individual .abo and .log files are in: $RUNS_DIR/<input-basename>/"
