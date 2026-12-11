#!/usr/bin/env bash
# Run constrained structural relaxations for qAgate-condensed AgNbO3 structures.
# Expected input names: condens100_*.in, condens110_*.in, condens111_*.in
# Original qAgate .in files are never modified.
#
# Each calculation keeps Nb (atom 2) fixed in reduced coordinates while
# relaxing the other atoms and the lattice (ionmov=2, optcell=2).
# Independent structures are executed concurrently, up to MAX_JOBS at a time.

set -uo pipefail
shopt -s nullglob

# ---------------- User settings ----------------
PSEUDO_DIR="/packages/pseudos/NC/PBEsol_SR_standard"
ECUT="40.0"
NBAND="26"
NGKPT="6 6 6"
TOLVRS="1.0d-12"
NSTEP="100"
ECUTSM="0.5"       # Must match the reference calculation.
NTIME="100"        # Maximum structural optimization steps.
TOLMXF="5.0d-4"    # Force/stress convergence threshold.

RUNS_DIR="constrained_energy_landscape"
CSV_FILE="energy_constrained_landscape.csv"
REFERENCE_ENERGY_HA="${REFERENCE_ENERGY_HA:-}" # Optional matching constrained cubic reference.
MAX_JOBS="${MAX_JOBS:-4}"                      # Number of simultaneous serial ABINIT jobs.
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"          # Skip .abo files with a completion marker.

# Serial ABINIT per structure. For hybrid MPI + concurrent jobs, use e.g.
# ABINIT_CMD=(mpirun -np 2 abinit) and set MAX_JOBS accordingly.
ABINIT_CMD=(abinit)
# ------------------------------------------------

if ! [[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: MAX_JOBS must be a positive integer (got: $MAX_JOBS)." >&2
    exit 1
fi

if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 3) )); then
    echo "ERROR: This script requires Bash 4.3 or newer (for wait -n)." >&2
    exit 1
fi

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

# Avoid oversubscription from threaded math libraries: each serial ABINIT job
# should use approximately one CPU core unless you deliberately configure MPI.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$RUNS_DIR"
failures=0
active=0

printf 'Found %d qAgate inputs. Running up to %d constrained relaxations simultaneously.\n' \
    "${#inputs[@]}" "$MAX_JOBS"
printf 'Output directory: %s\n' "$RUNS_DIR"

run_one() {
    local direction="$1"
    local base="$2"
    local run_dir="$3"

    echo "[$direction] START $base"

    # Remove an incomplete/stale .abo so a failed run cannot be mistaken for
    # a previously successful calculation.
    rm -f "$run_dir/$base.abo"

    if (cd "$run_dir" && "${ABINIT_CMD[@]}" "$base.abi" > "$base.log" 2>&1); then
        if [[ -s "$run_dir/$base.abo" ]] && grep -qi 'Calculation completed' "$run_dir/$base.abo"; then
            echo "[$direction] DONE  $base"
            return 0
        fi
        echo "[$direction] FAILED $base: ABINIT returned success but no completion marker was found. Check $run_dir/$base.log and .abo." >&2
        return 1
    else
        local status=$?
        echo "[$direction] FAILED $base: ABINIT exit status $status. Check $run_dir/$base.log." >&2
        return 1
    fi
}

# Wait for any one background calculation and update the active-job count.
wait_for_one() {
    if wait -n; then
        :
    else
        failures=$((failures + 1))
    fi
    active=$((active - 1))
}

for src in "${inputs[@]}"; do
    base=${src##*/}
    base=${base%.in}

    case "$base" in
        condens100_*) direction="100" ;;
        condens110_*) direction="110" ;;
        condens111_*) direction="111" ;;
        *) continue ;;
    esac

    run_dir="$RUNS_DIR/$base"
    mkdir -p "$run_dir"
    run_input="$run_dir/$base.abi"

    # Skip only if a previous .abo is non-empty and contains ABINIT's
    # normal successful-completion marker.
    if [[ "$SKIP_COMPLETED" == "1" ]] &&
       [[ -s "$run_dir/$base.abo" ]] &&
       grep -qi 'Calculation completed' "$run_dir/$base.abo"; then
        echo "[$direction] SKIP completed $base"
        continue
    fi

    # Recreate the run input from the untouched qAgate geometry each time.
    cp -- "$src" "$run_input"

    {
        cat <<ABINIT_INPUT

# ============================================================
# Electronic structure settings
# Constrained relaxation of qAgate-condensed AgNbO3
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

ecutsm $ECUTSM

# ---------- Constrained structural relaxation ----------
# Keep atom 2 (Nb) fixed in reduced coordinates.
# Relax Ag and O atoms, and optimize the complete cell.
ionmov 2
optcell 2
natfix 1
iatfix 2
ntime $NTIME
tolmxf $TOLMXF

# ---------- Unique output names ----------
output_file "$base.abo"
outdata_prefix "$base"
tmpdata_prefix "$base"

# ---------- Suppress unnecessary large output files ----------
prtden 0
prtpot 0
prtwf 0
ABINIT_INPUT
    } >> "$run_input"

    echo "[$direction] QUEUE $base"

    run_one "$direction" "$base" "$run_dir" &
    active=$((active + 1))

    if (( active >= MAX_JOBS )); then
        wait_for_one
    fi
done

# Wait for all remaining calculations.
while (( active > 0 )); do
    wait_for_one
done

echo
echo "All launched ABINIT jobs have finished. Failed/incomplete jobs: $failures"

# Parse the Nb displacement from the original qAgate inputs and the final
# total energy from each constrained-relaxation .abo file.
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
            atoms = []
            for row in lines[i + 1:]:
                s = row.strip()
                if not s or s.startswith("#"):
                    continue
                fields = s.split()
                try:
                    xyz = [float(v.replace("D", "E").replace("d", "e")) for v in fields[:3]]
                except (ValueError, IndexError):
                    if atoms:
                        break
                    continue
                if len(xyz) == 3:
                    atoms.append(xyz)
                if len(atoms) == 2:  # atom 2 is Nb (Ag is atom 1)
                    return atoms[1]
    raise ValueError(f"Could not read the second atom (Nb) from xred in {path}")


def read_energy(path):
    if not path.exists():
        return None
    text = path.read_text(errors="replace")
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
    match = re.match(r"condens(100|110|111)_", name)
    if not match:
        continue

    direction = match.group(1)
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
        completed = (
            abo.exists()
            and re.search(r"Calculation completed", abo.read_text(errors="replace"), re.IGNORECASE) is not None
        )

        rows.append({
            "direction": f"[{direction}]",
            "input": name,
            "eta_Nb_reduced": eta,
            "Nb_dx_reduced": delta[0],
            "Nb_dy_reduced": delta[1],
            "Nb_dz_reduced": delta[2],
            "energy_Ha": energy,
            "energy_eV": None if energy is None else energy * 27.211386245988,
            "status": "OK" if energy is not None and completed else "INCOMPLETE_OR_ENERGY_NOT_PARSED",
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

# A matching constrained cubic reference energy must be supplied separately,
# unless an exact eta=0 structure is present among the qAgate dumps.
if reference_energy_env:
    reference_energy = float(
        reference_energy_env.replace("D", "E").replace("d", "e")
    )
else:
    zero_energies = [
        row["energy_Ha"] for row in rows
        if row["energy_Ha"] is not None
        and row["eta_Nb_reduced"] is not None
        and abs(row["eta_Nb_reduced"]) < 1.0e-8
    ]
    reference_energy = (
        sum(zero_energies) / len(zero_energies)
        if zero_energies else None
    )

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
print("The eta_Nb_reduced column is computed from the original qAgate input.")
print(f"Parsed energies: {sum(row['energy_Ha'] is not None for row in rows)}/{len(rows)}")

if reference_energy is None:
    print("No exact zero-amplitude structure was found; E0_Ha and deltaE_meV remain blank.")
    print("After obtaining a matching constrained cubic reference energy, rebuild the CSV without rerunning ABINIT:")
    print(f"  REFERENCE_ENERGY_HA=<E0_in_Hartree> SKIP_COMPLETED=1 MAX_JOBS={MAX_JOBS} ./{Path(sys.argv[0]).name}")
else:
    print(f"Using constrained cubic reference energy E0 = {reference_energy:.12f} Ha")

bad = [row for row in rows if row["status"] != "OK"]
if bad:
    print(f"WARNING: {len(bad)} entries are incomplete or could not be parsed.")
    print("Inspect the status column and the corresponding .abo/.log files.")
PY

if (( failures > 0 )); then
    echo
    echo "Finished with $failures failed or incomplete ABINIT calculation(s)." >&2
    exit 1
fi

echo
echo "All ABINIT jobs completed successfully. Summary: $CSV_FILE"
echo "Individual .abo and .log files are in: $RUNS_DIR/<input-basename>/"
