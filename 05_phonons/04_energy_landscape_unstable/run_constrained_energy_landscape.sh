#!/usr/bin/env bash
# Constrained energy landscape for AgNbO3 (assignment part c).
# For each qAgate-condensed geometry:
#   - keep Nb (atom 2) fixed using natfix/iatfix
#   - relax the other ions and the full lattice (ionmov=2, optcell=2)
# Runs one ABINIT calculation at a time, directly (no mpirun).
# Original qAgate .in files are never modified.

set -uo pipefail
shopt -s nullglob

# ---------------- User settings ----------------
PSEUDO_DIR="/packages/pseudos/NC/PBEsol_SR_standard"
ECUT="40.0"
NBAND="26"
NGKPT="6 6 6"
TOLVRS="1.0d-12"
NSTEP="100"
ECUTSM="0.5"
DILATMX="1.10"
NTIME="100"
TOLMXF="5.0d-4"

RUNS_DIR="constrained_energy_landscape"
CSV_FILE="energy_constrained_landscape.csv"
REFERENCE_ENERGY_HA="${REFERENCE_ENERGY_HA:-}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}" # Skip only results completed by this script or with ABINIT completion marker.

ABINIT_CMD=(abinit) # Intentionally serial: do NOT replace with mpirun for this run.
# ------------------------------------------------

inputs=(condens100_*.in condens110_*.in condens111_*.in)
if ((${#inputs[@]} == 0)); then
    echo "ERROR: No inputs found matching condens100_*.in, condens110_*.in or condens111_*.in" >&2
    echo "Run this script from the directory containing the qAgate .in files." >&2
    exit 1
fi

if ! command -v "${ABINIT_CMD[0]}" >/dev/null 2>&1; then
    echo "ERROR: Cannot find executable: ${ABINIT_CMD[0]}" >&2
    exit 1
fi

if [[ "$SKIP_COMPLETED" != "0" && "$SKIP_COMPLETED" != "1" ]]; then
    echo "ERROR: SKIP_COMPLETED must be 0 or 1." >&2
    exit 1
fi

# Keep numerical libraries from creating hidden extra threads.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$RUNS_DIR"
failures=0
completed=0
skipped=0

is_completed() {
    local run_dir="$1"
    local base="$2"
    local abo="$run_dir/$base.abo"
    local donefile="$run_dir/$base.done"

    [[ -s "$abo" ]] || return 1
    if [[ -f "$donefile" ]]; then
        return 0
    fi
    # Accept a completed ABINIT output from an earlier version of this script.
    if grep -qi 'Calculation completed' "$abo"; then
        touch "$donefile"
        return 0
    fi
    return 1
}

printf 'Found %d qAgate inputs. Running constrained relaxations sequentially.\n' "${#inputs[@]}"
printf 'ABINIT command: %s (one process; no MPI launcher)\n' "${ABINIT_CMD[*]}"
printf 'Output directory: %s\n' "$RUNS_DIR"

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
    abo="$run_dir/$base.abo"
    log="$run_dir/$base.log"
    donefile="$run_dir/$base.done"

    if [[ "$SKIP_COMPLETED" == "1" ]] && is_completed "$run_dir" "$base"; then
        echo "[$direction] SKIP completed $base"
        skipped=$((skipped + 1))
        continue
    fi

    # Preserve the previous incomplete attempt before starting a clean retry.
    stamp=$(date +%Y%m%d_%H%M%S)
    [[ -e "$abo" ]] && mv -- "$abo" "$abo.incomplete_$stamp"
    [[ -e "$log" ]] && mv -- "$log" "$log.incomplete_$stamp"
    rm -f -- "$donefile"

    # Rebuild from the pristine qAgate geometry every time (never append twice).
    cp -- "$src" "$run_input"
    cat >> "$run_input" <<ABINIT_INPUT

# ============================================================
# Electronic settings: same as the fixed-geometry energy landscape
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

# ============================================================
# Part (c): fixed Nb displacement, relaxed ions and lattice
# Atom 2 is Nb. Keep it fixed at its qAgate reduced coordinate.
# ============================================================
ionmov 2
optcell 2
natfix 1
iatfix 2
ntime $NTIME
tolmxf $TOLMXF
dilatmx $DILATMX

# Unique output names for this structure
output_file "$base.abo"
outdata_prefix "$base"
tmpdata_prefix "$base"

# No density, potential or wavefunction files are required
prtden 0
prtpot 0
prtwf 0
ABINIT_INPUT


    echo
    echo "[$direction] START $base"
    echo "  Input: $run_input"
    echo "  Command: ${ABINIT_CMD[*]} $base.abi"

    if (cd "$run_dir" && "${ABINIT_CMD[@]}" "$base.abi" > "$base.log" 2>&1); then
        if [[ -s "$abo" ]]; then
            # The zero exit status plus a non-empty ABINIT output marks a clean run.
            # Keep a per-structure completion stamp for reliable resume support.
            touch "$donefile"
            echo "[$direction] DONE  $base"
            completed=$((completed + 1))
        else
            echo "[$direction] FAILED $base: ABINIT returned zero but .abo is missing/empty." >&2
            failures=$((failures + 1))
        fi
    else
        status=$?
        echo "[$direction] FAILED $base (ABINIT exit status $status). See $log" >&2
        failures=$((failures + 1))
    fi
done

# Build CSV from original input geometries and ABINIT outputs.
# ABINIT 10 prints energies as: Total energy (etotal) [Ha]= ...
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
    re.compile(r"\btotal\s+energy\s*\(\s*etotal\s*\)\s*\[\s*ha\s*\]\s*=\s*" + num, re.IGNORECASE),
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
                if len(atoms) == 2:
                    return atoms[1]
    raise ValueError(f"Could not read the second atom (Nb) from xred in {path}")

def read_energy(path):
    if not path.exists():
        return None
    content = path.read_text(errors="replace")
    for pattern in energy_patterns:
        matches = pattern.findall(content)
        if matches:
            value = matches[-1].replace("D", "E").replace("d", "e")
            return float(value)
    return None

def minimum_image(x):
    return (x + 0.5) % 1.0 - 0.5

rows = []
for src in sorted(root.glob("condens*.in")):
    match = re.match(r"condens(100|110|111)_", src.name)
    if not match:
        continue
    direction = match.group(1)
    base = src.stem
    result_dir = runs_dir / base
    abo = result_dir / f"{base}.abo"
    donefile = result_dir / f"{base}.done"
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
        has_done_stamp = donefile.exists()
        if not has_done_stamp and abo.exists():
            has_done_stamp = re.search(r"Calculation completed", abo.read_text(errors="replace"), re.IGNORECASE) is not None
        if has_done_stamp and energy is not None:
            status = "OK"
        elif energy is not None:
            status = "INCOMPLETE_OUTPUT"
        else:
            status = "NOT_COMPLETED_OR_ENERGY_NOT_FOUND"
        rows.append({
            "direction": f"[{direction}]",
            "input": src.name,
            "eta_Nb_reduced": eta,
            "Nb_dx_reduced": delta[0],
            "Nb_dy_reduced": delta[1],
            "Nb_dz_reduced": delta[2],
            "energy_Ha": energy,
            "energy_eV": None if energy is None else energy * 27.211386245988,
            "status": status,
        })
    except Exception as exc:
        rows.append({
            "direction": f"[{direction}]",
            "input": src.name,
            "eta_Nb_reduced": None,
            "Nb_dx_reduced": None,
            "Nb_dy_reduced": None,
            "Nb_dz_reduced": None,
            "energy_Ha": None,
            "energy_eV": None,
            "status": f"PARSE_ERROR: {exc}",
        })

if reference_energy_env:
    reference_energy = float(reference_energy_env.replace("D", "E").replace("d", "e"))
else:
    zero_energies = [
        r["energy_Ha"] for r in rows
        if r["status"] == "OK" and r["energy_Ha"] is not None
        and r["eta_Nb_reduced"] is not None
        and abs(r["eta_Nb_reduced"]) < 1.0e-8
    ]
    reference_energy = sum(zero_energies) / len(zero_energies) if zero_energies else None

for row in rows:
    row["E0_Ha"] = reference_energy
    row["deltaE_meV"] = (
        None if row["status"] != "OK" or row["energy_Ha"] is None or reference_energy is None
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

n_ok = sum(r["status"] == "OK" for r in rows)
print(f"\nCSV updated: {csv_path} ({n_ok}/{len(rows)} completed and parsed)")
if reference_energy is None:
    print("No exact eta=0 reference found; E0_Ha and deltaE_meV remain blank.")
else:
    print(f"Using reference energy E0 = {reference_energy:.12f} Ha")
PY

echo
echo "Finished: $completed newly completed, $skipped skipped, $failures failed in this invocation."
echo "CSV: $CSV_FILE"
echo "Individual outputs: $RUNS_DIR/<input-basename>/"
if (( failures > 0 )); then
    echo "Some calculations failed. Inspect their .log/.abo files; rerun with SKIP_COMPLETED=1 to resume." >&2
    exit 1
fi
