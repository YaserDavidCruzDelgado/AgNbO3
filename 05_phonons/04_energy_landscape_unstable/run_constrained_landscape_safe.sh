#!/usr/bin/env bash
# Safe, resumable runner for constrained AgNbO3 landscape calculations.
# Runs ONE ABINIT calculation at a time (no concurrent ABINIT instances).
# Original qAgate inputs are never modified.

set -Eeuo pipefail
shopt -s nullglob

# ---------------- User settings ----------------
PSEUDO_DIR="${PSEUDO_DIR:-/packages/pseudos/NC/PBEsol_SR_standard}"
ECUT="${ECUT:-40.0}"
NBAND="${NBAND:-26}"
NGKPT="${NGKPT:-6 6 6}"
TOLVRS="${TOLVRS:-1.0d-12}"
NSTEP="${NSTEP:-100}"
ECUTSM="${ECUTSM:-0.5}"
DILATMX="${DILATMX:-1.10}"
NTIME="${NTIME:-100}"
TOLMXF="${TOLMXF:-5.0d-4}"

RUNS_DIR="${RUNS_DIR:-constrained_energy_landscape}"
CSV_FILE="${CSV_FILE:-energy_constrained_landscape.csv}"
REFERENCE_ENERGY_HA="${REFERENCE_ENERGY_HA:-}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
# Default is one MPI rank. Set MPI_NP=4 to use four MPI ranks for each
# calculation, still strictly one structure at a time.
MPI_NP="${MPI_NP:-1}"
# ------------------------------------------------

if ! [[ "$MPI_NP" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: MPI_NP must be a positive integer (got: $MPI_NP)." >&2
    exit 1
fi
if [[ "$SKIP_COMPLETED" != "0" && "$SKIP_COMPLETED" != "1" ]]; then
    echo "ERROR: SKIP_COMPLETED must be 0 or 1." >&2
    exit 1
fi

if (( MPI_NP == 1 )); then
    command -v abinit >/dev/null 2>&1 || { echo "ERROR: abinit not found in PATH." >&2; exit 1; }
    ABINIT_CMD=(abinit)
else
    command -v mpirun >/dev/null 2>&1 || { echo "ERROR: mpirun not found; cannot launch MPI_NP=$MPI_NP." >&2; exit 1; }
    command -v abinit >/dev/null 2>&1 || { echo "ERROR: abinit not found in PATH." >&2; exit 1; }
    ABINIT_CMD=(mpirun -np "$MPI_NP" abinit)
fi

inputs=(condens100_*.in condens110_*.in condens111_*.in)
if ((${#inputs[@]} == 0)); then
    echo "ERROR: No inputs found: condens100_*.in, condens110_*.in, condens111_*.in" >&2
    echo "Run this script from the directory containing the qAgate .in files." >&2
    exit 1
fi

# Keep math libraries single-threaded. MPI ranks, if requested, are controlled
# only through MPI_NP; this script never starts multiple structures in parallel.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_DYNAMIC=FALSE

mkdir -p "$RUNS_DIR"
printf 'Found %d inputs. Running ONE structure at a time with MPI_NP=%s.\n' "${#inputs[@]}" "$MPI_NP"
printf 'Output directory: %s\n' "$RUNS_DIR"
printf 'Cell expansion allowance: dilatmx=%s\n\n' "$DILATMX"

is_completed() {
    local abo="$1"
    [[ -s "$abo" ]] && grep -qi 'Calculation completed' "$abo"
}

write_csv() {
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
    re.compile(r"\betotal\s*:\s*" + num, re.IGNORECASE),
    re.compile(r"\btotal\s+energy\s*\(\s*etotal\s*\)\s*\[\s*ha\s*\]\s*=\s*" + num, re.IGNORECASE),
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
                if len(atoms) == 2:  # atom 1 = Ag, atom 2 = Nb
                    return atoms[1]
    raise ValueError(f"Could not read the second atom (Nb) from xred in {path}")


def read_energy(path):
    if not path.exists():
        return None
    content = path.read_text(errors="replace")
    # Select the last energy record by its position in the output, regardless
    # of which ABINIT output format produced it.
    found = []
    for pattern in energy_patterns:
        for match in pattern.finditer(content):
            found.append((match.start(), match.group(1)))
    if not found:
        return None
    value = max(found, key=lambda item: item[0])[1]
    return float(value.replace("D", "E").replace("d", "e"))


def minimum_image(x):
    return (x + 0.5) % 1.0 - 0.5


rows = []
for src in sorted(root.glob("condens*.in")):
    match = re.match(r"condens(100|110|111)_", src.name)
    if not match:
        continue
    direction = match.group(1)
    base = src.stem
    abo = runs_dir / base / f"{base}.abo"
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
        completed = abo.exists() and re.search(
            r"Calculation completed", abo.read_text(errors="replace"), re.IGNORECASE
        ) is not None
        rows.append({
            "direction": f"[{direction}]",
            "input": src.name,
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
            "direction": f"[{direction}]", "input": src.name,
            "eta_Nb_reduced": None, "Nb_dx_reduced": None,
            "Nb_dy_reduced": None, "Nb_dz_reduced": None,
            "energy_Ha": None, "energy_eV": None,
            "status": f"PARSE_ERROR: {exc}",
        })

if reference_energy_env:
    reference_energy = float(reference_energy_env.replace("D", "E").replace("d", "e"))
else:
    zero_energies = [
        row["energy_Ha"] for row in rows
        if row["energy_Ha"] is not None
        and row["eta_Nb_reduced"] is not None
        and abs(row["eta_Nb_reduced"]) < 1.0e-8
    ]
    reference_energy = sum(zero_energies) / len(zero_energies) if zero_energies else None

for row in rows:
    row["E0_Ha"] = reference_energy
    row["deltaE_meV"] = (
        None if row["energy_Ha"] is None or reference_energy is None
        else (row["energy_Ha"] - reference_energy) * 27.211386245988 * 1000.0
    )

fields = [
    "direction", "input", "eta_Nb_reduced", "Nb_dx_reduced", "Nb_dy_reduced",
    "Nb_dz_reduced", "energy_Ha", "energy_eV", "E0_Ha", "deltaE_meV", "status",
]
with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

ok = sum(row["status"] == "OK" for row in rows)
print(f"\nCSV updated: {csv_path} ({ok}/{len(rows)} completed and parsed)")
if reference_energy is None:
    print("No exact eta=0 reference found; E0_Ha and deltaE_meV remain blank.")
else:
    print(f"Using reference energy: {reference_energy:.12f} Ha")
PY
}

run_one() {
    local src="$1"
    local base="${src##*/}"
    base="${base%.in}"
    local direction="${base#condens}"
    direction="${direction%%_*}"
    local run_dir="$RUNS_DIR/$base"
    local run_input="$run_dir/$base.abi"
    local abo="$run_dir/$base.abo"
    local log="$run_dir/$base.log"
    local stamp

    mkdir -p "$run_dir"
    if [[ "$SKIP_COMPLETED" == "1" ]] && is_completed "$abo"; then
        echo "[$direction] SKIP $base (already completed)"
        return 0
    fi

    # Preserve failed/incomplete output for diagnosis before retrying.
    stamp="$(date +%Y%m%d_%H%M%S)"
    [[ -e "$abo" ]] && mv -- "$abo" "$abo.previous_$stamp"
    [[ -e "$log" ]] && mv -- "$log" "$log.previous_$stamp"

    # Rebuild .abi from the original qAgate geometry, avoiding duplicate blocks.
    cp -- "$src" "$run_input"
    cat >> "$run_input" <<ABINIT_INPUT

# ---------- Electronic structure settings ----------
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
dilatmx $DILATMX

# ---------- Constrained relaxation: Nb (atom 2) fixed ----------
ionmov 2
optcell 2
natfix 1
iatfix 2
ntime $NTIME
tolmxf $TOLMXF

# ---------- Output ----------
output_file "$base.abo"
outdata_prefix "$base"
tmpdata_prefix "$base"
prtden 0
prtpot 0
prtwf 0
ABINIT_INPUT

    echo "[$direction] RUN  $base"
    echo "          command: ${ABINIT_CMD[*]} $base.abi"
    local rc=0
    (cd "$run_dir" && "${ABINIT_CMD[@]}" "$base.abi" > "$base.log" 2>&1) || rc=$?

    if (( rc == 0 )) && is_completed "$abo"; then
        echo "[$direction] DONE $base"
        return 0
    fi

    echo "[$direction] FAILED $base (exit status: $rc). Stopping the batch." >&2
    echo "Last diagnostic lines from $log:" >&2
    tail -n 35 "$log" >&2 || true
    return 1
}

failed=0
for src in "${inputs[@]}"; do
    if ! run_one "$src"; then
        failed=1
        break
    fi
done

# Write/update the CSV even if the batch stopped, so completed results are kept.
write_csv

if (( failed )); then
    echo >&2
    echo "Batch stopped at the first failed calculation. Completed jobs are preserved." >&2
    echo "Fix the cause, then rerun this script: SKIP_COMPLETED=1 will skip successful .abo files." >&2
    exit 1
fi

echo
echo "All input structures completed successfully. Summary: $CSV_FILE"
echo "Individual .abo/.log files: $RUNS_DIR/<input-basename>/"
