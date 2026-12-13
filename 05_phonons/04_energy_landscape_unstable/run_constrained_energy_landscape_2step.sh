#!/usr/bin/env bash
# AgNbO3 constrained energy landscape — assignment part (c)
# Two-stage relaxation for every qAgate-condensed geometry:
#   Dataset 1: relax free ions at fixed cell (optcell1=0).
#   Dataset 2: relax ions + full cell (optcell2=2), starting from dataset 1.
# Nb (atom 2) is fixed in reduced coordinates in BOTH datasets.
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
NTIME="100"
TOLMXF="5.0d-4"
DILATMX="1.10"
STRPRECON="0.1"
STRFACT="100"

# Keep the same MPI style you have been using. Override with NPROC=1 if needed.
NPROC="${NPROC:-4}"
MPIEXEC="${MPIEXEC:-mpirun}"
ABINIT="${ABINIT:-abinit}"

# New output directory: does not mix old one-step attempts with this two-step method.
RUNS_DIR="constrained_energy_landscape_2step"
CSV_FILE="energy_constrained_2step.csv"
REFERENCE_ENERGY_HA="${REFERENCE_ENERGY_HA:-}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
STOP_ON_FAILURE="${STOP_ON_FAILURE:-1}"
ONLY="${ONLY:-}"   # Optional: ONLY=condens100_08 to test one structure.
# ------------------------------------------------

if ! [[ "$NPROC" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NPROC must be a positive integer (got '$NPROC')." >&2
    exit 2
fi
if [[ "$SKIP_COMPLETED" != 0 && "$SKIP_COMPLETED" != 1 ]]; then
    echo "ERROR: SKIP_COMPLETED must be 0 or 1." >&2
    exit 2
fi
if [[ "$STOP_ON_FAILURE" != 0 && "$STOP_ON_FAILURE" != 1 ]]; then
    echo "ERROR: STOP_ON_FAILURE must be 0 or 1." >&2
    exit 2
fi
for exe in "$MPIEXEC" "$ABINIT" python3; do
    if ! command -v "$exe" >/dev/null 2>&1; then
        echo "ERROR: executable not found: $exe" >&2
        exit 2
    fi
done

inputs=(condens100_*.in condens110_*.in condens111_*.in)
if ((${#inputs[@]} == 0)); then
    echo "ERROR: No condens100_*.in / condens110_*.in / condens111_*.in files found." >&2
    echo "Run this script from the directory containing the original qAgate inputs." >&2
    exit 2
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$RUNS_DIR"

is_fully_completed() {
    local abo="$1"
    [[ -s "$abo" ]] || return 1
    grep -qi 'Calculation completed' "$abo" || return 1
    local nconv
    nconv=$(grep -ic 'gradients are converged' "$abo" 2>/dev/null || true)
    [[ "$nconv" =~ ^[0-9]+$ ]] || return 1
    (( nconv >= 2 ))
}

collect_csv() {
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
    re.compile(r"\btotal\s+energy\s*\(\s*etotal\s*\)\s*\[\s*ha\s*\]\s*=\s*" + num, re.I),
    re.compile(r"\btotal_energy\s*:\s*" + num, re.I),
    re.compile(r"\btotal\s+energy\s*\(\s*hartree\s*\)\s*=\s*" + num, re.I),
    re.compile(r"\btotal\s+energy\s*\(\s*ha\s*\)\s*=\s*" + num, re.I),
]

def read_nb_xred(path):
    lines = path.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\s*xred(?:\s|$)", line, re.I):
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
                if len(atoms) == 2:  # atom 1=Ag, atom 2=Nb
                    return atoms[1]
    raise ValueError(f"Could not read Nb xred from {path}")

def read_energy(path):
    if not path.exists():
        return None
    content = path.read_text(errors="replace")
    for pattern in energy_patterns:
        matches = pattern.findall(content)
        if matches:
            return float(matches[-1].replace("D", "E").replace("d", "e"))
    return None

def min_image(x):
    return (x + 0.5) % 1.0 - 0.5

rows = []
for src in sorted(root.glob("condens*.in")):
    m = re.match(r"condens(100|110|111)_", src.name)
    if not m:
        continue
    direction = m.group(1)
    base = src.stem
    result_dir = runs_dir / base
    abo = result_dir / f"{base}.abo"
    donefile = result_dir / f"{base}.done"
    try:
        nb = read_nb_xred(src)
        delta = [min_image(nb[j] - 0.5) for j in range(3)]
        if direction == "100":
            eta = delta[0]
        elif direction == "110":
            eta = (delta[0] + delta[1]) / math.sqrt(2.0)
        else:
            eta = (delta[0] + delta[1] + delta[2]) / math.sqrt(3.0)
        energy = read_energy(abo)
        text = abo.read_text(errors="replace") if abo.exists() else ""
        nconv = len(re.findall(r"gradients are converged", text, re.I))
        completed_marker = re.search(r"Calculation completed", text, re.I) is not None
        if completed_marker and nconv >= 2 and donefile.exists():
            status = "BOTH_STAGES_CONVERGED"
        elif completed_marker and nconv >= 2:
            status = "BOTH_STAGES_CONVERGED_CHECK_DONE_MARKER"
        elif nconv == 1:
            status = "ONLY_ONE_STAGE_CONVERGED"
        elif energy is not None:
            status = "OUTPUT_WITHOUT_TWO_STAGE_CONVERGENCE"
        else:
            status = "INCOMPLETE_OR_ENERGY_NOT_PARSED"
        rows.append({
            "direction": f"[{direction}]", "input": src.name,
            "eta_Nb_reduced": eta,
            "Nb_dx_reduced": delta[0], "Nb_dy_reduced": delta[1], "Nb_dz_reduced": delta[2],
            "energy_Ha": energy,
            "energy_eV": None if energy is None else energy * 27.211386245988,
            "n_geometry_convergences": nconv,
            "E0_Ha": None, "deltaE_meV": None, "status": status,
        })
    except Exception as exc:
        rows.append({
            "direction": f"[{direction}]", "input": src.name,
            "eta_Nb_reduced": None, "Nb_dx_reduced": None,
            "Nb_dy_reduced": None, "Nb_dz_reduced": None,
            "energy_Ha": None, "energy_eV": None,
            "n_geometry_convergences": 0, "E0_Ha": None,
            "deltaE_meV": None, "status": f"PARSE_ERROR: {exc}",
        })

if reference_energy_env:
    e0 = float(reference_energy_env.replace("D", "E").replace("d", "e"))
else:
    zeroes = [r["energy_Ha"] for r in rows
              if r["status"].startswith("BOTH_STAGES_CONVERGED")
              and r["energy_Ha"] is not None
              and r["eta_Nb_reduced"] is not None
              and abs(r["eta_Nb_reduced"]) < 1e-8]
    e0 = sum(zeroes) / len(zeroes) if zeroes else None

for r in rows:
    r["E0_Ha"] = e0
    if (r["status"].startswith("BOTH_STAGES_CONVERGED")
            and r["energy_Ha"] is not None and e0 is not None):
        r["deltaE_meV"] = (r["energy_Ha"] - e0) * 27.211386245988 * 1000.0

fields = ["direction", "input", "eta_Nb_reduced", "Nb_dx_reduced", "Nb_dy_reduced", "Nb_dz_reduced",
          "energy_Ha", "energy_eV", "n_geometry_convergences", "E0_Ha", "deltaE_meV", "status"]
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

n_ok = sum(r["status"].startswith("BOTH_STAGES_CONVERGED") for r in rows)
print(f"\nCSV updated: {csv_path} ({n_ok}/{len(rows)} with both geometry stages converged)")
if e0 is None:
    print("No exact eta=0 reference found. E0_Ha and deltaE_meV are blank.")
PY
}

printf 'Found %d qAgate inputs. Two-stage constrained relaxations.\n' "${#inputs[@]}"
printf 'ABINIT command: %s -n %s %s\n' "$MPIEXEC" "$NPROC" "$ABINIT"
printf 'Outputs: %s\n' "$RUNS_DIR"
printf 'Method: DS1 ion relaxation (optcell=0), DS2 full cell+ion relaxation (optcell=2).\n'

completed=0
skipped=0
failed=0

for src in "${inputs[@]}"; do
    base=${src##*/}
    base=${base%.in}
    case "$base" in
        condens100_*) direction="100" ;;
        condens110_*) direction="110" ;;
        condens111_*) direction="111" ;;
        *) continue ;;
    esac

    if [[ -n "$ONLY" && "$base" != "$ONLY" ]]; then
        continue
    fi

    run_dir="$RUNS_DIR/$base"
    mkdir -p "$run_dir"
    run_input="$run_dir/$base.abi"
    abo="$run_dir/$base.abo"
    log="$run_dir/$base.log"
    donefile="$run_dir/$base.done"

    if [[ "$SKIP_COMPLETED" == 1 ]] && is_fully_completed "$abo"; then
        touch "$donefile"
        echo "[$direction] SKIP $base (both geometry datasets converged)"
        skipped=$((skipped + 1))
        continue
    fi

    # Archive all files from an earlier incomplete/failed attempt, including
    # stale DS1_WFK files, so that the new two-dataset chain starts cleanly.
    if compgen -G "$run_dir/*" >/dev/null; then
        stamp=$(date +%Y%m%d_%H%M%S)
        archive_dir="$run_dir/attempts/$stamp"
        mkdir -p "$archive_dir"
        find "$run_dir" -maxdepth 1 -type f -exec mv -t "$archive_dir" -- {} +
    fi

    # Rebuild from the pristine qAgate geometry. Never append settings twice.
    cp -- "$src" "$run_input"
    cat >> "$run_input" <<ABINIT_INPUT

# ============================================================
# Common electronic settings — same as the fixed-cell landscape
# ============================================================
ndtset 2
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
# Dataset 1: relax free ionic coordinates at fixed lattice
# Nb is atom 2 and remains fixed at the qAgate reduced coordinate.
# ============================================================
ionmov1 2
optcell1 0
natfix1 1
iatfix1 2
ntime1 $NTIME
tolmxf1 $TOLMXF
prtwf1 1

# ============================================================
# Dataset 2: use relaxed coordinates and WFK from dataset 1;
# relax ions + full lattice while keeping Nb fixed.
# ============================================================
getxred2 -1
getwfk2 -1
ionmov2 2
optcell2 2
natfix2 1
iatfix2 2
ntime2 $NTIME
tolmxf2 $TOLMXF
dilatmx2 $DILATMX
strprecon2 $STRPRECON
strfact2 $STRFACT
prtwf2 0

# Output files
output_file "$base.abo"
outdata_prefix "$base"
tmpdata_prefix "$base"
prtden 0
prtpot 0
ABINIT_INPUT

    echo
    echo "[$direction] START $base"
    echo "  Input: $run_input"
    echo "  Command: $MPIEXEC -n $NPROC $ABINIT $base.abi"

    if (cd "$run_dir" && "$MPIEXEC" -n "$NPROC" "$ABINIT" "$base.abi" > "$base.log" 2>&1); then
        if is_fully_completed "$abo"; then
            touch "$donefile"
            echo "[$direction] DONE $base (both datasets reached force/stress convergence)"
            completed=$((completed + 1))
        else
            nconv=$(grep -ic 'gradients are converged' "$abo" 2>/dev/null || true)
            echo "[$direction] INCOMPLETE $base: ABINIT exited normally but found $nconv/2 geometry-convergence markers." >&2
            failed=$((failed + 1))
            collect_csv
            if [[ "$STOP_ON_FAILURE" == 1 ]]; then
                echo "Stopping at first incomplete structure. Fix/review it, then rerun with SKIP_COMPLETED=1." >&2
                exit 1
            fi
        fi
    else
        status=$?
        echo "[$direction] FAILED $base (ABINIT exit status $status). See $log and $abo." >&2
        failed=$((failed + 1))
        collect_csv
        if [[ "$STOP_ON_FAILURE" == 1 ]]; then
            echo "Stopping at first failed structure. Previous completed outputs are preserved." >&2
            exit 1
        fi
    fi
done

collect_csv
echo
echo "Finished: $completed newly completed, $skipped skipped, $failed failed/incomplete."
echo "CSV: $CSV_FILE"
echo "Outputs: $RUNS_DIR/<input-basename>/"
(( failed == 0 ))
