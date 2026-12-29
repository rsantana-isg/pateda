#!/bin/bash
#SBATCH --job-name=soft_ap
#SBATCH --output=outputs/soft_ap_%A_%a.out
#SBATCH --error=outputs/soft_ap_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=CPU

# Positional parameters (match scripts/run_soft_ap_overlap.py, seed first):
# $1 SEED  $2 PROBLEM  $3 POP  $4 NGEN  $5 ALG  $6 WEIGHTING  $7 K  $8 OUT_DIR
# PROBLEM is <name>-<arg>: ovtrap5-61, trap5-60, ising-SG_100_1, sat-uf100-01
SEED=$1; PROBLEM=$2; POP=$3; NGEN=$4; ALG=$5
WEIGHTING="${6:-proportional}"
K="${7:-8}"
OUT_DIR="${8:-results/soft_ap_overlap}"

mkdir -p "$OUT_DIR" outputs

# Output name encodes all parameters; skip if the run is already complete.
OUTPUT="${OUT_DIR}/sap_${PROBLEM}_${ALG}_pop${POP}_g${NGEN}_w${WEIGHTING}_k${K}_s${SEED}.dat"
if [ -f "$OUTPUT" ] && grep -q "^RESULT," "$OUTPUT"; then
    echo "[SKIP] $OUTPUT"
    exit 0
fi

# Node information (useful when comparing run times)
echo "Node: $(hostname)" > "$OUTPUT.tmp"

# Same convention as the other pateda SLURM scripts: run inside the project's bnd
# (Apptainer + uv) environment when available, so the system/user-site Python
# (e.g. ~/.local/lib/python3.9) is never used.
CMD="scripts/run_soft_ap_overlap.py $SEED $PROBLEM $POP $NGEN $ALG $WEIGHTING $K"
if command -v bnd &> /dev/null; then
    echo "Executing: bnd run --cpu python $CMD"
    bnd run --cpu python $CMD >> "$OUTPUT.tmp"
else
    echo "Executing: python3 $CMD"
    python3 $CMD >> "$OUTPUT.tmp"
fi
STATUS=$?

# Keep the output only if the run produced its RESULT line (idempotent re-runs)
if [ $STATUS -eq 0 ] && grep -q "^RESULT," "$OUTPUT.tmp"; then
    mv "$OUTPUT.tmp" "$OUTPUT"
else
    echo "[FAILED] exit status $STATUS; partial output kept in $OUTPUT.tmp" >&2
    exit 1
fi

# Example:
# sbatch slurm/slurm_soft_ap_overlap.sh 111 ovtrap5-61 12200 100 apsoft_graph proportional 8 results/soft_ap_overlap
