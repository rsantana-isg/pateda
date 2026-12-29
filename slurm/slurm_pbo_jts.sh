#!/bin/bash

# Job name
#SBATCH --job-name=pbo_jts
# Define output and error files
#SBATCH --output=outputs/PBO_JTS_%A_%a.out
#SBATCH --error=outputs/PBO_JTS_%A_%a.err

# Resource requirements
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=CPU

# Parameters (positional, seed first):
# $1 = seed (base seed; runs seed..seed+n_runs-1)
# $2 = n_runs
# $3 = tag (jts-L.sparse_gtest-A.0.01-S.part-K.1-M.single-R.por-W.prop ...)
# $4 = fid (PBO function id, 1..25)
# $5 = dim
# $6 = pop_size
# $7 = cap_evals (hard evaluation cap; the only stop rule)
# $8 = instance (default 1)
# $9 = out_root (default results/pbo_jts_cluster)
#
# The tag fully defines the algorithm (see src/pateda/algorithms/jts.py).
# IOH folders go to $9; the stdout log of each job goes to $9/dat/ (skipped if it
# already contains "Done.").

INSTANCE="${8:-1}"
OUT_ROOT="${9:-results/pbo_jts_cluster}"
DAT_DIR="${OUT_ROOT}/dat"
mkdir -p outputs "$OUT_ROOT" "$DAT_DIR"

OUTPUT_FILE="${DAT_DIR}/results_${3}_f${4}_dim${5}_p${6}_c${7}_i${INSTANCE}_s${1}.dat"

if [ -s "$OUTPUT_FILE" ] && grep -q "Done." "$OUTPUT_FILE" 2>/dev/null; then
    echo "[SKIP] Result file already exists and completed: $OUTPUT_FILE"
    exit 0
fi

CMD="scripts/run_pbo_jts.py $1 $2 $3 $4 $5 $6 $7 $INSTANCE $OUT_ROOT"
if command -v bnd &> /dev/null; then
    echo "Executing: bnd run --cpu python $CMD > $OUTPUT_FILE"
    bnd run --cpu python $CMD > "$OUTPUT_FILE"
else
    echo "Executing: python3 $CMD > $OUTPUT_FILE"
    python3 $CMD > "$OUTPUT_FILE"
fi

# Example:
# sbatch slurm/slurm_pbo_jts.sh 1 5 jts-L.nmi-S.part-M.single-R.por-W.prop 19 64 640 64640 1 results/pbo_jts_E1a
