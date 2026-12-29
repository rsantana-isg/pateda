#!/bin/bash

# Job name
#SBATCH --job-name=pbo_scaffold
# Define output and error files
#SBATCH --output=outputs/PBO_SCAFFOLD_%A_%a.out
#SBATCH --error=outputs/PBO_SCAFFOLD_%A_%a.err

# Resource requirements
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=CPU

# Parameters (seed first, matching scripts/run_pbo_scaffold_comparison.py):
# $1 = seed (base seed; runs seed..seed+n_runs-1)
# $2 = n_runs
# $3 = algorithm (jt_scaffold_direct, jt_scaffold_accumbp_gtest, p3, gomea, ...)
# $4 = fid (PBO function id, 1..25)
# $5 = dim (16, 64, 100)
# $6 = pop_size (10n or 50n)
# $7 = n_gen (100)
# $8 = sel_ratio (truncation selection ratio, default 0.5)

OUT_DIR="results/pbo_scaffold_cluster"
mkdir -p outputs "$OUT_DIR"

# Output filename encodes all parameters (saved directly inside results directory)
OUTPUT_FILE="${OUT_DIR}/results_pbo_scaffold_${3}_f${4}_dim${5}_p${6}_g${7}_s${1}.dat"

# Skip only if already finished successfully (idempotent, safe to re-launch).
# Requires the file to be non-empty and contain the 'Done.' completion line.
if [ -s "$OUTPUT_FILE" ] && grep -q "Done." "$OUTPUT_FILE" 2>/dev/null; then
    echo "[SKIP] Result file already exists and completed: $OUTPUT_FILE"
    exit 0
fi

if command -v bnd &> /dev/null; then
    echo "Executing: bnd run --cpu python scripts/run_pbo_scaffold_comparison.py $1 $2 $3 $4 $5 $6 $7 ${8:-0.5} > $OUTPUT_FILE"
    bnd run --cpu python scripts/run_pbo_scaffold_comparison.py $1 $2 $3 $4 $5 $6 $7 ${8:-0.5} > "$OUTPUT_FILE"
else
    echo "Executing: python3 scripts/run_pbo_scaffold_comparison.py $1 $2 $3 $4 $5 $6 $7 ${8:-0.5} > $OUTPUT_FILE"
    python3 scripts/run_pbo_scaffold_comparison.py $1 $2 $3 $4 $5 $6 $7 ${8:-0.5} > "$OUTPUT_FILE"
fi

# Example usage:
# sbatch slurm/slurm_pbo_scaffold.sh 1 5 jt_scaffold_accumbp_gtest 19 100 1000 100 0.5
# sbatch slurm/slurm_pbo_scaffold.sh 1 5 p3 19 100 1000 100 0.5
# sbatch slurm/slurm_pbo_scaffold.sh 1 5 gomea 19 100 1000 100 0.5
