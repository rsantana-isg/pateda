#!/bin/bash

# Job name
#SBATCH --job-name=mnfda_scl
# Define output and error files
#SBATCH --output=outputs/MNFDA_SCL_%A_%a.out
#SBATCH --error=outputs/MNFDA_SCL_%A_%a.err

# Resource requirements
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=4G
#SBATCH --partition=CPU

# Parameters (seed first, matching scripts/run_mnfda_scaling_pbo.py):
# $1 = seed (base seed; runs seed..seed+n_runs-1)
# $2 = n_runs
# $3 = algorithm  (MNFDA_k9, MNFDA_ABP_a80, MNFDA_AMI_a60, MNFDA_ARC, MNFDA_ARCS, ...)
# $4 = fid        (PBO function id, 1..25)
# $5 = dim        (16, 64, 625)
# $6 = pop_size
# $7 = n_gen
# $8 = sel_ratio  (truncation selection ratio)

# Output filename encodes all parameters (self-describing results)
OUTPUT_FILE="results_mnfda_scaling_${3}_f${4}_dim${5}_${6}_${7}_${8}_${1}.dat"

# Skip if already done (idempotent, safe to re-launch).
if [ -f "$OUTPUT_FILE" ]; then
    exit 0
fi

if command -v bnd &> /dev/null; then
    echo "Executing: bnd run --cpu python scripts/run_mnfda_scaling_pbo.py $1 $2 $3 $4 $5 $6 $7 $8 > $OUTPUT_FILE"
    bnd run --cpu python scripts/run_mnfda_scaling_pbo.py $1 $2 $3 $4 $5 $6 $7 $8 > "$OUTPUT_FILE"
else
    echo "Executing: python3 scripts/run_mnfda_scaling_pbo.py $1 $2 $3 $4 $5 $6 $7 $8 > $OUTPUT_FILE"
    python3 scripts/run_mnfda_scaling_pbo.py $1 $2 $3 $4 $5 $6 $7 $8 > "$OUTPUT_FILE"
fi

# Example usage:
# sbatch slurm/slurm_mnfda_scaling.sh 1 5 MNFDA_ABP_a80 18 64  200  50  0.5
# sbatch slurm/slurm_mnfda_scaling.sh 1 1 MNFDA_ARC     18 625 1000 100 0.5
# sbatch slurm/slurm_mnfda_scaling.sh 1 5 MNFDA_k9      18 64  200  50  0.5
