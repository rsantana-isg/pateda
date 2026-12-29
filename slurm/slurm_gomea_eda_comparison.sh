#!/bin/bash

# Job name
#SBATCH --job-name=gom_eda
# Output and error files
#SBATCH --output=outputs/GOMEDA_%A_%a.out
#SBATCH --error=outputs/GOMEDA_%A_%a.err

# Resource requirements
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=CPU

# Parameters (positional, matching scripts/run_gomea_eda_comparison.py):
# $1 = problem      (Trap5, StepTrap7, HIFF, Ising, MAX3SAT)
# $2 = dim          (e.g. 20, 21, 16, 36, 64...)
# $3 = algorithm    (gom_univ, gom_bmp, gom_lt, gom_flt, gom_slt, umda, tree, mk_eda, mnfda, mnfdag, mnfdag_r, bounded_bn, k2, bic)
# $4 = seed         (integer RNG seed)
# $5 = eval_limit   (budget cap, e.g. 50000, 200000, 500000)
# $6 = out_dir      (output directory, e.g. results/gomea_eda_comparison)
# $7 = pop_size     (optional, 'auto' or integer, default 'auto')
# $8 = fihc         (optional, '0' or '1', default '0')
# $9 = weighting    (optional, 'proportional', 'uniform', 'boltzmann', default 'proportional')

PROBLEM="$1"
DIM="$2"
ALGO="$3"
SEED="$4"
BUDGET="$5"
OUT_DIR="${6:-results/gomea_eda_comparison}"
POP_SIZE="${7:-auto}"
FIHC="${8:-0}"
WEIGHTING="${9:-proportional}"

mkdir -p "$OUT_DIR" outputs

POP_TAG="$POP_SIZE"
if [ "$POP_SIZE" != "auto" ]; then
    POP_TAG="p${POP_SIZE}"
fi

OUTPUT_FILE="${OUT_DIR}/res_${PROBLEM}_d${DIM}_${ALGO}_s${SEED}_b${BUDGET}_${POP_TAG}_fihc${FIHC}_w${WEIGHTING}.json"

if [ -f "$OUTPUT_FILE" ]; then
    echo "[SKIP] Result already exists: $OUTPUT_FILE"
    exit 0
fi

if command -v bnd &> /dev/null; then
    echo "Executing: bnd run --cpu python scripts/run_gomea_eda_comparison.py $PROBLEM $DIM $ALGO $SEED $BUDGET $OUT_DIR $POP_SIZE $FIHC $WEIGHTING"
    bnd run --cpu python scripts/run_gomea_eda_comparison.py "$PROBLEM" "$DIM" "$ALGO" "$SEED" "$BUDGET" "$OUT_DIR" "$POP_SIZE" "$FIHC" "$WEIGHTING"
else
    echo "Executing: python3 scripts/run_gomea_eda_comparison.py $PROBLEM $DIM $ALGO $SEED $BUDGET $OUT_DIR $POP_SIZE $FIHC $WEIGHTING"
    python3 scripts/run_gomea_eda_comparison.py "$PROBLEM" "$DIM" "$ALGO" "$SEED" "$BUDGET" "$OUT_DIR" "$POP_SIZE" "$FIHC" "$WEIGHTING"
fi

# Example usage:
# sbatch slurm/slurm_gomea_eda_comparison.sh Trap5 20 gom_lt 1 50000 results/gomea_eda_comparison auto 0 proportional
# sbatch slurm/slurm_gomea_eda_comparison.sh Trap5 20 tree 1 50000 results/gomea_eda_comparison auto 0 proportional
