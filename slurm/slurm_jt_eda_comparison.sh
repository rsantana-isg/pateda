#!/bin/bash

# Job name
#SBATCH --job-name=jt_eda
# Output and error files
#SBATCH --output=outputs/JT_EDA_%A_%a.out
#SBATCH --error=outputs/JT_EDA_%A_%a.err

# Resource requirements
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=CPU

# Parameters (positional, matching scripts/run_jt_eda_comparison.py):
# $1  = problem     (Trap5, StepTrap7, HIFF, Ising, MAX3SAT)
# $2  = dim         (e.g. 20, 21, 16, 36, 64...)
# $3  = algorithm   (jt_ebna_k2, jt_ebna_bic, jt_boa, jt_lfda, jt_sartre,
#                     jt_a1_dt, jt_a2_dg, jt_a3_fast, jt_a4_mdl, jt_a5_ndg)
# $4  = seed        (integer RNG seed)
# $5  = eval_limit  (budget cap, e.g. 50000, 200000, 500000)
# $6  = out_dir     (output directory)
# $7  = pop_size    (optional, 'auto' or integer, default 'auto')
# $8  = mpc         (optional, '0' or '1', default '0')
# $9  = k           (optional, treewidth bound, default '8')
# $10 = weighting   (optional, 'proportional', 'uniform', 'boltzmann', default 'proportional')

PROBLEM="$1"
DIM="$2"
ALGO="$3"
SEED="$4"
BUDGET="$5"
OUT_DIR="${6:-results/jt_eda_comparison}"
POP_SIZE="${7:-auto}"
MPC="${8:-0}"
K="${9:-8}"
WEIGHTING="${10:-proportional}"

mkdir -p "$OUT_DIR" outputs

POP_TAG="$POP_SIZE"
if [ "$POP_SIZE" != "auto" ]; then
    POP_TAG="p${POP_SIZE}"
fi

MPC_TAG="mpc${MPC}"
OUTPUT_FILE="${OUT_DIR}/res_${PROBLEM}_d${DIM}_${ALGO}_s${SEED}_b${BUDGET}_${POP_TAG}_${MPC_TAG}_k${K}_w${WEIGHTING}.json"

if [ -f "$OUTPUT_FILE" ]; then
    echo "[SKIP] Result already exists: $OUTPUT_FILE"
    exit 0
fi

if command -v bnd &> /dev/null; then
    echo "Executing: bnd run --cpu python scripts/run_jt_eda_comparison.py $PROBLEM $DIM $ALGO $SEED $BUDGET $OUT_DIR $POP_SIZE $MPC $K $WEIGHTING"
    bnd run --cpu python scripts/run_jt_eda_comparison.py "$PROBLEM" "$DIM" "$ALGO" "$SEED" "$BUDGET" "$OUT_DIR" "$POP_SIZE" "$MPC" "$K" "$WEIGHTING"
else
    echo "Executing: python3 scripts/run_jt_eda_comparison.py $PROBLEM $DIM $ALGO $SEED $BUDGET $OUT_DIR $POP_SIZE $MPC $K $WEIGHTING"
    python3 scripts/run_jt_eda_comparison.py "$PROBLEM" "$DIM" "$ALGO" "$SEED" "$BUDGET" "$OUT_DIR" "$POP_SIZE" "$MPC" "$K" "$WEIGHTING"
fi

# Example usage:
# sbatch slurm/slurm_jt_eda_comparison.sh Trap5 20 jt_ebna_k2 1 50000 results/jt_eda_comparison auto 0 4 proportional
# sbatch slurm/slurm_jt_eda_comparison.sh HIFF 64 jt_a2_dg 1 200000 results/jt_eda_comparison auto 1 8 proportional
