#!/bin/bash

# Job name
#SBATCH --job-name=jt_part_struct
# Output and error files
#SBATCH --output=outputs/JT_PART_STRUCT_%A_%a.out
#SBATCH --error=outputs/JT_PART_STRUCT_%A_%a.err

# Resource requirements
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=8G
#SBATCH --partition=CPU

# Parameters (positional, matching scripts/run_jt_partial_structured_p3.py):
# $1  = problem      (Trap5, StepTrap7, HIFF, Ising, MAX3SAT)
# $2  = dim          (e.g. 20, 21, 16, 36, 64...)
# $3  = algorithm    (jt_ebna_k2, jt_ebna_bic, jt_boa, jt_lfda, jt_sartre,
#                      jt_a1_dt, jt_a2_dg, jt_a3_fast, jt_a4_mdl, jt_a5_ndg, jt_scaffold_direct,
#                      jt_vid, jt_dsmga, jt_probe, jt_dsm)
# $4  = seed         (integer RNG seed)
# $5  = eval_limit   (budget cap, e.g. 50000, 200000, 500000)
# $6  = out_dir      (output directory, default: results/jt_partial_structured_p3_comparison)
# $7  = pop_size     (optional, 'auto' or integer, default 'auto')
# $8  = mpc          (optional, '1' or '0', default '1')
# $9  = clique_size  (optional, treewidth / max clique size k: '4' or '8', default '4')
# $10 = n_cliques    (optional, number of cliques selected in partial sampling: '1' or '4', default '1')
# $11 = weighting    (optional, 'proportional', 'uniform', 'boltzmann', default 'proportional')
# $12 = fihc         (optional, '0' or '1', default '0')

PROBLEM="$1"
DIM="$2"
ALGO="$3"
SEED="$4"
BUDGET="$5"
OUT_DIR="${6:-results/jt_partial_structured_p3_comparison}"
POP_SIZE="${7:-auto}"
MPC="${8:-1}"
K="${9:-4}"
N_CLIQUES="${10:-1}"
WEIGHTING="${11:-proportional}"
FIHC="${12:-0}"

mkdir -p "$OUT_DIR" outputs

POP_TAG="$POP_SIZE"
if [ "$POP_SIZE" != "auto" ]; then
    POP_TAG="p${POP_SIZE}"
fi

MPC_TAG="mpc${MPC}"
FIHC_TAG="fihc${FIHC}"
OUTPUT_FILE="${OUT_DIR}/res_${PROBLEM}_d${DIM}_${ALGO}_s${SEED}_b${BUDGET}_${POP_TAG}_${MPC_TAG}_k${K}_c${N_CLIQUES}_${FIHC_TAG}_w${WEIGHTING}.json"

if [ -f "$OUTPUT_FILE" ]; then
    echo "[SKIP] Result already exists: $OUTPUT_FILE"
    exit 0
fi

if command -v bnd &> /dev/null; then
    echo "Executing: bnd run --cpu python scripts/run_jt_partial_structured_p3.py $PROBLEM $DIM $ALGO $SEED $BUDGET $OUT_DIR $POP_SIZE $MPC $K $N_CLIQUES $WEIGHTING $FIHC"
    bnd run --cpu python scripts/run_jt_partial_structured_p3.py "$PROBLEM" "$DIM" "$ALGO" "$SEED" "$BUDGET" "$OUT_DIR" "$POP_SIZE" "$MPC" "$K" "$N_CLIQUES" "$WEIGHTING" "$FIHC"
else
    echo "Executing: python3 scripts/run_jt_partial_structured_p3.py $PROBLEM $DIM $ALGO $SEED $BUDGET $OUT_DIR $POP_SIZE $MPC $K $N_CLIQUES $WEIGHTING $FIHC"
    python3 scripts/run_jt_partial_structured_p3.py "$PROBLEM" "$DIM" "$ALGO" "$SEED" "$BUDGET" "$OUT_DIR" "$POP_SIZE" "$MPC" "$K" "$N_CLIQUES" "$WEIGHTING" "$FIHC"
fi
