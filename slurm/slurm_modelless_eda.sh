#!/bin/bash

#SBATCH --job-name=modelless_eda
#SBATCH --output=outputs/MODELLESS_%A_%a.out
#SBATCH --error=outputs/MODELLESS_%A_%a.err

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --partition=CPU

# Parameters:
#   $1 = seed        (integer seed, e.g. 111)
#   $2 = obj_func    (objective function: onemax, deceptive3, trap5, nk)
#   $3 = n_vars      (number of variables: 20)
#   $4 = pop_size    (population size: 100)
#   $5 = n_gen       (max generations: 50)
#   $6 = local_opt   (local optimizer name)
#   $7 = max_evals   (max evaluation budget, e.g. 10000)

OUT_DIR="results/modelless_eda"
mkdir -p "$OUT_DIR" outputs

OUTPUT_FILE="${OUT_DIR}/modelless_${2}_n${3}_${6}_s${1}.json"

if [ -f "$OUTPUT_FILE" ]; then
    echo "SKIP (exists): $OUTPUT_FILE"
    exit 0
fi

echo "Executing: python3 scripts/run_modelless_eda.py $1 $2 $3 $4 $5 modelless 1.0 0.5 --max_evals $7 --local_opt $6 --output $OUTPUT_FILE"

python3 scripts/run_modelless_eda.py "$1" "$2" "$3" "$4" "$5" modelless 1.0 0.5 --max_evals "$7" --local_opt "$6" --output "$OUTPUT_FILE"
