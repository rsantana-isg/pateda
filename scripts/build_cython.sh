#!/usr/bin/env bash
# Build all Cython/C extensions for pateda and bayes_nets.
#
# Compiles in-place for the active Python version (3.11 or 3.12).
# Run this once per environment before launching experiments.
#
# Usage:
#   bash scripts/build_cython.sh                        # uses python3 from PATH
#   PYTHON=python3.11 bash scripts/build_cython.sh      # explicit interpreter
#   bnd run --devel bash scripts/build_cython.sh        # inside bnd devel container (with gcc)
set -euo pipefail

PYTHON="${PYTHON:-python3}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Building Cython extensions ==="
echo "  Python:    $($PYTHON --version)"
echo "  Repo root: $REPO_ROOT"
echo

# --- 1. pateda extensions (c_ktree, c_gibbs, c_mutual_info, ...) ---
echo "[1/3] Building pateda extensions..."
cd "$REPO_ROOT"
$PYTHON setup.py build_ext --inplace 2>&1 | tail -5
echo "  Done."

# --- 2. bayes_nets extensions (_kernels: pairwise_mi, ancestral_sample, ...) ---
# Try several strategies to locate bayes_nets source directory:
#   a) BN_DIR environment variable (explicit override)
#   b) editable install: ask pip/importlib for the source path
#   c) known relative path from local development layout
BN_DIR="${BN_DIR:-}"

if [ -z "$BN_DIR" ]; then
    # Try to find it via Python importlib (works for editable installs)
    BN_DIR=$($PYTHON -c "
import importlib.util, os
spec = importlib.util.find_spec('bayes_nets')
if spec and spec.origin:
    pkg_dir = os.path.dirname(spec.origin)
    # editable installs: package lives inside repo, setup.py is one level up
    candidate = os.path.dirname(pkg_dir)
    if os.path.isfile(os.path.join(candidate, 'setup.py')):
        print(candidate)
" 2>/dev/null || true)
fi

if [ -z "$BN_DIR" ]; then
    # Fallback: known relative path for local development
    candidate="$REPO_ROOT/../../../N160_Bayes_Nets_EDAs/github/edas_bayes_nets"
    if [ -d "$candidate" ]; then
        BN_DIR="$candidate"
    fi
fi

if [ -n "$BN_DIR" ] && [ -d "$BN_DIR" ] && [ -f "$BN_DIR/setup.py" ]; then
    echo "[2/3] Building bayes_nets extensions in $BN_DIR ..."
    cd "$BN_DIR"
    $PYTHON setup.py build_ext --inplace 2>&1 | tail -5
    echo "  Done."
else
    echo "[2/3] bayes_nets source directory not found — skipping Cython build."
    echo "  To build manually:  cd /path/to/edas_bayes_nets && $PYTHON setup.py build_ext --inplace"
    echo "  Or set BN_DIR:      BN_DIR=/path/to/edas_bayes_nets bash scripts/build_cython.sh"
fi

# --- 3. Verify ---
echo "[3/3] Verifying extensions..."
cd "$REPO_ROOT"
$PYTHON -c "
from pateda._accelerated import (
    c_mutual_info, c_marginal_prob, c_gibbs, c_ktree,
    c_fda_sampling, c_tournament, c_pareto, c_problems, c_local_search,
    c_variable_interaction,
)
mods = {
    'c_mutual_info': c_mutual_info, 'c_marginal_prob': c_marginal_prob,
    'c_gibbs': c_gibbs, 'c_ktree': c_ktree,
    'c_fda_sampling': c_fda_sampling, 'c_tournament': c_tournament,
    'c_pareto': c_pareto, 'c_problems': c_problems,
    'c_local_search': c_local_search,
    'c_variable_interaction': c_variable_interaction,
}
for name, mod in mods.items():
    ok = mod is not None
    print(f'  pateda.{name}: {\"OK\" if ok else \"MISSING\"}')

try:
    from bayes_nets._native import HAVE_NATIVE
    print(f'  bayes_nets._native: {\"OK\" if HAVE_NATIVE else \"FALLBACK (pure Python)\"}')
except ImportError:
    print('  bayes_nets._native: NOT INSTALLED')

from pateda.sampling.bayesian_network import _bn_ancestral_sample
print(f'  ancestral_sample (Cython): {\"OK\" if _bn_ancestral_sample is not None else \"FALLBACK\"}')
"

echo
echo "=== Build complete ==="
