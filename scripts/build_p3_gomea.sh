#!/usr/bin/env bash
# Build P3 (standalone executable + libp3.so bridge) and GOMEA (Cython extensions).
#
# Usage:
#   bash scripts/build_p3_gomea.sh                     # local environment
#   bnd run --devel bash scripts/build_p3_gomea.sh     # bnd cluster container
#
set -euo pipefail

PYTHON="${PYTHON:-python3}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Building P3 and GOMEA ==="
echo "  Python:    $($PYTHON --version)"
echo "  Repo root: $REPO_ROOT"
echo

# 1. Build P3 standalone binary (Release/P3)
echo "[1/4] Building P3 standalone binary (Release/P3)..."
P3_DIR="$REPO_ROOT/external_code/P3_Code/FastEfficientP3-master"
make -C "$P3_DIR/Release" P3
echo "  P3 binary: OK ($P3_DIR/Release/P3)"

# 2. Build P3 shared library with callback bridge (libp3.so)
echo "[2/4] Building P3 shared library bridge (libp3.so)..."
cd "$P3_DIR"
if [ ! -f "src/p3_bridge.cpp" ]; then
  echo "  Creating src/p3_bridge.cpp bridge code..."
  mkdir -p src
  cat << 'EOF' > src/p3_bridge.cpp
#include "Configuration.h"
#include "Evaluation.h"
#include "MiddleLayer.h"
#include "Pyramid.h"
#include "Util.h"
#include <vector>
#include <memory>
#include <iostream>

using std::vector;
using std::shared_ptr;

class CallbackEvaluator : public Evaluator {
 public:
  typedef double (*EvalCallback)(const int* bits, int length, void* user_data);
  EvalCallback cb;
  void* user_data;
  int length;

  CallbackEvaluator(EvalCallback cb, void* user_data, int length)
      : cb(cb), user_data(user_data), length(length) {}

  float evaluate(const vector<bool>& solution) override {
    std::vector<int> bits(solution.size());
    for (size_t i = 0; i < solution.size(); ++i) {
      bits[i] = solution[i] ? 1 : 0;
    }
    return (float)cb(bits.data(), (int)bits.size(), user_data);
  }
};

extern "C" {
  void run_p3_callback(
      const char* default_cfg_path,
      const char* p3_cfg_path,
      int length,
      int seed,
      int eval_limit,
      double fitness_limit,
      double (*eval_cb)(const int* bits, int length, void* user_data),
      void* user_data,
      double* out_best_fitness,
      int* out_evaluations
  ) {
    Configuration config;
    if (default_cfg_path && default_cfg_path[0]) {
      config.parse((char*)default_cfg_path);
    }
    if (p3_cfg_path && p3_cfg_path[0]) {
      config.parse((char*)p3_cfg_path);
    }

    config.set<int>("length", length);
    config.set<int>("eval_limit", eval_limit);
    config.set<float>("fitness_limit", (float)fitness_limit);
    config.set<int>("seed", seed);

    Random rand(seed);
    shared_ptr<Evaluator> actual_problem = std::make_shared<CallbackEvaluator>(eval_cb, user_data, length);
    shared_ptr<Middle_Layer> recorder(new Middle_Layer(config, actual_problem));
    recorder->results.start_clock();
    auto optimizer = Pyramid::create(rand, std::static_pointer_cast<Evaluator>(recorder), config);

    bool improvement_possible = true;
    while (recorder->best_fitness < fitness_limit && recorder->evaluations < (size_t)eval_limit && improvement_possible) {
      improvement_possible = optimizer->iterate();
    }
    *out_best_fitness = recorder->best_fitness;
    *out_evaluations = (int)recorder->evaluations;
  }
}
EOF
fi

g++ -O3 -fPIC -shared -std=c++11 -Isrc \
  src/Configuration.cpp src/Evaluation.cpp src/Experiments.cpp src/HBOA.cpp \
  src/HillCimb.cpp src/LTGA.cpp src/LambdaLambda.cpp src/MiddleLayer.cpp \
  src/OptimizationCollection.cpp src/Popless.cpp src/Population.cpp \
  src/Pyramid.cpp src/RandomRestartHC.cpp src/Record.cpp src/Util.cpp \
  src/p3_bridge.cpp -o libp3.so
echo "  libp3.so:  OK ($P3_DIR/libp3.so)"

# 3. Build GOMEA Cython extensions
echo "[3/4] Building GOMEA Cython extensions..."
GOMEA_DIR="$REPO_ROOT/external_code/GOMEA-dev"
cd "$GOMEA_DIR"
$PYTHON setup.py build_ext --inplace
# Register with pip if possible (inside bnd or venv)
$PYTHON -m pip install -e . --no-build-isolation --no-deps 2>/dev/null || \
  $PYTHON -m pip install -e . --no-build-isolation --no-deps --break-system-packages 2>/dev/null || true
echo "  GOMEA:     OK (compiled in-place in $GOMEA_DIR)"

# 4. Verify builds
echo "[4/4] Verifying installations..."
cd "$REPO_ROOT"
$PYTHON -c "
import os, sys, ctypes
so_path = '$P3_DIR/libp3.so'
assert os.path.exists(so_path), f'Missing {so_path}'
lib = ctypes.CDLL(so_path)
print('  [x] P3 libp3.so loaded successfully')

bin_path = '$P3_DIR/Release/P3'
assert os.path.isfile(bin_path) and os.access(bin_path, os.X_OK), f'Missing {bin_path}'
print('  [x] P3 executable verified')

sys.path.insert(0, '$GOMEA_DIR')
import gomea
print('  [x] gomea imported successfully from:', gomea.__file__)
"

echo
echo "=== P3 and GOMEA Build Complete ==="
