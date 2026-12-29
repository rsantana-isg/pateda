"""
Build configuration for PATEDA compiled C/Cython extensions.
"""
import os
import sys
import numpy as np
from setuptools import setup, Extension

try:
    from Cython.Build import cythonize
    USE_CYTHON = True
except ImportError:
    USE_CYTHON = False

extra_compile_args = []
extra_link_args = []

# ``-march=native`` produces binaries that raise SIGILL on CPUs older than the
# build machine, so it is strictly opt-in for local source builds:
#     PATEDA_NATIVE_ARCH=1 pip install -e .
# Wheels and default builds use portable code generation.
_native = ["-march=native"] if os.environ.get("PATEDA_NATIVE_ARCH", "0") == "1" else []

if sys.platform.startswith("win"):
    extra_compile_args = ["/O2", "/openmp"]
    extra_link_args = []
elif sys.platform.startswith("darwin"):
    # Apple clang has no OpenMP by default; the extensions use prange only
    # when OpenMP is available at build time.
    extra_compile_args = ["-O3"] + _native
    extra_link_args = []
else:
    # Linux (GCC / Clang)
    extra_compile_args = ["-O3", "-fopenmp", "-fPIC"] + _native
    extra_link_args = ["-fopenmp"]


def make_extension(name, pyx_path):
    """Create an Extension object if the source file exists."""
    src_file = pyx_path if USE_CYTHON else pyx_path.replace(".pyx", ".c")
    if not os.path.exists(pyx_path) and not os.path.exists(pyx_path.replace(".pyx", ".c")):
        return None
    return Extension(
        name=name,
        sources=[src_file],
        include_dirs=[
            np.get_include(),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "pateda", "_accelerated")),
        ],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
    )


candidate_extensions = [
    ("pateda._accelerated.c_mutual_info", "src/pateda/_accelerated/c_mutual_info.pyx"),
    ("pateda._accelerated.c_marginal_prob", "src/pateda/_accelerated/c_marginal_prob.pyx"),
    ("pateda._accelerated.c_gibbs", "src/pateda/_accelerated/c_gibbs.pyx"),
    ("pateda._accelerated.c_fda_sampling", "src/pateda/_accelerated/c_fda_sampling.pyx"),
    ("pateda._accelerated.c_pareto", "src/pateda/_accelerated/c_pareto.pyx"),
    ("pateda._accelerated.c_tournament", "src/pateda/_accelerated/c_tournament.pyx"),
    ("pateda._accelerated.c_local_search", "src/pateda/_accelerated/c_local_search.pyx"),
    ("pateda._accelerated.c_problems", "src/pateda/_accelerated/c_problems.pyx"),
    ("pateda._accelerated.c_ktree", "src/pateda/_accelerated/c_ktree.pyx"),
    ("pateda._accelerated.c_variable_interaction", "src/pateda/_accelerated/c_variable_interaction.pyx"),
]

import shutil
import subprocess

def _has_working_compiler():
    candidates = [os.environ.get("CC"), "cc", "gcc", "clang"]
    for comp in candidates:
        if comp and shutil.which(comp):
            try:
                res = subprocess.run(
                    [comp, "--version"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if res.returncode == 0:
                    return True
            except Exception:
                pass
    return False

# Detect if a working C compiler is available
has_compiler = _has_working_compiler()

# Allow disabling C extension building via environment variable
force_no_build = os.environ.get("PATEDA_NO_BUILD_EXT", "0") == "1"
explicit_build = any(arg in sys.argv for arg in ("build_ext", "build_clib"))

if (not has_compiler or force_no_build) and not explicit_build:
    if not has_compiler:
        print(
            "INFO [setup.py]: No C compiler ('cc'/'gcc') found in environment. "
            "Skipping compilation of Cython extensions. "
            "Pre-compiled .so files or pure Python fallbacks will be used."
        )
    ext_modules = []
else:
    extensions = [
        ext for name, pyx in candidate_extensions
        if (ext := make_extension(name, pyx)) is not None
    ]

    if USE_CYTHON and extensions:
        ext_modules = cythonize(
            extensions,
            compiler_directives={
                "language_level": "3",
                "boundscheck": False,
                "wraparound": False,
                "initializedcheck": False,
                "cdivision": True,
                "embedsignature": True,
            },
        )
    else:
        ext_modules = extensions

setup(ext_modules=ext_modules)

