# Change to the release workflow (pateda 0.4.0)

Date: 2026-12-29. Files: `publish.yml` (rewritten), `tests.yml` (new).
Not yet run on GitHub: it was validated only as YAML and by building a wheel
locally.

## What changed
Before: one job ran `python -m build` and uploaded one pure-Python wheel
(`py3-none-any`) plus the sdist.
Now `publish.yml` has four jobs in one file:
1. `wheels`: `cibuildwheel` builds manylinux wheels for cp310, cp311, cp312 on
   `x86_64` and `aarch64` (6 wheels; `CIBW_ARCHS_LINUX` explicitly pins the
   target architecture so `ubuntu-latest` does not also build 32-bit `i686`
   wheels), bundling the OpenMP runtime, and smoke-tests each one (all 10
   compiled extensions load, `OMP_NUM_THREADS=1` and `SLURM_CPUS_PER_TASK=1`
   each give 1 thread).
2. `sdist`: builds the source distribution and checks that it contains the
   `.pyx` sources, no compiled `.so` binaries, and no GNBG data.
3. `verify`: `needs: [wheels, sdist]`; runs on both tag pushes **and** manual
   `workflow_dispatch` dry runs. Downloads all artifacts, checks that exactly
   6 wheels and 1 sdist are present, runs `python -m twine check dist/*` under
   `actions/setup-python@v5`, and on `refs/tags/v*` verifies that the tag
   version matches `dist/pateda-<version>.tar.gz`.
4. `publish`: `needs: [verify]`; runs only on `refs/tags/v*` and uploads the
   verified distributions with the same Trusted Publishing step as before.

Trigger (tag `v*`), workflow filename (`publish.yml`) and environment (`pypi`)
are unchanged, so the PyPI Trusted Publisher needs no reconfiguration.
`tests.yml` is separate: it runs on pushes and pull requests only and never
publishes.

## Why
The 0.3.0 pure wheel had none of the compiled extensions (10-100x slower, e.g.
39 s vs ~3 s for UMDA at n=1802). Compiled code needs one wheel per Python
version and CPU type, which a single `python -m build` cannot produce.
`pyproject.toml` pins `numpy>=2.0` in `[build-system].requires` so compiled
wheels use the NumPy 2 C API (ABI-compatible with both NumPy 1.x and NumPy 2.x
at runtime) and `setuptools>=77.0.3` for PEP 639 license metadata.
A first attempt used a second workflow (`wheels.yml`) started by the same tag;
the two ran at the same time and `publish` could upload before the wheels
existed. Merging them with `needs:` removes that race.

## Risks when you publish
- **Untested on GitHub.** The first tag push is the first real run. Do a dry run
  first: Actions -> "Publish pateda to PyPI" -> Run workflow (builds, uploads
  artifacts, and runs `verify`, never publishes), and inspect the artifacts.
- **PyPI versions are immutable.** If a bad release goes out you must bump the
  version; you cannot overwrite it. Dry-run before tagging.
- **Slower release:** compiling 6 wheels takes ~10-20 min instead of ~1 min.
- **aarch64 runner** (`ubuntu-24.04-arm`) availability depends on your GitHub
  plan/repo visibility (free for public repositories; private repos need larger
  runners enabled). If that job cannot start, remove the `ubuntu-24.04-arm`
  entry from the matrix and change `-eq 6` to `-eq 3` in the `verify` job.
- **Wheel-count guard:** `verify` fails if the artifact count is not exactly
  6 wheels and 1 sdist. This is deliberate, but it must be edited if you change
  the Python or architecture matrix.
- **Fail-fast:** if any wheel fails its smoke test, nothing is published.
- **Pinned action versions** (`cibuildwheel@v2.21`, artifact actions v4) can
  change behaviour or be retired; check them if a run fails oddly.
- **Tag-vs-version guard:** `__version__` is `0.4.0`. Pushing any `v*` tag
  triggers the workflow, and `verify` fails before publishing unless the tag
  matches `v<__version__>` (e.g. `v0.4.0`). Avoid pushing pre-release or test
  tags matching `v*` with a matching `__version__` unless you intend to publish.
- **macOS/Windows:** no wheels are built; those users compile from the sdist or
  use the pure-Python fallback (a one-time warning explains this).

## Going back
Before committing this change, restore the old file with:
`git checkout -- .github/workflows/publish.yml`.
After committing, restore from the previous commit with:
`git show <pre-0.4.0-commit>:.github/workflows/publish.yml > .github/workflows/publish.yml`
(or `git revert`). It publishes a pure-Python wheel again (slow fallbacks, no
compiled extensions).

## Note: manylinux image (added after the v0.4.1 release run)

The first tag run failed in the cp310 test environment: pip tried to build
Pillow (a matplotlib dependency) from source because the default
`manylinux2014` image (glibc 2.17) has no compatible Pillow wheel.
`publish.yml` now sets `CIBW_MANYLINUX_{X86_64,AARCH64}_IMAGE: manylinux_2_28`.
Consequence: wheels are tagged `manylinux_2_28`, so systems with glibc < 2.28
(CentOS 7, Ubuntu 18.04) install from the sdist instead.

## Note: pure-Python fallback wheel (added before the 0.4.1 release)

Releases up to 0.3.x shipped a pure-Python wheel that installed on every
platform. With only compiled Linux wheels plus an sdist, macOS/Windows users and
Linux systems with glibc < 2.28 would have had to compile from source. The
workflow now also builds one `py3-none-any` wheel (`PATEDA_NO_BUILD_EXT=1`), in a
new `purewheel` job.

- pip always prefers a compatible compiled wheel (more specific tag); the pure
  wheel is used only where no compiled wheel matches. It never conflicts with them.
- Job order is unchanged: `wheels`, `purewheel`, `sdist` -> `verify` -> `publish`
  (tag only). `verify` now expects exactly 6 compiled + 1 pure wheel + 1 sdist,
  and, for a tag push, that all 7 wheels carry the tagged version.
- The pure wheel is installed in a clean venv and must report all 10
  extensions as pure-Python fallbacks.
- Also fixed: `! cmd` lines never fail a step under `bash -e`, so the old
  "sdist has no .so / no GNBG" checks did not enforce anything. They are now
  explicit `if ...; then exit 1; fi` tests.
- Risk: on an unsupported platform pip silently installs the slow pure wheel
  instead of failing; users see this only through the acceleration warning
  (silence with `PATEDA_SILENCE_C_EXT_WARNING=1`).
