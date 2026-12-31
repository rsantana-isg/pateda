# Releasing pateda to PyPI

The whole release is driven by one workflow, `.github/workflows/publish.yml`. It builds the
compiled manylinux wheels (CPython 3.10-3.12, x86_64 and aarch64), one pure-Python fallback wheel
(`py3-none-any`) and the sdist, checks them, and uploads them with PyPI Trusted Publishing. Nothing
is uploaded unless every build job succeeded and the run was started by a version tag.

**Order matters:** `pateda` depends on `bayes_nets`. If `pateda` needs a newer `bayes_nets`, release
`bayes_nets` first (see its own `RELEASING.md`) and raise the pin in `pyproject.toml`.

## Steps

1. **Bump the version** in `src/pateda/__init__.py` (the only place) and add a
   `## [X.Y.Z] - date` heading to `CHANGELOG.md`.
2. **Commit** the change on `main`.
3. **Pre-flight check** (never pushes or uploads anything):
   ```bash
   python3 scripts/prepare_release.py X.Y.Z
   ```
   It checks the clean tree, branch, free tag, version and changelog, builds the sdist and the
   pure wheel, runs `twine check`, and prints the commands below with the version filled in.
4. `git push origin main`, then wait for the **tests** workflow to be green.
5. **Dry run** (optional, recommended for any change to packaging): Actions -> *Publish pateda to
   PyPI* -> *Run workflow*, or `gh workflow run publish.yml --ref main && gh run watch`. It builds
   and verifies everything and does **not** publish.
6. **Release:** `gh release create vX.Y.Z --title "pateda X.Y.Z" --generate-notes`
   (or *Releases -> Draft a new release* on GitHub with tag `vX.Y.Z`). This creates the tag and
   starts the workflow; `gh run watch` follows it.
7. **Verify** in a clean environment:
   ```bash
   python3 -m venv /tmp/v && /tmp/v/bin/pip install pateda==X.Y.Z
   /tmp/v/bin/python -c "import pateda; print(pateda.__version__); print(pateda.acceleration_summary())"
   ```
   On Linux x86_64/aarch64 with Python 3.10-3.12 the summary must list all extensions as loaded;
   elsewhere pip installs the pure fallback wheel and the package runs without the C extensions.

## If something goes wrong

* A build job fails: nothing is published; fix, push, and create a new tag only after deleting the
  failed one (`git push --delete origin vX.Y.Z && git tag -d vX.Y.Z && gh release delete vX.Y.Z`).
* PyPI never accepts the same version twice. If a bad version was published, *yank* it on PyPI
  and release `X.Y.(Z+1)`.
* One-time PyPI setup (already done): Trusted Publisher for project `pateda`, owner
  `rsantana-isg`, repository `pateda`, workflow `publish.yml`, environment `pypi`.
