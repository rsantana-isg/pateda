#!/usr/bin/env python3
"""Pre-flight checks for a PyPI release (works for bayes_nets and pateda).

Usage (from the repository root):

    python3 scripts/prepare_release.py 0.4.0            # checks + local build
    python3 scripts/prepare_release.py 0.4.0 --no-build # checks only (fast)

It never pushes, tags or uploads anything.  It verifies that

  * the working tree is clean and you are on ``main``;
  * the version you pass equals ``__version__`` and the tag does not exist yet;
  * the changelog has an entry for the version;
  * the sdist and the pure-Python fallback wheel build, pass ``twine check``, and
    contain what they should (extension sources in the sdist, no binaries, no
    compiled files in the pure wheel);

and then prints the exact commands that make the release.  Compiled wheels are
built by the GitHub workflow (cibuildwheel), not here.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout.strip()


def fail(msg):
    print(f"  FAIL: {msg}")
    sys.exit(1)


def ok(msg):
    print(f"  ok:   {msg}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_build = "--no-build" in sys.argv
    if len(args) != 1 or not re.fullmatch(r"\d+\.\d+\.\d+", args[0]):
        sys.exit(__doc__)
    version = args[0]
    root = run(["git", "rev-parse", "--show-toplevel"])
    os.chdir(root)

    pyproject = open("pyproject.toml").read()
    pkg = re.search(r'^name\s*=\s*"([^"]+)"', pyproject, re.M).group(1)
    pkg_dir = "src/pateda" if os.path.isdir("src/pateda") else pkg
    init = open(os.path.join(pkg_dir, "__init__.py")).read()
    file_version = re.search(r'__version__\s*=\s*"([^"]+)"', init).group(1)
    env_var = "PATEDA_NO_BUILD_EXT" if pkg == "pateda" else "BAYES_NETS_NO_BUILD_EXT"
    marker = ("_accelerated/c_mutual_info.pyx" if pkg == "pateda"
              else "_native/_kernels.pyx")
    print(f"Releasing {pkg} {version}\n")

    print("Git state")
    if run(["git", "status", "--porcelain"]):
        fail("working tree not clean (commit or stash first)")
    ok("working tree clean")
    branch = run(["git", "branch", "--show-current"])
    if branch != "main":
        fail(f"on branch '{branch}', expected main")
    ok("on main")
    if f"v{version}" in run(["git", "tag"]).split():
        fail(f"tag v{version} already exists")
    ok(f"tag v{version} is free")

    print("Version and changelog")
    if file_version != version:
        fail(f"__version__ is {file_version}, not {version}")
    ok(f"__version__ == {version}")
    log = open("CHANGELOG.md").read() if os.path.exists("CHANGELOG.md") else ""
    if not re.search(rf"^##\s*\[?{re.escape(version)}\]?", log, re.M):
        fail(f"CHANGELOG.md has no '## [{version}]' heading")
    ok("changelog entry present")

    if not no_build:
        print("Local build (sdist + pure wheel)")
        out = tempfile.mkdtemp(prefix="release_")
        try:
            # throw-away virtual environment: never touches the system / user Python
            # (which is "externally managed" on Debian/Ubuntu)
            venv = os.path.join(out, ".venv")
            subprocess.run([sys.executable, "-m", "venv", venv], check=True)
            py = os.path.join(venv, "bin", "python")
            subprocess.run([py, "-m", "pip", "install", "-q", "build", "twine"], check=True)
            dist = os.path.join(out, "dist")
            # Build from the COMMITTED tree only (git archive HEAD), like CI does from a clean
            # checkout: local dev builds (*.so in src/, build/) are never packed into the
            # wheel, and the tracked Cython-generated .c files in the working tree are not
            # rewritten by the build.
            src = os.path.join(out, "src")
            os.makedirs(src)
            tar = subprocess.run(["git", "archive", "HEAD"], check=True, capture_output=True).stdout
            subprocess.run(["tar", "-x", "-C", src], input=tar, check=True)
            subprocess.run([py, "-m", "build", "--sdist", "--outdir", dist], check=True,
                           capture_output=True, cwd=src)
            env = dict(os.environ, **{env_var: "1"})
            subprocess.run([py, "-m", "build", "--wheel", "--outdir", dist], check=True,
                           capture_output=True, env=env, cwd=src)
            subprocess.run([py, "-m", "twine", "check"] + glob.glob(dist + "/*"),
                           check=True, capture_output=True)
            ok("twine check passed")
            sdist = glob.glob(dist + "/*.tar.gz")
            wheels = glob.glob(dist + "/*.whl")
            if len(sdist) != 1 or len(wheels) != 1:
                fail(f"expected 1 sdist + 1 wheel, got {sdist} {wheels}")
            names = tarfile.open(sdist[0]).getnames()
            if not any(n.endswith(marker) for n in names):
                fail(f"sdist lacks {marker}")
            if any(n.endswith((".so", ".pyd")) for n in names):
                fail("sdist contains compiled binaries")
            ok("sdist has extension sources and no binaries")
            if not wheels[0].endswith("-py3-none-any.whl"):
                fail(f"pure wheel has wrong tag: {os.path.basename(wheels[0])}")
            if any(n.endswith((".so", ".pyd")) for n in zipfile.ZipFile(wheels[0]).namelist()):
                fail("pure wheel contains compiled files")
            ok("pure wheel is py3-none-any with no compiled files")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    print(f"""
All checks passed.  To release (in this order):

  1. git push origin main
  2. wait for the 'tests' workflow on main to be green
  3. dry run of the build, no upload (optional but recommended):
       gh workflow run publish.yml --ref main && gh run watch
  4. publish (creates the tag v{version}; the workflow builds all wheels and uploads):
       gh release create v{version} --title "{pkg} {version}" --generate-notes
  5. gh run watch    # the 'publish' job runs only if every build job succeeded
  6. verify:  python3 -m venv /tmp/v && /tmp/v/bin/pip install {pkg}=={version} && /tmp/v/bin/python -c "import {pkg}; print({pkg}.__version__)"
""")


if __name__ == "__main__":
    main()
