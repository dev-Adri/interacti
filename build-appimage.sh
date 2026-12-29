#!/usr/bin/env bash
# Build a self-contained, no-sudo Linux x86_64 AppImage of Interacti.
#
# The image bundles a relocatable uv-managed CPython 3.12, the pinned runtime
# requirements from requirements.txt, the application, examples, docs and
# third-party licence notices. No FUSE is needed to run it:
#
#     ./Interacti-0.2.0-x86_64.AppImage --appimage-extract-and-run --help
#
set -Eeuo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$SCRIPT_DIR"

# Pinned official AppImage type 2 runtime (github.com/AppImage/type2-runtime).
# The primary URL is the immutable GitHub release asset ID (not the moving
# continuous tag); the stable 20251108 release is an explicit, separately
# SHA-256 pinned fallback used only when no runtime override is configured.
RUNTIME_URL_DEFAULT="https://api.github.com/repos/AppImage/type2-runtime/releases/assets/657374641"
RUNTIME_SHA256_DEFAULT="617aa77314d57c8b8e4fae9c3f0b35af7b30d5529cb69e98f64f92510ed98a46"
RUNTIME_FALLBACK_URL="https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64"
RUNTIME_FALLBACK_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"
RUNTIME_URL="${APPIMAGE_RUNTIME_URL:-$RUNTIME_URL_DEFAULT}"
RUNTIME_SHA256="${APPIMAGE_RUNTIME_SHA256:-$RUNTIME_SHA256_DEFAULT}"

usage() {
    cat <<'EOF'
Usage: ./build-appimage.sh [OPTIONS]

Build dist/Interacti-<version>-x86_64.AppImage and its .sha256 file.

Options:
  --version VERSION   Override the app version (default: interacti/__init__.py)
  --output PATH       Write the AppImage to PATH instead of dist/ (existing
                      non-AppImage files are never overwritten)
  --no-smoke          Skip the headless smoke tests after building
  --keep-build        Keep the staging AppDir and build intermediates
  -h, --help          Show this help and exit

Build requirements (no sudo needed):
  uv, mksquashfs (squashfs-tools), curl, sha256sum, timeout, ldd, realpath
  Network access is needed only when a pinned tool or dependency is not cached.

Environment overrides:
  APPIMAGE_RUNTIME_URL / APPIMAGE_RUNTIME_SHA256
                       Use another runtime URL, still verified against its SHA-256
  TMPDIR               Temporary directory used for smoke-test extraction

Output:
  The AppImage is a Type 2 image (official type2-runtime + SquashFS). It can be
  run without FUSE using:
      ./Interacti-0.2.0-x86_64.AppImage --appimage-extract-and-run --help

  Smoke checks (unless --no-smoke) run from a directory outside the repository:
    * --help exits successfully
    * a headless --screenshot run succeeds
    * importing a STEP file through the bundled CAD _worker.py succeeds
EOF
}

die() { printf 'build-appimage.sh: error: %s\n' "$*" >&2; exit 1; }
log() { printf '==> %s\n' "$*"; }

VERSION=""
OUTPUT=""
DO_SMOKE=1
KEEP_BUILD=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --version)
            [ "$#" -ge 2 ] || die "--version needs a value"
            VERSION=$2; shift 2 ;;
        --version=*) VERSION=${1#*=}; shift ;;
        --output)
            [ "$#" -ge 2 ] || die "--output needs a path"
            OUTPUT=$2; shift 2 ;;
        --output=*) OUTPUT=${1#*=}; shift ;;
        --no-smoke) DO_SMOKE=0; shift ;;
        --keep-build) KEEP_BUILD=1; shift ;;
        --) shift; break ;;
        -*) die "unknown option '$1' (try --help)" ;;
        *) die "unexpected argument '$1' (try --help)" ;;
    esac
done
[ "$#" -eq 0 ] || die "unexpected argument '$1' (try --help)"

if [ -z "$VERSION" ]; then
    VERSION=$(sed -n 's/^__version__[[:space:]]*=[[:space:]]*["'"'"']\([^"'"'"']*\)["'"'"'].*/\1/p' interacti/__init__.py | head -n1)
    [ -n "$VERSION" ] || die "could not read __version__ from interacti/__init__.py"
fi
case "$VERSION" in
    *[!A-Za-z0-9._+-]*) die "invalid version '$VERSION' (use letters, digits, . _ + -)" ;;
esac
[ "$(uname -s)" = "Linux" ] || die "this builder targets Linux only"
[ "$(uname -m)" = "x86_64" ] || die "this builder targets x86_64 (found $(uname -m))"

if [ -z "$OUTPUT" ]; then
    OUTPUT="$SCRIPT_DIR/dist/Interacti-${VERSION}-x86_64.AppImage"
else
    case "$OUTPUT" in
        /*) ;;
        *) OUTPUT="$SCRIPT_DIR/$OUTPUT" ;;
    esac
fi

for tool in uv mksquashfs curl sha256sum timeout ldd realpath; do
    command -v "$tool" >/dev/null 2>&1 || die "missing build tool '$tool' (try --help for requirements)"
done

# Never overwrite source files or arbitrary existing files. Only a previous
# Type 2 AppImage and its matching .sha256 sidecar may be replaced.
[ ! -L "$OUTPUT" ] || die "--output must not be a symlink: $OUTPUT"
OUTPUT=$(realpath -m -- "$OUTPUT")
[ -n "$OUTPUT" ] && [ "$OUTPUT" != "/" ] || die "invalid --output path"
[ ! -d "$OUTPUT" ] || die "--output is a directory: $OUTPUT"
OUTPUT_DIR=$(dirname -- "$OUTPUT")
OUTPUT_BASE=$(basename -- "$OUTPUT")
SHA_FILE="${OUTPUT}.sha256"
if [ -e "$OUTPUT" ]; then
    [ -f "$OUTPUT" ] || die "refusing to overwrite non-regular file: $OUTPUT"
    existing_magic=$(head -c 11 "$OUTPUT" | tail -c 3 | od -An -tx1 | tr -d ' \n')
    [ "$existing_magic" = "414902" ] || die "refusing to overwrite existing non-AppImage file: $OUTPUT"
fi
[ ! -L "$SHA_FILE" ] || die "--checksum output must not be a symlink: $SHA_FILE"
if [ -e "$SHA_FILE" ]; then
    [ -f "$SHA_FILE" ] || die "refusing to overwrite non-regular file: $SHA_FILE"
    if [ "$(wc -l < "$SHA_FILE")" -ne 1 ] || ! grep -Eq '^[0-9a-f]{64}  ' "$SHA_FILE"; then
        die "refusing to overwrite existing non-checksum file: $SHA_FILE"
    fi
fi

log "Interacti AppImage builder: version $VERSION"
log "Target: $OUTPUT"

mkdir -p "$SCRIPT_DIR/.cache"
BUILD_DIR=$(mktemp -d "$SCRIPT_DIR/.cache/appimage-build.XXXXXX")
cleanup() {
    [ -z "${FINAL_OUT_TMP:-}" ] || rm -f -- "$FINAL_OUT_TMP"
    [ -z "${FINAL_SHA_TMP:-}" ] || rm -f -- "$FINAL_SHA_TMP"
    if [ "$KEEP_BUILD" -eq 1 ]; then
        printf 'Kept build directory: %s\n' "$BUILD_DIR" >&2
    else
        rm -rf "$BUILD_DIR"
    fi
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
# 1. Portable CPython 3.12 from uv (install on demand, no system Python)
# ---------------------------------------------------------------------------
log "Locating uv-managed portable CPython 3.12"
PY=$(uv python find --no-project --resolve-links --managed-python 3.12 2>/dev/null || true)
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
    log "Installing portable CPython 3.12 with uv"
    uv python install 3.12
    PY=$(uv python find --no-project --resolve-links --managed-python 3.12)
fi
[ -x "$PY" ] || die "could not find an executable Python 3.12"
PYROOT=$(CDPATH= cd -- "$(dirname -- "$PY")/.." && pwd -P)
if [ ! -f "$PYROOT/lib/libpython3.12.so.1.0" ] && [ ! -f "$PYROOT/lib/libpython3.12.so" ]; then
    die "expected a standalone uv-managed CPython 3.12 at $PYROOT"
fi
log "Using standalone CPython: $PYROOT"

# ---------------------------------------------------------------------------
# 2. Clean dependency staging with uv from requirements.txt
# ---------------------------------------------------------------------------
VENV="$BUILD_DIR/venv"
log "Creating clean staging environment and installing requirements.txt"
uv venv --python "$PY" "$VENV" >/dev/null
uv pip install --python "$VENV/bin/python" -r "$SCRIPT_DIR/requirements.txt"

# ---------------------------------------------------------------------------
# 3. Assemble AppDir
# ---------------------------------------------------------------------------
APPDIR="$BUILD_DIR/AppDir"
PY_BUNDLE="$APPDIR/usr/lib/interacti-python"
SITE="$PY_BUNDLE/lib/python3.12/site-packages"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/1024x1024/apps" \
         "$APPDIR/usr/share/interacti" \
         "$APPDIR/usr/share/doc/interacti"

log "Copying relocatable CPython and staged packages"
cp -a "$PYROOT" "$PY_BUNDLE"
# Drop build-only pieces of the standalone interpreter.
rm -rf "$PY_BUNDLE/include" "$PY_BUNDLE/share" "$PY_BUNDLE/lib/pkgconfig"
rm -f "$PY_BUNDLE"/bin/2to3* "$PY_BUNDLE"/bin/idle3* "$PY_BUNDLE"/bin/pydoc3* \
      "$PY_BUNDLE"/bin/pip* "$PY_BUNDLE"/bin/python3-config "$PY_BUNDLE"/bin/python3.12-config
rm -rf "$PY_BUNDLE/lib/python3.12/site-packages"
cp -a "$VENV/lib/python3.12/site-packages" "$SITE"
# The virtualenv marker is not part of a relocatable bundle.
rm -f "$SITE/_virtualenv.py" "$SITE/_virtualenv.pth"

log "Copying application, examples and documentation"
"$PY_BUNDLE/bin/python3.12" -I -B - "$SCRIPT_DIR" "$APPDIR" "$SITE" <<'PYSTAGE'
import os
import shutil
import sys
from pathlib import Path

project = Path(sys.argv[1]).resolve(strict=True)
appdir = Path(sys.argv[2])
site = Path(sys.argv[3])

EXAMPLES = {
    "README.md",
    "imports/bracket_and_pins.step",
    "imports/clevis_mm.stl",
    "imports/coloured_rig.glb",
    "mixed/bracket.step",
    "mixed/lever.glb",
    "mixed_assembly.py",
    "roller_guide/README.md",
    "roller_guide/free_carriage.interacti",
    "roller_guide/generate.py",
    "roller_guide/guided_carriage.interacti",
}
DOCS = {
    "AI.md",
    "ARCHITECTURE.md",
    "MATING.md",
    "PHYSICS.md",
    "guide.md",
    "images/exoskeleton.png",
    "images/limits.png",
    "images/playground.png",
    "images/rollers.png",
}
ROOT_DOCS = {"README.md", "LICENSE", "CONTRIBUTORS.md", "requirements.txt"}


def copy_file(root, rel, dest_root):
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise SystemExit(f"unsafe staged path: {rel}")
    root_real = root.resolve(strict=True)
    src = root / rel_path
    if src.is_symlink() or not src.is_file():
        raise SystemExit(f"refusing missing or symlinked source file: {src}")
    real = src.resolve(strict=True)
    try:
        real.relative_to(root_real)
    except ValueError:
        raise SystemExit(f"source path escapes its directory: {src}")
    out = dest_root / rel_path
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)


# Application sources: only regular .py files (no caches, data files or symlink escapes).
app_root = project / "interacti"
if app_root.is_symlink() or not app_root.is_dir():
    raise SystemExit(f"missing application source directory: {app_root}")
app_root_real = app_root.resolve(strict=True)
app_dest = site / "interacti"
for dirpath, dirs, files in os.walk(app_root, followlinks=False):
    here = Path(dirpath)
    for d in list(dirs):
        if (here / d).is_symlink():
            dirs.remove(d)
    for name in sorted(files):
        src = here / name
        if src.is_symlink() or src.suffix != ".py":
            continue
        real = src.resolve(strict=True)
        try:
            real.relative_to(app_root_real)
        except ValueError:
            raise SystemExit(f"application source escapes interacti/: {src}")
        rel = src.relative_to(app_root)
        out = app_dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)

# Packaged application logo (same PNG used by the Qt window icon and desktop integration).
copy_file(app_root, "assets/logo.png", app_dest)

# Examples and documentation are explicit shipped-file allowlists only.
examples_dest = appdir / "usr/share/interacti/examples"
shutil.rmtree(examples_dest, ignore_errors=True)
for rel in sorted(EXAMPLES):
    copy_file(project / "examples", rel, examples_dest)
docs_dest = appdir / "usr/share/doc/interacti/docs"
shutil.rmtree(docs_dest, ignore_errors=True)
for rel in sorted(DOCS):
    copy_file(project / "docs", rel, docs_dest)
doc_dest = appdir / "usr/share/doc/interacti"
for rel in sorted(ROOT_DOCS):
    copy_file(project, rel, doc_dest)
PYSTAGE

# Desktop entry and icon (root AppImage metadata and standard freedesktop paths).
APP_ICON="$SCRIPT_DIR/interacti/assets/logo.png"
cp -a "$SCRIPT_DIR/packaging/interacti.desktop" "$APPDIR/interacti.desktop"
cp -a "$APP_ICON" "$APPDIR/interacti.png"
ln -sf interacti.png "$APPDIR/.DirIcon"
cp -a "$SCRIPT_DIR/packaging/interacti.desktop" "$APPDIR/usr/share/applications/interacti.desktop"
cp -a "$APP_ICON" "$APPDIR/usr/share/icons/hicolor/1024x1024/apps/interacti.png"

# ---------------------------------------------------------------------------
# 4. Prune non-runtime files, tests and unused Qt components
# ---------------------------------------------------------------------------
log "Pruning tests, caches and unused Qt modules from the bundle"
"$PY_BUNDLE/bin/python3.12" -I -B - "$SITE" <<'PYPRUNE'
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

site = Path(sys.argv[1])
pyside = site / "PySide6"
qt = pyside / "Qt"

# Remove Python caches everywhere.
for root, dirs, files in os.walk(site):
    for d in list(dirs):
        if d == "__pycache__":
            shutil.rmtree(Path(root) / d, ignore_errors=True)
            dirs.remove(d)
    for f in files:
        if f.endswith((".pyc", ".pyo")):
            try:
                (Path(root) / f).unlink()
            except OSError:
                pass

# Remove upstream test suites and type stubs; none are runtime requirements.
for root, dirs, files in os.walk(site):
    for d in list(dirs):
        if d in {"tests", "__pycache__"}:
            shutil.rmtree(Path(root) / d, ignore_errors=True)
            dirs.remove(d)
        elif Path(root, d) == site / "vtkmodules" / "test":
            shutil.rmtree(Path(root) / d, ignore_errors=True)
            dirs.remove(d)
    for f in files:
        if f.endswith(".pyi"):
            try:
                (Path(root) / f).unlink()
            except OSError:
                pass
stem = site / "vtkmodules" / "test"
if stem.exists():
    shutil.rmtree(stem, ignore_errors=True)

if pyside.is_dir():
    keep_modules = {
        "QtCore", "QtGui", "QtWidgets", "QtOpenGL", "QtOpenGLWidgets",
        "QtSvg", "QtSvgWidgets", "QtDBus", "QtNetwork", "QtConcurrent",
        "QtPrintSupport", "QtXml",
    }
    # Remove optional Qt binding modules, but keep their .dist-info so licence
    # metadata for installed distributions (including PySide6 Addons) is kept.
    for p in list(pyside.iterdir()):
        if p.is_file() and (p.name.endswith(".abi3.so") or p.name.endswith(".pyi")):
            mod = p.name.split(".", 1)[0]
            if mod not in keep_modules:
                p.unlink()
        elif p.is_file() and p.name.startswith("PySide6_") and p.suffix == ".json":
            if p.name not in {"PySide6_Essentials.json"}:
                p.unlink()
    # Remove translator resources, docs, QML, headers/tools not used by Interacti.
    for name in ("translations", "qml", "metatypes", "resources", "libexec", "doc", "include", "scripts"):
        target = qt / name
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    for name in ("support", "typesystems", "glue", "scripts", "doc", "include"):
        target = pyside / name
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    # Remove developer tool executables that some wheels put in the package root.
    for p in list(pyside.iterdir()):
        if p.is_file() and os.access(p, os.X_OK) and p.suffix not in {".so", ".py"} and ".so." not in p.name:
            p.unlink()

    plugins = qt / "plugins"
    keep_plugin_dirs = {
        "platforms", "xcbglintegrations", "wayland-decoration-client",
        "wayland-graphics-integration-client", "wayland-shell-integration",
        "imageformats", "iconengines", "platforminputcontexts", "platformthemes",
    }
    if plugins.is_dir():
        for child in list(plugins.iterdir()):
            if child.name not in keep_plugin_dirs:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink()

    # Keep only the Qt libraries needed by the retained Python modules/plugins.
    libdir = qt / "lib"
    if libdir.is_dir():
        roots = []
        for mod in keep_modules:
            for cand in pyside.glob(f"{mod}.*.so"):
                roots.append(cand)
        if plugins.is_dir():
            roots.extend(plugins.rglob("*.so*"))
        keep_libs = set()
        libdir_real = libdir.resolve()

        def add_with_symlink_targets(name):
            pending = [name]
            while pending:
                current = pending.pop()
                if current in keep_libs:
                    continue
                candidate = libdir / current
                if not candidate.exists() and not candidate.is_symlink():
                    continue
                keep_libs.add(current)
                if candidate.is_symlink():
                    try:
                        target = Path(os.readlink(candidate))
                    except OSError:
                        continue
                    if not target.is_absolute():
                        target = candidate.parent / target
                    try:
                        rel = target.resolve(strict=False).relative_to(libdir_real)
                    except (OSError, ValueError):
                        continue
                    if len(rel.parts) == 1:
                        pending.append(rel.name)

        dep_names = set()
        for root in roots:
            if not root.is_file() and not root.is_symlink():
                continue
            try:
                out = subprocess.run(["ldd", str(root)], capture_output=True, text=True, check=False).stdout
            except OSError:
                out = ""
            for line in out.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                # Collect the dependency name (first field) rather than the
                # host-resolved path, which may contain spaces and may point
                # at host Qt libraries. Example lines:
                #   libQt6Core.so.6 => /path with spaces/libQt6Core.so.6 (0x...)
                #   libQt6Core.so.6 => not found
                #   /path with spaces/libQt6Core.so.6 (0x...)
                if " => " in stripped:
                    dep = stripped.split(" => ", 1)[0].strip()
                else:
                    m = re.match(r"(.+?)\s+\(0x[0-9a-fA-F]+\)\s*$", stripped)
                    if not m:
                        continue
                    dep = Path(m.group(1)).name
                if dep:
                    dep_names.add(dep)

        # Select bundled copies by dependency name, independent of where ldd
        # resolved the host copy, and retain symlinks plus their targets.
        for dep in dep_names:
            add_with_symlink_targets(dep)
        # Also retain symlink aliases pointing at an already-selected library.
        changed = True
        while changed:
            changed = False
            for p in libdir.iterdir():
                if p.name in keep_libs or not p.is_symlink():
                    continue
                try:
                    rel = p.resolve(strict=True).relative_to(libdir_real)
                except (OSError, ValueError):
                    continue
                if len(rel.parts) == 1 and rel.name in keep_libs:
                    add_with_symlink_targets(p.name)
                    changed = True

        if roots:
            for p in list(libdir.iterdir()):
                if p.name not in keep_libs:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink()
        missing_qt = [
            name for name in ("libQt6Core", "libQt6Gui", "libQt6Widgets")
            if not any(p.name.startswith(name + ".so") for p in libdir.iterdir())
        ]
        if missing_qt:
            raise SystemExit(
                "Qt pruning dropped required bundled libraries: " + ", ".join(missing_qt)
            )
    # Remove any remaining package json metadata for gone optional components.
    for p in pyside.glob("PySide6_*.json"):
        if p.name != "PySide6_Essentials.json":
            p.unlink()

# Remove miscellaneous caches/info files that are not runtime data.
for p in site.rglob(".DS_Store"):
    p.unlink(missing_ok=True)
PYPRUNE

# ---------------------------------------------------------------------------
# 5. Third-party licensing metadata
# ---------------------------------------------------------------------------
log "Collecting third-party licence metadata"
"$PY_BUNDLE/bin/python3.12" -I -B - "$SITE" "$APPDIR/usr/share/doc/interacti" "$VERSION" <<'PYLIC'
import importlib.metadata as md
import re
import shutil
import sys
from pathlib import Path

site = Path(sys.argv[1])
docdir = Path(sys.argv[2])
version = sys.argv[3]
licdir = docdir / "licenses"
licdir.mkdir(parents=True, exist_ok=True)
patterns = re.compile(
    r"(^|/)(licen[cs]e|copying|notice|third[-_ ]party|authors|patents)([^/]*)$", re.I
)
rows = []
for dist in sorted(md.distributions(path=[str(site)]), key=lambda d: (d.metadata.get("Name") or "").lower()):
    name = dist.metadata.get("Name") or "unknown"
    ver = dist.version or ""
    lic = (dist.metadata.get("License-Expression") or dist.metadata.get("License") or
           next((c.split(" :: ")[-1] for c in (dist.metadata.get_all("Classifier") or [])
                 if c.startswith("License ::" )), "See included licence files"))
    lic = " ".join(str(lic).split())
    if len(lic) > 160:
        lic = lic[:157] + "..."
    rows.append((name, ver, lic))
    safe = re.sub(r"[^A-Za-z0-9._+-]+", "_", f"{name}-{ver}")
    dest = licdir / safe
    dest.mkdir(parents=True, exist_ok=True)
    copied = 0
    files = dist.files or []
    for item in files:
        rel = Path(str(item))
        if patterns.search(rel.as_posix()):
            src = site / rel
            if src.is_file() and src.stat().st_size <= 4_000_000:
                try:
                    out = dest / rel.name
                    if not out.exists():
                        shutil.copy2(src, out)
                        copied += 1
                except OSError:
                    pass
    # Keep at least the distribution METADATA for attribution.
    try:
        (dest / "METADATA").write_text(dist.read_text("METADATA") or "", encoding="utf-8")
    except Exception:
        pass

lines = [
    f"# Third-party notices for Interacti {version}",
    "",
    "Interacti itself is licensed under the MIT License (see ../LICENSE).",
    "This AppImage bundles the following third-party components. Their licence",
    "texts and package metadata are under `licenses/` in this directory.",
    "",
    "| Component | Version | License |",
    "| --- | --- | --- |",
]
for name, ver, lic in rows:
    lines.append(f"| {name} | {ver} | {lic.replace('|', '/')} |")
lines += [
    "",
    "Note: PySide6/Qt is bundled under LGPL v3; Open CASCADE (OCP) under",
    "LGPL 2.1 with the OCCT exception; MuJoCo under Apache 2.0. The full",
    "licence texts shipped by the wheels are reproduced in `licenses/`.",
    "",
]
(docdir / "THIRD_PARTY_NOTICES.md").write_text("\n".join(lines), encoding="utf-8")
PYLIC

# ---------------------------------------------------------------------------
# 6. AppRun / launcher and final permissions
# ---------------------------------------------------------------------------
log "Writing AppRun and desktop launcher"
cat > "$APPDIR/AppRun" <<'APPRUN'
#!/bin/sh
# Interacti AppImage entry point. Works from a mounted AppImage, an extracted
# AppDir, or with --appimage-extract-and-run (no FUSE required).
set -eu
APPDIR=${APPDIR:-$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)}
PY="$APPDIR/usr/lib/interacti-python/bin/python3.12"
QT_LIB="$APPDIR/usr/lib/interacti-python/lib/python3.12/site-packages/PySide6/Qt/lib"
QT_PLUGINS="$APPDIR/usr/lib/interacti-python/lib/python3.12/site-packages/PySide6/Qt/plugins"
export QT_PLUGIN_PATH="$QT_PLUGINS"
export QT_QPA_PLATFORM_PLUGIN_PATH="$QT_PLUGINS/platforms"
export LD_LIBRARY_PATH="$QT_LIB:$APPDIR/usr/lib/interacti-python/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_DATA_DIRS="$APPDIR/usr/share:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"

if [ "${1:-}" = "--install-desktop" ]; then
    shift
    if [ "$#" -ne 0 ]; then
        printf '%s\n' 'AppRun: --install-desktop takes no arguments' >&2
        exit 2
    fi
    exec "$PY" -I -B - "$APPDIR" <<'PYINSTALL'
import base64
import os
import sys
import tempfile
from pathlib import Path


def fail(message):
    raise SystemExit("interacti --install-desktop: " + message)


def atomic_write(path, data, mode):
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def quote_exec_arg(value):
    # First apply Desktop Entry Exec quoting, then the general string escape
    # rule (which applies before Exec quoting when the file is parsed). This
    # is why a literal backslash must appear as four backslashes and quotes,
    # backticks, dollar signs and backslashes introduced by Exec quoting must
    # have their backslash doubled again. Spaces are protected by the quotes
    # and literal percent signs are doubled so they are not taken as field codes.
    exec_quoted = []
    for char in value:
        if char == "%":
            exec_quoted.append("%%")
        elif char in '\\"`$':
            exec_quoted.append("\\" + char)
        else:
            exec_quoted.append(char)
    out = []
    for char in "".join(exec_quoted):
        if char == "\\":
            out.append("\\\\")
        elif char == "\t":
            out.append("\\t")
        elif char == "\n":
            out.append("\\n")
        elif char == "\r":
            out.append("\\r")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def render_desktop(appimage):
    encoded = base64.b64encode(appimage.encode("utf-8")).decode("ascii")
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Name=Interacti",
        "GenericName=Physics Workbench",
        "Comment=Build or import parts, connect them with joints and simulate multi-body physics experiments",
        "Exec=" + quote_exec_arg(appimage) + " %f",
        "Icon=interacti",
        "Terminal=false",
        "Categories=Graphics;Engineering;3DGraphics;",
        "Keywords=physics;simulation;CAD;MuJoCo;3D;",
        "MimeType=application/x-interacti;model/step;model/stl;model/gltf-binary;",
        "StartupNotify=true",
        "StartupWMClass=interacti",
        "X-Interacti-Managed=appimage",
        "X-Interacti-AppImage-Base64=" + encoded,
        "",
    ]
    return "\n".join(lines)


appdir = Path(sys.argv[1]).resolve()
appimage_env = os.environ.get("APPIMAGE") or os.environ.get("ARGV0") or ""
if not appimage_env:
    fail("run this command from the AppImage file, for example: ./Interacti-x86_64.AppImage --install-desktop")
if "\n" in appimage_env or "\r" in appimage_env:
    fail("the AppImage path must not contain newline characters")
appimage = os.path.abspath(appimage_env)
if not os.path.isfile(appimage) or not os.access(appimage, os.X_OK):
    fail("current AppImage path is not an executable file: " + appimage)

home_env = os.environ.get("HOME") or str(Path.home())
home = Path(home_env)
xdg_data = os.environ.get("XDG_DATA_HOME", "")
data_home = Path(xdg_data) if xdg_data and os.path.isabs(xdg_data) else home / ".local/share"
desktop_path = data_home / "applications" / "interacti.desktop"
icon_path = data_home / "icons" / "hicolor" / "512x512" / "apps" / "interacti.png"

logo = appdir / "interacti.png"
if not logo.is_file():
    logo = appdir / "usr/share/icons/hicolor/1024x1024/apps/interacti.png"
if not logo.is_file():
    fail("embedded logo is missing from the AppImage")
logo_bytes = logo.read_bytes()

wanted_desktop = render_desktop(appimage)

if desktop_path.is_symlink():
    fail("refusing to overwrite symlink desktop entry: " + str(desktop_path))
if desktop_path.exists():
    if not desktop_path.is_file():
        fail("refusing to overwrite non-regular desktop entry: " + str(desktop_path))
    try:
        existing = desktop_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        fail("cannot read existing desktop entry %s: %s" % (desktop_path, exc))
    marker = "X-Interacti-Managed=appimage\n"
    source_prefix = "X-Interacti-AppImage-Base64="
    old_source = ""
    for line in existing.splitlines():
        if line.startswith(source_prefix):
            old_source = line[len(source_prefix):]
            break
    if marker not in existing or not old_source:
        fail("refusing to overwrite unrelated desktop entry: %s" % desktop_path)
    try:
        old_path = base64.b64decode(old_source.encode("ascii"), validate=True).decode("utf-8")
    except Exception:
        fail("refusing to overwrite customized desktop entry: %s" % desktop_path)
    if existing != render_desktop(old_path):
        fail("refusing to overwrite customized desktop entry: %s" % desktop_path)

if icon_path.is_symlink():
    fail("refusing to overwrite symlink icon: " + str(icon_path))
if icon_path.exists():
    if not icon_path.is_file():
        fail("refusing to overwrite non-regular icon: " + str(icon_path))
    if icon_path.read_bytes() != logo_bytes:
        fail("refusing to overwrite existing different icon: " + str(icon_path))

if desktop_path.exists() and desktop_path.read_text(encoding="utf-8") == wanted_desktop and icon_path.exists():
    print("Interacti desktop entry is already installed at " + str(desktop_path))
else:
    atomic_write(desktop_path, wanted_desktop.encode("utf-8"), 0o644)
    atomic_write(icon_path, logo_bytes, 0o644)
    print("Installed Interacti desktop entry: " + str(desktop_path))
    print("Installed Interacti icon: " + str(icon_path))
print("Launch path: " + appimage)
PYINSTALL
fi

exec "$PY" -I -B -m interacti "$@"
APPRUN
chmod 0755 "$APPDIR/AppRun"

cat > "$APPDIR/usr/bin/interacti" <<'WRAPPER'
#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec "$HERE/../../AppRun" "$@"
WRAPPER
chmod 0755 "$APPDIR/usr/bin/interacti" "$PY_BUNDLE/bin/python3.12"
chmod 0644 "$APPDIR/interacti.desktop" "$APPDIR/interacti.png" \
      "$APPDIR/usr/share/applications/interacti.desktop" \
      "$APPDIR/usr/share/icons/hicolor/1024x1024/apps/interacti.png"

log "Removing Python caches and build leftovers from AppDir"
"$PY_BUNDLE/bin/python3.12" -I -B - "$APPDIR" <<'PYCLEAN'
import os
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
cache_dirs = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
for dirpath, dirs, files in os.walk(root):
    here = Path(dirpath)
    for d in list(dirs):
        if d in cache_dirs:
            shutil.rmtree(here / d, ignore_errors=True)
            dirs.remove(d)
    for f in files:
        if f.endswith((".pyc", ".pyo")) or f == ".DS_Store":
            try:
                (here / f).unlink()
            except OSError:
                pass

# Drop non-runtime stdlib extras shipped by the standalone CPython (Tk/idle,
# ensurepip, legacy lib2to3, pydoc data and venv); Interacti uses Qt, not Tk.
py_lib = root / "usr/lib/interacti-python/lib/python3.12"
for name in ("tkinter", "idlelib", "turtledemo", "ensurepip", "lib2to3", "pydoc_data", "venv"):
    shutil.rmtree(py_lib / name, ignore_errors=True)
for pattern in ("tcl8*", "tk8*", "itcl*", "thread*", "libtcl*", "libtk*"):
    for target in (root / "usr/lib/interacti-python/lib").glob(pattern):
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        else:
            target.unlink(missing_ok=True)
PYCLEAN

# Reproducible hash-based bytecode speeds up packaged imports without touching
# sources. Compile the application package, CPython stdlib, and the specific
# startup/physics dependencies needed by the default scene (mesh mass/collision
# data). Unrelated bundled libraries in site-packages (Qt, OCP/VTK, etc.) are
# deliberately left uncompiled, and all .py sources stay in place.
log "Precompiling reproducible bytecode for startup modules"
"$PY_BUNDLE/bin/python3.12" -I -B - "$APPDIR" "$SITE" <<'PYCOMPILE'
import importlib.util
import py_compile
import sys
from pathlib import Path

appdir = Path(sys.argv[1]).resolve()
site = Path(sys.argv[2]).resolve()
py_lib = appdir / "usr/lib/interacti-python/lib/python3.12"
app_root = (site / "interacti").resolve()
dependency_names = (
    "trimesh", "networkx", "numpy", "scipy", "mujoco", "OpenGL",
)
dependency_roots = []
for name in dependency_names:
    candidate = site / name
    if candidate.is_dir() and not candidate.is_symlink():
        root = candidate.resolve()
        if root.is_relative_to(site):
            dependency_roots.append(root)
mode = py_compile.PycInvalidationMode.UNCHECKED_HASH
skip_parts = {"test", "tests", "tools"}


def compile_tree(root, skip_site_packages=False):
    count = 0
    if not root.is_dir():
        return count
    for source in sorted(root.rglob("*.py")):
        rel = source.relative_to(root)
        if "__pycache__" in rel.parts or source.is_symlink():
            continue
        if skip_site_packages and rel.parts and rel.parts[0] == "site-packages":
            continue
        if any(part in skip_parts for part in rel.parts):
            continue
        cfile = Path(importlib.util.cache_from_source(str(source)))
        dfile = source.relative_to(appdir).as_posix()
        cfile.parent.mkdir(parents=True, exist_ok=True)
        py_compile.compile(
            str(source),
            cfile=str(cfile),
            dfile=dfile,
            doraise=True,
            optimize=0,
            invalidation_mode=mode,
        )
        count += 1
    return count


compiled = compile_tree(app_root)
compiled += compile_tree(py_lib, skip_site_packages=True)
for root in dependency_roots:
    compiled += compile_tree(root)
if compiled == 0:
    raise SystemExit("no startup modules were found to precompile")
print("Precompiled %d startup modules" % compiled)
PYCOMPILE

# Normalise permissions: directories 0755, ordinary files readable (0644).
find "$APPDIR" -type d -exec chmod 0755 {} +
find "$APPDIR" -type f ! -perm /111 -exec chmod 0644 {} +
# Shared libraries/key binaries that came from wheels stay executable where needed.
chmod 0755 "$APPDIR/AppRun" "$APPDIR/usr/bin/interacti" "$PY_BUNDLE/bin/python3.12"
if [ -L "$APPDIR/.DirIcon" ]; then :; else ln -sf interacti.png "$APPDIR/.DirIcon"; fi

# Safety checks on the staged tree before packing. Use find -print -quit (no
# pipe into grep -q, which can SIGPIPE earlier commands under pipefail).
# Bytecode is allowed only for the application, CPython stdlib and the specific
# startup dependencies under the real nested site-packages path, and every
# .pyc must match a retained .py source outside tests/tools.
"$PY_BUNDLE/bin/python3.12" -I -B - "$APPDIR" "$SITE" <<'PYCHECK'
import sys
from pathlib import Path

appdir = Path(sys.argv[1]).resolve()
site = Path(sys.argv[2]).resolve()
py_lib = appdir / "usr/lib/interacti-python/lib/python3.12"
app_root = (site / "interacti").resolve()
dependency_names = (
    "trimesh", "networkx", "numpy", "scipy", "mujoco", "OpenGL",
)
dependency_roots = tuple(
    (site / name).resolve()
    for name in dependency_names
    if (site / name).is_dir() and not (site / name).is_symlink()
)
skip_parts = {"test", "tests", "tools"}

def has_skipped_part(rel):
    return any(part in skip_parts for part in rel.parts)

def under_allowed(path):
    # Application bytecode lives under the nested site-packages/interacti path.
    # Check explicit allowed roots before the stdlib rule, because site is
    # itself inside py_lib/site-packages.
    if path.is_relative_to(app_root):
        return not has_skipped_part(path.relative_to(app_root))
    for root in dependency_roots:
        if path.is_relative_to(root):
            return not has_skipped_part(path.relative_to(root))
    if path.is_relative_to(py_lib):
        rel = path.relative_to(py_lib)
        if not rel.parts or rel.parts[0] == "site-packages":
            return False
        return not has_skipped_part(rel)
    return False

for path in sorted(appdir.rglob("*")):
    if path.suffix not in {".pyc", ".pyo"} and path.name != "__pycache__":
        continue
    if not under_allowed(path):
        raise SystemExit("unexpected Python cache in staged AppDir: %s" % path)
    if path.suffix in {".pyc", ".pyo"}:
        if len(path.name.split(".")) < 3:
            raise SystemExit("malformed bytecode filename: %s" % path)
        source = path.parent.parent / (path.name.split(".", 1)[0] + ".py")
        if not source.is_file():
            raise SystemExit("bytecode without retained source: %s" % path)
PYCHECK
test_hit=$(find "$SITE" -maxdepth 2 \
        \( -name "pytest" -o -name "pytest-*" -o -name "_pytest" -o -name "tests" \) -print -quit)
[ -z "$test_hit" ] || die "staged AppDir still contains test/dev packages: $test_hit"
abs_link=$(find "$APPDIR" -type l -lname '/*' -print -quit)
[ -z "$abs_link" ] || die "staged AppDir contains an absolute symlink: $abs_link"
broken_link=$(find "$APPDIR" -xtype l -print -quit)
[ -z "$broken_link" ] || die "staged AppDir contains a broken symlink: $broken_link"
if grep -rIlq -F -e "$SCRIPT_DIR" -e "$BUILD_DIR" "$APPDIR" 2>/dev/null; then
    die "staged AppDir contains references to the source or build directory"
fi

# ---------------------------------------------------------------------------
# 7. Pinned, SHA-256 verified AppImage Type 2 runtime
# ---------------------------------------------------------------------------
TOOLS_CACHE="$SCRIPT_DIR/.cache/appimage-tools"
mkdir -p "$TOOLS_CACHE"
log "Preparing AppImage type 2 runtime"
verify_sha() {
    local file=$1 wanted=$2 got
    got=$(sha256sum "$file" | awk '{print $1}')
    [ "$got" = "$wanted" ] || die "SHA-256 mismatch for $file: expected $wanted, got $got"
}
try_runtime() {
    local url=$1 wanted=$2 cache tmp got
    cache="$TOOLS_CACHE/runtime-x86_64-$wanted"
    if [ -f "$cache" ]; then
        verify_sha "$cache" "$wanted"
        RUNTIME_CACHE=$cache
        return 0
    fi
    tmp="$cache.part.$$"
    log "Downloading official AppImage type 2 runtime (SHA-256 pinned)"
    if ! curl -fL --retry 3 --proto '=https' --tlsv1.2 \
            -H 'Accept: application/octet-stream' -o "$tmp" "$url"; then
        rm -f "$tmp"
        return 1
    fi
    got=$(sha256sum "$tmp" | awk '{print $1}')
    if [ "$got" != "$wanted" ]; then
        printf 'build-appimage.sh: error: SHA-256 mismatch for runtime from %s: expected %s, got %s\n' \
            "$url" "$wanted" "$got" >&2
        rm -f "$tmp"
        return 1
    fi
    mv -f "$tmp" "$cache"
    RUNTIME_CACHE=$cache
    return 0
}
if ! try_runtime "$RUNTIME_URL" "$RUNTIME_SHA256"; then
    if [ -z "${APPIMAGE_RUNTIME_URL:-}" ] && [ -z "${APPIMAGE_RUNTIME_SHA256:-}" ] \
            && try_runtime "$RUNTIME_FALLBACK_URL" "$RUNTIME_FALLBACK_SHA256"; then
        log "Using stable-release fallback runtime"
    else
        die "could not download or verify runtime from $RUNTIME_URL"
    fi
fi
RUNTIME="$BUILD_DIR/runtime-x86_64"
cp "$RUNTIME_CACHE" "$RUNTIME"
chmod 0755 "$RUNTIME"

# ---------------------------------------------------------------------------
# 8. SquashFS + concatenation -> Type 2 AppImage
# ---------------------------------------------------------------------------
log "Packing AppDir with mksquashfs"
SQUASHFS="$BUILD_DIR/interacti.squashfs"
mksquashfs "$APPDIR" "$SQUASHFS" -noappend -all-root -no-xattrs -comp zstd -b 128K >/dev/null

log "Creating AppImage candidate"
CANDIDATE="$BUILD_DIR/Interacti-${VERSION}-x86_64.AppImage"
cat "$RUNTIME" "$SQUASHFS" > "$CANDIDATE"
chmod 0755 "$CANDIDATE"
# Verify the ELF header and Type 2 magic ('AI\x02' at offset 8).
magic=$(head -c 11 "$CANDIDATE" | tail -c 3 | od -An -tx1 | tr -d ' \n')
[ "$magic" = "414902" ] || die "runtime does not have AppImage Type 2 magic (got $magic)"

# ---------------------------------------------------------------------------
# 9. Repeatable no-FUSE smoke checks, run from outside the repository
# ---------------------------------------------------------------------------
if [ "$DO_SMOKE" -eq 1 ]; then
    log "Running no-FUSE smoke checks from outside the repository"
    SMOKE_ROOT=$(mktemp -d /var/tmp/interacti-appimage-smoke.XXXXXX)
    cleanup_smoke() { rm -rf "$SMOKE_ROOT"; }
    trap 'cleanup_smoke; cleanup' EXIT
    mkdir -p "$SMOKE_ROOT/work" "$SMOKE_ROOT/home" "$SMOKE_ROOT/config" \
             "$SMOKE_ROOT/cache" "$SMOKE_ROOT/data" "$SMOKE_ROOT/tmp"
    smoke_env() {
        env HOME="$SMOKE_ROOT/home" \
            XDG_CONFIG_HOME="$SMOKE_ROOT/config" \
            XDG_CACHE_HOME="$SMOKE_ROOT/cache" \
            XDG_DATA_HOME="$SMOKE_ROOT/data" \
            TMPDIR="$SMOKE_ROOT/tmp" \
            LIBGL_ALWAYS_SOFTWARE=1 \
            "$@"
    }
    check_png() {
        local file=$1
        [ -s "$file" ] || die "smoke test did not create $file"
        local sig size
        sig=$(head -c 8 "$file" | od -An -tx1 | tr -d ' \n')
        [ "$sig" = "89504e470d0a1a0a" ] || die "smoke test output is not a PNG: $file"
        size=$(stat -c%s "$file")
        [ "$size" -gt 10000 ] || die "smoke test PNG is suspiciously small ($size bytes): $file"
    }

    # --help (must not start Qt or require a display)
    (cd "$SMOKE_ROOT/work" && smoke_env timeout 90 "$CANDIDATE" --appimage-extract-and-run --help \
        > "$SMOKE_ROOT/help.out" 2> "$SMOKE_ROOT/help.err") \
        || { cat "$SMOKE_ROOT/help.err" >&2; die "--help smoke check failed"; }
    grep -q -- "--screenshot" "$SMOKE_ROOT/help.out" || die "--help output is missing options"

    # Headless screenshot of the bundled playground example.
    (cd "$SMOKE_ROOT/work" && smoke_env timeout 180 "$CANDIDATE" --appimage-extract-and-run \
        --example playground --screenshot "$SMOKE_ROOT/screenshot.png" \
        > "$SMOKE_ROOT/screenshot.log" 2>&1) \
        || { cat "$SMOKE_ROOT/screenshot.log" >&2; die "screenshot smoke check failed"; }
    check_png "$SMOKE_ROOT/screenshot.png"

    # STEP import through the bundled CAD worker (sys.executable -I), from a
    # file located and launched outside the repository.
    cp "$SCRIPT_DIR/examples/mixed/bracket.step" "$SMOKE_ROOT/work/bracket.step"
    (cd "$SMOKE_ROOT/work" && smoke_env timeout 180 "$CANDIDATE" --appimage-extract-and-run \
        --screenshot "$SMOKE_ROOT/step.png" "$SMOKE_ROOT/work/bracket.step" \
        > "$SMOKE_ROOT/step.log" 2>&1) \
        || { cat "$SMOKE_ROOT/step.log" >&2; die "STEP import smoke check failed"; }
    check_png "$SMOKE_ROOT/step.png"
    if grep -qiE "error|failed|traceback" "$SMOKE_ROOT/step.log"; then
        cat "$SMOKE_ROOT/step.log" >&2
        die "STEP import smoke log contains errors"
    fi
    log "Smoke checks passed: --help, screenshot, STEP import (no FUSE)"
fi

# Only replace an existing working build after every check has passed.
log "Writing final AppImage and SHA-256 file"
mkdir -p "$OUTPUT_DIR"
sum=$(sha256sum "$CANDIDATE" | awk '{print $1}')
FINAL_OUT_TMP="$OUTPUT_DIR/.${OUTPUT_BASE}.tmp.$$"
FINAL_SHA_TMP="$OUTPUT_DIR/.${OUTPUT_BASE}.sha256.tmp.$$"
cp "$CANDIDATE" "$FINAL_OUT_TMP"
chmod 0755 "$FINAL_OUT_TMP"
printf '%s  %s\n' "$sum" "$OUTPUT_BASE" > "$FINAL_SHA_TMP"
printf '%s  %s\n' "$sum" "$FINAL_OUT_TMP" | sha256sum -c - >/dev/null
mv -f "$FINAL_OUT_TMP" "$OUTPUT"
FINAL_OUT_TMP=""
mv -f "$FINAL_SHA_TMP" "$SHA_FILE"
FINAL_SHA_TMP=""
chmod 0755 "$OUTPUT"
(cd "$OUTPUT_DIR" && sha256sum -c "$(basename -- "$SHA_FILE")" >/dev/null)
log "Built $OUTPUT"
log "SHA-256 $SHA_FILE"

log "Done."
