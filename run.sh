#!/usr/bin/env bash
# Starts Interacti. The first run creates a private environment in .venv (needs internet once).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PY=.venv/bin/python
if ! [ -x "$PY" ] || ! [ .venv/.interacti-ready -nt requirements.txt ]; then
  echo "Checking the Interacti environment…"
  if ! [ -x "$PY" ]; then
    if command -v uv >/dev/null; then uv venv --python 3.12 --seed .venv
    else
      for c in python3.12 python3.13 ""; do
        [ -n "$c" ] || { echo "Python 3.12 or 3.13 is required (or install 'uv')." >&2; exit 1; }
        command -v "$c" >/dev/null && { "$c" -m venv .venv; break; }
      done
    fi
  fi
  # An environment that already has the right versions needs no download.
  if ! "$PY" -I - requirements.txt <<'CHECK'
import sys
from importlib.metadata import PackageNotFoundError, version
try:
    wanted = [line.strip().split("==") for line in open(sys.argv[1]) if "==" in line]
    sys.exit(any(version(name) != number for name, number in wanted))
except PackageNotFoundError:
    sys.exit(1)
CHECK
  then
    echo "Downloading libraries (once, about 2 GB on disk)…"
    "$PY" -m pip install --disable-pip-version-check -r requirements.txt
  fi
  touch .venv/.interacti-ready
fi
exec "$PY" -m interacti "$@"
