#!/usr/bin/env bash
set -euo pipefail

NO_LAUNCH=0
for arg in "$@"; do
  case "$arg" in
    --no-launch) NO_LAUNCH=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: ./install.sh [--no-launch]" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required (version 3.10+)." >&2
  exit 1
fi

python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Error: Python 3.10+ is required (found {sys.version.split()[0]}).")
print(f"Using Python {sys.version.split()[0]}")
PY

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment (.venv)..."
  python3 -m venv .venv
fi

VENV_PY="$SCRIPT_DIR/.venv/bin/python"
VENV_PIP="$SCRIPT_DIR/.venv/bin/pip"

echo "Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip >/dev/null

echo "Installing JARVIS OS..."
if ! "$VENV_PIP" install -e ".[all]"; then
  echo "Optional system audio/desktop extras failed; trying .[browser,comms]..."
  if ! "$VENV_PIP" install -e ".[browser,comms]"; then
    echo "Falling back to core JARVIS OS package..."
    "$VENV_PIP" install -e .
  fi
fi

echo "Installing Playwright Chromium (optional browser automation)..."
"$VENV_PY" -m playwright install chromium || true

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "Created .env from .env.example (no manual editing required — configure inside the HUD!)."
fi

echo ""
echo "JARVIS OS installation complete!"
if [ "$NO_LAUNCH" -eq 1 ]; then
  echo "Run '$SCRIPT_DIR/.venv/bin/jarvis ui' anytime to launch the HUD."
  exit 0
fi

echo "Launching JARVIS OS HUD..."
exec "$SCRIPT_DIR/.venv/bin/jarvis" ui
