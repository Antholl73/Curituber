#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$ROOT_DIR/.venv/bin/curituber" ]]; then
  if command -v uv >/dev/null 2>&1; then
    (cd "$ROOT_DIR" && uv sync)
  else
    "$ROOT_DIR/scripts/install.sh" --no-bin
  fi
fi
exec "$ROOT_DIR/.venv/bin/curituber" menu "$@"
