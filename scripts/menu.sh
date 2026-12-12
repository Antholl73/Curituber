#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "$ROOT_DIR/.venv/bin/curituber" ]]; then
  exec "$ROOT_DIR/.venv/bin/curituber" menu "$@"
fi
exec uv run --project "$ROOT_DIR" curituber menu "$@"
