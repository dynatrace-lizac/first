#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    printf 'Project interpreter not found at %s. Create the virtual environment first.\n' "$PYTHON" >&2
    exit 1
fi

exec "$PYTHON" "$SCRIPT_DIR/myLocalLLMServer.py"
