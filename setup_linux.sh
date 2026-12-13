#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,13)))' 2>/dev/null; then
    exec "$candidate" scripts/setup.py "$@"
  fi
done
echo 'Install Python 3.10 through 3.13 and the distribution venv package, then try again.'
exit 1
