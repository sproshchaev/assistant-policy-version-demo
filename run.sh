#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
report=$(python3 -B check.py)
diff -u expected.txt <(printf '%s\n' "$report")
printf '%s\n' "$report"
