#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
pdb_code="${1:-1AKI}"
ph="${2:-7.0}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
exec python scripts/inference.py --pdb-code "$pdb_code" --pH "$ph" "$@"
