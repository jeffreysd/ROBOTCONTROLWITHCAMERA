#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_BASE="${ROOT_DIR}/runtime_records/test_outputs/hmi_acceptance_runs"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  python3 "${ROOT_DIR}/scripts/hmi_acceptance_jog_movel.py" --help
  exit 0
fi

if [[ "${1:-}" != "" && "${1:0:2}" != "--" ]]; then
  OUT_BASE="$1"
  shift
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_BASE}/${STAMP}"
mkdir -p "${OUT_DIR}"

echo "[acceptance] out_dir=${OUT_DIR}"
python3 "${ROOT_DIR}/scripts/hmi_acceptance_jog_movel.py" --out-dir "${OUT_DIR}" "$@"
