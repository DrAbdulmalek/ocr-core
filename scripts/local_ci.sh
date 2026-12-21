#!/usr/bin/env bash
# Local substitute for the unavailable GitHub Actions checks.
# Does not download models, process documents, modify data, or push anything.
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "ERROR: run this script inside an ocr-core Git checkout." >&2
  exit 2
}
cd "$ROOT"

BASE="origin/main"
INSTALL_DEPS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base)
      [[ $# -ge 2 ]] || { echo "ERROR: --base requires a git ref." >&2; exit 2; }
      BASE="$2"; shift 2 ;;
    --install-deps)
      INSTALL_DEPS=1; shift ;;
    -h|--help)
      cat <<'HELP'
Usage: scripts/local_ci.sh [--base REF] [--install-deps]

Runs local validation gates:
  1. Python compile check
  2. Secret scan of committed PR diff and tracked working-tree changes
  3. Contract-version guard against BASE
  4. Full pytest suite
  5. Ruff lint

No dependencies are installed unless --install-deps is explicitly supplied.
The optional install uses project dev/preprocess/benchmark/golden extras; it
does not install PaddleOCR, download model weights, or access document data.

Examples:
  scripts/local_ci.sh --base origin/main
  scripts/local_ci.sh --base origin/main --install-deps
HELP
      exit 0 ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2 ;;
  esac
done

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required." >&2; exit 2; }
command -v git >/dev/null 2>&1 || { echo "ERROR: git is required." >&2; exit 2; }
git rev-parse --verify "${BASE}^{commit}" >/dev/null 2>&1 || {
  echo "ERROR: base ref '${BASE}' is unavailable; fetch it or pass --base <commit>." >&2
  exit 2
}

if [[ "$INSTALL_DEPS" -eq 1 ]]; then
  python3 -m pip install -e ".[dev,preprocess,benchmarks,golden]"
fi

python3 -m pytest --version >/dev/null 2>&1 || {
  echo "ERROR: pytest is missing. Run with --install-deps or install the dev extra." >&2
  exit 2
}
command -v ruff >/dev/null 2>&1 || {
  echo "ERROR: ruff is missing. Run with --install-deps or install the dev extra." >&2
  exit 2
}

echo "[1/5] Python compile check"
python3 -m compileall -q src tests

echo "[2/5] Secret gate: committed branch diff"
git diff --no-ext-diff --unified=0 "${BASE}...HEAD" |
  python3 scripts/scan_diff_secrets.py

echo "[3/5] Secret gate: tracked working-tree changes"
git diff --no-ext-diff --unified=0 HEAD |
  python3 scripts/scan_diff_secrets.py

echo "[4/5] Contract guard"
BASE_SHA="$(git rev-parse "${BASE}^{commit}")"
python3 scripts/ci/contract_guard.py --base "$BASE_SHA"

echo "[5/5] Full tests and lint"
python3 -m pytest -q
ruff check src tests

echo "LOCAL CI: PASS — all configured gates completed on this checkout."
