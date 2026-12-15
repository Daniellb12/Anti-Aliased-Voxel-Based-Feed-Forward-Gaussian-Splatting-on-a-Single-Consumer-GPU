#!/usr/bin/env bash
# Feed-forward baselines for Monday deadline.
# Order: [1] smoke -> official_6v for each method; [2] ACID for smoke-passers.
# No official_4v. Always exit 0 so the parent chain never aborts.
# Usage: bash scripts/run_baselines_ff.sh [method ...]
#   default methods: mvsplat pixelsplat hisplat
main() {
set +e
set -u
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF
mkdir -p reports/baselines outputs/baselines

if [[ $# -gt 0 ]]; then
  METHODS=("$@")
else
  METHODS=(mvsplat pixelsplat hisplat)
fi

PASSED_METHODS=()

smoke_and_official() {
  local method="$1"
  local log="outputs/baselines/${method}.log"
  echo ""
  echo "######################################################################"
  echo "### BASELINE: ${method} (smoke -> official_6v)"
  echo "######################################################################"
  echo "=== [${method}] 5-scene smoke (dilation only) ===" | tee "$log"
  python -u scripts/eval_baseline_ff.py --method "$method" --mode smoke --max_scenes 5 2>&1 | tee -a "$log"
  if [[ ${PIPESTATUS[0]} -ne 0 ]]; then
    local reason="smoke failed (see ${log}); official_6v and ACID skipped"
    echo "### ${method} SKIPPED: ${reason}" | tee -a "$log"
    printf '%s\n' "skipped: ${method} — ${reason}" > "outputs/baselines/${method}_skipped.txt"
    return 1
  fi
  echo "=== [${method}] official 709 RE10K 6v ===" | tee -a "$log"
  python -u scripts/eval_baseline_ff.py --method "$method" --mode official_6v 2>&1 | tee -a "$log"
  if [[ ${PIPESTATUS[0]} -ne 0 ]]; then
    echo "[${method}] official 6v FAILED (continuing; still eligible for ACID)" | tee -a "$log"
  fi
  echo "[${method}] smoke+6v done" | tee -a "$log"
  return 0
}

run_acid() {
  local method="$1"
  local log="outputs/baselines/${method}.log"
  echo ""
  echo "######################################################################"
  echo "### BASELINE ACID: ${method}"
  echo "######################################################################"
  echo "=== [${method}] ACID zero-shot 6v (match DepthSplat N=173) ===" | tee -a "$log"
  python -u scripts/eval_baseline_ff.py --method "$method" --mode acid 2>&1 | tee -a "$log"
  if [[ ${PIPESTATUS[0]} -ne 0 ]]; then
    echo "[${method}] ACID FAILED (continuing)" | tee -a "$log"
  fi
  echo "[${method}] ACID done" | tee -a "$log"
  return 0
}

for method in "${METHODS[@]}"; do
  if smoke_and_official "$method"; then
    PASSED_METHODS+=("$method")
  fi
done

echo ""
echo "=== ACID pass for methods whose smoke succeeded: ${PASSED_METHODS[*]:-(none)} ==="
for method in "${PASSED_METHODS[@]+"${PASSED_METHODS[@]}"}"; do
  run_acid "$method" || true
done

# AnySplat only when running the default full set (no explicit method args)
if [[ $# -eq 0 ]]; then
  if python -c "from eval.baselines import anysplat; raise SystemExit(0 if anysplat.describe().get('status')=='ready' else 1)"; then
    if smoke_and_official anysplat; then
      run_acid anysplat || true
    fi
  else
    echo "### AnySplat SKIPPED (not ready for Monday deadline)"
    echo "skipped: anysplat — pose-free camera alignment not wired for Monday deadline" \
      | tee outputs/baselines/anysplat_skipped.txt
  fi
fi

echo "=== FEED-FORWARD BASELINES COMPLETE (best-effort; methods=${METHODS[*]}; no 4v) ==="
return 0
}
main "$@"
exit 0
