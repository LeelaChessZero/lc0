#!/usr/bin/env bash
#
# Finds fast lc0 settings for the HIP backend on the local AMD GPU. Written
# for the Radeon Instinct MI50 (gfx906), but works for any GPU and network.
#
#   scripts/tune_hip.sh <network file> [lc0 binary]
#
# 1. backendbench: raw network throughput for each batch size, and lc0's own
#    recommendation of a minibatch size per time control.
# 2. benchmark: real searches (nodes/second) for several batch sizes, with and
#    without multi_stream, then graph capture and residual block fusing off
#    for the best of them. The best settings are printed at the end.
#
# The lc0 binary defaults to the one scripts/build_hip.sh builds.
#
# Environment:
#   BACKEND      hip-fp16 (default), hip or hip-auto.
#   GPU          GPU index (default: 0).
#   OPT_BATCHES  Batch sizes to search with (default: "0 32 64 96 128 192 256";
#                0 means the backend's own choice).
#   MOVETIME     Search time per position in ms (default: 3000).
#   POSITIONS    Number of benchmark positions, 1-34 (default: 6).
#   BATCHES      backendbench batches per size (default: 40).
#   MAX_BATCH    Largest backendbench batch size (default: 512).
#   EXTRA_OPTS   Backend options added to every run, e.g. graph_capture=false
#                if lc0 fails while capturing HIP graphs at network load.
#   OUTDIR       Where the logs go (default: tune-hip-<date-time>).

set -euo pipefail

WEIGHTS=${1:?"usage: $0 <network file> [lc0 binary]"}
LC0=${2:-$(dirname -- "$0")/../build/hip-${AMD_GFX:-gfx906}/lc0}
BACKEND=${BACKEND:-hip-fp16}
GPU=${GPU:-0}
OPT_BATCHES=${OPT_BATCHES:-"0 32 64 96 128 192 256"}
MOVETIME=${MOVETIME:-3000}
POSITIONS=${POSITIONS:-6}
BATCHES=${BATCHES:-40}
MAX_BATCH=${MAX_BATCH:-512}
EXTRA_OPTS=${EXTRA_OPTS:-}
OUTDIR=${OUTDIR:-tune-hip-$(date +%Y%m%d-%H%M%S)}

if [ ! -x "${LC0}" ]; then
  echo "lc0 binary not found at ${LC0}; pass its path as second argument." >&2
  exit 1
fi
if [ ! -f "${WEIGHTS}" ]; then
  echo "Network file ${WEIGHTS} not found." >&2
  exit 1
fi

mkdir -p "${OUTDIR}"
SUMMARY="${OUTDIR}/summary.txt"
: >"${SUMMARY}"

if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi >"${OUTDIR}/rocm-smi.txt" 2>&1 || true
fi

echo "== Network throughput per batch size (backendbench)"
"${LC0}" backendbench --weights="${WEIGHTS}" --backend="${BACKEND}" \
  --backend-opts="gpu=${GPU}${EXTRA_OPTS:+,${EXTRA_OPTS}}" \
  --start-batch-size=8 --batch-step=8 \
  --max-batch-size="${MAX_BATCH}" --batches="${BATCHES}" \
  --header-only-once --clippy 2>&1 | tee "${OUTDIR}/backendbench.log"

BEST_NPS=0
BEST_THREADS=""
BEST_OPTS=""
BEST_ALL_OPTS=""

# run_benchmark <label> <threads> <backend options>
run_benchmark() {
  local label=$1 threads=$2 opts=$3
  local log="${OUTDIR}/benchmark-${label}.log"
  local all_opts="${opts}${EXTRA_OPTS:+${opts:+,}${EXTRA_OPTS}}"
  "${LC0}" benchmark --weights="${WEIGHTS}" --backend="${BACKEND}" \
    --backend-opts="gpu=${GPU}${all_opts:+,${all_opts}}" \
    --threads="${threads}" --num-positions="${POSITIONS}" \
    --movetime="${MOVETIME}" >"${log}" 2>&1 || true
  local nps
  nps=$(sed -n 's/^Nodes\/second *: *//p' "${log}" | tail -n 1)
  printf '%-28s threads=%s  backend-opts=%-48s nps=%s\n' "${label}" \
    "${threads}" "${all_opts:-(default)}" "${nps:-failed, see ${log}}" |
    tee -a "${SUMMARY}"
  if [ -n "${nps}" ] && [ "${nps}" -gt "${BEST_NPS}" ]; then
    BEST_NPS=${nps}
    BEST_THREADS=${threads}
    BEST_OPTS=${opts}
    BEST_ALL_OPTS=${all_opts}
  fi
}

echo
echo "== Search speed (benchmark, ${POSITIONS} positions x ${MOVETIME} ms)"
for batch in ${OPT_BATCHES}; do
  # opt_batch sets the minibatch size lc0 searches with and the batch sizes
  # whose graphs are captured when the network is loaded.
  opts=""
  [ "${batch}" -gt 0 ] && opts="opt_batch=${batch}"
  run_benchmark "batch-${batch}" 2 "${opts}"
  run_benchmark "batch-${batch}-multistream" 3 \
    "${opts:+${opts},}multi_stream=true"
done

if [ -n "${BEST_THREADS}" ]; then
  echo
  echo "== Variations of the best setting so far"
  if [[ "${EXTRA_OPTS}" != *graph_capture* ]]; then
    run_benchmark "best-no-graphs" "${BEST_THREADS}" \
      "${BEST_OPTS:+${BEST_OPTS},}graph_capture=false"
  fi
  if [[ "${EXTRA_OPTS}" != *res_block_fusing* ]]; then
    run_benchmark "best-no-res-block-fusing" "${BEST_THREADS}" \
      "${BEST_OPTS:+${BEST_OPTS},}res_block_fusing=false"
  fi
fi

echo
if [ -n "${BEST_THREADS}" ]; then
  echo "Fastest: ${BEST_NPS} nodes/second with --threads=${BEST_THREADS}" \
    "${BEST_ALL_OPTS:+--backend-opts=${BEST_ALL_OPTS}}" | tee -a "${SUMMARY}"
  echo "In a chess GUI set Threads=${BEST_THREADS} and" \
    "BackendOptions=${BEST_ALL_OPTS:-(empty)}."
  echo "Larger batches give more nodes/second but search a bit less"
  echo "selectively; for fast time controls prefer the backendbench"
  echo "recommendation above."
else
  echo "No benchmark finished; see the logs in ${OUTDIR}."
fi
echo "Logs: ${OUTDIR}"
