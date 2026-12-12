#!/usr/bin/env bash
#
# Finds fast lc0 settings for the HIP backend on the local AMD GPU. Written
# for the Radeon Instinct MI50 (gfx906), but works for any GPU and network.
#
#   scripts/tune_hip.sh <network file>... [lc0 binary]
#
# For each network, one after the other:
# 1. backendbench: raw network throughput for each batch size, and lc0's own
#    recommendation of a minibatch size per time control.
# 2. benchmark: real searches (nodes/second) for several batch sizes, with and
#    without multi_stream, then graph capture and residual block fusing off
#    for the best of them. The best settings are printed at the end.
#
# The lc0 binary is the last argument if that is a program rather than a
# network file, else $LC0, else the first of build/hip-<gfx>/lc0 (the default
# of scripts/build_hip.sh), build/amd/lc0 and build/release/lc0 that exists.
#
# Environment:
#   BACKEND      hip-fp16 (default), hip or hip-auto.
#   GPU          GPU index (default: 0).
#   OPT_BATCHES  Batch sizes to search with
#                (default: "0 64 128 192 256 320 384"; 0 means the backend's
#                own choice).
#   MOVETIME     Search time per position in ms (default: 3000).
#   POSITIONS    Number of benchmark positions, 1-34 (default: 6).
#   BATCHES      backendbench batches per size (default: 20).
#   BATCH_STEP   backendbench batch size step (default: 16).
#   MAX_BATCH    Largest backendbench batch size (default: 512).
#   EXTRA_OPTS   Backend options added to every run, e.g. graph_capture=false
#                if lc0 fails while capturing HIP graphs at network load.
#   OUTDIR       Where the logs go, one directory per network
#                (default: tune-hip-<date-time>).

set -euo pipefail

usage() {
  echo "usage: $0 <network file>... [lc0 binary]" >&2
  exit 1
}
[ $# -ge 1 ] || usage

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

# Network files are .pb.gz (gzip) files; anything else is not one.
is_network() {
  case "$1" in
    *.pb.gz | *.pb | *.gz | *.onnx) return 0 ;;
  esac
  [ "$(head -c 2 -- "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n')" = "1f8b" ]
}

NETWORKS=("$@")
LAST=${NETWORKS[$((${#NETWORKS[@]} - 1))]}
if [ ${#NETWORKS[@]} -ge 2 ] && [ -f "${LAST}" ] && [ -x "${LAST}" ] &&
  ! is_network "${LAST}"; then
  LC0=${LAST}
  unset "NETWORKS[$((${#NETWORKS[@]} - 1))]"
fi

if [ -z "${LC0:-}" ]; then
  # The most recently built one, if there are several.
  for candidate in "${ROOT}/build/hip-${AMD_GFX:-gfx906}/lc0" \
    "${ROOT}/build/amd/lc0" "${ROOT}/build/release/lc0"; do
    if [ -f "${candidate}" ] && [ -x "${candidate}" ] &&
      { [ -z "${LC0:-}" ] || [ "${candidate}" -nt "${LC0}" ]; }; then
      LC0=${candidate}
    fi
  done
fi
if [ -z "${LC0:-}" ] || [ ! -f "${LC0}" ] || [ ! -x "${LC0}" ] ||
  is_network "${LC0}"; then
  echo "No lc0 binary found: pass its path as last argument or in LC0." >&2
  exit 1
fi

for weights in "${NETWORKS[@]}"; do
  if [ ! -f "${weights}" ]; then
    echo "Network file ${weights} not found." >&2
    exit 1
  fi
done

BACKEND=${BACKEND:-hip-fp16}
GPU=${GPU:-0}
OPT_BATCHES=${OPT_BATCHES:-"0 64 128 192 256 320 384"}
MOVETIME=${MOVETIME:-3000}
POSITIONS=${POSITIONS:-6}
BATCHES=${BATCHES:-20}
BATCH_STEP=${BATCH_STEP:-16}
MAX_BATCH=${MAX_BATCH:-512}
EXTRA_OPTS=${EXTRA_OPTS:-}
OUTDIR=${OUTDIR:-tune-hip-$(date +%Y%m%d-%H%M%S)}

mkdir -p "${OUTDIR}"
OVERVIEW="${OUTDIR}/overview.txt"
: >"${OVERVIEW}"
echo "lc0: ${LC0}"
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi >"${OUTDIR}/rocm-smi.txt" 2>&1 || true
fi

# run_benchmark <label> <threads> <backend options>; uses WEIGHTS, NET_DIR.
run_benchmark() {
  local label=$1 threads=$2 opts=$3
  local log="${NET_DIR}/benchmark-${label}.log"
  local all_opts="${opts}${EXTRA_OPTS:+${opts:+,}${EXTRA_OPTS}}"
  "${LC0}" benchmark --weights="${WEIGHTS}" --backend="${BACKEND}" \
    --backend-opts="gpu=${GPU}${all_opts:+,${all_opts}}" \
    --threads="${threads}" --num-positions="${POSITIONS}" \
    --movetime="${MOVETIME}" >"${log}" 2>&1 || true
  local nps
  nps=$(sed -n 's/^Nodes\/second *: *//p' "${log}" | tail -n 1)
  printf '%-28s threads=%s  backend-opts=%-48s nps=%s\n' "${label}" \
    "${threads}" "${all_opts:-(default)}" "${nps:-failed, see ${log}}" |
    tee -a "${NET_DIR}/summary.txt"
  if [ -n "${nps}" ] && [ "${nps}" -gt "${BEST_NPS}" ]; then
    BEST_NPS=${nps}
    BEST_THREADS=${threads}
    BEST_OPTS=${opts}
    BEST_ALL_OPTS=${all_opts}
  fi
}

# tune_network <network file>
tune_network() {
  WEIGHTS=$1
  local name
  name=$(basename -- "${WEIGHTS}")
  name=${name%.gz}
  name=${name%.pb}
  NET_DIR="${OUTDIR}/${name}"
  local n=2
  while [ -e "${NET_DIR}" ]; do
    NET_DIR="${OUTDIR}/${name}-$((n++))"
  done
  mkdir -p "${NET_DIR}"
  : >"${NET_DIR}/summary.txt"
  BEST_NPS=0
  BEST_THREADS=""
  BEST_OPTS=""
  BEST_ALL_OPTS=""

  echo
  echo "######## ${WEIGHTS}"
  echo "== Network throughput per batch size (backendbench)"
  "${LC0}" backendbench --weights="${WEIGHTS}" --backend="${BACKEND}" \
    --backend-opts="gpu=${GPU}${EXTRA_OPTS:+,${EXTRA_OPTS}}" \
    --start-batch-size="${BATCH_STEP}" --batch-step="${BATCH_STEP}" \
    --max-batch-size="${MAX_BATCH}" --batches="${BATCHES}" \
    --header-only-once --clippy 2>&1 | tee "${NET_DIR}/backendbench.log" ||
    true

  echo
  echo "== Search speed (benchmark, ${POSITIONS} positions x ${MOVETIME} ms)"
  local batch opts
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
  local result
  if [ -n "${BEST_THREADS}" ]; then
    result="${BEST_NPS} nodes/second with --threads=${BEST_THREADS}"
    result+="${BEST_ALL_OPTS:+ --backend-opts=${BEST_ALL_OPTS}}"
    echo "Fastest: ${result}" | tee -a "${NET_DIR}/summary.txt"
    echo "In a chess GUI set Threads=${BEST_THREADS} and" \
      "BackendOptions=${BEST_ALL_OPTS:-(empty)}."
  else
    result="no benchmark finished, see ${NET_DIR}"
    echo "No benchmark finished; see the logs in ${NET_DIR}."
  fi
  printf '%s: %s\n' "${WEIGHTS}" "${result}" >>"${OVERVIEW}"
}

for weights in "${NETWORKS[@]}"; do
  tune_network "${weights}"
done

echo
echo "######## Overview"
cat "${OVERVIEW}"
echo "Larger batches give more nodes/second but search a bit less"
echo "selectively; for fast time controls prefer the backendbench"
echo "recommendation of each network."
echo "Logs: ${OUTDIR}"
