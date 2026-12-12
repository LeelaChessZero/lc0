#!/usr/bin/env bash
#
# Compares the speed of lc0 backends on the local AMD GPU, network by network.
# Written to find out whether the MIOpen backend of PR #2375 (rocm-fp16) beats
# the HIP backend (hip-fp16) on some networks, but compares any backends.
#
#   scripts/compare_amd_backends.sh <network file>... [lc0 binary]
#
# For each network, one after the other:
# 1. check: largest deviation of each backend's value and policy outputs from
#    an fp32 reference, so that a fast but wrong backend stands out.
# 2. backendbench: raw network throughput (evaluations/second) per batch size.
# 3. benchmark: real searches (nodes/second) with the same minibatch sizes for
#    all backends, REPEATS runs each. The order of the backends alternates
#    from run to run, so warm-up and throttling of the GPU favour none of them.
# Each network ends with tables and a verdict; the overview collects them.
#
# The rocm backends know only the backend options gpu, max_batch, min_batch
# and res_block_fusing, and lc0 stops with "Unknown ... option" on any other,
# so scripts/tune_hip.sh (opt_batch, multi_stream, graph_capture) can't tune
# them. Here every backend gets the minibatch size through --minibatch-size,
# and the HIP backends also through opt_batch, which captures their graphs
# when the network is loaded instead of during the timed search.
#
# The lc0 binary is the last argument if that is a program rather than a
# network file, else $LC0, else the newest of build/hip-<gfx>/lc0,
# build/amd/lc0 and build/release/lc0. It must have all compared backends;
# rocm-fp16 needs a build with: scripts/build_hip.sh -Drocm=true
#
# Environment:
#   BACKENDS     Backends to compare, separated by spaces
#                (default: "hip-fp16 rocm-fp16"). An entry may add backend
#                options after a colon, e.g. "hip-fp16:fused_mha=false". The
#                first entry is the baseline of the differences in percent.
#   MINIBATCHES  Search minibatch sizes (default: "0 64 128 256 384"; 0 means
#                each backend's own choice).
#   THREADS      Search threads (default: 2).
#   REPEATS      Search runs per backend and minibatch size (default: 2).
#   MOVETIME     Search time per position in ms (default: 3000).
#   POSITIONS    Number of benchmark positions, 1-34 (default: 6).
#   BATCHES      backendbench batches per size (default: 20).
#   BATCH_STEP   backendbench batch size step (default: 32).
#   MAX_BATCH    Largest backendbench batch size (default: 512).
#   CHECK        1 (default) compares the outputs with REFERENCE first,
#                0 skips that.
#   REFERENCE    Reference backend of the check (default: hip, i.e. fp32).
#   CHECK_LIMIT  Deviations above this are marked as suspicious
#                (default: 0.05; fp16 usually stays around 1e-2).
#   NOISE        Differences up to this many percent count as a tie
#                (default: 3).
#   GPU          GPU index (default: 0).
#   OUTDIR       Where the logs go, one directory per network
#                (default: compare-amd-<date-time>).

set -euo pipefail

usage() {
  echo "usage: $0 <network file>... [lc0 binary]" >&2
  exit 1
}
[ $# -ge 1 ] || usage

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)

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

BACKENDS=${BACKENDS:-"hip-fp16 rocm-fp16"}
MINIBATCHES=${MINIBATCHES:-"0 64 128 256 384"}
THREADS=${THREADS:-2}
REPEATS=${REPEATS:-2}
MOVETIME=${MOVETIME:-3000}
POSITIONS=${POSITIONS:-6}
BATCHES=${BATCHES:-20}
BATCH_STEP=${BATCH_STEP:-32}
MAX_BATCH=${MAX_BATCH:-512}
CHECK=${CHECK:-1}
REFERENCE=${REFERENCE:-hip}
CHECK_LIMIT=${CHECK_LIMIT:-0.05}
NOISE=${NOISE:-3}
GPU=${GPU:-0}
OUTDIR=${OUTDIR:-compare-amd-$(date +%Y%m%d-%H%M%S)}

read -r -a ENTRIES <<<"${BACKENDS}"
if [ ${#ENTRIES[@]} -eq 0 ]; then
  echo "BACKENDS is empty." >&2
  exit 1
fi
BASE=${ENTRIES[0]}

# The backend name and the extra backend options of a BACKENDS entry.
backend_name() { printf '%s' "${1%%:*}"; }
backend_extra() {
  case "$1" in
    *:*) printf '%s' "${1#*:}" ;;
  esac
}
# A BACKENDS entry as part of a file name.
file_label() { printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_'; }

# Stop early if the binary lacks a backend; its --help lists them all.
AVAILABLE=$("${LC0}" benchmark --help 2>&1 | sed -n 's/.*VALUES: *//p' |
  tr -d ' ]' | tr ',' '\n' || true)
if [ -n "${AVAILABLE}" ]; then
  REQUIRED=()
  for entry in "${ENTRIES[@]}"; do
    REQUIRED+=("$(backend_name "${entry}")")
  done
  if [ "${CHECK}" = 1 ]; then
    REQUIRED+=("${REFERENCE}")
  fi
  for backend in "${REQUIRED[@]}"; do
    if ! printf '%s\n' "${AVAILABLE}" | grep -qxF -- "${backend}"; then
      echo "${LC0} has no backend ${backend}." >&2
      echo "The rocm backends need a build with:" \
        "scripts/build_hip.sh -Drocm=true" >&2
      exit 1
    fi
  done
fi

# Column width of the tables.
WIDTH=16
for entry in "${ENTRIES[@]}"; do
  if [ $((${#entry} + 2)) -gt "${WIDTH}" ]; then
    WIDTH=$((${#entry} + 2))
  fi
done

mkdir -p "${OUTDIR}"
OVERVIEW="${OUTDIR}/overview.txt"
: >"${OVERVIEW}"
echo "lc0: ${LC0}"
echo "Backends: ${ENTRIES[*]} (baseline: ${BASE})"
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi >"${OUTDIR}/rocm-smi.txt" 2>&1 || true
fi

# pct <value> <baseline>: the difference in percent, e.g. "+3.2%".
pct() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%+.1f%%", (a / b - 1) * 100 }'; }

# above <value> <baseline>: whether value beats baseline by more than NOISE %.
above() {
  awk -v a="$1" -v b="$2" -v n="${NOISE}" \
    'BEGIN { exit !((a / b - 1) * 100 > n) }'
}

# verdict <entry> <value> <baseline value>
verdict() {
  awk -v e="$1" -v a="$2" -v b="$3" -v base="${BASE}" -v n="${NOISE}" 'BEGIN {
    d = (a / b - 1) * 100
    if (d > n) printf "%s faster by %.1f%%", e, d
    else if (d < -n) printf "%s faster by %.1f%%", base, (b / a - 1) * 100
    else printf "tie (%+.1f%%, within +-%s%%)", d, n
  }'
}

# say <text>: prints a line and adds it to the summary of the network.
say() { printf '%s\n' "$*" | tee -a "${SUMMARY}"; }

# row <first column> <cells...>: prints a table row.
row() {
  local line
  line=$(printf '%-11s' "$1")
  shift
  local cell
  for cell in "$@"; do
    line+=$(printf '%-*s' "${WIDTH}" "${cell}")
  done
  say "${line%"${line##*[! ]}"}"
}

# run_check <entry>: largest deviations from REFERENCE over all batches.
run_check() {
  local entry=$1 name extra log value policy mark
  name=$(backend_name "${entry}")
  extra=$(backend_extra "${entry}")
  if [ "${name}" = "${REFERENCE}" ] && [ -z "${extra}" ]; then
    say "  $(printf '%-*s' "${WIDTH}" "${entry}")is the reference"
    return
  fi
  log="${NET_DIR}/check-$(file_label "${entry}").log"
  # The check backend computes every batch with both backends; it takes
  # its first subdict (a) as the one to check and the second (b) as reference.
  "${LC0}" benchmark --weights="${WEIGHTS}" --backend=check \
    --backend-opts="mode=display,freq=1.0,a(backend=${name},gpu=${GPU}${extra:+,${extra}}),b(backend=${REFERENCE},gpu=${GPU})" \
    --threads=1 --num-positions=2 --movetime=2000 >"${log}" 2>&1 || true
  value=$(sed -n 's/.*value: absolute: *\([^,]*\),.*/\1/p' "${log}" |
    sort -g | tail -n 1)
  policy=$(sed -n 's/.*policy: absolute: *\([^,]*\),.*/\1/p' "${log}" |
    sort -g | tail -n 1)
  if [ -z "${value}" ] || [ -z "${policy}" ]; then
    say "  $(printf '%-*s' "${WIDTH}" "${entry}")failed, see ${log}"
    return
  fi
  mark=""
  if awk -v v="${value}" -v p="${policy}" -v l="${CHECK_LIMIT}" \
    'BEGIN { exit !(v > l || p > l) }'; then
    mark="  <-- suspicious, above ${CHECK_LIMIT}"
  fi
  say "  $(printf '%-*s' "${WIDTH}" "${entry}")value ${value}  policy ${policy}${mark}"
}

# run_backendbench <entry>: fills BENCH[entry|size] with evaluations/second.
run_backendbench() {
  local entry=$1 name extra log size nps
  name=$(backend_name "${entry}")
  extra=$(backend_extra "${entry}")
  log="${NET_DIR}/backendbench-$(file_label "${entry}").log"
  echo "  ${entry} ..."
  "${LC0}" backendbench --weights="${WEIGHTS}" --backend="${name}" \
    --backend-opts="gpu=${GPU}${extra:+,${extra}}" \
    --start-batch-size="${BATCH_STEP}" --batch-step="${BATCH_STEP}" \
    --max-batch-size="${MAX_BATCH}" --batches="${BATCHES}" \
    --header-only-once >"${log}" 2>&1 || true
  # CSV rows: size, mean nps, ...
  while IFS=, read -r size nps _; do
    BENCH["${entry}|${size// /}"]=${nps// /}
  done < <(grep -E '^ *[0-9]+,' "${log}" || true)
}

# run_search <entry> <minibatch> <run>: one benchmark; sets NPS.
run_search() {
  local entry=$1 minibatch=$2 run=$3 name extra opts log
  local args=()
  name=$(backend_name "${entry}")
  extra=$(backend_extra "${entry}")
  opts="gpu=${GPU}"
  if [ "${minibatch}" -gt 0 ]; then
    args+=(--minibatch-size="${minibatch}")
    case "${name}" in
      hip*) opts+=",opt_batch=${minibatch}" ;;
    esac
  fi
  opts+="${extra:+,${extra}}"
  log="${NET_DIR}/search-$(file_label "${entry}")-mb${minibatch}-run${run}.log"
  "${LC0}" benchmark --weights="${WEIGHTS}" --backend="${name}" \
    --backend-opts="${opts}" --threads="${THREADS}" \
    --num-positions="${POSITIONS}" --movetime="${MOVETIME}" \
    ${args[@]+"${args[@]}"} >"${log}" 2>&1 || true
  NPS=$(sed -n 's/^Nodes\/second *: *//p' "${log}" | tail -n 1)
  printf '  %-*s minibatch %-5s run %s: %s\n' "${WIDTH}" "${entry}" \
    "${minibatch}" "${run}" "${NPS:-failed, see ${log}}"
}

declare -A BENCH=() RUNS=()

# compare_network <network file>
compare_network() {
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
  SUMMARY="${NET_DIR}/summary.txt"
  : >"${SUMMARY}"
  BENCH=()
  RUNS=()
  local entry size minibatch run i cell value base_value label
  local cells=()

  echo
  echo "######## ${WEIGHTS}"
  if [ "${CHECK}" = 1 ]; then
    say "== Output check against ${REFERENCE}: largest absolute deviation"
    for entry in "${ENTRIES[@]}"; do
      run_check "${entry}"
    done
  fi

  echo
  echo "== Network throughput per batch size (backendbench)"
  for entry in "${ENTRIES[@]}"; do
    run_backendbench "${entry}"
  done

  echo
  echo "== Search speed (benchmark, ${POSITIONS} positions x ${MOVETIME} ms," \
    "${THREADS} threads)"
  local order=()
  for minibatch in ${MINIBATCHES}; do
    for ((run = 1; run <= REPEATS; run++)); do
      order=("${ENTRIES[@]}")
      if [ $((run % 2)) -eq 0 ]; then
        order=()
        for ((i = ${#ENTRIES[@]} - 1; i >= 0; i--)); do
          order+=("${ENTRIES[i]}")
        done
      fi
      for entry in "${order[@]}"; do
        run_search "${entry}" "${minibatch}" "${run}"
        RUNS["${entry}|${minibatch}"]+="${NPS} "
      done
    done
  done

  # Tables.
  say ""
  say "== backendbench: evaluations/second per batch size"
  row "batch" "${ENTRIES[@]}"
  local -A bench_best=() bench_best_size=() ahead_bench=()
  for ((size = BATCH_STEP; size <= MAX_BATCH; size += BATCH_STEP)); do
    cells=()
    base_value=${BENCH["${BASE}|${size}"]:-}
    for entry in "${ENTRIES[@]}"; do
      value=${BENCH["${entry}|${size}"]:-}
      if [ -z "${value}" ]; then
        cells+=("-")
        continue
      fi
      cell=${value}
      if [ "${entry}" != "${BASE}" ] && [ -n "${base_value}" ]; then
        cell+=" ($(pct "${value}" "${base_value}"))"
        if above "${value}" "${base_value}"; then
          ahead_bench["${entry}"]+="${size} "
        fi
      fi
      cells+=("${cell}")
      if [ "${value}" -gt "${bench_best[${entry}]:-0}" ]; then
        bench_best["${entry}"]=${value}
        bench_best_size["${entry}"]=${size}
      fi
    done
    row "${size}" "${cells[@]}"
  done
  cells=()
  for entry in "${ENTRIES[@]}"; do
    if [ -n "${bench_best[${entry}]:-}" ]; then
      cells+=("${bench_best[${entry}]} @${bench_best_size[${entry}]}")
    else
      cells+=("failed")
    fi
  done
  row "peak" "${cells[@]}"

  say ""
  say "== Search: nodes/second, mean of ${REPEATS} runs"
  row "minibatch" "${ENTRIES[@]}"
  local -A mean=() best=() best_minibatch=() spread=() ahead_search=()
  local stats
  for minibatch in ${MINIBATCHES}; do
    for entry in "${ENTRIES[@]}"; do
      # shellcheck disable=SC2086 # the runs are separated by spaces
      stats=$(printf '%s\n' ${RUNS["${entry}|${minibatch}"]:-} | awk '
        NF { n++; s += $1
             if (n == 1 || $1 < lo) lo = $1
             if (n == 1 || $1 > hi) hi = $1 }
        END { if (n) printf "%.0f %.1f", s / n, (hi - lo) / (s / n) * 100 }')
      if [ -n "${stats}" ]; then
        mean["${entry}|${minibatch}"]=${stats% *}
        if awk -v a="${stats#* }" -v b="${spread[${entry}]:-0}" \
          'BEGIN { exit !(a > b) }'; then
          spread["${entry}"]=${stats#* }
        fi
      fi
    done
    label=${minibatch}
    if [ "${minibatch}" -eq 0 ]; then
      label="auto"
    fi
    cells=()
    base_value=${mean["${BASE}|${minibatch}"]:-}
    for entry in "${ENTRIES[@]}"; do
      value=${mean["${entry}|${minibatch}"]:-}
      if [ -z "${value}" ]; then
        cells+=("failed")
        continue
      fi
      cell=${value}
      if [ "${entry}" != "${BASE}" ] && [ -n "${base_value}" ]; then
        cell+=" ($(pct "${value}" "${base_value}"))"
        if above "${value}" "${base_value}"; then
          ahead_search["${entry}"]+="${label} "
        fi
      fi
      cells+=("${cell}")
      if [ "${value}" -gt "${best[${entry}]:-0}" ]; then
        best["${entry}"]=${value}
        best_minibatch["${entry}"]=${label}
      fi
    done
    row "${label}" "${cells[@]}"
  done
  cells=()
  for entry in "${ENTRIES[@]}"; do
    if [ -n "${best[${entry}]:-}" ]; then
      cell="${best[${entry}]} @${best_minibatch[${entry}]}"
      if [ "${entry}" != "${BASE}" ] && [ -n "${best[${BASE}]:-}" ]; then
        cell+=" ($(pct "${best[${entry}]}" "${best[${BASE}]}"))"
      fi
      cells+=("${cell}")
    else
      cells+=("failed")
    fi
  done
  row "best" "${cells[@]}"
  cells=()
  for entry in "${ENTRIES[@]}"; do
    if [ -n "${best[${entry}]:-}" ]; then
      cells+=("${spread[${entry}]:-0}%")
    else
      cells+=("-")
    fi
  done
  row "max spread" "${cells[@]}"

  # Verdict, here and in the overview.
  say ""
  say "== Verdict (best search speed of each backend)"
  local result="" line
  for entry in "${ENTRIES[@]}"; do
    if [ -n "${best[${entry}]:-}" ]; then
      result+="${result:+ | }${entry} ${best[${entry}]} nps @${best_minibatch[${entry}]}"
    else
      result+="${result:+ | }${entry} failed"
    fi
  done
  for entry in "${ENTRIES[@]:1}"; do
    if [ -z "${best[${BASE}]:-}" ] || [ -z "${best[${entry}]:-}" ]; then
      line="${entry} vs ${BASE}: no result, see the logs in ${NET_DIR}"
    else
      line="${entry} vs ${BASE}: $(verdict "${entry}" "${best[${entry}]}" \
        "${best[${BASE}]}")"
    fi
    say "  ${line}"
    value=${ahead_search[${entry}]:-none }
    say "    ahead by more than ${NOISE}% in search at minibatch: ${value% }"
    value=${ahead_bench[${entry}]:-none }
    say "    ahead by more than ${NOISE}% in backendbench at batch: ${value% }"
    result+="; ${line}"
  done
  printf '%s: %s\n' "${WEIGHTS}" "${result}" >>"${OVERVIEW}"
}

for weights in "${NETWORKS[@]}"; do
  compare_network "${weights}"
done

echo
echo "######## Overview"
cat "${OVERVIEW}"
echo "Differences up to ${NOISE}% are within the run-to-run noise; the"
echo "\"max spread\" rows show how much the runs of one setting varied."
echo "Logs and tables: ${OUTDIR}"
