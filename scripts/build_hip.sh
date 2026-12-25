#!/usr/bin/env bash
#
# Builds lc0 with the HIP (ROCm) backend in release mode.
#
#   scripts/build_hip.sh [extra meson options]
#
# The GPU kernels are compiled for one AMD GPU architecture, by default gfx906:
# Radeon Instinct MI50 / MI60 and Radeon VII. Set AMD_GFX for another GPU
# (rocminfo lists it as "gfx..."), e.g. AMD_GFX=gfx90a scripts/build_hip.sh.
#
# Environment:
#   AMD_GFX    GPU architecture to build the kernels for (default: gfx906).
#   ROCM_PATH  ROCm installation (default: /opt/rocm). If it has no hipcc, the
#              hipcc in PATH and the libraries of the distribution packages are
#              used, e.g. Ubuntu 24.04's ROCm 5.7 packages (built for gfx906):
#                apt install hipcc libamdhip64-dev libhipblas-dev \
#                  librocblas-dev rocm-device-libs-17 rocminfo
#   BUILDDIR   Build directory (default: build/hip-$AMD_GFX).

set -euo pipefail

# Move to the source tree (the parent of this script's directory).
CDPATH= cd -- "$(dirname -- "$0")/.."

AMD_GFX=${AMD_GFX:-gfx906}
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
BUILDDIR=${BUILDDIR:-build/hip-${AMD_GFX}}

if [ -x "${ROCM_PATH}/bin/hipcc" ]; then
  export PATH="${ROCM_PATH}/bin:${PATH}"
  HIP_LIBDIR="${ROCM_PATH}/lib"
  HIP_INCLUDE="${ROCM_PATH}/include"
elif command -v hipcc >/dev/null 2>&1; then
  # Distribution packages keep the libraries in the multiarch directory.
  HIP_LIBDIR="/usr/lib/$(gcc -dumpmachine 2>/dev/null || echo x86_64-linux-gnu)"
  HIP_INCLUDE="/usr/include"
else
  echo "hipcc not found: install ROCm or point ROCM_PATH to it." >&2
  exit 1
fi

MESON=$(PATH="${PATH}:${HOME}/.local/bin" command -v meson || :)
MESON=${MESON:?"Could not find meson. Is it installed and in PATH?"}

echo "Building lc0 for ${AMD_GFX} with $(command -v hipcc) in ${BUILDDIR}"

# lc0's HIP kernels are linked into a non-LTO host build, and the NVIDIA
# backends are switched off so that no CUDA toolkit is looked for. The CPU
# (BLAS) backend is left out too; pass -Dblas=true to build it as well.
OPTIONS=(
  -Dbuildtype=release
  -Dhip=true
  "-Damd_gfx=${AMD_GFX}"
  "-Dhip_libdirs=${HIP_LIBDIR}"
  "-Dhip_include=${HIP_INCLUDE}"
  -Dplain_cuda=false
  -Dcudnn=false
  -Dcutlass=false
  -Dnvcc=false
  -Db_lto=false
  -Dblas=false
  -Dgtest=false
)

if [ -f "${BUILDDIR}/build.ninja" ]; then
  "${MESON}" configure "${BUILDDIR}" "${OPTIONS[@]}" "$@"
else
  "${MESON}" setup "${BUILDDIR}" "${OPTIONS[@]}" "$@"
fi

"${MESON}" compile -C "${BUILDDIR}"

echo
echo "Built ${BUILDDIR}/lc0. It picks the hip-fp16 backend on its own;"
echo "scripts/tune_hip.sh <network file>... measures the best settings."
