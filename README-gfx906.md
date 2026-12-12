# LC0 ROCm Backend für AMD Instinct MI50 / MI60 (gfx906)

Dieser Branch bietet einen funktionierenden ROCm-Backend-Build von LC0 für die
AMD Instinct MI50 / MI60 (Vega 20, gfx906) auf modernen ROCm-Versionen
(getestet mit ROCm 6.3.3 auf Ubuntu 24.04).

## Hintergrund

[PR #2375](https://github.com/LeelaChessZero/lc0/pull/2375) (von johnny-t-shi)
fügt LC0 einen ROCm-Backend hinzu. Spätere Commits in dem PR (Flash Attention,
Multi-Stream, hipBLASLt-Integration) sind aber für RDNA3 (gfx1151) optimiert
und **regressieren auf gfx906 deutlich**:

| LC0-Stand | nps (BT4, MI50, ROCm 6.3.3, minibatch=256) |
|---|---|
| `62848ec` (vor Flash Attention) | **3142** |
| `fade9a9` (mit Flash Attention + Multi-Stream) | 1578 |
| `06dffd0` (mit hipBLASLt Split-K) | crash auf gfx906 |

Dieser Branch pinnt LC0 auf den letzten Stand vor der Regression (`62848ec`)
und fügt nur einen minimalen Compatibility-Patch für ROCm 6.3+ hinzu.

## Systemvoraussetzungen

- AMD Instinct MI50 oder MI60 (gfx906)
- ROCm 6.3.x (getestet mit 6.3.3 auf Ubuntu 24.04 Noble)
- Build-Tools: `meson` (≥1.3), `ninja-build`, `pkg-config`, `build-essential`
- ROCm-Pakete: `rocm-hip-sdk`, `rocblas`, `hipblas`, `miopen-hip`, `rocminfo`

## Build-Anleitung

### 1. Repository klonen

```bash
git clone --recurse-submodules -b gfx906-pr2375-stable \
  https://github.com/Dimitri-Ingenieur/lc0.git
cd lc0
```

### 2. ROCm device-libs Symlink (einmalig pro System)

LC0 erwartet die ROCm-Bitcode-Files unter `/opt/rocm/lib/llvm/amdgcn/bitcode`,
ROCm 6.x legt sie aber in der Clang-Resource-Directory ab:

```bash
RD=$(/opt/rocm/lib/llvm/bin/clang++ --print-resource-dir)
sudo mkdir -p /opt/rocm/lib/llvm/amdgcn
sudo ln -sfn "$RD/lib/amdgcn/bitcode" /opt/rocm/lib/llvm/amdgcn/bitcode
```

### 3. Konfigurieren und bauen

```bash
meson setup build/rocm \
  --buildtype=release \
  -Drocm=true \
  -Damd_gfx=gfx906 \
  -Dgtest=false \
  -Dhip_libdirs="['/opt/rocm/lib']" \
  -Dhip_include="['/opt/rocm/include']"

meson compile -C build/rocm
```

Build dauert ~5–15 Minuten je nach CPU. Warnings zu `unused variable` und
`nodiscard` sind harmlos.

### 4. Test

```bash
./build/rocm/lc0 benchmark \
  --backend=rocm-fp16 \
  --weights=/pfad/zu/BT4-network.pb.gz \
  --minibatch-size=256 --threads=2
```

Erwartete Performance auf MI50: ~3000 nps mit BT4.

## Was wurde geändert

Genau ein Patch gegenüber `62848ec`:

- `src/neural/backends/rocm/rocm_common.h`: Compatibility-Shim für
  `__shfl_sync`, `__shfl_down_sync`, `__shfl_xor_sync`. Diese Funktionen sind
  in den HIP-Headern ab ROCm 6.3 nicht mehr automatisch verfügbar. Der Shim
  emuliert CUDA-warp32-Semantik über die 3-Argument-`__shfl*`-Builtins von HIP.

## Credits

- Original ROCm Backend: [@johnny-t-shi](https://github.com/johnny-t-shi)
  in [PR #2375](https://github.com/LeelaChessZero/lc0/pull/2375)
- Original LC0: [LeelaChessZero](https://github.com/LeelaChessZero/lc0)

## Lizenz

Wie LC0: GPL v3 (siehe [LICENSE](LICENSE)).
