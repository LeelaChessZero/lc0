# LC0 ROCm Backend für AMD Instinct MI50 / MI60 (gfx906)

Dieser Stand bietet LC0 mit auf die AMD Instinct MI50 / MI60 (Vega 20, gfx906)
optimierten AMD-Backends für ROCm 6.3 (getestet mit ROCm 6.3.3 auf Ubuntu 24.04).

## Stand

Dieser Stand basiert auf dem aktuellen upstream-`master` (mit dem nativen
HIP-Backend aus #2420 und den gfx906-Fixes) und enthält zusätzlich den
ROCm-Backend aus [PR #2375](https://github.com/LeelaChessZero/lc0/pull/2375)
(Stand vor den Flash-Attention-Commits, die auf gfx906 regressieren). Es werden
also zwei AMD-Backends gebaut:

- `hip-fp16` / `hip` – upstream HIP-Backend, **auf gfx906 optimiert, empfohlen**
- `rocm-fp16` / `rocm` – PR-#2375-Backend (MIOpen)

### gfx906-Optimierungen im HIP-Backend (fp16)

- Fusionierter Attention-Kernel (`fusedAttentionHip`): QKV-Bias, q·kᵀ·scale,
  Smolgen, Softmax und P·V in einem Kernel pro (Brett, Head); die Logits
  bleiben im LDS, `v_dot2_f32_f16` mit fp32-Akkumulation, DPP-Reduktionen.
  Ersetzt 2 Pointer-Batched-GEMMs + Softmax + Bias-Kernel
  (1,6 → 0,5 ms pro Encoder-Layer bei Batch 256). Abschaltbar mit
  `--backend-opts=fused_mha=false`.
- Smolgen-Compress-GEMM mit vortransponierten Gewichten (rocBLAS NN statt TN,
  0,55 → 0,35 ms pro Layer).

Die übrigen GEMMs laufen mit rocBLAS bereits bei ~21 TFLOPS, also am Limit des
unter Last gedrosselten Takts.

### Messwerte (BT4, MI50 32 GB, ROCm 6.3.3)

| Backend | backendbench Batch 256 (Eval/s) | Suche nps (minibatch 256, 2 Threads, 15 s) |
|---|---|---|
| `hip-fp16` (optimiert) | **1088** | **2471** |
| `hip-fp16` vor Optimierung | 1014 | 2348 |
| `rocm-fp16` | 1010 | 2250 |
| `hip` (fp32) | 542 | – |
| `rocm` (fp32) | ~520 | – |

Numerik geprüft mit `--backend=check` gegen `hip` (fp32): fp32-Backends
weichen ≤1e-6 ab, fp16-Backends ≤1e-2.

### Takt / Power-Limit

Unter Last taktet die MI50 nur mit ~1386 MHz statt 1725 MHz, weil sie am
Power-Limit (225 W) hängt (Junction ~88 °C). Mehr Leistung bringt nur bessere
Kühlung bzw. ein höheres Power-Limit (falls die Karte es erlaubt):

```bash
rocm-smi --showpower --showclocks --showtemp   # während eines Benchmarks
```

## Systemvoraussetzungen

- AMD Instinct MI50 oder MI60 (gfx906)
- ROCm 6.3.x (getestet mit 6.3.3 auf Ubuntu 24.04 Noble)
- Build-Tools: `meson` (≥1.3), `ninja-build`, `pkg-config`, `build-essential`
- ROCm-Pakete: `rocm-hip-sdk`, `rocblas`, `hipblas`, `miopen-hip`, `rocminfo`

## Build

```bash
git clone --recurse-submodules https://github.com/Dimitri-Ingenieur/lc0.git
cd lc0
BUILDDIR=build/amd scripts/build_hip.sh -Drocm=true
```

Ohne `-Drocm=true` wird nur das HIP-Backend gebaut (MIOpen nicht nötig).

## Test

```bash
./build/amd/lc0 benchmark --backend=hip-fp16 \
  --weights=/pfad/zu/BT4-network.pb.gz --minibatch-size=256 --threads=2
```

## Credits

- Original ROCm Backend: [@johnny-t-shi](https://github.com/johnny-t-shi)
  in [PR #2375](https://github.com/LeelaChessZero/lc0/pull/2375)
- Original LC0: [LeelaChessZero](https://github.com/LeelaChessZero/lc0)

## Lizenz

Wie LC0: GPL v3 (siehe [LICENSE](LICENSE)).
