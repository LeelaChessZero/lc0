# INT8 evaluation in the cuda-fp16 backend

`--backend=cuda-fp16 --backend-opts=int8=true` evaluates the encoder blocks of
a transformer network with INT8 tensor-core GEMMs instead of FP16 cuBLAS GEMMs.
The embedding, the first layers of smolgen and the heads stay in FP16. The
network file is quantized when it is loaded; there is no retraining and no
calibration file.

## Requirements

- A GPU with tensor cores and compute capability 7.5 or higher (RTX 20 series
  and newer), and a build with CUDA 12 or newer for such a target.
- Encoder blocks with smolgen, Mish, an embedding size of 512, 768 or 1024 and
  a head depth of 32 (for example the BT4, BT3 and T3 networks), or a BT6
  network with blocks of 1024 channels and 32 heads, which needs compute
  capability 8.0 (RTX 30 series and newer). See the end for BT6.
- `max_batch` a multiple of 16, and `multi_stream=false`.

With anything else `int8=true` fails at load with a message.

## Quantization

**Weights** have one scale per output channel, and are rounded at load:

    scale[n] = max_k |W[n, k]| / 127        Wq[n, k] = round(W[n, k] / scale[n])

**Activations** are quantized at run time by the kernel that computes them. The
scale comes from the values themselves, so nothing is clipped:

    s = max |x - mu| / 127                  q = round((x - mu) / s)

The maximum is that of a whole row (one token) or of each 128 channels of it.
The latter is more accurate, the former makes the GEMM that reads the values
cheaper.

**Centering.** `mu` is the mean of a layer's input, per channel. With it
subtracted, the 8 bits cover the spread of the values and not their offset. The
bias of the layer makes up for it:

    y = x @ W^T + b = (x - mu) @ W^T + (b + mu @ W^T)

`mu` is measured at load, on 256 positions from random play. Without it the
policy error below is six times as large.

## An encoder block

| Step | Kernel | Input | Output |
|---|---|---|---|
| smolgen, compress and dense 1, 2 | cuBLAS | FP16 | FP16 |
| smolgen, LayerNorms | `smolgen_layer_norm_kernel` | FP16 | FP16, the second INT8 (row) |
| smolgen, attention bias | `gemm_fp16_kernel` | INT8 (row) | FP16 |
| Q, K, V projection and attention | `attention_int8_kernel` | INT8 (row) | INT8 (128) |
| attention output projection | `gemm_fp16_kernel` | INT8 (128) | FP16 |
| skip connection, LayerNorm 1 | `layer_norm_int8_kernel` | FP16 | FP16 and INT8 (128) |
| FFN dense 1, Mish | `gemm_mish_int8_kernel` | INT8 (128) | INT8 (128) |
| FFN dense 2 | `gemm_fp16_kernel` | INT8 (128) | FP16 |
| skip connection, LayerNorm 2 | `layer_norm_int8_kernel` | FP16 | FP16 and INT8 (row) |

(row) and (128) say what an INT8 tensor has a scale for. No tensor is quantized
in a pass of its own, and Q, K, V, the attention output and the FFN activations
never go to global memory in FP16.

The integer products of a GEMM are accumulated exactly. The sums are converted
to FP32 and scaled once at the end or after every 128 channels.

## Files

- `int8_gemm.cuh`: the GEMM. A thread block computes tiles of 128 x 128
  outputs, or with a small batch, which cannot fill the GPU, one of 64 x 128.
  Its operands come from an `OperandStream`, the only part that differs between
  GPUs: from sm_80 `cp.async` copies them to shared memory while the MMAs of the
  copy before run; on sm_75 they are loaded straight into registers, for which
  the INT8 matrices have another layout (`Int8Offset()`).
- `int8_attention.cuh`: projection and attention in one kernel.
- `int8_kernels.cu`: the LayerNorms, and the functions that launch the kernels.
- `int8_layers.cc`: the host side. `Int8Body` replaces the loop over the encoder
  blocks in `AttentionBody::Eval()`. It evaluates a batch as two halves on two
  streams, because a thread block of a GEMM takes a whole SM: the kernels of one
  half use the SMs that those of the other leave idle.

## Measured

`backendbench` with BT4-1024x15x32h, nodes per second:

| GPU | batch | 8 | 16 | 32 | 64 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|
| RTX PRO 6000 Blackwell | FP16 | 5,100 | 7,900 | 10,800 | 13,500 | 14,400 | 14,500 | 14,300 |
| | INT8 | 5,900 | 11,100 | 17,000 | 23,400 | 25,400 | 26,000 | 25,400 |
| | ratio | 1.16 | 1.40 | 1.57 | 1.73 | 1.77 | 1.79 | 1.78 |
| RTX 2060 | FP16 | 870 | 1,030 | 1,180 | 1,270 | 1,300 | | |
| | INT8 | 1,500 | 1,980 | 2,310 | 2,490 | 2,600 | | |
| | ratio | 1.73 | 1.92 | 1.96 | 1.96 | 2.00 | | |

Against FP16 on 2,000 positions, the KL divergence of the policy is 3.7e-4 for
BT4, 2.4e-4 for BT3 and 3.0e-4 for T3, and the mean error of the value (-1 to 1)
is 0.003 for each of them.

The same batch always gives the same result, but the result of a position depends
on the size of its batch, by about as much as INT8 differs from FP16.

# BT6 networks

The encoder blocks of `NETWORK_ATTENTIONBODY_BT6` have little in common with
those above, so they have kernels of their own (`int8_bt6*`), and `Int8Bt6Body`
evaluates everything from the input embedding's bias to the final norm. In FP16
stay the first two layers of the embedding, the attack graph, the pair stream,
the edge stream's updates and the heads.

| Step | Kernel | Input | Output |
|---|---|---|---|
| embedding: Mish, LayerNorm, input gating | `bt6_embedding_kernel` | FP16 | FP16 and INT8 (row) |
| gated FFN layers: (x W + b) sigmoid(x G) | `gemm_gated_int8_kernel` | INT8 (row) | INT8 (128) |
| output projections, added to the residual | `gemm_residual_kernel` | INT8 (128) | FP16 |
| pre-norms | `bt6_norm_kernel` | FP16 | INT8 (row) |
| Q, K, V and output gate | `gemm_heads_large_kernel` | INT8 (row) | INT8 (head) |
| attention | `bt6_attention_kernel` | INT8 (head) | INT8 (256) |
| edge stream, after five of the blocks | `bt6_edge_*`, `bt6_triplet_kernel` | FP16 | FP16 and INT8 |

(head) is one scale for the 64 rows of a position and the 32 channels of a head.
(256) is one for 256 channels of a row, which the reading layer takes as two
blocks of 128. The residual stream is FP16. The norms subtract the `mu` of the
layer that reads them, measured as above, in one run through the FP16 blocks.

**Attention.** The logits of a pair of squares (i, j) are

    L = (t_node (q_i . k_j / sqrt(32) + attack + pair . Z) + t_edge E . e) (1 + M . e)

with the edge state e and the pair stream Z of the pair, 16 channels each, and
attack a sum over the attack-graph channels that are set for it. A thread block
has one position and eight heads.

- Everything that is multiplied is INT8: Q, K, V, the edge state (a scale per
  position and channel), its weights, softmax x gate (unsigned, a scale per row).
- About 250 of the 4,096 pairs have a channel set. For the others Z depends on
  the offset of the squares only, which is a table. What the listed pairs add
  comes from `Bt6PairList`: at most 1,120 pairs. The longest list that a search
  over legal material found has 1,072.
- E . e and M . e are computed on the tensor cores, by a B operand that is zero
  but for the diagonal, so that a lane gets the products of its own pairs. G . e,
  for the gate of the attention weights, on the integer units meanwhile.

**Integers that are floats.** The integer sums start at the bits of 1.5 x 2^23.
Read as a float the sum is then 1.5 x 2^23 plus itself, as long as it stays
below 2^22, and an FMA with a suitable constant scales it. In the other direction
the low byte of x + 1.5 x 2^23 is x as INT8. Conversions have half the rate of an
FMA or less.

**Power is the limit.** On the RTX PRO 6000 every kernel here runs at the power
limit, below the highest clock. So an evaluation takes the time that its energy
needs, and gaps, more streams or overlapping evaluations change little. A byte
from the L2 cache costs as much as 55 INT8 products. That is why the GEMM for Q,
K, V and the gate has tiles of 256 x 128, which load a quarter less per product
than 128 x 128, and why nothing but the residual stream is FP16.

**Parts of a batch.** Below 120 positions a batch is evaluated in three parts on
three streams, above in two, and with more than 160 in rounds: the tensors of a
block then stay in the L2 cache.

`backendbench` with BT6-1024x24x32h-swa-7000000, nodes per second on the RTX PRO
6000 Blackwell:

| batch | 32 | 64 | 128 | 192 | 256 |
|---|---|---|---|---|---|
| FP16 | 3,270 | 3,720 | 3,820 | | |
| INT8 | 13,400 | 16,000 | 16,400 | 16,300 | 16,300 |

Against FP32 on 2,000 positions the KL divergence of the policy is 3.5e-4 (median
1.4e-4), and the mean error of the value 0.003.
