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

The encoder blocks of `NETWORK_ATTENTIONBODY_V2` have little in common with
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

# BT6 networks with 4 bits

`--backend-opts=nvfp4_file=<file>` evaluates a BT6 network with products of 4
bits. The file has the rounded weights of just this network; without the option
the network is evaluated in FP16 or with `int8=true` as above. A path with other
characters than letters, digits and `/ . _ -` stands in quotes:
`nvfp4_file="C:/nets/BT6.nvfp4"`. It needs a GPU with compute capability 12.0
(RTX 50 series, RTX PRO Blackwell) and a build with CUDA 12.8 or newer for it.

It is a network of its own (`network_bt6.cc`), which shares with `int8=true` the
attention, the edge stream and the feed-forward network of the input embedding.
Everything else has other kernels. The result of a position does not depend on
its batch, and is the same on an RTX 6000D and an RTX PRO 6000. This option is
experimental.

**Making the file** takes five minutes and 22 GB of memory on a GPU that PyTorch
supports. It needs Python with `torch` and `numpy` (tried: torch 2.7, 2.13 and
2.16; an RTX 50 needs 2.7 or newer). In lc0's folder:

    pip install torch numpy
    python scripts/make_nvfp4.py BT6-1024x24x32h-swa-7000000.pb.gz BT6.nvfp4 \
        training-run1-test80-20250924-0317.tar

The network (937 MB) is in
https://data.lczero.org/files/networks/contrib/BT6/, the training data (684 MB)
in https://storage.lczero.org/files/training_data/test80/; any of the larger
`.tar` files there will do. The script takes 4,096 positions from it, two of a
game. lc0 still needs the file of the network, too. Other positions give other
weights and errors that differ by some percent. The file of our own test matches
was not made by this script but in the same way, from positions that are not
public. The numbers below are those of the script.

**The format.** A value is code x scale x factor. The codes (E2M1) are 0, 1/2, 1,
3/2, 2, 3, 4 and 6 with a sign. Each block of 16 neighbouring channels has a
scale (UE4M3), which the tensor cores apply themselves, and each output of a layer
a factor, which the end of the kernel applies. An instruction makes twice as many
products as in INT8 for 15% more energy, and the operands are 0.56 of the bytes.
Of a block of activations the largest value becomes 6.

**The file.** The rounding error of such a value is 8 to 9%, against 1 to 2% in
INT8. So the rounding of the weights decides how much of the network is left. In
the file (`Fp4File`) are weights whose errors make up for each other where the
outputs would feel them, and a factor for each output that restores its size:
rounding makes values smaller on average, and the network minds a common factor
more than noise.

| BT6-1024x24x32h-swa-7000000 against FP16, 2,000 positions | KL of the policy | value, rms error |
|---|---|---|
| `int8=true` | 3.9e-4 | 0.008 |
| `nvfp4_file` | 6.1e-3 | 0.028 |

`backendbench` with this network on the RTX PRO 6000 Blackwell, nodes per second:

| batch | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|---|---|
| `int8=true` | | | | 11,900 | | 15,800 | 16,600 | 16,400 |
| `nvfp4_file` | | | | 15,800 | | 20,400 | 20,900 | 23,300 |
| `nvfp4_file`, `--threads=4` | 21,000 | 26,700 | 28,900 | 29,300 | 29,500 | | | |

**No kernels for the norms.** Before a large product stands the norm of the
residual stream r. A kernel for it would read r once more and make the GPU wait.
Instead the kernel that adds to r packs the input of the next product at once. It
sees only 128 of the 1024 channels, so it does not know the mean m and the
standard deviation s of a row. But

    norm(r) = (r - m) / s = mu + something small,

where mu, the mean over many positions, is by far the larger part. What is packed is
r - m' - s' mu with guesses m' and s' from the row before the addition (the file
has two numbers for each norm), and the kernel leaves its parts of the sums of the
row behind. The product then knows s, multiplies its sums by 1 / s and adds
(s' / s - 1) W mu. The error of m' is not made up for: it costs a KL of 3e-5.

## Before and after the blocks

With the usual kernels these are 50 small ones, most of them one after the other.

**The first two layers of the embedding** are linear, and the first, 768 inputs
and 32,768 outputs, reads only which piece is where. So both together are a sum of
rows of a table, one for each piece on the board, and of the second layer's own
rows for the planes that are set on a square. The table has 768 + 104 rows of 64 x
1024 values, in INT8 with a scale for each output: 57 MB. A batch of a search has
about 120 different pieces on squares, and each row is read once for 64 positions:
as the product of a matrix of zeros and ones, which a warp makes from bits, with
the rows.

**The board.** The attack graph, the list of the pairs with channels, the seed of
the edge stream in FP16 and INT8 and the pair stream's part of the policy come
from one kernel, which reads the bits of the planes. It runs beside the embedding,
on the SMs that this leaves.

**The heads** share one layer: their embeddings are one product. The policy's
logits for the squares i and j are a bilinear form of their embeddings,

    (Q e_i + p) . (K e_j + k) / sqrt(d) = e_i M e_j + a . e_j + b . e_i + c,

and the weighted sum of several policy heads (`policy_blend_*`) is one such form
too. So any blend costs one product with a 512 x 512 matrix. The value, its error
(`GetEVal()`, if the network has it) and moves left are computed beside it.
Without options for the heads the policy is that of `grill` with 0.5685 of
`optimistic`, which plays best with the network above.

## Batches at the same time

Computations that run at the same time have a lane each: memory, streams and CUDA
graphs of their own. The first step of a batch starts at once; its blocks begin
when the batch that was launched before has done four of its own. So one batch
hides the small kernels before and after the blocks of another, and the GPU stays
full with small batches: four of 24 are as fast as two of 64.

**The L2 cache** keeps only about a third of its size as data that differ from the
memory, and writes back what is beyond, also what nobody needs any more. So the
kernels tell it which lines have been read for the last time, and the arrays of
the blocks lie side by side in the part of the cache that keeps what it is told to
(up to 80 positions; larger batches do without).

**Small batches.** Tiles of 256 x 128 leave SMs without work when only few
positions are on the GPU. Then the products have tiles of 128 x 128 or 128 x 64.

**Copies** from and to the host are kernels that read and write its memory, so all
of a graph stays on one engine of the GPU.
