The files in this directory comprise the OpenCL backend of Lc0.

## Overview

The backend runs on any OpenCL 1.2 (or later) device: GPUs with the vendor
drivers, Mesa (rusticl) and CPUs through PoCL. It only uses the C API and core
features of OpenCL C, and supports the same networks as the cuda backend:

* classical and SE residual networks (relu and mish), with classical,
  convolution or attention policy heads,
* attention body networks (BT2/BT3/BT4 style) with smolgen, input gating and
  both kinds of input embedding (`PE_MAP` and `PE_DENSE`),
* WDL and classical value heads, the moves left head,
* multi-head network files (`policy_head` and `value_head` selection).

Two backends are registered:

* `opencl`: everything in single precision.
* `opencl-fp16`: the weights of the matrix multiplications are stored in half
  precision, which halves the largest memory stream of the evaluation. The
  activations and all the arithmetic stay in single precision, and only core
  OpenCL features are needed (`cl_khr_fp16` is not). Whether this is faster
  depends on the device, try both.

## Files

* `network_opencl.cc`: the `Network` and `NetworkComputation` implementation.
  Turns the weights file into a graph.
* `opencl_graph.{h,cc}`: the graph is a flat list of kernel invocations (`Op`)
  operating on a fixed set of work buffers (`Slot`), built once per network.
  An `Executor` holds what a computation needs to run it: a command queue, its
  own kernel objects and the work buffers.
* `opencl_runtime.{h,cc}`: device selection, kernel compilation and the tuner
  of the matrix multiplication kernel.
* `opencl_common.h`: OpenCL headers, error handling, handle wrapper.
* `kernels/*.opencl`: the OpenCL C sources, compiled into the binary.
  * `gemm.opencl`: batched matrix multiplication with fused bias and
    activation. This is where nearly all the time goes; every fully connected
    layer, 1x1 convolution and (through the Winograd transforms) 3x3
    convolution uses it.
  * `convolution.opencl`: input plane expansion, Winograd transforms (also
    fused with what lies between two convolutions), squeeze-and-excitation,
    policy map.
  * `attention.opencl`: layer normalization, input gating, fused multi-head
    attention, attention policy head.
  * `common.opencl`: types, vector helpers and activation functions.

All activations are stored channels last (`[N][64][C]`), in single precision.

## Options

Backend options are given with `--backend-opts`, for example
`--backend=opencl --backend-opts=gpu=1,max_batch=128`.

| Option | Default | Meaning |
|--------|---------|---------|
| `gpu` | -1 | Index of the device to use, as listed at startup. -1 selects automatically, GPUs first. |
| `max_batch` | 256 | Largest batch evaluated in one pass; larger batches are split. Work buffers are only allocated for the batch sizes actually used. |
| `opt_batch` | measured | Minibatch size suggested to search. On a GPU the default is the largest batch the device evaluates in about a third of a second, at most 256, found by timing two small batches when the network is loaded (the log shows them); on a CPU device 8 to 32 by the number of cores. |
| `threads` | 1 | Number of search threads to suggest (lc0 adds one for a GPU). |
| `policy_head` | vanilla | Policy head to use for multi-head networks. |
| `value_head` | winner | Value head to use for multi-head networks. |
| `mlh` | true | Evaluate the moves left head. |
| `tune` | true | Tune the matrix multiplication kernel for the device (once, the result is cached). |
| `force_tune` | false | Tune again even if a cached result exists. |
| `tune_verbose` | false | Print the timing of every candidate while tuning. |
| `tuner_file` | `<user cache>/lc0/opencl_gemm_tuning` | Where the tuning results are kept. |
| `gemm_tb`, `gemm_to`, `gemm_vw` | tuned | Set the tile of the matrix multiplication kernel by hand (rows, output vectors and vector width per work item) instead of tuning. |
| `batch_tiles` | true | Use the tiles that the tuner found to be faster for batches of 1 to 16 positions (see Tuning). false uses the tile for large batches throughout. |
| `gemm_kb`, `gemm_group` | tuned | The variant of that kernel for GPUs: the work items of a group (`gemm_group` x `gemm_group`, 8 or 16) copy their part of the two matrices to local memory `gemm_kb` columns at a time (8, 16, 32 or 64) and compute from there. 0 reads from global memory. |
| `vector_width` | by device | Vector width (4, 8 or 16) of the other kernels. |
| `flush_work` | 4, 0 for CPU devices | Flush the command queue whenever about this many GFLOP of matrix multiplications have been queued, so that the driver sees several short jobs instead of one long one. 0 only flushes at the end of an evaluation. |
| `flushes` | 8, 0 for CPU devices | Flush the command queue at least this many times per evaluation, however small the batch: the device has nothing to do until the launches that the driver has queued are flushed. 0 leaves it to `flush_work`. |
| `gpu_kernels` | true, false for CPU devices | Use the kernel variants written for GPUs: a layer normalization that shares a row between the work items of a group, and matrix multiplication loops that handle several columns per iteration so that their loads are issued together. The layers with only a row or a few per position then use the smallest tile, squeeze-and-excitation runs its pool and both layers in one launch, and the attention and layer normalization loops are arranged the same way. |
| `serialize` | true | Let only one evaluation at a time use the device, through one command queue; evaluations of other search threads wait. false gives every search thread a command queue of its own. |
| `merge` | true | With `serialize`: evaluate what several search threads have waiting as one batch (up to `max_batch`) instead of one after the other. |
| `stats` | false | Print a summary at exit: the number of evaluations and their batch sizes, how many were merged, the share of the time spent inside evaluations and how long requests waited for the device. Costs nothing measurable, unlike `profile`. |
| `fuse` | same as `gpu_kernels` | Merge the output transform of a convolution, the squeeze-and-excitation scaling or skip connection after it and the input transform of the next convolution into one kernel launch, and let squeeze-and-excitation pool the convolution output before its output transform. A residual block with squeeze-and-excitation then takes five launches instead of eight. |
| `profile` | false | Print a summary at exit: the batch sizes that were evaluated, the time per evaluation on the host and how long evaluations waited for another thread, and per kind of kernel the time between the start and the end timestamps that the driver reports for its launches. |
| `profile_wait` | false | The same summary, but timed on the host, which waits for every single launch. Slow, and the round trip to the driver is part of every number. |
| `tail_vectors` | 16 | Vectors of channels per work group of the fused kernel between two convolutions (1, 2, 4, 8 or 16). |

## Tuning

The first time a device is used with a given network size, variants of the
matrix multiplication kernel are compiled and timed: about twenty on a CPU
device, which takes a few seconds, and well over a hundred on other
devices, which takes longer. The result is stored in the tuner file, keyed
by device, driver version, precision and network width, and reused from
then on.

On devices other than CPUs the test has the shape of what the network runs
for a batch of 8 to 64 positions (the 16 matrices of a Winograd
convolution, or one matrix with a row per square). A timed run is a row of
launches, as in an evaluation: waiting for a single launch takes longer
than the launch. The tuner also tries smaller tiles there, and variants in
which the work items of a group share their part of the two matrices
through local memory instead of each reading it from global memory. Their
groups have from 8x8 to 32x16 or 64x4 items (rows times output tiles), and
each is timed in two orders of launching it, the rows or the output tiles
as the first dimension; which block a group then finds in the caches of
the device differs. If such a variant wins, the layers that only have a
row or a few per position (squeeze-and-excitation, smolgen, the heads)
still use the fastest of the others: going through local memory only pays
off when there is enough work to keep the device busy.

A tile that gets the most done on a large batch is not the fastest on a
batch of one or two positions, which neither fills its work groups nor
keeps the device busy. The tuner therefore also times the tiles that can
run on the weights as they are packed for the winner on batches of 1 to 16
positions, and the backend switches to another tile for the batch sizes
where one is clearly faster (`batch_tiles`). That test is one kind of
launch in a row of its own, and for small batches the best tiles are close
in it while they rank differently in an evaluation. So the choice among
the best few of every batch size is made by timing evaluations of the
network itself, once, right after the tuner has run. The batch sizes fall
into short ranges (1, 2, 3 to 4, 5 to 6, 7 to 8, 9 to 12, 13 to 16) that
each get the tile that is the fastest at both of their ends: one tile for
5 to 8 positions was 5% off its best at one end or the other. The larger
batches are a range of their own that is timed at 32 and at 64 positions:
the tuner's test is smaller than what a wide network moves for a large
batch, and what the order of a launch is worth grows with the batch. The
fastest four tiles of each order are timed for it. The candidates are
timed in three rounds, in turns, and the median of the rounds counts, as
the speed of a card drifts a little within seconds; one round where an
evaluation takes more than 150 ms.

With a small batch most of a GPU is idle, and a launch takes as long as a
single work item does: what counts then is the number of instructions of
an item, not the work in total. The tiles for small batches may therefore
be narrower than the packed tiles of the weights, down to a single output:
a work group still copies whole packed tiles to local memory, and four or
eight times as many items share them. They may be wider as well, but a
tile 8 wide is slower on weights that are packed for tiles of 4 than on
its own packing, so the weights are packed 8 wide for all the tiles up to
that width, and the tuner times every tile on the packing it will run on.
The same holds for the fused kernel between two convolutions, which exists
a second time with one channel per work item instead of a vector of four;
which of the two a batch size uses is timed in the network as well.

## Kernel launches

A GPU needs about as long to start a small kernel as to run it, so for
small batches the number of launches per evaluation decides the speed. On
such devices the backend therefore runs the kernels that sit between two
matrix multiplications of a residual tower as one (`fuse`): the output
transform with bias, squeeze-and-excitation scaling, skip connection and
activation, and the input transform of the next convolution. The 16 tiles
of a position form a work group; the squares they produce go through local
memory to the overlapping tiles of the input transform. The
squeeze-and-excitation pool is taken from the untransformed output of the
convolution, where the sum of the four squares of a tile is a combination
of nine of its sixteen values. The number of launches per evaluation is
printed at startup.

A small batch leaves most of a GPU idle, and what an evaluation costs then
is how much the single work items have to do one thing after the other.
For batches of up to 16 positions the squeeze-and-excitation kernel
therefore uses a larger work group and splits its sums between the items.

## Attention

Every query square of a head needs the keys and the values of all 64
squares of that head. On a GPU the 64 work items of a group are the
squares of one head of one position, and each copies its own key and value
to local memory first, so that a head is read from global memory once
instead of once per square. The 64 attention weights of an item stay in
registers. Devices with too little local memory for two rows of 64 by the
head depth, and CPU devices, use a kernel with one independent work item
per row and the keys transposed by a launch of their own.

On a GPU both kernels carry a hint for their work-group size of 64 items.
Mesa's radeonsi otherwise compiles a kernel for the largest group it
allows, which halves the vector registers of a work item, and then moves
about a hundred of them to memory in these two kernels. With the hint a
Radeon RX 470 evaluates batches of 9 and 17 positions of a BT4 network
0.7% faster.

## Search threads

The device runs one evaluation at a time here (`serialize`). The search
threads share one command queue and one set of work buffers. A thread that
finds the device busy leaves its batch in a line; whoever gets the device
next evaluates everything that is waiting as a single batch (`merge`),
since two small batches one after the other take the device longer than
both together.

A command queue for each search thread (`serialize=false`) is the
alternative, and it is not faster. On a GPU it also runs into a bug of
Mesa: the radeonsi driver crashes when two command queues of rusticl
launch the same kernel at once (seen with Mesa 26.3.2,
https://gitlab.freedesktop.org/mesa/mesa/-/work_items/17574). With the fix
proposed in https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47880
a Radeon RX 470 searched a 20x256 network with two threads at a fifth to a
quarter fewer nodes per second with a queue each than with the shared one,
and a BT4 network at the same speed. A CPU device uses all its cores for
one evaluation, and with PoCL on 12 threads two search threads got as many
positions evaluated through the shared queue as with a queue each, in one
run a third more.

## CPU devices

On an OpenCL CPU device (PoCL) the backend uses neither the kernels with
work-group local memory nor the fused launches (`gpu_kernels`, `fuse`);
they work there, but were not faster. lc0 starts a single search thread for
such a device.

PoCL uses every logical CPU unless told otherwise. On an idle machine that
is the fastest setting, and a thread count between the number of cores and
the number of logical CPUs is slower than either end. PoCL 7.1 (built with
OpenMP) on 6 cores with 12 threads, 20x256 network, batches of 24:

| PoCL threads         |  4 |   5 |   6 |  7 |  8 |  10 |  11 |  12 |
|----------------------|----|-----|-----|----|----|-----|-----|-----|
| positions per second | 87 | 109 | 124 | 82 | 92 | 111 | 123 | 133 |

With all logical CPUs in use, anything else that runs on the machine holds
up the whole evaluation: with a web browser open, a search got between 70
and 108 positions per second evaluated from one run to the next instead of
130, and about 100 with 6 threads instead of 122. On a machine that is not
left alone, the number of cores is the steadier choice
(`POCL_CPU_MAX_CU_COUNT=6`).

Mesa's llvmpipe (through rusticl, `RUSTICL_ENABLE=llvmpipe`) gives the right
results too, but is not worth using: on the same machine it evaluated 14
positions per second, a tenth of PoCL and less than the eigen backend does
on a single thread.

## Long evaluations

GPU drivers may reset the OpenCL context when a single job runs for more
than a few seconds (with amdgpu the process then reports "context lost").
The backend flushes the command queue once in a while for that reason
(`flush_work`). If a slow device still runs into the limit with a
large network, lower `max_batch` or the search minibatch size.

## Timed games with pondering

lc0 cannot take back an evaluation that is on the device. When it ponders,
the opponent's move finds up to one batch per search thread in flight; lc0
waits for them before it starts its own clock, and its time manager does
not see that wait. On a fast GPU it is a few milliseconds. With BT4 on an
RX 470 one batch takes about 0.3 s, and at 120 s + 2 s per move lc0 lost 7
of 50 games on time with the default `--move-overhead` of 200 ms, all of
them after the base time had run out. With `--move-overhead=1000` it lost
none of 26, its moves ending up to 0.55 s after its own limit.

So for timed games with pondering on a slow device, set `--move-overhead`
to the time of one batch per search thread plus a margin. The line that
the backend prints at startup gives the suggested minibatch size and the
time of 4 and of 8 positions to work that out from.

## License

Leela Chess is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Leela Chess is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

**The source files of this directory are not covered by any additional
permission.**

The Winograd transforms in `kernels/convolution.opencl` derive from the
previous OpenCL backend, which came from Leela Zero.
