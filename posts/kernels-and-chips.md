---
title: Understanding Kernels is One of the Keys to Unlocking RSI
date: 2026-12-21T00:00:00.000Z
tags: [ML Systems, CUDA, Triton, Pallas, Hardware]
summary: A first-principles walkthrough of how GPU kernels move data, how modern chips automate tiling, and an interactive kernel puzzle comparing CUDA, Triton, and Pallas.
image: images/kernels-and-chips/kernel-and-chip-cover.jpeg
---



## 1. Why kernels are the bottleneck between ideas and silicon

We like to talk about FLOPs as if they're a scarce resource in deep learning. On a modern GPU, you almost never run out of math -- you run out of patience waiting for bytes to arrive.

A lot of AGI timeline talk has shifted to Recursive Self-Improvement (RSI) related talk for a number of reasons. But if AI systems (or human researchers) are going to improve themselves with new ideas (faster training runs, novel architectures, custom optimizers, etc.), they'll eventually hit the same problem: how efficiently it maps onto silicon. Model code decides ***what*** math should happen; **kernels** decide whether the chip spends its time doing that math or sitting idle waiting for data. New model ideas only become real when someone maps them onto silicon with kernels — and that hardware-software co-design loop (architecture -> kernels -> utilization -> next chip) is what drives ML progress.

A **kernel** is simply a program that decides two things: which tiles of data get moved between memory tiers and which math runs on them before they leave.

To measure how well a kernel actually balances those two jobs -- moving bytes vs doing math, we use one ratio called **Arithmetic Intensity (AI)**: 

$$
\text{Arithmetic Intensity (AI)} = \frac{\text{FLOPs performed}}{\text{Bytes moved (HBM)}}
$$

Every chip has a **ridge point**: the ratio of its peak compute speed to its peak memory bandwidth. For an H100 SXM (3.35 TB/s of HBM bandwidth):

- **FP32 CUDA Cores** (~67 TFLOP/s): $\dfrac{67 \times 10^{12}}{3.35 \times 10^{12}} \approx 20\ \text{FLOPs/byte}$
- **BF16 Tensor Cores** (~989 TFLOP/s): $\dfrac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\ \text{FLOPs/byte}$

If your kernel's AI is **below** that ridge point, your math units sit idle waiting on memory (**memory-bound**). If it's **above**, data arrives fast enough to keep the chip saturated (**compute-bound**)—the core distinction Horace He breaks down in [Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html).

### Deriving it for Matmul ($C = A \times B$, size $N \times N$)

In deep learning, matrix multiplication is the main event because of a **surface-area-to-volume law**—its compute grows faster than its data:

- **Total FLOPs:** Each of the $N^2$ output elements in $C$ is a dot product of length $N$. Each step does 1 multiply + 1 add (**1 FMA, or Fused Multiply-Add**, which counts as 2 FLOPs), so:
  $$
  \text{FLOPs} = 2N^3
  $$
- **Ideal Bytes Moved (if you have infinite cache):** You only read $A$ ($N^2$), read $B$ ($N^2$), and write $C$ ($N^2$) once—that's $3N^2$ elements. In **BF16** (2 bytes per element), that is $6N^2$ bytes.
  $$
  \text{AI}_{\text{ideal}} = \frac{2N^3}{6N^2} = \frac{N}{3}\text{ FLOPs/byte}
  $$

  For any reasonably large $N$ (say $N \ge 1024$), $\frac{N}{3} \approx 341\text{ FLOPs/byte}$—comfortably **past** the H100's 295 FLOPs/byte Tensor Core ridge point.
- **Naive Bytes Moved (no tiling / no reuse):** In a naive loop computing one element of $C$ at a time, every single multiply-add fetches one element of $A$ and one element of $B$ (2 elements = **4 bytes** in BF16) straight from HBM:
  $$
  \text{AI}_{\text{naive}} = \frac{2\text{ FLOPs}}{4\text{ bytes}} = \mathbf{0.5\text{ FLOPs/byte}}
  $$

  *(Even in FP32, it's $\frac{2\text{ FLOPs}}{8\text{ bytes}} = 0.25\text{ FLOPs/byte}$.)*
- **Tiled Bytes Moved (the real knob we control):** Real GPUs don't have infinite cache, so we process $C$ in tiles of size $B_M \times B_N$ using inner chunks of $B_K$ (with $b$ bytes per element, so $b = 2$ for BF16). Each tile step does $2 \cdot B_M \cdot B_N \cdot B_K$ FLOPs while loading $b \cdot (B_M \cdot B_K + B_K \cdot B_N) = b \cdot B_K \cdot (B_M + B_N)$ bytes from HBM (ignoring L2 reuse). Dividing them cancels $B_K$ out:

$$
\text{AI}_{\text{tile}} = \frac{2 \cdot B_M \cdot B_N}{b \cdot (B_M + B_N)}
$$

For a square tile ($B_M = B_N = B$), that simplifies to:

$$
\text{AI}_{\text{tile}} = \frac{B}{b}\text{ FLOPs/byte}
$$

Plug in $B = 1$ (no tiling) in BF16 and you get our exact naive number (**0.5 FLOPs/byte**). Plug in a classic $128 \times 128$ tile and you jump to **64 FLOPs/byte**—still short of the H100's 295 FLOPs/byte ridge point from HBM alone, which is why real kernels rely on L2 cache reuse (and why newer architectures pair neighboring SMs to share bigger tiles).

> *Note: this formula is purely algorithmic—it sets the ceiling for a given tile size. Features like TMA, `wgmma`, and `tcgen05` don't change the formula; they just let you afford bigger tiles and overlap the data movement with the math so you actually hit it.*

The punchline: **you didn't change the math at all**, yet failing to reuse data collapses your arithmetic intensity from $\frac{N}{3}$ down to **0.5 FLOPs/byte**—leaving roughly 99% of an H100's Tensor Cores sitting idle. Every optimization in the rest of this post exists to push that dot back to the right across the roofline ridge point.

![NVIDIA H100 SXM Roofline Model](images/kernels-and-chips/h100-sxm-roofline.svg)

*Figure 1: NVIDIA H100 SXM roofline model (`3.35 TB/s` HBM3, dense peaks). Moving from a naive loop (`B = 1`) to tiled kernels slides the workload up the 45° bandwidth ceiling toward the BF16 Tensor Core plateau.*

If you don't respect the chip's memory hierarchy, you stay trapped on the left side of the roofline - so let's see how these chips are actually built.

---

## 2. How a GPU is actually built (before Tensor Cores)

The hard physics reality is you can only fit so much memory next to the math core units. If hardware engineers could put 80GB of 1-cycle memory on chip next to the core processor then we wouldn't need kernel engineers.

Memory is a tradeoff between speed and density. Fast on-chip memory (**SRAM**, built from 6 transistors per bit) is physically huge and expensive per gigabyte. Dense off-chip memory (**DRAM / HBM**, built from 1 transistor + 1 capacitor per bit) packs gigabytes cheaply, but moving bits across millimeters of silicon and interposer wires takes hundreds of clock cycles and burns far more energy than the math itself.

Because of this the name of the game in kernel engineering is trying to keep your compute cores as busy as possible by preparing the data as early as possible. The game that comes to my mind when kernel engineering is that **Overcooked** restaurant kitchen co-op game. You have dozens of separate kitchen rooms (Streaming Multiprocessors), each packed with chef squads trying to crank out dishes as fast as possible. The ingredients live in a giant freezer out back, but walking to the freezer takes forever. So the kitchen relies on a shared prep counter in the middle of the room and tiny personal cutting boards right in front of the stoves. Every optimization in this post is really just figuring out how to stop your chefs from sprinting back to the freezer for every single onion.

In real silicon (using H100 ballpark numbers), that kitchen maps onto a **4-tier memory pyramid**:

![GPU Memory Hierarchy vs. The Overcooked Kitchen](images/kernels-and-chips/gpu-memory-hierarchy-pyramid.jpeg)

*Figure 2: The 4-tier GPU memory hierarchy (H100 ballpark specs) mapped onto the Overcooked kitchen analogy — from ~1-cycle private registers up to ~400–600-cycle HBM.*

### Software hierarchy vs. physical silicon

To program this kitchen, CUDA gives you a nested software hierarchy—and the single most important thing to understand is **which software unit maps to which piece of hardware**:

- **Thread:** One scalar execution lane—a single **chef** with their own private registers (personal cutting board).
- **Warp (32 threads):** The actual unit of scheduling. All 32 threads in a warp execute in lockstep, like a synchronized **Chef Squad**.
- **CTA / Thread Block (up to 1,024 threads):** A group of warps cooperating on one tile of output. **1 CTA is pinned to 1 Streaming Multiprocessor (SM)** for its entire lifetime. Because all its warps live in the same kitchen room, they share the same **SMEM** prep counter and coordinate with `__syncthreads()` (ringing the prep bell).
- **Grid:** All the CTAs launched for your kernel, spread across the GPU's 100+ kitchen rooms (SMs).

Inside each SM, the hardware is split into **4 sub-partitions (SMSPs)**—think of them as 4 cooking stations. Each SMSP has its own **warp scheduler**, a private **64 KB slice of the Register File**, and its own **CUDA Cores** for general scalar math (FP32, indexing, and activations like ReLU or SiLU). *(Modern SMs also pack 4 dedicated **Tensor Cores** for matrix tiles, which we'll bring in once we've mastered the basics in Section 3.)*

### Latency hiding: why GPUs love having too many warps

Even with this hierarchy, a trip to HBM still takes ~400–600 cycles. A GPU doesn't make that trip faster. It **hides it**.

Unlike a CPU, where switching threads means saving state to RAM and flushing caches, a GPU switches warps in **zero clock cycles**. Every resident warp's registers stay permanently live in the SM's 256 KB Register File, so every chef squad already has its own cutting board laid out.

When Warp 0 hits a slow HBM load and stalls, the SMSP's hardware warp scheduler doesn't wait. On the very next clock tick, it points the math units at Warp 1 (whose data is already in registers) and executes an FMA. By the time the scheduler cycles through Warps 1, 2, 3..., Warp 0's data has arrived from HBM and it's ready to run again.

:::embed embeds/latency-hiding.html 575

*Figure 3: Interactive SMSP warp scheduler simulation (GTO issue). Compare 1, 2, and 4 resident warps per SMSP—with enough warps, memory waits are hidden behind other warps' math in 0 cycles.*

This creates the **core tradeoff of GPU kernel programming**:

- Give each thread a **bigger tile** to compute, and you get better data reuse with fewer trips to HBM and SMEM.
- **But** bigger tiles eat more registers per thread, which means fewer warps fit in the SM's fixed 256 KB Register File (**lower occupancy**). Push it too far and registers spill out to slow local memory (**register spilling**).
- If occupancy drops too low, *every* resident warp can end up waiting on HBM at the same time, and the math units stall anyway.

Now that we know how the kitchen is laid out and why overloading your cutting board kills occupancy, let's watch what happens when we actually run a matrix multiply on it, step by step from naive code to 2D register tiling.

---

## 3. How you actually program a kernel: the 3-level tiling ladder

Every version of a GEMM kernel computes the exact same number of FMAs ($MNK$, or $2MNK$ FLOPs). The only thing that changes as you optimize it is **how many times you drag the same numbers across the memory pyramid**. *(If you want to follow this progression in full C++ benchmarks, Sean Zhang's [Hitchhiker's Guide to CUDA SGEMM](https://www.seanzhang.me/blog/cuda_gemm) and Simon Boehm's [CUDA Matmul Worklog](https://siboehm.com/articles/22/CUDA-MMM) are two of the best walkthroughs on the internet.)*

Remember the tiling formula from Section 1: arithmetic intensity scales with your tile size ($AI \propto B$). To climb out of the memory-bound region of the roofline, you apply that exact same trick twice: first to protect HBM, and then to protect SMEM.

:::embed embeds/tiling-ladder.html 1020

*Figure 4: Interactive 3-level tiling walkthrough (`32×32` output block, `K = 32`). Switch between `v1` (Naive), `v2` (SMEM tiling), and `v3` (2D Register tiling), click any block in `C`, and press Play or Step to watch memory traffic drop while total FMAs stay identical (`32,768`).*

You can use the interactive walkthrough above to step through all three versions and watch the memory counters drop. Here is the core bottleneck that forces each jump:

### v1: Naive (HBM-bound)

Each thread computes a single output element $C[i, j]$ by looping across $K$, reading one float from $A$ and one float from $B$ straight from HBM on every step. Because adjacent threads need the exact same rows of $A$ and columns of $B$, the GPU ends up fetching the same data from the freezer hundreds of times. You are pinned hard to the left side of the roofline.

### v2: Shared memory tiling (SMEM-bound)

Instead of every thread walking to HBM alone, the whole CTA cooperates. All threads load one $B_M \times B_K$ tile of $A$ and one $B_K \times B_N$ tile of $B$ into SMEM, and then run their inner loop entirely out of SMEM.

Because warps inside a CTA execute independently, you have to place **two** `__syncthreads()` **calls** inside every $K$-tile loop. Calling `__syncthreads()` acts as a block-wide barrier: every warp in the CTA must pause at that line until all warps arrive, guaranteeing that all SMEM writes before it are finished and visible.

1. **First** `__syncthreads()` **(after loading into SMEM, before math):** pauses fast warps so they don't start reading uninitialized garbage before slower warps finish copying their slices of `As` and `Bs`.
2. **Second** `__syncthreads()` **(after math, before the next load):** pauses fast warps so they don't overwrite `As` and `Bs` with tile $k+1$ while slower warps are still computing on tile $k$.

Global memory traffic drops by a factor of the tile size. But once HBM stops being the bottleneck, a new one appears immediately: **SMEM bandwidth**. In v2, every single FMA still requires 2 reads from SMEM. Your chefs stopped walking to the freezer, only to get stuck in a traffic jam at the shared prep counter.

### v3: 2D register tiling (Compute-bound)

To relieve the prep counter, each thread stops computing just 1 output and instead owns a small $T_M \times T_N$ patch of $C$ (like $8 \times 8 = 64$ outputs) kept live in its own registers.

On each tick of the inner $k$ loop, the thread pulls just $T_M$ floats from `As` and $T_N$ floats from `Bs` into registers, then computes their **outer product**: $T_M \times T_N$ FMAs from only $T_M + T_N$ SMEM reads. Click any thread cell below to trace how a single thread pulls its slices from SMEM into registers.

:::embed embeds/inside-sm.html 860

*Figure 5: Zoom inside one SM (4 SMSPs). Click any thread tile `T(r, c)` or step `inner k = 0..3` to trace how `a_frag` and `b_frag` stream from shared SMEM into one SMSP's private 64 KB Register File for the `2×2` outer product.*

### The last-mile hardware plumbing

Register tiling gets you most of the way to peak FP32 performance, but a few low-level hardware details can still quietly tank your throughput if you ignore them:

- **Global memory coalescing (**`float4`**):** HBM serves data in wide 128-byte cache lines. When all 32 threads in a warp read consecutive floats, the hardware merges them into a single clean transaction. Strided reads waste most of your bandwidth. Packing loads into 128-bit `float4` instructions cuts instruction overhead even further.
- **SMEM bank conflicts and XOR swizzling:** The shared prep counter isn't one wide-open table. It is a **32-cubby ingredient shelf (32 banks)**, each 4 bytes wide, where only one thread can reach into a cubby per cycle. If all 32 threads hit different banks, they finish in 1 cycle; if they hit the same bank for different addresses (a 32-way bank conflict), their accesses serialize one by one. Adding padding or applying **XOR swizzling** (`smem[row][row ^ col]`) scrambles the bank assignments so all 32 threads read in parallel with zero wasted memory. *(Hardware quirk: if all 32 threads read the exact same 4-byte address, the hardware broadcasts it in 1 cycle with no conflict.)*
- **Double buffering (software pipelining):** Even with tiling, threads still stall while waiting for the next $K$-tile to arrive from HBM. Allocating two SMEM buffers lets you compute on tile $k$ while asynchronously prefetching tile $k+1$ into the second buffer.
- **L2 cache swizzling (CTA scheduling):** Launching CTAs in naive row-major order makes parallel SMs stream huge, non-overlapping chunks of $B$ and thrash the 50 MB L2 cache. Reordering CTA indices into 2D strips ("threadblock swizzling") lets neighboring SMs reuse the same tiles of $A$ and $B$ out of L2 before going to HBM.
- **Wave quantization (the tail effect):** If an H100 has 132 SMs and your tiled matrix produces 133 CTAs, the first 132 run together in Wave 1 and the last 1 runs alone in Wave 2 while 131 SMs sit idle. Choosing tile sizes that divide cleanly into the SM count (or using techniques like Split-K and persistent kernels) avoids paying for a nearly empty final wave.

Writing all of this by hand on FP32 CUDA Cores already takes real effort. Now imagine what happened when NVIDIA added **Tensor Cores** that execute matrix math an order of magnitude faster: manual thread-driven loads and block-wide `__syncthreads()` stalls simply couldn't feed the stove fast enough anymore. That is why modern chips started turning this entire ladder into dedicated silicon.

---

## 4. How modern chips automate the ladder (Hopper, Blackwell & TPU)

In Section 3, we had to manually orchestrate every single step of the tiling ladder: threads issued `float4` loads, copied tiles through registers into SMEM, rang the `__syncthreads()` bell twice per loop, and juggled double buffers by hand.

That worked when FP32 CUDA Cores were the stove. Then NVIDIA added **Tensor Cores**—dedicated matrix-multiply units an order of magnitude faster than scalar cores. Suddenly, the bottleneck flipped: if your chefs spend half their cycles issuing memory instructions, computing addresses, and waiting at block-wide `__syncthreads()` barriers, the Tensor Cores sit starving.

Over the last three GPU generations, NVIDIA's solution has been simple: **take every manual trick from Section 3 and bake it straight into silicon.**

| **Feature**                | **Ampere (`sm80`)**                                              | **Hopper (`sm90`)**                                                  | **Blackwell (`sm100`)**                                                                 |
| -------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| **HBM $\rightarrow$ SMEM** | `cp.async` (threads still compute addresses, bypasses registers) | **TMA** (1 thread launches a full 2D tile copy + hardware swizzling) | **TMA** (plus 2-CTA MMA multicast across paired SMs)                                    |
| **Matrix Math**            | `mma.sync` (**1 warp / 32 threads**, synchronous)                | `wgmma` (**1 warpgroup / 128 threads**, async, reads SMEM directly)  | `tcgen05.mma` / **UMMA** (**1 single thread** launches it, async, supports 2-CTA pairs) |
| **Synchronization**        | `__syncthreads()` (freezes whole CTA)                            | `mbarrier` (TMA async producer/consumer signaling)                   | `mbarrier` (plus cross-CTA UMMA cluster barriers)                                       |
| **Accumulators**           | Register File (256 KB)                                           | Register File (256 KB)                                               | **TMEM** (dedicated 256 KB Tensor Memory)                                               |

![Ampere, Hopper, and Blackwell Tensor Core Dataflow Progression](images/kernels-and-chips/ampere-hopper-blackwell-dataflow.jpeg)

*Figure 6: Dataflow progression across Ampere (`sm80`), Hopper (`sm90`), and Blackwell (`sm100`) — from staging inputs and accumulators in the Register File (`mma.sync`), to direct SMEM reads (`wgmma`), to dedicated 256 KB Tensor Memory (`TMEM`) accumulators (`tcgen05.mma`) that free the Register File from the inner loop.*

### From thread tiling to warp and warpgroup tiling

Notice how the unit of execution changed in that table. In Section 3, we chopped a CTA tile (say, $128 \times 128$) straight into individual thread register tiles ($8 \times 8$), because scalar CUDA Cores let a single thread run FMAs on its own. Tensor Cores do not work that way, instead they execute matrix instructions collectively across a group of threads.

- **Ampere (**`mma.sync` **— warp-level tiling):** An `mma.sync` instruction requires an entire **warp (32 threads)** to cooperate on a single 2D matrix tile. Instead of assigning threads directly across the CTA, you insert a middle layer aka **warp-level tiling**. This chops the $128 \times 128$ CTA tile into dedicated 2D sub-tiles (like $64 \times 32$) where each warp owns and computes its own slice together.
- **Hopper (**`wgmma` **— warpgroup-level tiling):** [`wgmma`](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html) scales that up one more notch to a **warpgroup (4 warps / 128 threads)** operating together on an even larger tile, reading inputs straight out of SMEM without staging them through registers first.

### Hopper's leap: Warp Specialization and `mbarrier`

Even with faster instructions, the old synchronous loop (`load` $\rightarrow$ `__syncthreads()` $\rightarrow$ `compute` $\rightarrow$ `__syncthreads()`) wastes too much time. Ringing a kitchen-wide bell freezes every chef in the room just because one delivery is still on the way.

Hopper (`H100`) breaks this with **three hardware primitives** that let you run a fully asynchronous [warp-specialized GEMM pipeline](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/):

1. **TMA (Tensor Memory Accelerator):** Instead of 128 threads calculating pointer offsets to copy a tile from HBM to SMEM, **one single thread** hands a tensor descriptor to the TMA hardware engine. TMA fetches the entire 2D tile asynchronously in the background, handles out-of-bounds clamping, and applies **SMEM XOR swizzling automatically** on the way in.
2. **Warp Specialization (Producer vs. Consumer):** Because TMA only needs one thread to fire loads, you stop making every warp do the same job and split the CTA into dedicated roles: a **Producer warp** (the delivery runner, doing zero math and only firing TMA requests to keep SMEM buffers stocked) and **Consumer warpgroups** (the line cooks, doing zero HBM loading and continuously feeding `wgmma` instructions to the Tensor Cores as soon as tiles land in SMEM).
3. **`mbarrier` (replacing `__syncthreads()`):** Instead of halting the entire CTA, producers and consumers coordinate through lightweight asynchronous barriers (`mbarrier`). When TMA finishes dropping tile $k$ onto the prep counter, it automatically flips the `mbarrier` for that buffer. The consumer warpgroup starts cooking on tile $k$ immediately and signals a second `mbarrier` when it is done so the producer can safely refill that slot.

![Hopper Asynchronous Warp-Specialized Pipeline](images/kernels-and-chips/hopper-warp-specialized-pipeline.jpeg)

*Figure 7: Hopper asynchronous warp-specialized pipeline. The producer warp continuously issues TMA loads (`HBM → SMEM`) while the 128-thread consumer warpgroup runs `wgmma` on the alternating SMEM buffer, coordinated via `mbarrier` arrive/release signals.*

This asynchronous design also pairs cleanly with **persistent kernels**, a software scheduling pattern for fixing **wave quantization** from Section 3. Instead of launching thousands of short-lived CTAs and paying for an empty tail wave, you launch exactly one CTA per SM (132 on an H100) and loop over output tiles in software. That lets you overlap the epilogue (writing finished tile $i$ back to HBM) with the TMA load for tile $i+1$.

### Blackwell's twist: Fixing the Register File bottleneck

Hopper solved data movement into SMEM, which immediately exposed the next wall: **the Register File**.

In `wgmma`, the giant FP32 accumulator matrix still lives in the SM's 256 KB Register File. That eats up so many registers that you constantly risk **register spilling**, where the compiler runs out of registers and is forced to dump overflow values back out to slow HBM/L2 ("local memory"). This is especially painful in fused kernels like FlashAttention, where scalar CUDA Cores need register space right next to the Tensor Cores to run softmax.

Blackwell (`B200`) fixes this with two clean changes (detailed in [Colfax's Blackwell Tensor Memory tutorial](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/)):

- **TMEM (256 KB Tensor Memory):** A brand-new, dedicated on-chip memory tier sitting right beside the Tensor Core solely for accumulators. During the inner $K$-loop, [`tcgen05.mma`](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/tcgen05_programming.html) reads from SMEM and accumulates directly into TMEM without touching the Register File at all. Threads only pull the finished tile from TMEM into registers (`tcgen05.ld`) at the very end for the epilogue.
- **Single-thread launch + 2-CTA pairs:** Launching a massive Tensor Core op no longer requires herding 128 threads in lockstep—a **single thread** issues `tcgen05.mma`. Better yet, two neighboring CTAs in a cluster can pair up (`cta_group::2`) to compute a single giant tile (like $256 \times 256$) together, sharing their inputs across SMs. Remember our formula from Section 1 ($AI = B / b$): doubling the effective tile size cuts HBM traffic in half again.

### The plot twist: How Google TPUs skip half of this

If you zoom out, notice the arc NVIDIA just took: GPUs started as thousands of independent scalar threads sharing caches, and spent a decade bolting on TMA, `mbarrier`, TMEM, and 2-CTA clusters to turn them into asynchronous tile engines.

**Google TPUs** took the opposite bet from day one (the JAX Scaling Book's [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) and [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/) give a great side-by-side mental model). Instead of building a general-purpose kitchen with 132 tiny rooms and thousands of independent chefs, a TPU is an industrial factory line built strictly around giant matrix tiles.

| **Dimension**            | **NVIDIA GPU (Hopper / Blackwell)**                                          | **Google TPU (v5p / v6e Trillium)**                                                              |
| ------------------------ | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| **Execution model**      | **SIMT** (thousands of threads grouped into warps, hardware warp schedulers) | **SIMD / VLIW** (1 scalar control thread driving massive vector & matrix units)                  |
| **Matrix engine**        | 100+ SMs with small distributed Tensor Cores                                 | 2–4 massive **MXUs** ($128 \times 128$ on v5p; $256 \times 256$ on v6e) per TensorCore (1–2 cores/chip) |
| **Scalar / vector math** | CUDA Cores (mixed right next to Tensor Cores)                                | Dedicated **VPU** (Vector Processing Unit)                                                       |
| **On-chip memory**       | Small SMEM (~228 KB/SM) + Registers + TMEM + hardware L1/L2 caches           | One massive, **software-managed VMEM** scratchpad (tens of MBs per core), no hardware data cache |
| **Data movement**        | TMA + hardware caching + warp-level latency hiding                           | Explicit **DMA engine** statically scheduled by the XLA compiler (or **Pallas**)                 |

Because a TPU has no hardware caches to thrash and no warp schedulers juggling thousands of threads, you don't worry about occupancy, register spilling, or bank-conflict swizzling in the same way. The tradeoff is flexibility: when your workload is dense matrix math and regular tiles, the TPU's giant systolic array and explicit DMA pipeline are brutally efficient; when your workload gets messy, sparse, or branch-heavy, the GPU's fine-grained thread hierarchy still shines.

![NVIDIA H100 SXM5 GPU vs. Google TPU Architecture](images/kernels-and-chips/nvidia-gpu-vs-google-tpu-architecture.jpeg)

*Figure 8: Architectural contrast between an NVIDIA H100 SXM5 GPU (SIMT with 132 SMs, hardware warp schedulers, and hardware-managed L1/L2 caches) and a Google TPU TensorCore (VLIW/SIMD with compiler-scheduled Scalar, Vector, and Matrix Multiply Units backed by software-managed VMEM).*

Whether you are writing CUDA/CuTe for Blackwell, Triton for Hopper, or Pallas for TPU, the underlying physics never changes: **push your arithmetic intensity past the ridge point, keep the scratchpad full, and never let the math unit wait on HBM.** Now let's put that intuition to work in an interactive kernel lab.

---

## 5. Interactive Kernel Lab: Spot the Bug & Writing It 3 Ways

Reading about coalescing, barriers, and tile masking is one thing; spotting them in real code is another. Below are three common kernel bugs that need to be solved in this puzzle, paired with a side-by-side implementation of the same tiled GEMM inner loop across CUDA, Triton, and Pallas.

### Spot the Bug: Diagnose 3 Real Kernel Failures

Each snippet below has one subtle bug that either craters HBM bandwidth, corrupts outputs intermittently, or crashes on non-square shapes. Click directly on the line you think is responsible.

:::embed embeds/spot-the-bug.html 580

*Figure 9: Interactive 3-challenge kernel diagnostic lab covering CUDA memory coalescing, SMEM barrier synchronization, and Triton boundary masking.*

### One Tiled GEMM, Three Ways (CUDA, Triton, Pallas)

Whether you write raw CUDA C++, [OpenAI Triton](https://triton-lang.org/main/getting-started/tutorials/), or [JAX Pallas](https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html), the underlying hardware steps never change: compute tile coordinates, stage data from HBM into on-chip scratchpad (SMEM on a GPU, VMEM on a TPU), synchronize, and run the multiply-accumulate loop. Switch tabs below to see how the exact same four steps map across all three programming models.

:::embed embeds/gemm-dialects.html 660

*Figure 10: Side-by-side syntax cheat sheet for the same tiled GEMM inner loop across thread-level CUDA C++, block-level OpenAI Triton, and JAX Pallas on TPU.*

---

## 6. Where this goes next (future deep dives)

The roofline bounds, memory hierarchy, and pipelining mechanics in this post matter for more than just hand-tuning a single GEMM. They are a direct bottleneck to model research and Recursive Self-Improvement (RSI). As Sara Hooker framed it in [*The Hardware Lottery*](https://arxiv.org/abs/2009.06489), research ideas often win or die based on how well they fit existing hardware and software kernels rather than their theoretical merit. Novel architectures, sparse routing, and custom low-precision ops frequently stall simply because they lack fast implementations and run an order of magnitude slower than standard dense matrix math. That also makes kernel engineering one of the cleanest testbeds for self-improving AI systems, since it provides an objective, verifiable reward signal (numerical correctness paired with hard profiler latency) where every efficiency gain compounds directly into faster RL rollouts, cheaper test-time compute, and shorter training runs. Moving from single-chip GEMMs to fused attention, FP4/FP8 scaling, and multi-chip collectives all comes back to the same hardware physics.

Future deep dives will build directly on these same physics. On a single chip, that means unpacking specific kernel breakthroughs like FlashAttention, block-sparse kernels, and megakernels that fuse entire model layers into persistent executions to eliminate HBM round-trips. Scaling past a single device adds another tier to the memory hierarchy: coordinating many chips through parallelism strategies and high-bandwidth interconnects like NVLink and ICI, where overlapping matrix math with collective communication becomes the primary challenge. Mastering these constraints is what determines how fast both human researchers and future automated systems can push the frontier.

---

## References & further reading

- Horace He — [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)
- Sean Zhang — [Hitchhiker's Guide to CUDA SGEMM](https://www.seanzhang.me/blog/cuda_gemm) & Simon Boehm — [CUDA Matmul Worklog](https://siboehm.com/articles/22/CUDA-MMM)
- JAX Scaling Book — [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) & [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/)
- Colfax Research — [CUTLASS Tutorial: GEMM Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) & [Writing GEMM Kernels Using Tensor Memory for NVIDIA Blackwell GPUs](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/)
- NVIDIA CUTLASS — [WGMMA Programming](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html) & [tcgen05 MMA Programming](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/tcgen05_programming.html)
- OpenAI Triton — [Official Tutorials](https://triton-lang.org/main/getting-started/tutorials/) & JAX — [Pallas TPU Quickstart](https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html) / [Pallas Matmul](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html)
- Sara Hooker — [The Hardware Lottery](https://arxiv.org/abs/2009.06489)
