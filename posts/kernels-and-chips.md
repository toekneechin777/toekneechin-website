---
title: Understanding Kernels is one of the keys to unlocking RSI
date: 2026-12-01
tags: [ML Systems, CUDA, Triton, Pallas, Hardware]
summary: A first-principles walkthrough of how GPU kernels move data, how modern chips automate tiling, and an interactive kernel puzzle comparing CUDA, Triton, and Pallas.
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

If your kernel's AI is **below** that ridge point, your math units sit idle waiting on memory (**memory-bound**). If it's **above**, data arrives fast enough to keep the chip saturated (**compute-bound**).

### Deriving it for Matmul ($C = A \times B$, size $N \times N$)

In deep learning, matrix multiplication is the main event because of a **surface-area-to-volume law**—its compute grows faster than its data:

- **Total FLOPs:** Each of the $N^2$ output elements in $C$ is a dot product of length $N$. Each step does 1 multiply + 1 add (**2 FLOPs**), so:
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
- **Tiled Bytes Moved (the real knob we control):** Real GPUs don't have infinite cache, so we process $C$ in tiles of size $B_M \times B_N$ using inner chunks of $B_K$ (with $b$ bytes per element, so $b = 2$ for BF16):
  - **FLOPs per tile step:** $2 \cdot B_M \cdot B_N \cdot B_K$
  - **Bytes loaded from HBM (ignoring L2 reuse):** $b \cdot (B_M \cdot B_K + B_K \cdot B_N) = b \cdot B_K \cdot (B_M + B_N)$
  - **Divide them ($B_K$ cancels out):**
    $$
    \text{AI}_{\text{tile}} = \frac{2 \cdot B_M \cdot B_N}{b \cdot (B_M + B_N)}
    $$

  For a square tile ($B_M = B_N = B$), that simplifies to:
  $$
  \text{AI}_{\text{tile}} = \frac{B}{b}\text{ FLOPs/byte}
  $$

  Plug in $B = 1$ (no tiling) in BF16 and you get our exact naive number (**0.5 FLOPs/byte**). Plug in a classic $128 \times 128$ tile and you jump to **64 FLOPs/byte**—still short of the H100's 295 FLOPs/byte ridge point from HBM alone, which is why real kernels rely on L2 cache reuse (and why newer architectures pair neighboring SMs to share bigger tiles).
  > *Note: this formula is purely algorithmic—it sets the ceiling for a given tile size. Features like TMA,* `wgmma`*, and* `tcgen05` *don't change the formula; they just let you afford bigger tiles and overlap the data movement with the math so you actually hit it.*

The punchline: **you didn't change the math at all**, yet failing to reuse data collapses your arithmetic intensity from $\frac{N}{3}$ down to **0.5 FLOPs/byte**—leaving roughly 99% of an H100's Tensor Cores sitting idle. Every optimization in the rest of this post exists to push that dot back to the right across the roofline ridge point.

![NVIDIA H100 SXM Roofline Model](images/h100-roofline.svg)

*Figure 1: NVIDIA H100 SXM roofline model (`3.35 TB/s` HBM3, dense peaks). Moving from a naive loop (`B = 1`) to tiled kernels slides the workload up the 45° bandwidth ceiling toward the BF16 Tensor Core plateau.*

If you don't respect the chip's memory hierarchy, you stay trapped on the left side of the roofline - so lets see how these chips are actually built. 

---

## 2. How a GPU is actually built (before Tensor Cores)

The hard physics reality is you can only fit so much memory next to the math core units. If hardware engineers could put 80GB of 1-cycle memory on chip next to the core processor then we wouldn't need kernel engineers.

Memory is a tradeoff between speed and density. Fast on-chip memory (**SRAM**, built from 6 transistors per bit) is physically huge and expensive per gigabyte. Dense off-chip memory (**DRAM / HBM**, built from 1 transistor + 1 capacitor per bit) packs gigabytes cheaply, but moving bits across millimeters of silicon and interposer wires takes hundreds of clock cycles and burns far more energy than the math itself.

Because of this the name of the game in kernel engineering is trying to keep your compute cores as busy as possible by preparing the data as early as possible. The game that comes to my mind when kernel engineering is that **Overcooked** restaurant kitchen co-op game. You have dozens of separate kitchen rooms (Streaming Multiprocessors), each packed with chef squads trying to crank out dishes as fast as possible. The ingredients live in a giant freezer out back, but walking to the freezer takes forever. So the kitchen relies on a shared prep counter in the middle of the room and tiny personal cutting boards right in front of the stoves. Every optimization in this post is really just figuring out how to stop your chefs from sprinting back to the freezer for every single onion.

In real silicon (using H100 ballpark numbers), that kitchen maps onto a **4-tier memory pyramid**:

![GPU Memory Hierarchy vs. The Overcooked Kitchen](images/memory_pyramid.jpeg)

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

[Draft the v1 -> v2 -> v3 walkthrough here...]

---

## 4. How modern chips automate the ladder (Hopper, Blackwell & TPU)

[TODO: Draft gen table + Hopper 3-track + mention UMMA + GPU vs TPU contrast table]

---

## 5. Interactive Kernel Lab: Diagnose → Tune → Write it 3 Ways

[TODO: Build interactive lab + run 1 real Triton/CUDA benchmark]

---

## 6. Where this goes next (future deep dives)

[TODO: Draft short teaser + closing reflection]

---

## References & further reading

- Horace He — [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)
- Sean Zhang — [Hitchhiker's Guide to CUDA SGEMM](https://www.seanzhang.me/blog/cuda_gemm)
- JAX Scaling Book — [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) & [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/)
- Colfax Research — [CUTLASS Tutorial: GEMM Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/)
- NVIDIA CUTLASS — [WGMMA Programming (CuTe Python DSL)](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html)
- Tri Dao et al. — [FlashAttention-3](https://tridao.me/blog/2024/flash3/)
- Together AI — [Last year we built megakernels. This year we deleted them](https://www.together.ai/blog/road-to-together-compiler)
