# Writing guide: Kernels, chips, and ML research (RSI loop)

Personal reference for a technical blog post on how custom kernels connect model architecture, training/inference, and chip design — across NVIDIA/CUDA/Triton, Google TPU/JAX/Pallas, and newer ASICs (MatX, Etched, AMD, etc.).

**Working thesis:** New model ideas only become real when someone maps them onto silicon with kernels. RSI (recursive self-improvement / hardware–software co-design) is that loop closing: architecture → kernels → utilization → faster iteration → better architecture.

**Emphasis for this draft:** Go deep on **chip architecture ↔ kernel code** — not just “we fused an op,” but *which hardware units the instructions talk to* (Hopper **TMA** + **WGMMA**; Blackwell **TMEM** / **`tcgen05`**; CuTeDSL layout algebra vs Triton’s hidden budgets), and careful TPU analogues (**SMEM↔VMEM**, **TMEM↔accumulator memory** — not “Tensor Cores = systolic arrays”).

---

## Post scaffold

### 1. Why kernels sit between models and chips
- What a “kernel” is (a program that owns tiles of compute + memory movement on-device)
- **First-principles geometry of GEMM:** \(O(N^2)\) data vs. \(O(N^3)\) math — every float in `A` and `B` gets reused \(N\) times, which is the *only* reason fast matmul is physically possible
- Compute-bound vs bandwidth-bound vs overhead-bound (**Roofline intuition:** e.g. H100 FP32 needs ~20 FLOPs/byte ≈ 40 FMAs/float from HBM; BF16 Tensor Cores need ~295 FLOPs/byte)
- Why framework ops leave FLOPs on the table (fusion, tiling, layout, launch overhead)
- Teaser: the interesting kernels are the ones that **expose new silicon features** (TMA, WGMMA / UMMA, SparseCore, …)

### 2. Chip mental models — how a GPU is built (before Tensor Cores)
- **Why memory has layers (physics, not software):** area (6T SRAM vs 1T1C DRAM) + wire distance/energy force a 4-tier pyramid:
  - **HBM / Global (~400–600 cyc, ~80 GB)** ↔ **L2 (~200 cyc, ~50 MB)** ↔ **SMEM (~20–30 cyc, up to ~228 KB/SM on H100)** ↔ **Registers (~1 cyc, 256 KB/SM = 64 KB/SMSP)**
  - *(Note: TPU's on-chip scratchpad **VMEM** sits at the SMEM tier conceptually, but is much larger — tens to ~128 MiB/chip — covered in §6.)*
  - *(Optional ELI5 framing — Overcooked kitchen analogy: Walk-in Freezer = HBM, Hallway Pantry = L2, 1 Kitchen Room = 1 SM, Shared Prep Counter = SMEM, Prep Bell = `__syncthreads()`, 4 Cooking Stations = 4 SMSPs, Personal Cutting Board = Registers, Stove = Compute Cores, Chef Squads = Warps)*

> **[VISUAL PLACEHOLDER · A]** Memory hierarchy / Overcooked map  
> Source: `study/cuda-gemm-visualizer/` · **Tab 1** (legend chips + Walk-in Freezer / Kitchen / Prep Counter / Cutting Board)  
> Embed: static screenshot *or* iframe with analogy toggle ON · Caption: “Four tiers, same kitchen metaphor — HBM is the freezer walk.”  
> Status: ✅ already built

- **CUDA software hierarchy (who contains whom) — learn this vocabulary once:**

  | Level | Also called | Contains | Why it exists |
  | --- | --- | --- | --- |
  | **Thread** | lane | 1 program counter + private registers | Smallest unit you write; owns a tiny slice of work (e.g. 1 cell or a `TM×TN` patch) |
  | **Warp** | — | **32 threads** (SIMT) | Hardware issue unit: one instruction broadcast to 32 lanes; unit of latency hiding / scheduling |
  | **Warpgroup** | — | **4 warps = 128 threads** | Hopper MMA *issue* grain (`wgmma`); on Blackwell, still used for epilogue / warp specialization — **not** for issuing `tcgen05` MMA (see §5) |
  | **CTA** | **Thread Block**, cooperative thread array | Up to 1,024 threads (GEMMs often 1 CTA / SM) | Scope of **SMEM** + `__syncthreads()` / mbarriers; stays pinned to **1 SM** for its lifetime |
  | **Cluster** | Thread Block Cluster | **2–16 CTAs** (Hopper+) | Neighboring CTAs can share distributed SMEM / cooperate on one MMA (`CtaGroup.TWO` on Blackwell) |
  | **Grid** | kernel launch | Many CTAs (grouped into clusters) | Covers the whole problem (e.g. all tiles of `C`) |

  Nesting (inner → outer): `Thread ⊂ Warp ⊂ Warpgroup ⊂ CTA (Thread Block) ⊂ Cluster ⊂ Grid`  
  **Hardware mapping (don't confuse with software nesting):** one **CTA → one SM**; inside that SM, warps are split across **4 SMSPs (Sub-Partitions)** — each SMSP has its own Warp Scheduler, private 64 KB Register File, and math units, while all 4 share the SM's SMEM. A **Cluster** can span multiple nearby SMs.

> **[VISUAL PLACEHOLDER · B]** Inside one SM (CTA/Block → 4 SMSPs → warps → registers)  
> Source: `study/cuda-gemm-visualizer/` · **Tab 2** (Order Tray partition + Shared Prep Counter + 4 Cooking Stations)  
> Embed: interactive preferred (click a `T(r,c)` to trace SMEM→regs) · Caption: “Why a whole CTA lives on one SM: one shared prep counter, private cutting boards.”  
> Status: ✅ already built

- **Latency hiding & the fundamental tradeoff:**
  - Instead of giant CPU caches, each SMSP keeps multiple warps' registers physically live and switches warps in **0 cycles** whenever one stalls on HBM (**occupancy**).
  - **Tradeoff:** bigger per-thread tiles → better register reuse, *but* higher register pressure → fewer resident warps (lower occupancy) or register spilling to slow local memory.

> **[VISUAL PLACEHOLDER · C]** Latency hiding / occupancy timeline  
> Source: `study/cuda-gemm-visualizer/` · **Tab 3** (1 vs 2 vs 4 warps/SMSP; red stall bubbles)  
> Embed: GIF of Play, or iframe · Caption: “0-cycle warp switch: the stove stays busy while another squad waits on the freezer.”  
> Status: ✅ already built

### 3. How you actually program a kernel (the 3-level tiling ladder — via CUDA SGEMM)
*Bridge section between basic GPU hardware (§2) and modern Hopper/TPU pipelines (§4–§6). Shows how every kernel optimization simply fixes whichever floor of the memory pyramid is currently choking.*  
*Primary home for the SGEMM visualizer — this is where readers should click Play.*

> **[VISUAL PLACEHOLDER · D]** Full tiling ladder (hero embed for §3)  
> Source: `study/cuda-gemm-visualizer/` · **Tab 1** · mode pills `v1` / `v2` / `v3` + Step/Play + traffic table  
> Embed: iframe (best) or three side-by-side screenshots at the same K-tile · Caption: “Same 32×32×32 = 32,768 FMAs — only memory traffic changes.”  
> Status: ✅ already built · *Ship this first if you only embed one interactive.*

- **v1 · Naive (1 thread = 1 output cell):** every thread fetches `A[row, k]` and `B[k, col]` directly from global memory (`2 global loads → 1 FMA = 0.5×`). Neighbors redundantly request the exact same elements (hardware L1/L2 catches some, still bandwidth-choked).

> **[VISUAL PLACEHOLDER · D1]** v1 Naive — empty SMEM / HBM arrows into SMSPs  
> Tab 1 · mode `v1` · zoom inset: `2 global loads → 1 FMA`

- **v2 · Shared Memory Tiling (fixes the HBM bottleneck):**
  - Whole block cooperatively loads a `BM × BK` tile of `A` and `BK × BN` tile of `B` into `As` / `Bs` (`__shared__`), hits `__syncthreads()`, computes `BK` steps from SMEM, hits `__syncthreads()` again.
  - For a `B × B` tile, cuts global load requests by **`B×`** (`32×` for `32×32`, `128×` for `128×128`), achieving **`B/2` FMAs per HBM float** (`16` for `32×32`, `64` for `128×128`).
  - **Why v2 is still slow:** the bottleneck just moved one floor down! Inner loop still does **2 SMEM reads per 1 FMA** (`LDS` traffic + instruction overhead choke the warp scheduler).

> **[VISUAL PLACEHOLDER · D2]** v2 SMEM tiling — HBM→SMEM then SMEM→1 scalar FMA  
> Tab 1 · mode `v2` · zoom inset: `2 SMEM reads → 1 FMA (0.5×)` · Caption: “Freezer fixed; prep counter now the bottleneck.”

- **v3 · 2D Register Tiling / Outer Product (fixes the SMEM bottleneck):**
  - Fewer threads, more outputs per thread: each thread owns a `TM × TN` patch (`float accum[TM][TN]`, e.g. `8×8 = 64` outputs) in private Registers.
  - On each tick of `k`, load `a_frag[TM]` + `b_frag[TN]` (`TM + TN` SMEM reads) and compute all `TM × TN` pairs purely in ~1-cycle registers! For `8×8`: **16 SMEM reads → 64 FMAs** (`4.0×` vs `0.5×` = **8× fewer SMEM reads than v2**).

> **[VISUAL PLACEHOLDER · D3]** v3 Register tiling — 1-thread outer-product zoom  
> Tab 1 · mode `v3` · zoom inset lighting `a0·b0`…`a1·b1` · *or* Tab 2 k-loop animate  
> Caption: “4 SMEM reads → 4 FMAs in registers (scales to 16→64 at 8×8).”  
> Status: ✅ already built

> **[VISUAL PLACEHOLDER · E]** Line-by-line CUDA walkthrough (synced to animation)  
> Source: Tab 1 · “CUDA code — line-by-line walkthrough” panel (HBM/SMEM/REG/SYNC pills)  
> Embed: screenshot of highlighted rows at OUTER PRODUCT step, *or* keep interactive next to iframe  
> Caption: “Left = CUDA C++; right = what the silicon/kitchen is doing.”  
> Status: ✅ already built

- **The 4 hardware plumbing details that take you from 50% → 95% peak:**
  - **Global memory coalescing + `float4` (128-bit) vectorized loads:** adjacent threads in a warp read adjacent addresses → merged into 128B memory transactions; `float4` cuts load instruction count 4×.
  - **SMEM bank conflicts → padding vs. swizzling (keep short — one figure + 4 bullets):**
    - SMEM = **32 banks** of 4-byte drawers (`bank = float_idx % 32`). Warp hits 32 different banks → 1 cycle; multiple threads hit the *same* bank at different addresses → serialized (up to 32× slower).
    - **Old fix — padding** (`As[32][33]`): shifts rows so columns don't collide, but wastes SMEM and breaks 128-bit alignment (`float4` / `ldmatrix` / TMA).
    - **Modern fix — swizzle** (`phys_col = col ^ row`): XOR permutation, **zero wasted bytes**, alignment intact, conflict-free for both row writes and column/tile reads. Show a tiny 4×4 `col` vs `col ^ row` grid — don't derive CuTe bit masks in the main post.
    - **Bridge:** Hopper **baked swizzle into TMA** (32B/64B/128B descriptor modes); CuTe `Swizzle<B,M,S>` is the software name for the same idea. Mention once here, revisit in §5.

> **[VISUAL PLACEHOLDER · F]** Bank conflicts (partial) + swizzle (not built yet)  
> Source today: Tab 2 · 32-bank strip (`Bank = float_index % 32`) — good for “what is a bank?”  
> Still need: side-by-side **padding vs XOR swizzle** 4×4 grid (static SVG/PNG is enough for v1 post)  
> Status: 🟨 banks ✅ · swizzle ❌ TODO

  - **Warp tiling:** shaping how warps tile the `BM × BN` block so accesses across 32 threads stay conflict-free and coalesced.
  - **Double buffering / software pipelining:** allocate 2 SMEM buffers so you prefetch tile `k+1` from HBM while computing tile `k` (hiding memory latency).

> **[VISUAL PLACEHOLDER · G]** Double-buffer / LOAD∥MMA pipeline (Colfax Fig. 1–2 style)  
> Optional static: stages `S0`/`S1` — TMA/`cp.async` fills next while WGMMA/`mma` eats current  
> Soft stand-in today: Tab 3 occupancy (idea #1 only) · Status: ❌ TODO for full pipeline still

- **The punchline bridge to §4 & §5 (modern silicon automates this ladder):**
  - *Important accuracy note:* FP32 SGEMM runs on **FP32 CUDA Cores**; ML BF16/FP16/FP8 uses the **exact same 3-level tiling hierarchy**, except modern silicon replaces the hand-coded steps with dedicated engines:
    - Hand-coded `float4` HBM→SMEM + double-buffering → **Hopper TMA** / **TPU DMA**
    - Hand-coded SMEM layout / XOR swizzle → **TMA swizzle modes** / CuTe `Swizzle<…>`
    - Hand-coded `2D register outer product` on CUDA Cores → **Hopper WGMMA** / **Blackwell UMMA (`tcgen05`) + TMEM** / **TPU MXU** *(role analogy, not “literal systolic wires”)*
    - `__syncthreads()` → **`mbarrier` / warpgroup `fence-commit-wait`**

### 4. Evolution ("Feed the beast") & programming stacks
*Frame from [Colfax: GEMM pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/): Tensor Cores got so fast that each NVIDIA generation mainly adds better hardware for **hiding copy latency (GMEM→SMEM) behind MMA**.*

- **Three latency-hiding ideas (complementary; different scopes):**
  1. **Excess warps / occupancy** (classic GPU) — many warps resident; scheduler switches in ~0 cycles when one stalls on memory (Tab 3 visual).
  2. **Multistage pipeline (double-/N-buffer SMEM)** — keep 2+ SMEM stages; while MMA reads stage `i`, async-load stage `i+1`. Same warps can be both producer and consumer once copy is async.
  3. **Warp specialization** — dedicate some warps to **copy (producers)** and others to **MMA (consumers)**; sync with barriers. Old idea (~2011); became *best practice again on Hopper* with TMA + warpgroup register reallocation.

- **NVIDIA generations → what unlocked in kernel code:**

  | Generation | Latency-hiding / pipeline tools you actually write | One-line “what unlocked” |
  | --- | --- | --- |
  | **Volta** | Tensor Cores (`wmma`); still mostly sync loads + occupancy | Math becomes a “beast” — feeding it starts to matter |
  | **Ampere** | **`cp.async`** + multistage SMEM buffers; `ldmatrix` / `mma.sync` | Same warp issues async copy for *next* tile, then MMA on *current* — FA2-style multistage kernels |
  | **Hopper** | **TMA** + **WGMMA** (128-thread lockstep) + **mbarrier**; warp-specialized producers/consumers often win | Dedicated async copy engine; MMA issued by a whole warpgroup because **C lives in private registers** |
  | **Blackwell** | **TMA** + **`tcgen05` / UMMA** + **TMEM**; **`CtaGroup.TWO`** (2-CTA / 2-SM MMA); WGMMA deprecated | Accumulators move out of registers into dedicated **TMEM**; **one thread** issues MMA |

  - **Through-line:** hand double-buffer + `float4` (§3) → Ampere `cp.async` multistage → Hopper TMA ∥ WGMMA → Blackwell TMA ∥ `tcgen05` + TMEM (+ optional 2-CTA)
  - *(One-sentence aside: grid-level tricks like CTA rasterization and persistent kernels hide other latency via L2 — complementary to block-level pipelining; don't deep-dive in v1.)*

- **Programming stacks (how code names these hardware units):**

  | Stack | Where | How hardware shows up in code |
  | --- | --- | --- |
  | PTX / CUDA | NVIDIA | Explicit `cp.async`, `wgmma` / `tcgen05`, barriers |
  | **CuTe (C++)** | NVIDIA | Same layout algebra; C++ templates + `nvcc` |
  | **CuTeDSL (Python)** | NVIDIA | Same `Layout` / `Tensor` / `Atom` algebra; Python + JIT via **MLIR** (~parity with C++ CuTe, often cited ~2% of peak gap) |
  | Triton | mostly NVIDIA | Tiles/autotune; **hides** SMEM alloc, swizzle, barriers behind a compiler |
  | JAX + Pallas | TPU (+ GPU) | `BlockSpec`, VMEM scratch, `emit_pipeline`, SparseCore |
  | Vendor stacks | MatX, Etched, AMD | Custom kernel APIs / compilers close to the metal |

- **CuTeDSL vs Triton (great reader hook):**  
  Triton = “write the tile math; the compiler owns SMEM budgets, swizzling, and barriers.”  
  CuTeDSL = “you explicitly budget SMEM (`@cute.struct`), compose swizzled layouts, wire TMA / TMEM / async barriers yourself — same hardware doorbells, in Python.”

### 5. Modern NVIDIA kernels — CuTeDSL mental model (Hopper → Blackwell)
*Primary study refs: [WGMMA (CuTeDSL)](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html) · [tcgen05 / Blackwell MMA](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/tcgen05_programming.html) · [Colfax pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) · [Colfax TMEM/Blackwell](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/).  
Blog v1: ship **layout algebra intuition + TMA + Hopper-vs-Blackwell “why 128 threads?”**; park dense `(MMA, MMA_M, …)` algebra in study notes.*

#### 5.0 First principles — CuTe / CuTeDSL as layout algebra
- **CuTe (C++) vs CuTeDSL (Python):** same core objects — **`Layout`**, **`Tensor`**, **`Atom`** — and the same low-level hardware control. CuTeDSL is Python + JIT via **MLIR** instead of fighting C++ templates / `nvcc`. Aim is near-parity with careful C++ CuTe on the same algorithm (often cited as within ~**2%** of that C++ baseline — *not* “2% of peak”).
- **Layout algebra is the abstraction:** you describe *how* indices map to addresses/banks; the compiler/hardware execute it.
  - **Swizzling is declarative:** compose a swizzle atom (e.g. CuTe `S<3,4,3>` / DSL `SW128`…) onto an SMEM layout — **no manual `col ^ row` bit-twiddling in the inner loop**.
  - **Pipelining is a dimension:** multi-stage circular buffers (`ab_stage` / `PIPE`) are just an **extra mode** appended with `cute.tile_to_shape` — not a separate control-flow language.
- **TMA (Tensor Memory Accelerator):** replaces thread-level GMEM→SMEM load loops with **descriptor-based async tile copies** that can do **bounds checking + swizzling in hardware** while Tensor Cores keep multiplying.
- **Explicit resource budgeting (unlike Triton):** CuTeDSL (`@cute.struct`, etc.) makes you **lay out SMEM buffers, alignment, and producer/consumer async barriers yourself**. Triton hides those; CuTeDSL exposes the doorbells.

#### 5.1 Hopper (SM90a) — 3-track dataflow & why 128 threads
Parallel tracks in one CTA:

| Track | Path | What’s special |
| --- | --- | --- |
| **A, B operands** | **GMEM → SMEM via TMA** | Staged into `sA` / `sB` (often with a `PIPE` / stage mode) |
| **Into WGMMA** | **SMEM → Tensor Core via hardware descriptors** | TC **already reads A/B from SMEM** (or A from RMEM); **no** “128 threads manually carrying A and B” |
| **Accumulator C/D** | lives in **per-thread registers (RMEM)** | That’s why **all 128 threads of a warpgroup must issue WGMMA in lockstep** — each thread owns its private slice of `C` (complex **TV layout** for C). Epilogue: RMEM → SMEM (`stmatrix`) → GMEM (TMA store) |

> **Sanity check — “Why 128 threads?”:**  
> Hopper warpgroups exist because **C is scattered across private registers**. Tensor Cores already fetch A/B from SMEM descriptors. Do **not** explain 128 threads as “manually carrying A and B.”

> **[VISUAL PLACEHOLDER · H]** 3-track Hopper dataflow (TMA ∥ WGMMA ∥ epilogue)  
> Status: ❌ TODO interactive · static Colfax-style diagram OK for v1

**CuTe naming legend (decode real kernels):**

| Name | Meaning |
| --- | --- |
| `mX` | Full matrix in **GMEM** (`mA`, `mB`, `mC`) |
| `gX` | CTA **local_tile** view of GMEM (`gA: (BM, BK, k)`) |
| `sX` | **SMEM** allocation (`sA: (BM, BK, PIPE)`) |
| `tAgA` / `tAsA` | **TMA**-partitioned GMEM / SMEM views |
| `tCsX` / `tCrX` | MMA-partitioned SMEM view / descriptor fragment for `cute.gemm` |
| `acc` | Register accumulator fragment (Hopper C/D in RMEM) |

- **Hopper constraints (quick):** WGMMA `M = 64` fixed; `8 ≤ N ≤ 256` step 8; `K = 16` (FP16/BF16) or `32` (FP8/INT8).  
- **`OperandSource.SMEM` vs `RMEM`:** standard GEMM reads A from SMEM; fused kernels (FA-class) can keep GEMM1’s output in registers and feed it as A into GEMM2 with **no SMEM round-trip**.  
- **Issue sequence:** after TMA/`mbarrier` fills a stage → `warpgroup.fence()` (orders prior **register**/generic writes before async MMA) → `cute.gemm` → `commit_group` → `wait_group(k)` → drain with `wait_group(0)` before epilogue.

#### 5.2 Blackwell (SM100) — UMMA, TMEM, single-thread MMA, Clusters
*WGMMA is deprecated on datacenter Blackwell (SM100). The replacement MMA is PTX `tcgen05.mma` (“Tensor Core generation 5”). CUTLASS / CuTe call that instruction **UMMA** = **Unified Matrix Multiply-Accumulate** — same naming pair as Hopper `wgmma.mma_async` ↔ **WGMMA**.*

**Where UMMA fits:** same tiling-ladder rung as WGMMA. TMA still stages A/B into SMEM; UMMA is the tile multiply \(D = AB\) (or \(D = AB + D\)); **TMEM** is the new home for the accumulator. First-principles reason it exists: Hopper kept \(C\) in private registers, so 128 threads had to issue MMA together. Blackwell moved \(C\) into TMEM, so **one thread** can issue UMMA. Datacenter SM100 has TMEM; consumer Blackwell (CC 12.0) does not. Operands: A in SMEM or TMEM, B in SMEM, C in TMEM.

| | **Hopper WGMMA** | **Blackwell tcgen05 / UMMA** |
| --- | --- | --- |
| Who issues MMA? | **Whole warpgroup (128 threads)** lockstep | **One elected thread** |
| Where is accumulator C? | **Private registers (RMEM)** | **TMEM** (dedicated Tensor Memory) |
| Where are A / B? | B in SMEM; A in SMEM or RMEM | B in SMEM; A in SMEM or TMEM |
| Multi-SM cooperation | Clusters help distributed SMEM / sync | **`CtaGroup.TWO`**: two neighboring CTAs on **different SMs** run **one unified MMA**, pooling SMEM/TMEM and cutting redundant loads → higher arithmetic intensity |

- **Do not say “warpgroups don’t exist on Blackwell.”**  
  Warpgroups are **no longer required to issue MMA** (because C left the register file). They are **still used** to: (1) **read C out of TMEM’s 128 lanes in the epilogue**, and (2) **warp-specialize** producers (TMA) vs consumers / post-processing.
- **`CtaGroup.TWO` intuition:** one bigger MMA tile split across a CTA pair — each CTA owns half of M (and its TMEM rows); B can be shared — fewer duplicate HBM/SMEM trips for the same math.
- **Rubin / future note (light):** same direction as Blackwell — dedicated accumulator memory + async MMA issued without a 128-thread register lockstep. Confirm ISA names from current NVIDIA docs when you write; don’t invent opcode lists.

#### 5.3 TPU analogy for Blackwell (careful mapping)
- Useful map: **GPU SMEM ↔ TPU VMEM** (programmer-managed operand scratchpad) and **GPU TMEM ↔ TPU accumulator memory** (dedicated place for MMA results).
- **Do not claim** NVIDIA Tensor Cores are literal **2D systolic arrays** like a TPU MXU. They are matrix engines with a different microarchitecture; the *programming* analogy (stage tiles → fire big MMA → write results) is what transfers, not the wire diagram.

#### 5.4 Compact hardware ↔ code table

| Hardware | Role | Appears in CuTeDSL / PTX |
| --- | --- | --- |
| TMA | Async GMEM↔SMEM (+ swizzle, bounds) | `copy(tma, …)` / descriptors |
| SMEM + declarative swizzle | Operand staging | `sA`/`sB`, `SW128`… / `S<…>` |
| WGMMA (Hopper) | Warpgroup MMA; C in RMEM | `cute.gemm` + fence/commit/wait |
| tcgen05 / UMMA (Blackwell) | Single-thread MMA; C in TMEM | `tcgen05.*` / `CtaGroup.ONE|TWO` |
| TMEM | Dedicated accumulator (opt. A) | `make_fragment_C` / TMEM alloc |
| Barriers | Pipeline sync | `mbarrier` / Pipeline acquire-release |

#### 5.5 Three quick sanity checks when reviewing a draft
Use these before shipping prose (or before trusting an agent’s draft of §4–§6):

1. **“Why 128 threads?”** — Must say Hopper warpgroups lockstep because **C lives in private per-thread registers** (TV layout). Tensor Cores **already read A/B from SMEM**. Fail if the draft claims 128 threads “manually carry A and B.”
2. **TPU analogy** — Map **VMEM ↔ SMEM** and **Accumulator Memory ↔ TMEM**. Fail if it claims NVIDIA Tensor Cores are literal **2D systolic arrays** (programming-role analogy to MXU is OK; wire-copy is not).
3. **CuTeDSL vs Triton framing** — Hook: Triton **hides** SMEM allocation, swizzling, and barriers behind a compiler; CuTeDSL **exposes** the exact doorbells (TMA, swizzled layouts, TMEM, barriers) in Python. Fail if CuTeDSL is framed as “just another high-level tile language.”

### 6. Cross-vendor: GPU vs. TPU contrast & ASIC spectrum
*Keep contrastive (~½–1 page) in v1 so readers see “same physics, different kitchen.” Full TPU/Pallas deep dive = Part 2.*
- **Google TPU vs. NVIDIA GPU:**
  - **Chip shape:** 1–2 big TensorCores (MXU + VPU + VMEM) vs GPU's 100+ small SMs; TPU ≈ few giant stoves, GPU ≈ many small kitchens
  - **Memory:** large programmer-managed **VMEM** (tens–~128 MiB) ↔ HBM via explicit DMA; vs GPU SMEM (tiny per SM) + hardware L2 “spooky action”
  - **Latency strategy:** TPU is mostly **single-threaded / compiler-pipelined** (overlap HBM↔VMEM DMA with MXU); GPU hides latency with **many warps + 0-cycle switches**
  - **Programming model:** TPU VPU = wide **SIMD** (no CUDA-style Thread→Warp→CTA hierarchy; Pallas grids are *problem tiling*); GPU CUDA cores = **SIMT** (per-thread PCs, divergence cost)
  - **Name map (Scaling Book + Blackwell nuance):** SM↔TensorCore · **SMEM↔VMEM** · CUDA cores↔VPU · TMA↔DMA · big MMA unit↔MXU *(programming role, not “literal 2D systolic wire copy”)* · **TMEM↔TPU accumulator memory** (Blackwell)
  - **“Is Pallas/TPU easier?” — honest take:** *roofline / peak utilization* often easier on TPU (simpler machine, less L2 thrash mystery); *getting a novel irregular kernel working* can feel harder (more compiler/layout/padding-to-256 burden, less “just launch another kernel”). Pallas feels “Triton-like” at the tile level, but you still own VMEM + `emit_pipeline`.
  - **Cite:** [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) · [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/) (JAX Scaling Book)
- **ASIC spectrum (one short paragraph in v1):**
  - AMD CDNA / MatX / Etched / Groq / Cerebras as “same RSI idea, different specialization knob”
  - Porting FlashAttention / MoE isn't a rewrite of math — it's a rewrite of **copy + MMA + sync**
  - Distinguish whole-model software megakernels (§8) from ASIC hardcoded datapaths (Etched/MatX)

### 7. Case study — MoE / block-sparse (different chip pressure)
- Dynamic routing → ragged shapes → poor vanilla GEMM utilization
- Block-sparse / grouped GEMM: still Tensor Core math, but **indexing + layout + launch** dominate
- MegaBlocks, Megatron grouped GEMM, DeepSeek fused MoE + EP overlap
- Tie back: sparse *model* arch forces sparse-friendly *kernel* + sometimes sparse-friendly *silicon* (TPU SparseCore, MatX splittable arrays)

### 8. Megakernels — fuse the whole forward pass? (important tension)
- **What people mean:** one persistent GPU kernel runs (almost) an entire model step/forward — not just fused softmax/attention, but RMSNorm→QKV→attn→FFN→… scheduled inside one launch
- **Why it can win:** kill launch overhead / “bubbles,” keep SMs resident, overlap ops, custom on-device scheduling + SMEM paging
- **Why it’s painful in prod:** one model × one batch × one dtype × one customer; paged KV, new GPU gens, races, engine integration
- **Together AI’s arc (great narrative beat):** built megakernels → found CUDA Graphs + PDL on stock Inductor recovered ~98% → “multi-kernels” + agent/compiler loops beat hand megakernels → **deleted** megakernels for Together Compiler
- **Questions for the post:** Are megakernels fast because they’re *one kernel*, or because they encode a few primitives (no launch gaps, overlap, load balance)? When is extreme fusion the wrong hill?

### 9. Closing the RSI loop
- Chip features (TMA, WGMMA, FP8, SparseCore, splittable MXUs) → new kernels → new viable arches → next chip features
- Also: compilers/agents changing *who* writes the kernels (Together Compiler bitter lessons)
- Utilization × iteration speed; honest public vs lab limits

### 10. Code appendix
- Minimal CuTe/CUTLASS or Triton snippet that makes TMA vs compute overlap visible (even diagram-level)
- Pseudocode mainloop: `tma_load` ∥ `wgmma_accumulate`
- Optional: one MoE routing → grouped GEMM sketch
- Optional: diagram contrasting many small kernels vs CUDA Graph vs one megakernel

---

## Reading path (rough order)

### Foundations
1. [Making Deep Learning go Brrrr](https://horace.io/brrr_intro.html) — Horace He — fusion / memory vs compute
2. [Hitchhiker's Guide to CUDA SGEMM](https://www.seanzhang.me/blog/cuda_gemm) — Sean Zhang — *step-by-step Naive → SMEM tiling → 2D Register tiling → float4 / transpose As / warp tiling / double buffering* (plus [siboehm's SGEMM worklog](https://siboehm.com/articles/22/CUDA-MMM) for extra intuition)
3. [D2L: The Performance Model (roofline)](http://d2l.smola.org/chapter_computational-performance/performance-model.html)
4. [JAX Scaling Book — How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) · [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/) — *best contrastive chip mental models (modularity, VMEM vs SMEM, SIMT vs SIMD, latency hiding)*
5. NVIDIA CUDA C++ Programming Guide — memory hierarchy + Tensor Cores (skim)

### Chip ↔ kernel (Hopper / Blackwell / CuTeDSL) — prioritize these
6. [Colfax: CUTLASS Tutorial — WGMMA on Hopper](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/) — *best entry for WGMMA*
7. [Colfax: GEMM pipelining (TMA + warp-specialization)](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) — *pairs TMA producers with WGMMA consumers*
8. [CUTLASS: WGMMA programming (CuTe Python DSL)](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html) — 3-track dataflow, why C-in-RMEM needs 128-thread lockstep, TMA/swizzle
9. [CUTLASS: tcgen05 MMA programming (Blackwell)](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/tcgen05_programming.html) — TMEM, single-thread issue, `CtaGroup.TWO`
10. [Colfax: Writing GEMM with Tensor Memory (Blackwell)](https://research.colfax-intl.com/cutlass-tutorial-writing-gemm-kernels-using-tensor-memory-for-nvidia-blackwell-gpus/) — UMMA vs WGMMA, TMEM intuition
11. [CuTeDSL on Hopper — WGMMA and TMA intro](https://veitner.bearblog.dev/cutedsl-on-hopper-wgmma-and-tma-intro/)
12. CUTLASS example: [`examples/cute/tutorial/hopper/wgmma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_sm90.cu)
13. NVIDIA PTX / Hopper–Blackwell docs — `cp.async.bulk.tensor` (TMA), `wgmma.mma_async`, `tcgen05.mma` when you need ISA truth

### Triton / FlashAttention (ML payoff)
14. [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) — fused softmax, matmul, fused attention
15. FlashAttention: [FA1](https://arxiv.org/abs/2205.14135) · FA2 · [FA3 blog](https://tridao.me/blog/2024/flash3/) (explicitly: asynchrony / Hopper)
16. [Stanley Jacob — FlashAttention walkthrough](https://www.stanleyjacob.dev/oss/flash-attention)
17. Optional: [flash-attention-in-cuda-from-scratch](https://github.com/avikds/flash-attention-in-cuda-from-scratch)

### TPU / Pallas (analogous story)
18. [Pallas TPU quickstart](https://docs.jax.dev/en/latest/pallas/tpu/quickstart.html) — HBM/VMEM + pipelining
19. [Writing TPU kernels with Pallas](https://docs.jax.dev/en/latest/pallas/tpu/details.html)
20. [Pallas matmul](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html) · [SparseCore](https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html)
21. Google TPU architecture papers/blogs (v4/v5)

### MoE / sparse
22. [MegaBlocks](https://arxiv.org/abs/2211.15841)
23. [Megatron-Core MoE](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html)
24. [DeepGEMM](https://github.com/DeepSeek-AI/DeepGEMM)
25. DeepSeekMoE paper

### Megakernels → compilers (Together / Hazy) — read for the plot twist
26. [Together: Last year we built megakernels. This year we deleted them](https://www.together.ai/blog/road-to-together-compiler) — *primary piece*; CUDA Graphs + PDL ≈ megakernel; agents/compiler win flexibility
27. [Inside the Together AI kernels team](https://www.together.ai/blog/inside-the-together-ai-kernels-team) — earlier prod megakernel story (voice-agent latency)
28. [Together Compiler paper (arXiv)](https://arxiv.org/pdf/2611.14681) — continual compilation angle
29. [Hazy: Look Ma, No Bubbles! Llama-1B megakernel](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) — why bubbles/launch gaps hurt; on-GPU interpreter
30. [Hazy: ThunderMLA](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla) — fused decode megakernel
31. [ThunderKittens](https://github.com/HazyResearch/ThunderKittens/) · [TK 2.0](https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2) — tile DSL that grew megakernel support
32. [Hazy: Retire the Abstractions](https://hazyresearch.stanford.edu/blog/2026-08-05-retire-the-abstractions) — agents writing kernels; questioning CUDA DSLs
33. Optional summary: [Megakernel vs CUDA Graphs + PDL](https://agentspulse.github.io/tutorials/megakernel-vs-cuda-graphs/)

### ASICs / AMD
34. [MatX](https://matx.com/) · [Series B note](https://matx.com/research/series_b)
35. Etched / Sohu — [TechCrunch](https://techcrunch.com/2024/06/25/etched-is-building-an-ai-chip-that-only-runs-transformer-models/) · [Tokenless](https://tokenless.tech/posts/2025/flipping-the-inference-stack-specialized-hardware/)
36. AMD MI300X + ROCm / Composable Kernel docs
37. Survey: [Proprietary accelerators for LLMs](https://arxiv.org/html/2503.09650)

---

## Suggested study plan (≈ 2–3 weeks)

| Week | Focus | Done when you can… |
| --- | --- | --- |
| 1 | Horace + Colfax WGMMA/TMA + Blackwell TMEM/`tcgen05` skim | Draw Hopper (TMA→SMEM→WGMMA→RMEM) *and* say why Blackwell drops the 128-thread issue (TMEM) |
| 2 | FA3 blog + Stanley walkthrough + Triton attention/softmax | Explain how FA3’s “asynchrony” maps onto copy/MMA overlap |
| 3 | MegaBlocks/MoE + Pallas + MatX/Etched skim | Write “same algorithm, different instruction diet” |
| 3b | Together megakernel journey + Hazy “No Bubbles” | Explain megakernel vs Graphs/PDL vs compiler/agents in one paragraph |
| Then | Draft + 1–2 puzzle writeups | Mapping table + measured before/after from a puzzle |

---

## Hands-on projects & puzzles

Use these to *learn* and optionally as blog exhibits (small, measured, with a clear chip lesson). Prefer Triton first (fast iteration); graduate to CUTLASS/CuTe for WGMMA/TMA; try Pallas if you have TPU access.

### Tier A — weekend puzzles (great for the post)
Each one should end with: **correctness check + timing + one sentence tying result to hardware**.

1. **Fused vs unfused elementwise (Triton)**  
   Implement `y = gelu(x) * x` (or `cos(cos(x))`) as separate PyTorch ops vs one Triton kernel.  
   *Lesson:* bandwidth-bound fusion (Horace “brrrr”).  
   *Show:* bytes moved estimate + wall-clock.

2. **Softmax row kernel (Triton official tutorial)**  
   Naive multi-pass softmax vs fused online/max-stable softmax in one kernel.  
   *Lesson:* reductions + keeping the row in SRAM/registers.  
   *Show:* when it beats `torch.softmax` and when it doesn’t (row length).

3. **Tiled matmul (Triton tutorial 03)**  
   Blocked GEMM with autotune over `BLOCK_M/N/K`.  
   *Lesson:* tile shapes ↔ cache / Tensor Core friendliness.  
   *Show:* a tiny sweep plot of TFLOPS vs block size.

4. **Online-softmax attention tile (from-scratch)**  
   Follow [flash-attention-in-cuda-from-scratch](https://github.com/avikds/flash-attention-in-cuda-from-scratch) *or* reimplement the tiling math in Triton (correctness > speed).  
   *Lesson:* why \(O(N^2)\) scores never hit HBM.  
   *Show:* memory scaling table (naive scores vs flash scratch).

5. **Causal mask variant**  
   Same attention kernel + causal masking without materializing a mask matrix.  
   *Lesson:* control flow / predication inside the tile loop.

### Tier B — “chip feature” projects (core of *your* angle)
6. **Producer/consumer mental model (diagram + optional code)**  
   Even without writing raw TMA: sketch a 2-stage pipeline where copy overlaps MMA; implement a *software* double-buffer in Triton (`num_stages`) and measure.  
   *Lesson:* TMA/WGMMA spirit — overlap copy and compute.  
   *Blog fit:* bridge from intuition → Hopper ISA names.

7. **CUTLASS/CuTe WGMMA hello-world**  
   Build/run [`wgmma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_sm90.cu) (needs Hopper).  
   *Lesson:* warpgroup = 128 threads; B in SMEM; fence/commit/wait.  
   *Show:* annotated snippet of the MMA loop only (not the whole file).

8. **Colfax-style pipeline reading project**  
   Work through Colfax WGMMA + pipelining posts; reproduce one figure (warp-specialized producers vs consumers) as your own diagram.  
   *Lesson:* TMA warps vs WGMMA warps; `setmaxnreg`-style intuition.  
   *Blog fit:* the “hardware ↔ code” mapping table sourced from real kernels.

9. **FP16/BF16 vs FP8 attention microbench (if hardware allows)**  
   Compare SDPA / FlashAttention paths at different dtypes on Hopper.  
   *Lesson:* FA3’s low-precision + Tensor Core throughput story.  
   *Careful:* report hardware + library versions; don’t overclaim.

### Tier C — MoE / sparse / cross-backend
10. **Grouped GEMM toy**  
    Simulate MoE: many small GEMMs vs one grouped/batched call (PyTorch `grouped_mm` or Megatron-style).  
    *Lesson:* launch overhead + ragged expert sizes.  
    *Show:* speed vs number of experts / tokens-per-expert.

11. **Block-sparse matmul sketch**  
    Read MegaBlocks; implement a *tiny* block-sparse dense×sparse multiply in Triton or NumPy-first then GPU.  
    *Lesson:* sparsity structure must match Tensor Core tile sizes.  
    *Blog fit:* one figure from MegaBlocks redrawn simply.

12. **Pallas TPU “same kernel, other planet” (if you have TPU)**  
    Port the fused elementwise or small matmul to Pallas (`emit_pipeline`).  
    *Lesson:* HBM/VMEM + DMA pipeline ≈ TMA story with different names.  
    *Show:* side-by-side pseudocode GPU vs TPU.

### Tier D — stretch / portfolio (maybe series posts, not one article)
13. **Mini FlashAttention-2 style forward in Triton** — real shapes, causal, bench vs `torch.nn.functional.scaled_dot_product_attention`.  
14. **CUTLASS ping-pong / Stream-K reading + writeup** — advanced scheduling as a follow-up post.  
15. **Kernel puzzle series on the blog** — weekly: “fuse this graph” / “remove this HBM round-trip” with a public GitHub gist.

### Puzzle formats that work well in a post
- **Before/after:** eager PyTorch → fused kernel (ms + estimated bytes).  
- **Find the bottleneck:** given a tiny model fragment, is it compute, bandwidth, or launch-bound?  
- **Name that unit:** show 5 lines of CuTe/PTX — is it TMA, WGMMA, or epilogue?  
- **Tile size game:** pick `BLOCK_K` that maximizes TFLOPS on a fixed GPU; explain using roofline.  
- **Portability challenge:** same math in Triton vs Pallas pseudocode — what changed?

### Suggested “ship in the post” subset
If you only do three for v1 of the article:
1. Fused elementwise (Tier A.1) — intuition  
2. Softmax or tiny online-attention tile (A.2 or A.4) — ML relevance  
3. WGMMA/TMA diagram + CuTe hello or Colfax-derived annotated loop (B.7/B.8) — *your* chip↔code thesis  

Repo idea: `notes/kernel-puzzles/` or a separate gist/repo with notebooks; link from the post, don’t dump huge CUDA in the markdown.

---

## Framing notes

- Lead with **hardware units**, then show the **code that rings those doorbells** (WGMMA/TMA), then show the **ML algorithm** that needed them (FA, MoE).
- RSI = chip features unlock kernels unlock arches unlock the next chip features — illustrated with Hopper→FA3, SparseCore/splittable arrays→MoE.
- Megakernel subplot: extreme software fusion can win benches and still lose to **Graphs + PDL + better compilers/agents** once you care about shipping many shapes — a “bitter lesson” for kernel heroics.
- Day-job hook: you can teach the *public* ISA and design patterns without leaking proprietary kernels.
- Puzzles beat dumps: readers remember a 20-line fused kernel + a chart more than a 400-line CUTLASS file.

### Length / scope (this note is a syllabus, not a must-ship outline)
Only publish layers you can re-derive cleanly from first principles — park the rest for Part 2 or your personal study notes.

| Tier | Post v1 (NVIDIA spine) | Park for Part 2 / appendix |
| --- | --- | --- |
| **Must ship** | Thesis + \(O(N^2)/O(N^3)\) · GPU pyramid + `Thread→…→Cluster→Grid` (§2) · SGEMM tiling ladder + visual D/E (§3) · Gen table + **CuTeDSL vs Triton** hook (§4) · **Why Hopper needs 128 threads (C in RMEM)** + TMA as hardware async copy (§5) | Full Roofline derivation · every PTX opcode · full CUTLASS Pipeline class |
| **Should ship** | Blackwell **TMEM / single-thread MMA / `CtaGroup.TWO`** contrast · interactive kernel lab · ½-page GPU↔TPU map (**SMEM↔VMEM**, **TMEM↔accum**) · short FA3/megakernel teasers | Full `(MMA,…,PIPE)` algebra · CuTe `S<B,M,S>` bit masks · full Pallas/ICI · Rubin ISA laundry list |
| **Nice if short** | Declarative swizzle + “pipeline as a dimension” · CuTe name legend · 1-paragraph ASIC spectrum | Full MatX / Etched / AMD deep dives · full Hazy vs Together chronology |

**Rule of thumb:** if a paragraph feels like an NVIDIA reference manual instead of *"how do I think when writing/reading a kernel?"*, cut it or park it in `study/`. The interactive SGEMM notebook (`study/cuda-gemm-visualizer/`) can carry the long ELI5; the post can link it and stay sharp.

---

## Code / diagram ideas

### Visualizer embed map (`study/cuda-gemm-visualizer/`)
| ID | Post section | Visualizer piece | Ship in v1? |
| --- | --- | --- | --- |
| **A** | §2 hierarchy | Tab 1 Overcooked legend | Optional (or one static) |
| **B** | §2 SM / SMSPs | Tab 2 zoom inside SM | Optional |
| **C** | §2 occupancy | Tab 3 latency timeline | Optional |
| **D / D1–D3** | **§3 tiling ladder** | Tab 1 v1→v2→v3 + 1-thread zoom | **Yes — hero** |
| **E** | §3 code mapping | Line-by-line CUDA panel | Yes (next to D) |
| **F** | §3 banks/swizzle | Tab 2 bank strip + TODO swizzle SVG | Banks yes; swizzle static TODO |
| **G** | §3 double-buffer | TODO / Tab 3 soft stand-in | Optional |
| **H** | §5 Hopper TMA/WGMMA | Future / Colfax static | Static only for v1 |

**Length tip:** embed **D (+ E)** interactively; turn A/B/C into 1–2 stills or “open the notebook” links so the post doesn’t feel like a tour of the whole visualizer.

### Other diagrams (not from the SGEMM notebook)
- Diagram: Hopper CTA with producer warpgroup (TMA) and consumer warpgroup (WGMMA) + multi-stage SMEM buffers → **placeholder H**
- Table: hardware unit → PTX/CuTe symbol → role in GEMM/attention
- Pseudocode mainloop with explicit `tma_load` / `wgmma` / `wait`
- Contrast box: Ampere `cp.async` + `mma.sync` vs Hopper TMA + WGMMA
- Optional MoE: tokens → experts → grouped/block-sparse Tensor Core GEMMs
- Embed 1–2 puzzle results (plots/tables) from the Hands-on section above

---

## Checklist before publishing

- [ ] Thesis early (kernels as bridge; RSI as loop)
- [ ] Dedicated chip↔instruction section (TMA, WGMMA / tcgen05+TMEM, Cluster — not buried)
- [ ] CuTeDSL vs Triton hook + layout algebra (declarative swizzle, PIPE as a mode)
- [ ] Pass §5.5 sanity checks (why 128 / TPU map / not “Triton clone”)
- [ ] Mapping table: hardware ↔ code
- [ ] FA and/or MoE as payoff, not the only content
- [ ] Megakernel beat: what they are, why Together deleted them, Graphs/PDL/compiler angle
- [ ] Cross-vendor analogy without pretending APIs match (**SMEM↔VMEM**, **TMEM↔accum**)
- [ ] Honest “what’s public vs what’s not”
- [ ] Reading list
- [ ] Add slug to `POSTS` in `js/blog.js` when ready

**Possible post slug:** `kernels-chips-wgmma-tma` or `kernels-and-the-rsi-loop`
