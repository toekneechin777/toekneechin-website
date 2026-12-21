/**
 * Interactive CUDA SGEMM Notebook
 * Verified apples-to-apples tile math:
 *   Output block: BM = 32, BN = 32 (1,024 outputs)
 *   Inner K:      K = 32, split into 4 tiles of BK = 8
 *   Total FMAs:   32 * 32 * 32 = 32,768 across ALL 3 kernels (8,192 per K-tile)
 *
 *   v1 Naive (1,024 thr, 1 out/thr):
 *     Global loads / K-tile = 1,024 * (8 + 8) = 16,384  (total 65,536)
 *     SMEM reads / K-tile   = 0
 *     FMAs / K-tile         = 8,192
 *
 *   v2 SMEM Tiling (1,024 thr, 1 out/thr):
 *     Global loads / K-tile = 32*8 + 8*32 = 512         (total 2,048 -> 32x reduction)
 *     SMEM reads / K-tile   = 1,024 * 8 * 2 = 16,384    (total 65,536)
 *     FMAs / K-tile         = 8,192
 *
 *   v3 2D Register Tiling (256 thr = 8 warps = 2/SMSP, TM=2, TN=2 -> 4 out/thr):
 *     Global loads / K-tile = 32*8 + 8*32 = 512         (total 2,048 -> 32x reduction)
 *     SMEM reads / K-tile   = 256 * (2 + 2) * 8 = 8,192 (total 32,768 -> 2x fewer SMEM reads)
 *     FMAs / K-tile         = 256 * (2 * 2) * 8 = 8,192 (total 32,768 -> exact same math!)
 */

(() => {
  // Editorial ink & paper palette
  const P = {
    paper: "#ffffff",
    tint: "#f7f5f0",
    tintDark: "#eeeae2",
    ink: "#1e1c1a",
    muted: "#625c54",
    faint: "#91897f",
    rule: "#dcd6cc",
    ruleStrong: "#bfb7aa",
    hbm: "#c2412d",
    hbmFill: "rgba(194, 65, 45, 0.14)",
    smem: "#b7791f",
    smemFill: "rgba(183, 121, 31, 0.16)",
    teal: "#1d7a82",
    tealFill: "rgba(29, 122, 130, 0.16)",
    reg: "#2c7a4b",
    regFill: "rgba(44, 122, 75, 0.16)",
    sm: "#2b5b84",
    smFill: "rgba(43, 91, 132, 0.12)",
    warp: "#6b4c9a",
    warpFill: "rgba(107, 76, 154, 0.14)",
  };

  const WARP_STROKE = ["#2b5b84", "#6b4c9a", "#1d7a82", "#b85d19"];
  const WARP_FILL = [
    "rgba(43, 91, 132, 0.13)",
    "rgba(107, 76, 154, 0.13)",
    "rgba(29, 122, 130, 0.13)",
    "rgba(184, 93, 25, 0.13)",
  ];

  // ---------- Global Overcooked Analogy Toggle ----------
  let useAnalogy = true;

  function label(tech, kitchen) {
    return useAnalogy ? `${kitchen} (${tech})` : tech;
  }

  function updateAnalogyChrome() {
    document.getElementById("header-lede").innerHTML = useAnalogy
      ? `Think of a GPU like a giant <strong>Overcooked</strong> restaurant. The math is easy — the hard part is <em>not wasting all your time walking to the freezer (HBM)</em>. Toggle the switch top-right anytime for pure hardware terms.`
      : `A visual walkthrough of how <code>C = A × B</code> gets sliced into blocks, warps, and threads — and why moving data from <strong>HBM → SMEM → Registers</strong> is the whole game in fast CUDA kernels.`;

    const chips = useAnalogy
      ? [
          { cls: "hbm", t: "Walk-in Freezer (HBM)", d: "Huge, holds all of A, B, C. Slow walk (~400 cycles)." },
          { cls: "sm", t: "1 Kitchen Room (1 SM)", d: "Assigned 1 output block of C. Contains 4 cooking stations." },
          { cls: "smem", t: "Shared Prep Counter (SMEM)", d: "Center table reached by all 4 stations (~20–30 cycles)." },
          { cls: "reg", t: "Personal Cutting Board (Registers)", d: "Right in front of each chef (~1 cycle). Private to each station!" },
        ]
      : [
          { cls: "hbm", t: "HBM / Global Memory", d: "Off-chip DRAM (80 GB). Holds full A, B, C (~300–800 cyc)." },
          { cls: "sm", t: "1 SM (Streaming Multiprocessor)", d: "Runs whole Thread Block(s) so warps share SMEM." },
          { cls: "smem", t: "Shared Memory (SMEM)", d: "Programmer-managed on-SM SRAM (~20–30 cyc). Shared across 4 SMSPs." },
          { cls: "reg", t: "Register File (per SMSP)", d: "64 KB per SMSP (~1 cyc). Private to warps on that SMSP." },
        ];

    document.getElementById("analogy-legend").innerHTML = chips
      .map(
        (c) => `
        <div class="map-chip ${c.cls}">
          <div class="map-chip-title">${c.t}</div>
          <div class="map-chip-desc">${c.d}</div>
        </div>`
      )
      .join("");

    document.getElementById("sm-card-title").textContent = useAnalogy
      ? "Inside 1 Kitchen (SM) — 1 Shared Prep Counter (SMEM) + 4 Cooking Stations (SMSPs)"
      : "Why a Thread Block lives on one SM — while Warps run on its 4 SMSPs";

    document.getElementById("lat-card-title").textContent = useAnalogy
      ? "One Station Manager (Warp Scheduler): swapping chef squads while others wait on the freezer"
      : "How an SMSP hides slow memory trips by switching warps in 0 cycles";

    updateFlowUI();
    updateThreadInspector();
    updateLatencyCopy();
  }

  document.getElementById("toggle-analogy").addEventListener("change", (e) => {
    useAnalogy = e.target.checked;
    updateAnalogyChrome();
  });

  // ---------- Drawing helpers ----------
  function roundRect(ctx, x, y, w, h, r = 6) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, width = 1.8, dashed = false) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
    const a = Math.atan2(y2 - y1, x2 - x1);
    const h = 7;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - h * Math.cos(a - Math.PI / 6), y2 - h * Math.sin(a - Math.PI / 6));
    ctx.lineTo(x2 - h * Math.cos(a + Math.PI / 6), y2 - h * Math.sin(a + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawDotPacket(ctx, x1, y1, x2, y2, t, color, tag) {
    const px = x1 + (x2 - x1) * t;
    const py = y1 + (y2 - y1) * t;
    ctx.save();
    ctx.fillStyle = color;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    if (tag) {
      ctx.font = "bold 10px monospace";
      const tw = ctx.measureText(tag).width + 8;
      roundRect(ctx, px - tw / 2, py - 23, tw, 15, 3);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.textAlign = "center";
      ctx.fillText(tag, px, py - 12);
    }
    ctx.restore();
  }

  // ---------- Tab Switching ----------
  let activeTab = "flow";
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${activeTab}`);
      });
    });
  });

  // =========================================================================
  // TAB 1: BIG PICTURE & DATA MOVEMENT
  // =========================================================================
  const flowCanvas = document.getElementById("flow-canvas");
  const fctx = flowCanvas.getContext("2d");

  const GRID_M = 4;
  const GRID_N = 4;
  const K_TILES = 4; // K = 32, BK = 8

  const CODES = {
    naive: [
      {
        src: `int row = blockIdx.y * 32 + threadIdx.y;`,
        tag: "INDEX", tagCls: "idx",
        note: "Compute which row of C this thread owns (block offset + thread row 0..31).",
        kitchen: "Which dish row in the 32×32 tray this chef is assigned to cook.",
      },
      {
        src: `int col = blockIdx.x * 32 + threadIdx.x;`,
        tag: "INDEX", tagCls: "idx",
        note: "Compute which column of C this thread owns (1,024 threads total = 1 per cell).",
        kitchen: "Which dish column this chef owns (1,024 chefs = 1 dish per chef).",
      },
      {
        src: `float tmp = 0.0f;`,
        tag: "REG", tagCls: "reg",
        note: "One private FP32 scalar living in this thread's Register File (~1 cycle).",
        kitchen: "One single bowl sitting on this chef's personal cutting board (Registers).",
      },
      {
        src: `for (int k = 0; k < K; ++k) {`,
        tag: "LOOP", tagCls: "idx",
        note: "Walk across the entire inner dimension K one step at a time.",
        kitchen: "Step through all 32 ingredients of the recipe one by one.",
      },
      {
        src: `  float a = A[row * K + k];`,
        tag: "HBM", tagCls: "hbm",
        note: "Global memory read of 1 float from A. All 32 threads in this row ask for this same value!",
        kitchen: "Chef walks to the Walk-in Freezer (HBM) for 1 ingredient from A — even though 31 neighbors need the exact same one.",
      },
      {
        src: `  float b = B[k * N + col];`,
        tag: "HBM", tagCls: "hbm",
        note: "Global memory read of 1 float from B. All 32 threads in this column ask for this same value!",
        kitchen: "Another trip to the Walk-in Freezer (HBM) for 1 ingredient from B.",
      },
      {
        src: `  tmp += a * b;`,
        tag: "REG", tagCls: "reg",
        note: "1 FP32 FMA on the CUDA Core — then a and b are thrown away (2 global loads → 1 FMA!).",
        kitchen: "1 quick chop on the stove — then throw away the leftovers! 2 freezer trips per 1 chop.",
      },
      {
        src: `}`,
        tag: "LOOP", tagCls: "idx",
        note: "Repeat for all K steps (32 steps = 64 global load requests per thread).",
        kitchen: "Repeat 32 times (64 freezer trips per chef).",
      },
      {
        src: `C[row * N + col] = tmp;`,
        tag: "HBM", tagCls: "hbm",
        note: "Write the 1 finished output float from Registers back out to C in HBM.",
        kitchen: "Carry the 1 finished dish out to the dining room (Matrix C in HBM).",
      },
    ],
    smem: [
      {
        src: `__shared__ float As[32][8], Bs[8][32];`,
        tag: "SMEM", tagCls: "smem",
        note: "Reserve 2 KB of on-SM Shared Memory visible to all 1,024 threads in this block.",
        kitchen: "Clear space on the Shared Prep Counter (SMEM) so all 4 stations can share 1 tile of A and B.",
      },
      {
        src: `float tmp = 0.0f;`,
        tag: "REG", tagCls: "reg",
        note: "Still only 1 output float per thread in Registers (1,024 threads in the block).",
        kitchen: "Still 1,024 chefs, each with just 1 bowl on their personal cutting board.",
      },
      {
        src: `for (int k = 0; k < K; k += 8) {`,
        tag: "LOOP", tagCls: "idx",
        note: "Outer loop advances in chunks of BK = 8 (4 K-tiles instead of 32 separate trips).",
        kitchen: "Instead of 32 freezer trips, make 4 big bulk trips (8 ingredients wide each).",
      },
      {
        src: `  cooperative_load_tile(A, B, As, Bs);`,
        tag: "HBM", tagCls: "hbm",
        note: "All threads pitch in to load 256 floats of A + 256 of B = 512 floats from HBM → SMEM (32× less HBM!).",
        kitchen: "Teamwork! The kitchen makes 1 coordinated freezer run (512 floats total) onto the Shared Prep Counter.",
      },
      {
        src: `  __syncthreads();`,
        tag: "SYNC", tagCls: "sync",
        note: "Block-wide barrier across all 4 SMSPs: nobody reads As/Bs until every thread finishes writing.",
        kitchen: "Ring the Prep Bell! Nobody starts cooking until every crate is unloaded onto the counter.",
      },
      {
        src: `  for (int i = 0; i < 8; ++i) {`,
        tag: "LOOP", tagCls: "idx",
        note: "Inner loop crunches through the 8-wide slice now sitting in fast on-SM SMEM.",
        kitchen: "Now cook all 8 steps straight off the Shared Prep Counter — zero freezer trips!",
      },
      {
        src: `    float a = As[ty][i];  float b = Bs[i][tx];`,
        tag: "SMEM", tagCls: "smem",
        note: "THE NEW BOTTLENECK: each thread still issues 2 SMEM reads (~20–30 cyc) on every single i!",
        kitchen: "THE NEW BOTTLENECK: each chef still walks to the Shared Prep Counter twice for every single chop!",
      },
      {
        src: `    tmp += a * b;`,
        tag: "REG", tagCls: "reg",
        note: "1 FP32 FMA — then a and b are discarded. Ratio is still 2 SMEM reads → 1 FMA (0.50×).",
        kitchen: "Only 1 chop from those 2 counter trips! That's why v2 still leaves performance on the table.",
      },
      {
        src: `  }`,
        tag: "LOOP", tagCls: "idx",
        note: "End of inner k-loop for this tile.",
        kitchen: "Finished cooking this K-tile.",
      },
      {
        src: `  __syncthreads();`,
        tag: "SYNC", tagCls: "sync",
        note: "Second barrier: ensure all warps finish reading As/Bs before the next iteration overwrites them.",
        kitchen: "Ring the bell again so nobody wipes the prep counter while a slower station is still grabbing from it.",
      },
      {
        src: `}`,
        tag: "LOOP", tagCls: "idx",
        note: "Next K-tile (repeats 4 times total).",
        kitchen: "Move to the next K-tile.",
      },
      {
        src: `C_tile[ty][tx] = tmp;`,
        tag: "HBM", tagCls: "hbm",
        note: "Write all 1,024 finished outputs from Registers to Matrix C in HBM.",
        kitchen: "Serve the finished 32×32 tray out to Matrix C in HBM.",
      },
    ],
    register: [
      {
        src: `__shared__ float As[8][32], Bs[8][32];`,
        tag: "SMEM", tagCls: "smem",
        note: "Same 2 KB SMEM budget, but As is stored TRANSPOSED [BK][BM] so threads can load contiguous slices.",
        kitchen: "Same Shared Prep Counter, except crate As is stacked sideways (transposed) so chefs grab adjacent items in 1 scoop.",
      },
      {
        src: `float accum[2][2] = {0};`,
        tag: "REG", tagCls: "reg",
        note: "KEY CHANGE vs v2: 256 threads (not 1,024!), each holding a 2×2 = 4-float patch in private Registers.",
        kitchen: "KEY CHANGE vs v2: 256 chefs (not 1,024!), each keeping a 2×2 tray of 4 dishes right on their own cutting board!",
      },
      {
        src: `for (int k = 0; k < K; k += 8) {`,
        tag: "LOOP", tagCls: "idx",
        note: "Same 4 outer K-tiles (BK = 8) as v2.",
        kitchen: "Same 4 bulk freezer trips as v2.",
      },
      {
        src: `  load_tile_float4(A, B, As, Bs);`,
        tag: "HBM", tagCls: "hbm",
        note: "Same 512 floats loaded HBM → SMEM (using 128-bit float4 vector loads for fewer instructions).",
        kitchen: "Same 512 floats from the freezer onto the Shared Prep Counter, scooped 4 at a time (float4).",
      },
      {
        src: `  __syncthreads();`,
        tag: "SYNC", tagCls: "sync",
        note: "Wait until As and Bs are fully loaded in SMEM across all 4 SMSPs.",
        kitchen: "Ring the Prep Bell — wait until the counter is stocked.",
      },
      {
        src: `  for (int i = 0; i < 8; ++i) {`,
        tag: "LOOP", tagCls: "idx",
        note: "Walk across the 8 slices sitting in SMEM.",
        kitchen: "For each of the 8 steps in this K-tile...",
      },
      {
        src: `    float a_frag[2] = {As[i][r0], As[i][r1]};`,
        tag: "SMEM", tagCls: "smem",
        note: "Read TM=2 floats from As into private Registers ONCE (contiguous because As is transposed!).",
        kitchen: "Chef grabs 2 floats of A off the prep counter onto their cutting board ONCE.",
      },
      {
        src: `    float b_frag[2] = {Bs[i][c0], Bs[i][c1]};`,
        tag: "SMEM", tagCls: "smem",
        note: "Read TN=2 floats from Bs into private Registers ONCE. Total = 4 SMEM reads for this i.",
        kitchen: "Chef grabs 2 floats of B onto their cutting board ONCE (4 counter reads total).",
      },
      {
        src: `    for (int m = 0; m < 2; ++m)`,
        tag: "REG", tagCls: "reg",
        note: "Outer-product rows (m = 0, 1) — runs 100% inside ~1-cycle Registers!",
        kitchen: "Zero walking! Stay at your cutting board and pair every A with every B...",
      },
      {
        src: `      for (int n = 0; n < 2; ++n)`,
        tag: "REG", tagCls: "reg",
        note: "Outer-product cols (n = 0, 1) — reuses each a_frag[m] twice and each b_frag[n] twice!",
        kitchen: "Every a0, a1 is reused 2× and every b0, b1 is reused 2× (at 8×8 scale: reused 8×!).",
      },
      {
        src: `        accum[m][n] += a_frag[m] * b_frag[n];`,
        tag: "REG", tagCls: "reg",
        note: "4 FP32 FMAs from 4 SMEM reads (1.0× vs v2's 0.5× → 2× fewer SMEM reads; 8× fewer at TM=TN=8!).",
        kitchen: "4 chops on the stove with ZERO extra trips to the prep counter! (At 8×8: 16 reads → 64 chops!)",
      },
      {
        src: `  }`,
        tag: "LOOP", tagCls: "idx",
        note: "Next inner k-step.",
        kitchen: "Next slice on the prep counter.",
      },
      {
        src: `  __syncthreads();`,
        tag: "SYNC", tagCls: "sync",
        note: "Ensure all warps finish reading before overwriting As & Bs on the next K-tile.",
        kitchen: "Ring the bell before bringing in the next K-tile.",
      },
      {
        src: `}`,
        tag: "LOOP", tagCls: "idx",
        note: "Repeat across all 4 K-tiles.",
        kitchen: "Repeat for all 4 K-tiles.",
      },
      {
        src: `store_2x2_to_HBM(C, accum);`,
        tag: "HBM", tagCls: "hbm",
        note: "Each of the 256 threads writes its 4 finished floats = 1,024 outputs written to C in HBM.",
        kitchen: "Each of the 256 chefs serves their 2×2 tray (1,024 total dishes) out to Matrix C.",
      },
    ],
  };

  function buildSteps(mode) {
    const steps = [];
    if (mode === "naive") {
      steps.push({
        phase: "ASSIGN",
        title: "Assign one 32×32 output block to 1 SM",
        what: () =>
          useAnalogy
            ? "The restaurant hands one 32×32 tray of orders (a Thread Block) to one kitchen room (1 SM). In this naive version, there are 1,024 chefs — one per dish — and nobody uses the shared prep counter."
            : "The GPU assigns one 32×32 tile of C (1,024 threads = 32 warps) to one SM. Each thread will compute a single scalar output C[row][col] without using Shared Memory.",
        why: () =>
          useAnalogy
            ? "Watch what goes wrong next: without sharing ingredients, chefs in the same row all walk to the walk-in freezer for the exact same carrots."
            : "Every thread loops over K independently, issuing redundant global memory reads for elements its neighbors also need.",
        kTile: -1,
        action: "assign",
        codeLines: [0, 1, 2],
        hbmDelta: 0,
        smemDelta: 0,
        fmaDelta: 0,
      });
      for (let k = 0; k < K_TILES; k++) {
        steps.push({
          phase: `K-SLICE ${k + 1}/4`,
          title: `Every thread fetches A & B straight from global memory (no SMEM)`,
          what: () =>
            useAnalogy
              ? `For K-slice ${k + 1} (8 steps), all 1,024 chefs walk to the walk-in freezer themselves: 16,384 global ingredient trips just to do 8,192 chops (FMAs).`
              : `Across these 8 K-steps, 1,024 threads issue 1,024 × (8 + 8) = 16,384 global load requests to compute 8,192 FMAs.`,
          why: () =>
            "Two global loads for every single multiply-add (0.5 FMAs/load). L1/L2 caches rescue some duplicate trips, but you're still heavily bottlenecked on memory bandwidth.",
          kTile: k,
          action: "naive_compute",
          codeLines: [3, 4, 5, 6],
          hbmDelta: 16384,
          smemDelta: 0,
          fmaDelta: 8192,
        });
      }
      steps.push({
        phase: "WRITEBACK",
        title: "Write finished 32×32 tile of C back to HBM",
        what: () => "Each of the 1,024 threads writes its finished scalar tmp back to Matrix C in HBM.",
        why: () => "Total for 32,768 FMAs: 65,536 global load requests. Now switch to v2 (Shared memory tiling) to cut that by 32×.",
        kTile: K_TILES - 1,
        action: "writeback",
        codeLines: [8],
        hbmDelta: 0,
        smemDelta: 0,
        fmaDelta: 0,
      });
    } else if (mode === "smem") {
      steps.push({
        phase: "ASSIGN",
        title: "Assign 32×32 block to 1 SM — reserve Shared Memory tiles",
        what: () =>
          useAnalogy
            ? "Same 32×32 tray, same kitchen (SM) — but now the team clears space on the Shared Prep Counter (SMEM) for two crates: As (32×8) and Bs (8×32)."
            : "Same 32×32 block (1,024 threads) on 1 SM, now allocating __shared__ As[32][8] and Bs[8][32] in on-chip SMEM.",
        why: () =>
          "Why does a whole Thread Block have to live on one SM? Because all its warps need to read and write this shared SMEM pool!",
        kTile: -1,
        action: "assign",
        codeLines: [0, 1],
        hbmDelta: 0,
        smemDelta: 0,
        fmaDelta: 0,
      });
      for (let k = 0; k < K_TILES; k++) {
        steps.push({
          phase: `K-TILE ${k + 1}/4 · LOAD`,
          title: `Cooperate to load 512 floats: HBM → L2 → SMEM`,
          what: () =>
            useAnalogy
              ? `The team makes ONE coordinated freezer run for K-tile ${k + 1}: 256 floats of A + 256 floats of B = 512 floats total onto the Shared Prep Counter, then rings __syncthreads().`
              : `Threads cooperatively load As[32][8] (256 floats) and Bs[8][32] (256 floats) = 512 floats from HBM into SMEM, then wait at __syncthreads().`,
          why: () =>
            "Compare 512 global reads here vs 16,384 in v1 — a 32× drop! Every float loaded from HBM gets reused by 32 threads.",
          kTile: k,
          action: "hbm_to_smem",
          codeLines: [2, 3, 4],
          hbmDelta: 512,
          smemDelta: 0,
          fmaDelta: 0,
        });
        steps.push({
          phase: `K-TILE ${k + 1}/4 · COMPUTE`,
          title: `All 1,024 threads read from SMEM and do 8,192 FMAs`,
          what: () =>
            useAnalogy
              ? "Every chef grabs from the Shared Prep Counter (SMEM) and stirs their 1 dish: 8,192 FMAs done, zero trips to the freezer!"
              : "Each thread runs the inner loop i = 0..7, reading As[ty][i] and Bs[i][tx] from SMEM to accumulate its scalar tmp (8,192 FMAs).",
          why: () =>
            "Freezer trips are solved, BUT notice the new bottleneck: every single FMA still takes 2 trips to the prep counter (16,384 SMEM reads for 8,192 FMAs)!",
          kTile: k,
          action: "smem_compute",
          codeLines: [5, 6, 7, 9],
          hbmDelta: 0,
          smemDelta: 16384,
          fmaDelta: 8192,
        });
      }
      steps.push({
        phase: "WRITEBACK",
        title: "Write finished 32×32 tile of C back to HBM",
        what: () => "After all 4 K-tiles finish, the 1,024 threads write their finished C values back to HBM.",
        why: () => "Global reads dropped 32× (65,536 → 2,048), but SMEM reads are still 65,536. Next: v3 (Register tiling) shrinks SMEM reads too!",
        kTile: K_TILES - 1,
        action: "writeback",
        codeLines: [11],
        hbmDelta: 0,
        smemDelta: 0,
        fmaDelta: 0,
      });
    } else {
      // v3: Register Tiling (TM=2, TN=2 -> 256 threads = 8 warps = 2 warps/SMSP)
      steps.push({
        phase: "ASSIGN",
        title: "Same 32×32 block, but each thread computes a 2×2 patch in Registers",
        what: () =>
          useAnalogy
            ? "Instead of 1,024 chefs cooking 1 dish each, we use 256 chefs (8 squads across the 4 stations). Each chef keeps a 2×2 grid of dishes (accum[2][2]) right on their own cutting board (Registers)."
            : "Still a 32×32 output tile, now computed by 256 threads (8 warps = 2 warps per SMSP). Each thread owns a TM×TN (2×2) accumulator tile inside its SMSP's private Register File.",
        why: () =>
          "Fewer threads doing more work per thread lets each thread reuse every float it pulls from SMEM across multiple outputs — purely in ~1-cycle registers!",
        kTile: -1,
        action: "assign",
        codeLines: [0, 1],
        hbmDelta: 0,
        smemDelta: 0,
        fmaDelta: 0,
      });
      for (let k = 0; k < K_TILES; k++) {
        steps.push({
          phase: `K-TILE ${k + 1}/4 · HBM → SMEM`,
          title: `Load 512 floats from HBM → SMEM (storing As transposed)`,
          what: () =>
            useAnalogy
              ? `Same 1 freezer run (512 floats total) onto the Shared Prep Counter, neatly arranged (As transposed) so chefs can grab 4 floats in one scoop (float4), then __syncthreads().`
              : `256 threads cooperatively load As[8][32] (transposed) and Bs[8][32] = 512 floats from HBM → L2 → SMEM, then hit __syncthreads().`,
          why: () =>
            "HBM traffic stays tiny (512 floats/tile). Transposing As ensures contiguous, vectorized reads in the next step.",
          kTile: k,
          action: "hbm_to_smem",
          codeLines: [2, 3, 4],
          hbmDelta: 512,
          smemDelta: 0,
          fmaDelta: 0,
        });
        steps.push({
          phase: `K-TILE ${k + 1}/4 · SMEM → REG`,
          title: `Each thread grabs a_frag[2] & b_frag[2] from SMEM → Registers`,
          what: () =>
            useAnalogy
              ? "Each chef grabs 2 floats of A and 2 floats of B from the prep counter onto their cutting board: 4 floats total (8,192 SMEM reads across all 8 inner k-steps — HALF of v2!)."
              : "Across 8 inner k-steps, each of the 256 threads loads TM=2 floats of As and TN=2 floats of Bs into registers: 256 × 4 × 8 = 8,192 SMEM reads (2× less than v2).",
          why: () =>
            "In real kernels with TM=TN=8 on a 128×128 block, each thread reads 8+8 = 16 floats to do 8×8 = 64 FMAs — cutting SMEM reads by 8×!",
          kTile: k,
          action: "smem_to_reg",
          codeLines: [5, 6, 7],
          hbmDelta: 0,
          smemDelta: 8192,
          fmaDelta: 0,
        });
        steps.push({
          phase: `K-TILE ${k + 1}/4 · OUTER PRODUCT`,
          title: `FP32 CUDA Cores compute 2×2 outer product purely in Registers!`,
          what: () =>
            useAnalogy
              ? "Zero walking! Every chef stays at their station and cooks all 2×2 = 4 combinations on their cutting board (8,192 FMAs, zero HBM or SMEM traffic)."
              : "Each thread multiplies every pair a_frag[m] * b_frag[n] into accum[m][n]: 256 × 4 × 8 = 8,192 FP32 FMAs at register speed (~1 cycle).",
          why: () =>
            "Same 32,768 FMAs as v1 and v2 — but HBM loads are 32× smaller than v1, and SMEM reads are 2× smaller than v2 (and 8× smaller at TM=TN=8!).",
          kTile: k,
          action: "reg_fma",
          codeLines: [8, 9, 10, 12],
          hbmDelta: 0,
          smemDelta: 0,
          fmaDelta: 8192,
        });
      }
      steps.push({
        phase: "WRITEBACK",
        title: "Write finished 2×2 patches from Registers → Matrix C in HBM",
        what: () => "Only after ALL 4 K-tiles are done does each thread write its 2×2 accum tile (1,024 floats total) out to HBM.",
        why: () => "Every layer of memory (HBM → SMEM → Registers) did its job: fetch big chunks rarely from slow memory, reuse them heavily in fast memory.",
        kTile: K_TILES - 1,
        action: "writeback",
        codeLines: [14],
        hbmDelta: 0,
        smemDelta: 0,
        fmaDelta: 0,
      });
    }
    return steps;
  }

  const flowState = {
    mode: "register",
    selectedBy: 1,
    selectedBx: 2,
    steps: [],
    stepIdx: 0,
    progress: 0,
    playing: false,
    speed: 1.0,
    totals: { hbm: 0, smem: 0, fma: 0 },
  };

  const cBlockRects = [];

  function recalcTotals(idx) {
    let hbm = 0, smem = 0, fma = 0;
    for (let i = 0; i <= idx && i < flowState.steps.length; i++) {
      hbm += flowState.steps[i].hbmDelta;
      smem += flowState.steps[i].smemDelta;
      fma += flowState.steps[i].fmaDelta;
    }
    flowState.totals = { hbm, smem, fma };
  }

  function renderCodeBox(mode, activeLines) {
    const box = document.getElementById("code-box");
    const modeTag = document.getElementById("code-mode-tag");
    if (modeTag) {
      modeTag.textContent =
        mode === "naive"
          ? "v1 · Naive (no SMEM)"
          : mode === "smem"
          ? "v2 · Shared Memory Tiling"
          : "v3 · 2D Register Tiling";
    }
    box.innerHTML = CODES[mode]
      .map((item, i) => {
        const act = activeLines.includes(i);
        const escSrc = item.src
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;");
        const explain = useAnalogy ? item.kitchen : item.note;
        return `
          <div class="code-row${act ? " active" : ""}">
            <span class="code-ln">${i + 1}</span>
            <code class="code-src">${escSrc}</code>
            <div class="code-note"><span class="mem-pill ${item.tagCls}">${item.tag}</span>${explain}</div>
          </div>`;
      })
      .join("");
  }

  function updateFlowUI() {
    const step = flowState.steps[flowState.stepIdx];
    recalcTotals(flowState.stepIdx);
    const smId = (flowState.selectedBy * GRID_N + flowState.selectedBx) % 4;

    document.getElementById("phase-badge").textContent = step.phase;
    document.getElementById("phase-title").textContent = step.title;
    document.getElementById("narration-what").textContent = step.what();
    document.getElementById("narration-why").textContent = step.why();

    document.getElementById("m-kstep").textContent =
      step.kTile < 0 ? `0 / ${K_TILES}` : `${step.kTile + 1} / ${K_TILES}`;
    document.getElementById("m-block").textContent = useAnalogy
      ? `Tray (${flowState.selectedBy},${flowState.selectedBx}) → Kitchen SM ${smId}`
      : `Block (${flowState.selectedBy},${flowState.selectedBx}) → SM ${smId}`;

    document.getElementById("m-hbm").textContent = flowState.totals.hbm.toLocaleString();
    document.getElementById("m-smem").textContent = flowState.totals.smem.toLocaleString();
    document.getElementById("m-fma").textContent = flowState.totals.fma.toLocaleString();

    document.getElementById("m-reuse-hbm").textContent =
      flowState.totals.hbm > 0 ? `${(flowState.totals.fma / flowState.totals.hbm).toFixed(1)}×` : "—";
    document.getElementById("m-reuse-smem").textContent =
      flowState.totals.smem > 0 ? `${(flowState.totals.fma / flowState.totals.smem).toFixed(2)}×` : "—";

    document.getElementById("m-hbm-note").textContent =
      flowState.mode === "naive" ? "Logical requests (L1/L2 catches some)" : "1 cooperative load per K-tile";
    document.getElementById("m-smem-note").textContent =
      flowState.mode === "naive" ? "SMEM unused" : flowState.mode === "smem" ? "2 SMEM reads per FMA" : "2× fewer reads via 2×2 outer product";

    document.getElementById("m-footnote").textContent =
      flowState.mode === "register"
        ? "Scale-up note: with TM=TN=8 on a 128×128 block (still 256 threads!), Global reuse hits 64× and SMEM reuse hits 4.0× (8× better than v2)."
        : flowState.mode === "smem"
        ? "Notice: Global loads dropped 32× vs v1, but SMEM reuse is still only 0.50× (2 reads per FMA). Try v3 next."
        : "Every thread fetches its own A & B scalars from global memory — 0.5 FMAs per load request.";

    renderCodeBox(flowState.mode, step.codeLines);
  }

  function initFlowMode(mode) {
    flowState.mode = mode;
    flowState.steps = buildSteps(mode);
    flowState.stepIdx = 0;
    flowState.progress = 0;
    flowState.playing = false;
    document.getElementById("btn-play").textContent = "Play";
    updateFlowUI();
  }

  document.querySelectorAll("#mode-selector .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#mode-selector .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      initFlowMode(btn.dataset.mode);
    });
  });

  document.getElementById("btn-play").addEventListener("click", () => {
    if (flowState.stepIdx >= flowState.steps.length - 1 && flowState.progress >= 0.99) {
      flowState.stepIdx = 0;
      flowState.progress = 0;
      updateFlowUI();
    }
    flowState.playing = !flowState.playing;
    document.getElementById("btn-play").textContent = flowState.playing ? "Pause" : "Play";
  });

  document.getElementById("btn-step").addEventListener("click", () => {
    flowState.playing = false;
    document.getElementById("btn-play").textContent = "Play";
    flowState.stepIdx = (flowState.stepIdx + 1) % flowState.steps.length;
    flowState.progress = 0.08;
    updateFlowUI();
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    flowState.playing = false;
    document.getElementById("btn-play").textContent = "Play";
    flowState.stepIdx = 0;
    flowState.progress = 0;
    updateFlowUI();
  });

  document.getElementById("speed-slider").addEventListener("input", (e) => {
    flowState.speed = parseFloat(e.target.value);
  });

  flowCanvas.addEventListener("click", (e) => {
    const rect = flowCanvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * flowCanvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * flowCanvas.height;
    for (const r of cBlockRects) {
      if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) {
        flowState.selectedBy = r.by;
        flowState.selectedBx = r.bx;
        updateFlowUI();
        break;
      }
    }
  });

  function drawFlowCanvas() {
    const ctx = fctx;
    const W = flowCanvas.width;
    const H = flowCanvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = P.paper;
    ctx.fillRect(0, 0, W, H);

    const step = flowState.steps[flowState.stepIdx];
    const t = flowState.progress;
    const by = flowState.selectedBy;
    const bx = flowState.selectedBx;
    const kTile = step.kTile;
    const smId = (by * GRID_N + bx) % 4;

    // ===== TOP BOX: HBM / WALK-IN FREEZER =====
    roundRect(ctx, 18, 14, W - 36, 214, 8);
    ctx.fillStyle = P.tint;
    ctx.fill();
    ctx.strokeStyle =
      step.action === "hbm_to_smem" || step.action === "naive_compute" || step.action === "writeback"
        ? P.hbm
        : P.ruleStrong;
    ctx.lineWidth = step.action === "hbm_to_smem" || step.action === "naive_compute" ? 2 : 1.2;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = P.hbm;
    ctx.fillText(
      useAnalogy
        ? "WALK-IN FREEZER · HBM / Global Memory (huge, ~400-cycle round trip)"
        : "HBM / GLOBAL MEMORY (Off-chip DRAM · 80 GB · ~300–800 cycles)",
      32,
      35
    );

    ctx.textAlign = "right";
    ctx.font = "11px monospace";
    ctx.fillStyle = P.muted;
    ctx.fillText("Grid: 4×4 blocks (each 32×32) · K=32 (4 tiles of 8)", W - 32, 35);

    const cell = 33;
    const matA = { x: 56, y: 66, rows: GRID_M, cols: K_TILES };
    const matB = { x: 278, y: 66, rows: K_TILES, cols: GRID_N };
    const matC = { x: 518, y: 66, rows: GRID_M, cols: GRID_N };

    // Matrix A
    ctx.textAlign = "center";
    ctx.font = "bold 11px monospace";
    ctx.fillStyle = P.ink;
    ctx.fillText("A (M × K)", matA.x + (matA.cols * cell) / 2, matA.y - 10);

    let activeAX = matA.x + cell / 2;
    let activeAY = matA.y + by * cell + cell / 2;
    for (let r = 0; r < matA.rows; r++) {
      for (let c = 0; c < matA.cols; c++) {
        const x = matA.x + c * cell;
        const y = matA.y + r * cell;
        const inStrip = r === by;
        const isCur = inStrip && c === kTile;
        const isDone = inStrip && kTile >= 0 && c < kTile;
        ctx.fillStyle = isCur
          ? "rgba(183, 121, 31, 0.42)"
          : isDone
          ? "rgba(183, 121, 31, 0.16)"
          : inStrip
          ? "rgba(43, 91, 132, 0.10)"
          : "#ffffff";
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
        ctx.strokeStyle = isCur ? P.smem : inStrip ? P.sm : P.rule;
        ctx.lineWidth = isCur ? 2 : 1;
        ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);
        if (isCur) {
          activeAX = x + cell / 2;
          activeAY = y + cell / 2;
          ctx.fillStyle = P.ink;
          ctx.font = "bold 10px monospace";
          ctx.fillText(`A${r},${c}`, x + cell / 2, y + cell / 2 + 3);
        }
      }
    }

    ctx.font = "bold 20px sans-serif";
    ctx.fillStyle = P.faint;
    ctx.fillText("×", 232, matA.y + 72);

    // Matrix B
    ctx.font = "bold 11px monospace";
    ctx.fillStyle = P.ink;
    ctx.fillText("B (K × N)", matB.x + (matB.cols * cell) / 2, matB.y - 10);

    let activeBX = matB.x + bx * cell + cell / 2;
    let activeBY = matB.y + cell / 2;
    for (let r = 0; r < matB.rows; r++) {
      for (let c = 0; c < matB.cols; c++) {
        const x = matB.x + c * cell;
        const y = matB.y + r * cell;
        const inStrip = c === bx;
        const isCur = inStrip && r === kTile;
        const isDone = inStrip && kTile >= 0 && r < kTile;
        ctx.fillStyle = isCur
          ? "rgba(29, 122, 130, 0.40)"
          : isDone
          ? "rgba(29, 122, 130, 0.15)"
          : inStrip
          ? "rgba(43, 91, 132, 0.10)"
          : "#ffffff";
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
        ctx.strokeStyle = isCur ? P.teal : inStrip ? P.sm : P.rule;
        ctx.lineWidth = isCur ? 2 : 1;
        ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);
        if (isCur) {
          activeBX = x + cell / 2;
          activeBY = y + cell / 2;
          ctx.fillStyle = P.ink;
          ctx.font = "bold 10px monospace";
          ctx.fillText(`B${r},${c}`, x + cell / 2, y + cell / 2 + 3);
        }
      }
    }

    ctx.font = "bold 20px sans-serif";
    ctx.fillStyle = P.faint;
    ctx.fillText("=", 464, matA.y + 72);

    // Matrix C (clickable)
    ctx.font = "bold 11px monospace";
    ctx.fillStyle = P.ink;
    ctx.fillText("C (M × N) — click any block", matC.x + (matC.cols * cell) / 2, matC.y - 10);

    cBlockRects.length = 0;
    let activeCX = matC.x + bx * cell + cell / 2;
    let activeCY = matC.y + by * cell + cell / 2;
    for (let r = 0; r < matC.rows; r++) {
      for (let c = 0; c < matC.cols; c++) {
        const x = matC.x + c * cell;
        const y = matC.y + r * cell;
        cBlockRects.push({ x, y, w: cell, h: cell, by: r, bx: c });
        const isSel = r === by && c === bx;
        const done = isSel && step.action === "writeback";
        ctx.fillStyle = done
          ? "rgba(44, 122, 75, 0.32)"
          : isSel
          ? "rgba(43, 91, 132, 0.24)"
          : "#ffffff";
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
        ctx.strokeStyle = done ? P.reg : isSel ? P.sm : P.rule;
        ctx.lineWidth = isSel ? 2.2 : 1;
        ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);

        ctx.font = isSel ? "bold 10px monospace" : "9px monospace";
        ctx.fillStyle = isSel ? P.ink : P.faint;
        ctx.fillText(`${r},${c}`, x + cell / 2, y + cell / 2 + 3);

        if (isSel) {
          activeCX = x + cell / 2;
          activeCY = y + cell / 2;
        }
      }
    }

    // Subproblem summary note card inside HBM box
    const legX = 696;
    roundRect(ctx, legX, 54, 228, 150, 6);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = P.rule;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 11px sans-serif";
    ctx.fillStyle = P.ink;
    ctx.fillText(
      useAnalogy ? `Order Tray (${by}, ${bx}) → Kitchen SM ${smId}` : `Subproblem: Block (${by}, ${bx}) → SM ${smId}`,
      legX + 12,
      74
    );
    ctx.font = "11px sans-serif";
    ctx.fillStyle = P.muted;
    ctx.fillText(`• Uses row strip ${by} of A`, legX + 12, 95);
    ctx.fillText(`• Uses col strip ${bx} of B`, legX + 12, 113);
    ctx.fillText(`• Slides across K in 4 tiles (BK=8)`, legX + 12, 131);
    ctx.fillText(`• Computes 32×32 = 1,024 outputs`, legX + 12, 149);
    ctx.fillStyle = P.smem;
    ctx.font = "bold 10px monospace";
    ctx.fillText("Ochre = active A tile", legX + 12, 172);
    ctx.fillStyle = P.teal;
    ctx.fillText("Teal  = active B tile", legX + 12, 189);

    // ===== MIDDLE BAR: L2 CACHE =====
    const l2Y = 240;
    roundRect(ctx, 18, l2Y, W - 36, 32, 6);
    ctx.fillStyle = P.tintDark;
    ctx.fill();
    ctx.strokeStyle = step.action === "hbm_to_smem" || step.action === "naive_compute" ? P.sm : P.ruleStrong;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.font = "bold 11px sans-serif";
    ctx.fillStyle = P.sm;
    ctx.fillText(
      useAnalogy
        ? "HALLWAY PANTRY · L2 Cache (shared by all kitchens · hardware-managed · ~50 MB)"
        : "L2 CACHE (On-chip, shared by all SMs · ~40–50 MB · hardware-managed)",
      W / 2,
      l2Y + 20
    );

    // ===== BOTTOM BOX: ONE SM (KITCHEN ROOM) =====
    const smY = 286;
    const smH = 444;
    roundRect(ctx, 18, smY, W - 36, smH, 8);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = P.sm;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = P.sm;
    ctx.fillText(
      useAnalogy
        ? `KITCHEN ROOM · SM ${smId}   ←   cooking Order Tray (${by}, ${bx})`
        : `STREAMING MULTIPROCESSOR (SM ${smId})   ←   running Thread Block (${by}, ${bx})`,
      32,
      smY + 22
    );

    ctx.textAlign = "right";
    ctx.font = "11px sans-serif";
    ctx.fillStyle = P.muted;
    ctx.fillText("Whole block stays on 1 SM so all 4 SMSPs share SMEM", W - 32, smY + 22);

    // --- SMEM box ---
    const smemX = 32;
    const smemY = smY + 36;
    const smemW = 282;
    const smemH = 232;
    const smemActive =
      flowState.mode !== "naive" &&
      (step.action === "hbm_to_smem" || step.action === "smem_compute" || step.action === "smem_to_reg");

    roundRect(ctx, smemX, smemY, smemW, smemH, 6);
    ctx.fillStyle = flowState.mode === "naive" ? P.tint : "#fdfaf2";
    ctx.fill();
    ctx.strokeStyle = smemActive ? P.smem : P.ruleStrong;
    ctx.lineWidth = smemActive ? 2 : 1.1;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 11px sans-serif";
    ctx.fillStyle = flowState.mode === "naive" ? P.faint : P.smem;
    ctx.fillText(
      useAnalogy ? "SHARED PREP COUNTER (SMEM + L1)" : "SHARED MEMORY (SMEM) + L1 Pool",
      smemX + 12,
      smemY + 20
    );
    ctx.font = "10px monospace";
    ctx.fillStyle = P.muted;
    ctx.fillText(
      flowState.mode === "naive"
        ? "Not used in v1 Naive!"
        : "SRAM (~20–30 cyc) · Shared by 4 SMSPs",
      smemX + 12,
      smemY + 35
    );

    if (flowState.mode === "naive") {
      ctx.textAlign = "center";
      ctx.font = "italic 12px sans-serif";
      ctx.fillStyle = P.faint;
      ctx.fillText(
        useAnalogy ? "Empty counter — every chef walks" : "Bypassed — every thread fetches",
        smemX + smemW / 2,
        smemY + 115
      );
      ctx.fillText(
        useAnalogy ? "straight to the freezer!" : "straight from global memory!",
        smemX + smemW / 2,
        smemY + 135
      );
    } else {
      const hasTile = kTile >= 0;
      const tc = 18;
      // As
      const asX = smemX + 26;
      const asY = smemY + 68;
      ctx.textAlign = "center";
      ctx.font = "bold 10px monospace";
      ctx.fillStyle = P.smem;
      ctx.fillText(
        flowState.mode === "register" ? `As[8][32] (k=${hasTile ? kTile : "—"})` : `As[32][8] (k=${hasTile ? kTile : "—"})`,
        asX + 36,
        asY - 8
      );
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          const hi =
            (step.action === "smem_to_reg" || step.action === "smem_compute") &&
            (flowState.mode === "register" ? r === Math.floor(t * 4) % 4 : c === Math.floor(t * 4) % 4);
          ctx.fillStyle = !hasTile
            ? "#ffffff"
            : hi
            ? "rgba(183, 121, 31, 0.65)"
            : "rgba(183, 121, 31, 0.22)";
          ctx.fillRect(asX + c * tc, asY + r * tc, tc - 2, tc - 2);
          ctx.strokeStyle = hasTile ? P.smem : P.rule;
          ctx.lineWidth = 1;
          ctx.strokeRect(asX + c * tc, asY + r * tc, tc - 2, tc - 2);
        }
      }

      // Bs
      const bsX = smemX + 168;
      const bsY = smemY + 68;
      ctx.fillStyle = P.teal;
      ctx.fillText(`Bs[8][32] (k=${hasTile ? kTile : "—"})`, bsX + 36, bsY - 8);
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          const hi =
            (step.action === "smem_to_reg" || step.action === "smem_compute") &&
            r === Math.floor(t * 4) % 4;
          ctx.fillStyle = !hasTile
            ? "#ffffff"
            : hi
            ? "rgba(29, 122, 130, 0.65)"
            : "rgba(29, 122, 130, 0.22)";
          ctx.fillRect(bsX + c * tc, bsY + r * tc, tc - 2, tc - 2);
          ctx.strokeStyle = hasTile ? P.teal : P.rule;
          ctx.lineWidth = 1;
          ctx.strokeRect(bsX + c * tc, bsY + r * tc, tc - 2, tc - 2);
        }
      }

      // __syncthreads() barrier
      const barY = smemY + 164;
      const isSync = step.action === "hbm_to_smem" && t > 0.68;
      roundRect(ctx, smemX + 14, barY, smemW - 28, 48, 5);
      ctx.fillStyle = isSync ? P.warpFill : "#ffffff";
      ctx.fill();
      ctx.strokeStyle = isSync ? P.warp : P.rule;
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.font = "bold 11px monospace";
      ctx.fillStyle = isSync ? P.warp : P.muted;
      ctx.fillText(
        useAnalogy ? "__syncthreads() (ring the prep bell!)" : "__syncthreads() barrier",
        smemX + smemW / 2,
        barY + 20
      );
      ctx.font = "10px sans-serif";
      ctx.fillStyle = P.muted;
      ctx.fillText("All warps wait until As & Bs are loaded", smemX + smemW / 2, barY + 36);
    }

    // --- 4 SMSPs (4 Cooking Stations) ---
    const smspAreaX = 334;
    const smspGap = 10;
    const smspW = (W - 32 - smspAreaX - smspGap * 3) / 4;
    const smspY = smY + 36;
    const smspH = 232;

    const smspCenters = [];
    for (let s = 0; s < 4; s++) {
      const sx = smspAreaX + s * (smspW + smspGap);
      smspCenters.push({ x: sx + smspW / 2, y: smspY });

      const activeMath =
        step.action === "reg_fma" || step.action === "smem_compute" || step.action === "naive_compute";
      roundRect(ctx, sx, smspY, smspW, smspH, 6);
      ctx.fillStyle = P.tint;
      ctx.fill();
      ctx.strokeStyle = activeMath ? WARP_STROKE[s] : P.ruleStrong;
      ctx.lineWidth = activeMath ? 1.8 : 1;
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.font = "bold 11px monospace";
      ctx.fillStyle = WARP_STROKE[s];
      ctx.fillText(useAnalogy ? `Station ${s} (SMSP)` : `SMSP ${s}`, sx + smspW / 2, smspY + 19);
      ctx.font = "10px sans-serif";
      ctx.fillStyle = P.muted;
      ctx.fillText(
        flowState.mode === "register" ? "2 warps (64 thr)" : "8 warps (256 thr)",
        sx + smspW / 2,
        smspY + 34
      );

      // Register File (Cutting board)
      const rfX = sx + 9;
      const rfY = smspY + 46;
      const rfW = smspW - 18;
      const rfH = 102;
      const rfActive = step.action === "smem_to_reg" || step.action === "reg_fma";
      roundRect(ctx, rfX, rfY, rfW, rfH, 5);
      ctx.fillStyle = rfActive ? "#f0f8f3" : "#ffffff";
      ctx.fill();
      ctx.strokeStyle = rfActive ? P.reg : P.rule;
      ctx.lineWidth = rfActive ? 1.6 : 1;
      ctx.stroke();

      ctx.font = "bold 10px sans-serif";
      ctx.fillStyle = P.reg;
      ctx.fillText(
        useAnalogy ? "Cutting Board (Regs)" : "Register File (~1 cyc)",
        sx + smspW / 2,
        rfY + 15
      );

      if (flowState.mode === "register") {
        ctx.font = "9px monospace";
        ctx.fillStyle = P.smem;
        ctx.fillText("a_frag[2]", sx + smspW / 2 - 28, rfY + 32);
        ctx.fillStyle = P.teal;
        ctx.fillText("b_frag[2]", sx + smspW / 2 + 28, rfY + 32);

        const gx = sx + smspW / 2 - 19;
        const gy = rfY + 42;
        const gc = 19;
        const alpha =
          kTile < 0 ? 0.1 : Math.min(0.85, 0.2 + ((kTile + (step.action === "reg_fma" ? t : 0.6)) / K_TILES) * 0.65);
        for (let rr = 0; rr < 2; rr++) {
          for (let cc = 0; cc < 2; cc++) {
            ctx.fillStyle = `rgba(44, 122, 75, ${alpha.toFixed(2)})`;
            ctx.fillRect(gx + cc * gc, gy + rr * gc, gc - 2, gc - 2);
            ctx.strokeStyle = P.reg;
            ctx.lineWidth = 0.8;
            ctx.strokeRect(gx + cc * gc, gy + rr * gc, gc - 2, gc - 2);
          }
        }
        ctx.font = "9px monospace";
        ctx.fillStyle = P.muted;
        ctx.fillText("accum[2][2] / thr", sx + smspW / 2, rfY + 95);
      } else {
        ctx.font = "bold 10px monospace";
        ctx.fillStyle = P.ink;
        ctx.fillText("float tmp", sx + smspW / 2, rfY + 54);
        ctx.font = "9px sans-serif";
        ctx.fillStyle = P.muted;
        ctx.fillText("(only 1 output / thr)", sx + smspW / 2, rfY + 72);
      }

      // Compute Units (Stove — accurately FP32 CUDA Cores!)
      const cuY = smspY + 158;
      const cuH = 62;
      roundRect(ctx, rfX, cuY, rfW, cuH, 5);
      ctx.fillStyle = activeMath ? WARP_FILL[s] : "#ffffff";
      ctx.fill();
      ctx.strokeStyle = activeMath ? WARP_STROKE[s] : P.rule;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.font = "bold 10px sans-serif";
      ctx.fillStyle = P.ink;
      ctx.fillText(useAnalogy ? "Stove (FP32 Cores)" : "FP32 CUDA Cores", sx + smspW / 2, cuY + 22);
      ctx.font = "10px monospace";
      ctx.fillStyle = activeMath ? P.reg : P.faint;
      ctx.fillText(
        step.action === "reg_fma"
          ? "2×2 outer FMA!"
          : step.action === "smem_compute"
          ? "1×1 FMA (from SMEM)"
          : step.action === "naive_compute"
          ? "Waiting on HBM..."
          : "Idle",
        sx + smspW / 2,
        cuY + 42
      );
    }

    // ===== ANIMATED DATA MOVEMENT =====
    const smemTopX = smemX + smemW / 2;
    const smemTopY = smemY;

    if (step.action === "assign") {
      drawArrow(ctx, activeCX, activeCY + 14, smemX + smemW + 170, smY + 2, P.sm, 2, true);
      drawDotPacket(ctx, activeCX, activeCY + 14, smemX + smemW + 170, smY + 2, t, P.sm, `Block(${by},${bx})`);
    } else if (step.action === "hbm_to_smem") {
      drawArrow(ctx, activeAX, activeAY + 14, smemTopX - 42, smemTopY - 2, P.smem, 2.2);
      drawDotPacket(ctx, activeAX, activeAY + 14, smemTopX - 42, smemTopY - 2, t, P.smem, "As (256f)");
      drawArrow(ctx, activeBX, activeBY + 14, smemTopX + 42, smemTopY - 2, P.teal, 2.2);
      drawDotPacket(ctx, activeBX, activeBY + 14, smemTopX + 42, smemTopY - 2, t, P.teal, "Bs (256f)");
    } else if (step.action === "naive_compute") {
      for (let s = 0; s < 4; s++) {
        const d = smspCenters[s];
        drawArrow(ctx, activeAX, activeAY + 14, d.x - 10, d.y + 44, P.hbm, 1.4, true);
        drawDotPacket(ctx, activeAX, activeAY + 14, d.x - 10, d.y + 44, (t + s * 0.15) % 1, P.hbm);
        drawArrow(ctx, activeBX, activeBY + 14, d.x + 10, d.y + 44, P.hbm, 1.4, true);
        drawDotPacket(ctx, activeBX, activeBY + 14, d.x + 10, d.y + 44, (t + 0.5 + s * 0.15) % 1, P.hbm);
      }
    } else if (step.action === "smem_to_reg" || step.action === "smem_compute") {
      const srcX = smemX + smemW;
      const srcY = smemY + 96;
      for (let s = 0; s < 4; s++) {
        const destX = smspAreaX + s * (smspW + smspGap) + 10;
        const destY = smspY + 90;
        drawArrow(ctx, srcX, srcY, destX, destY, WARP_STROKE[s], 1.6);
        drawDotPacket(ctx, srcX, srcY, destX, destY, (t + s * 0.12) % 1, s % 2 === 0 ? P.smem : P.teal);
      }
    } else if (step.action === "reg_fma") {
      for (let s = 0; s < 4; s++) {
        const cx = smspCenters[s].x;
        drawDotPacket(ctx, cx - 16, smspY + 148, cx - 16, smspY + 162, t, P.reg);
        drawDotPacket(ctx, cx + 16, smspY + 162, cx + 16, smspY + 148, t, P.reg);
      }
    } else if (step.action === "writeback") {
      for (let s = 0; s < 4; s++) {
        const src = smspCenters[s];
        drawArrow(ctx, src.x, src.y + 46, activeCX, activeCY + 14, P.reg, 1.6);
        drawDotPacket(ctx, src.x, src.y + 46, activeCX, activeCY + 14, (t + s * 0.12) % 1, P.reg);
      }
    }

    // ===== BOTTOM INSET INSIDE SM: ZOOM INTO 1 SINGLE THREAD (v1 vs v2 vs v3!) =====
    const zX = 32;
    const zY = smY + 280;
    const zW = W - 64;
    const zH = 148;
    const isReg = flowState.mode === "register";
    const isSmem = flowState.mode === "smem";
    const isNaive = flowState.mode === "naive";

    const zoomAccent = isReg ? P.reg : isSmem ? P.smem : P.hbm;
    roundRect(ctx, zX, zY, zW, zH, 6);
    ctx.fillStyle = isReg ? "#f4faf6" : isSmem ? "#fdfaf2" : "#fdf5f3";
    ctx.fill();
    ctx.strokeStyle = zoomAccent;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // Inset header
    ctx.textAlign = "left";
    ctx.font = "bold 11px sans-serif";
    ctx.fillStyle = zoomAccent;
    ctx.fillText(
      useAnalogy
        ? "ZOOM INTO 1 CHEF (1 THREAD) — what happens on 1 tick of inner k:"
        : "ZOOM INTO 1 THREAD — exact operands & FMAs on 1 tick of inner k:",
      zX + 14,
      zY + 20
    );

    // Ratio pill top-right
    const ratioText = isReg
      ? "4 SMEM reads → 4 FMAs (1.0× · 2× fewer SMEM reads than v2)"
      : isSmem
      ? "2 SMEM reads → 1 FMA (0.5× · still hitting SMEM twice/FMA!)"
      : "2 global loads → 1 FMA (0.5× · hitting slow HBM twice/FMA!)";
    ctx.font = "bold 10px monospace";
    const rtw = ctx.measureText(ratioText).width + 16;
    roundRect(ctx, zX + zW - rtw - 12, zY + 7, rtw, 19, 4);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = zoomAccent;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillStyle = zoomAccent;
    ctx.fillText(ratioText, zX + zW - rtw / 2 - 12, zY + 20);

    // --- 1. Left box: Source of operands ---
    const b1X = zX + 14;
    const bY = zY + 34;
    const b1W = 224;
    const bH = 100;
    roundRect(ctx, b1X, bY, b1W, bH, 5);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = P.ruleStrong;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.font = "bold 10px sans-serif";
    ctx.fillStyle = isNaive ? P.hbm : P.smem;
    ctx.fillText(
      isNaive
        ? useAnalogy
          ? "1. Walk to Freezer (HBM)"
          : "1. Read from Global (HBM)"
        : useAnalogy
        ? "1. Walk to Prep Counter (SMEM)"
        : "1. Read from SMEM (~20–30 cyc)",
      b1X + b1W / 2,
      bY + 17
    );

    if (isReg) {
      const csz = 26;
      const a0x = b1X + 26;
      const b0x = b1X + 132;
      const cy = bY + 34;
      ["a0", "a1"].forEach((lbl, i) => {
        ctx.fillStyle = "rgba(183, 121, 31, 0.30)";
        ctx.fillRect(a0x + i * (csz + 4), cy, csz, csz);
        ctx.strokeStyle = P.smem;
        ctx.lineWidth = 1.2;
        ctx.strokeRect(a0x + i * (csz + 4), cy, csz, csz);
        ctx.fillStyle = P.ink;
        ctx.font = "bold 10px monospace";
        ctx.fillText(lbl, a0x + i * (csz + 4) + csz / 2, cy + 17);
      });
      ["b0", "b1"].forEach((lbl, i) => {
        ctx.fillStyle = "rgba(29, 122, 130, 0.28)";
        ctx.fillRect(b0x + i * (csz + 4), cy, csz, csz);
        ctx.strokeStyle = P.teal;
        ctx.lineWidth = 1.2;
        ctx.strokeRect(b0x + i * (csz + 4), cy, csz, csz);
        ctx.fillStyle = P.ink;
        ctx.font = "bold 10px monospace";
        ctx.fillText(lbl, b0x + i * (csz + 4) + csz / 2, cy + 17);
      });
      ctx.font = "10px monospace";
      ctx.fillStyle = P.muted;
      ctx.fillText("Grab 2 + 2 = 4 floats ONCE", b1X + b1W / 2, bY + 84);
    } else {
      const csz = 30;
      const cy = bY + 32;
      const ax = b1X + 58;
      const bx2 = b1X + 132;
      ctx.fillStyle = "rgba(183, 121, 31, 0.30)";
      ctx.fillRect(ax, cy, csz, csz);
      ctx.strokeStyle = P.smem;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(ax, cy, csz, csz);
      ctx.fillStyle = P.ink;
      ctx.font = "bold 10px monospace";
      ctx.fillText("a", ax + csz / 2, cy + 19);

      ctx.fillStyle = "rgba(29, 122, 130, 0.28)";
      ctx.fillRect(bx2, cy, csz, csz);
      ctx.strokeStyle = P.teal;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(bx2, cy, csz, csz);
      ctx.fillStyle = P.ink;
      ctx.fillText("b", bx2 + csz / 2, cy + 19);

      ctx.font = "10px monospace";
      ctx.fillStyle = P.muted;
      ctx.fillText("Grab 1 + 1 = 2 floats", b1X + b1W / 2, bY + 84);
    }

    // --- Arrow between Box 1 and Box 2 ---
    const arrX1 = b1X + b1W + 6;
    const arrX2 = b1X + b1W + 84;
    const arrY = bY + bH / 2;
    drawArrow(ctx, arrX1, arrY, arrX2, arrY, zoomAccent, 2);
    ctx.textAlign = "center";
    ctx.font = "bold 9px monospace";
    ctx.fillStyle = zoomAccent;
    ctx.fillText(isReg ? "4 floats" : "2 floats", (arrX1 + arrX2) / 2, arrY - 10);
    ctx.fillStyle = P.muted;
    ctx.fillText(isNaive ? "~400 cyc" : "~20–30 cyc", (arrX1 + arrX2) / 2, arrY + 18);
    if (
      (isNaive && step.action === "naive_compute") ||
      (isSmem && step.action === "smem_compute") ||
      (isReg && step.action === "smem_to_reg")
    ) {
      drawDotPacket(ctx, arrX1, arrY, arrX2, arrY, t, P.smem);
      drawDotPacket(ctx, arrX1, arrY, arrX2, arrY, (t + 0.45) % 1, P.teal);
    }

    // --- 2. Center box: Cutting board (Registers) ---
    const b2X = arrX2 + 8;
    const b2W = 286;
    roundRect(ctx, b2X, bY, b2W, bH, 5);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = isReg && step.action === "reg_fma" ? P.reg : P.ruleStrong;
    ctx.lineWidth = isReg && step.action === "reg_fma" ? 2 : 1;
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.font = "bold 10px sans-serif";
    ctx.fillStyle = P.reg;
    ctx.fillText(
      isReg
        ? useAnalogy
          ? "2. Cutting Board (Registers): 2×2 Outer Product"
          : "2. Private Registers (~1 cyc): 2×2 Outer Product"
        : useAnalogy
        ? "2. Cutting Board (Registers): just 1 dish!"
        : "2. Private Registers (~1 cyc): 1 scalar FMA",
      b2X + b2W / 2,
      bY + 17
    );

    if (isReg) {
      const gx = b2X + 76;
      const gy = bY + 38;
      const cw = 72;
      const ch = 22;
      ctx.font = "bold 10px monospace";
      ctx.fillStyle = P.teal;
      ctx.fillText("b0", gx + cw / 2, gy - 5);
      ctx.fillText("b1", gx + cw + cw / 2, gy - 5);
      ctx.fillStyle = P.smem;
      ctx.fillText("a0", gx - 16, gy + 14);
      ctx.fillText("a1", gx - 16, gy + ch + 14);

      const activeCell = step.action === "reg_fma" ? Math.floor(t * 4) % 4 : -1;
      const pairs = [
        ["a0·b0", "a0·b1"],
        ["a1·b0", "a1·b1"],
      ];
      for (let rr = 0; rr < 2; rr++) {
        for (let cc = 0; cc < 2; cc++) {
          const idx = rr * 2 + cc;
          const lit = activeCell === idx || (step.action === "reg_fma" && idx < activeCell);
          ctx.fillStyle = lit
            ? "rgba(44, 122, 75, 0.34)"
            : "rgba(44, 122, 75, 0.12)";
          ctx.fillRect(gx + cc * cw + 1, gy + rr * ch + 1, cw - 2, ch - 2);
          ctx.strokeStyle = lit ? P.reg : "#b6d8c3";
          ctx.lineWidth = lit ? 1.5 : 1;
          ctx.strokeRect(gx + cc * cw + 1, gy + rr * ch + 1, cw - 2, ch - 2);
          ctx.fillStyle = P.ink;
          ctx.font = lit ? "bold 10px monospace" : "10px monospace";
          ctx.fillText(pairs[rr][cc], gx + cc * cw + cw / 2, gy + rr * ch + 15);
        }
      }
      ctx.font = "9px sans-serif";
      ctx.fillStyle = P.reg;
      ctx.fillText("4 FMAs in registers — ZERO extra SMEM reads!", b2X + b2W / 2, bY + 94);
    } else {
      const sx = b2X + 78;
      const sy = bY + 34;
      const sw = 130;
      const sh = 32;
      const lit = step.action === "smem_compute" || step.action === "naive_compute";
      roundRect(ctx, sx, sy, sw, sh, 4);
      ctx.fillStyle = lit ? "rgba(44, 122, 75, 0.22)" : P.tint;
      ctx.fill();
      ctx.strokeStyle = lit ? P.reg : P.ruleStrong;
      ctx.stroke();
      ctx.fillStyle = P.ink;
      ctx.font = "bold 11px monospace";
      ctx.fillText("tmp += a * b", sx + sw / 2, sy + 20);

      ctx.font = "10px sans-serif";
      ctx.fillStyle = P.muted;
      ctx.fillText("Only 1 FMA — then a & b are thrown away!", b2X + b2W / 2, bY + 86);
    }

    // --- 3. Right box: Takeaway ---
    const b3X = b2X + b2W + 14;
    const b3W = zX + zW - b3X - 14;
    roundRect(ctx, b3X, bY, b3W, bH, 5);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = P.ruleStrong;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 10px sans-serif";
    ctx.fillStyle = zoomAccent;
    ctx.fillText(
      isReg ? "Why v3 beats v2:" : isSmem ? "Why v2 is STILL limited:" : "Why v1 is slow:",
      b3X + 12,
      bY + 19
    );

    ctx.font = "10.5px sans-serif";
    const takeawayLines = isReg
      ? [
          "Each float from SMEM is reused 2×",
          "right inside ~1-cycle registers.",
          "• Cuts SMEM traffic in HALF (65k → 32k)",
          "• At real 8×8: 16 reads → 64 FMAs!",
        ]
      : isSmem
      ? [
          "SMEM fixed HBM (32× fewer trips),",
          "but each thread still owns only 1 cell.",
          "• Still 2 SMEM reads per 1 FMA",
          "• Switch to v3 to reuse in Registers!",
        ]
      : [
          "No Shared Memory at all.",
          "Neighbors fetch the exact same A & B",
          "elements over and over from HBM/L2.",
          "• Switch to v2 to share via SMEM!",
        ];
    takeawayLines.forEach((line, i) => {
      ctx.fillStyle = i >= 2 ? P.muted : P.ink;
      ctx.fillText(line, b3X + 12, bY + 38 + i * 16);
    });
  }

  // =========================================================================
  // TAB 2: ZOOM INSIDE ONE SM (4 SMSPs + WARPS + SMEM)
  // =========================================================================
  const smCanvas = document.getElementById("sm-canvas");
  const sctx = smCanvas.getContext("2d");

  const smState = {
    kInner: 0,
    playing: false,
    accumT: 0,
    selTr: 1,
    selTc: 2,
  };

  const threadTileRects = [];

  function updateThreadInspector() {
    const tr = smState.selTr;
    const tc = smState.selTc;
    const warpId = Math.floor(tr / 2) * 2 + Math.floor(tc / 2);
    const ki = smState.kInner;

    document.getElementById("sm-narration-what").innerHTML = useAnalogy
      ? `Chef <code>T(${tr},${tc})</code> belongs to <strong style="color:${WARP_STROKE[warpId]}">Squad ${warpId} (Warp ${warpId})</strong> at <strong>Station ${warpId} (SMSP ${warpId})</strong>. At step <code>k=${ki}</code>, this chef grabs 2 floats from <code>As</code> and 2 floats from <code>Bs</code> off the shared prep counter onto their own cutting board.`
      : `Thread <code>T(${tr},${tc})</code> belongs to <strong style="color:${WARP_STROKE[warpId]}">Warp ${warpId}</strong> on <strong>SMSP ${warpId}</strong>. At <code>k_inner = ${ki}</code>, it loads <code>As[${ki}][${tr * 2}..${tr * 2 + 1}]</code> and <code>Bs[${ki}][${tc * 2}..${tc * 2 + 1}]</code> from SMEM into its private registers.`;

    document.getElementById("sm-narration-why").innerHTML = useAnalogy
      ? `Notice why all 4 stations sit inside the <strong>same kitchen (SM)</strong>: they all reach into the same Prep Counter (SMEM), while keeping their Cutting Boards (Registers) completely private.`
      : `All 4 SMSPs share the same SMEM pool (32 parallel 4-byte banks), while each SMSP owns a private 64 KB Register File (16,384 32-bit registers) and its own Warp Scheduler.`;
  }

  document.querySelectorAll("#kinner-selector .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#kinner-selector .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      smState.kInner = parseInt(btn.dataset.ki, 10);
      updateThreadInspector();
    });
  });

  document.getElementById("btn-sm-play").addEventListener("click", () => {
    smState.playing = !smState.playing;
    document.getElementById("btn-sm-play").textContent = smState.playing ? "Pause k loop" : "Animate k loop";
  });

  smCanvas.addEventListener("click", (e) => {
    const rect = smCanvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * smCanvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * smCanvas.height;
    for (const r of threadTileRects) {
      if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) {
        smState.selTr = r.tr;
        smState.selTc = r.tc;
        updateThreadInspector();
        break;
      }
    }
  });

  function drawSmCanvas(nowMs) {
    const ctx = sctx;
    const W = smCanvas.width;
    const H = smCanvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = P.paper;
    ctx.fillRect(0, 0, W, H);

    const tr = smState.selTr;
    const tc = smState.selTc;
    const selWarp = Math.floor(tr / 2) * 2 + Math.floor(tc / 2);
    const ki = smState.kInner;

    // ===== TOP-LEFT: THREAD BLOCK PARTITION =====
    roundRect(ctx, 18, 16, 412, 282, 8);
    ctx.fillStyle = P.tint;
    ctx.fill();
    ctx.strokeStyle = P.ruleStrong;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = P.sm;
    ctx.fillText(
      useAnalogy ? "1. Order Tray Partition (click a chef's 2×2 patch)" : "1. Thread Block Output Tile (click a Thread Tile)",
      32,
      37
    );
    ctx.font = "11px sans-serif";
    ctx.fillStyle = P.muted;
    ctx.fillText("4 Warp regions (colors) → each square = 1 thread's 2×2 register tile", 32, 54);

    const bx0 = 92;
    const by0 = 74;
    const tSize = 50;
    threadTileRects.length = 0;

    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const warpId = Math.floor(r / 2) * 2 + Math.floor(c / 2);
        const gx = c >= 2 ? 10 : 0;
        const gy = r >= 2 ? 10 : 0;
        const x = bx0 + c * tSize + gx;
        const y = by0 + r * tSize + gy;
        const isSel = r === tr && c === tc;
        threadTileRects.push({ x, y, w: tSize - 4, h: tSize - 4, tr: r, tc: c });

        ctx.fillStyle = isSel ? "rgba(44, 122, 75, 0.25)" : WARP_FILL[warpId];
        ctx.fillRect(x, y, tSize - 4, tSize - 4);
        ctx.strokeStyle = isSel ? P.reg : WARP_STROKE[warpId];
        ctx.lineWidth = isSel ? 2.4 : 1.1;
        ctx.strokeRect(x, y, tSize - 4, tSize - 4);

        // 2x2 outputs inside each thread tile
        for (let mr = 0; mr < 2; mr++) {
          for (let mc = 0; mc < 2; mc++) {
            ctx.fillStyle = isSel ? "rgba(44, 122, 75, 0.55)" : "rgba(30, 28, 26, 0.08)";
            ctx.fillRect(x + 6 + mc * 17, y + 6 + mr * 17, 14, 14);
          }
        }
        ctx.textAlign = "center";
        ctx.font = "bold 9px monospace";
        ctx.fillStyle = P.ink;
        ctx.fillText(`T(${r},${c})`, x + (tSize - 4) / 2, y + tSize - 8);
      }
    }

    ctx.font = "bold 10px monospace";
    ctx.textAlign = "left";
    ctx.fillStyle = WARP_STROKE[0];
    ctx.fillText(useAnalogy ? "Squad 0" : "Warp 0", 30, 108);
    ctx.fillStyle = WARP_STROKE[2];
    ctx.fillText(useAnalogy ? "Squad 2" : "Warp 2", 30, 218);
    ctx.fillStyle = WARP_STROKE[1];
    ctx.fillText(useAnalogy ? "Squad 1" : "Warp 1", 314, 108);
    ctx.fillStyle = WARP_STROKE[3];
    ctx.fillText(useAnalogy ? "Squad 3" : "Warp 3", 314, 218);

    // ===== TOP-RIGHT: SMEM POOL =====
    const smemX = 448;
    const smemY = 16;
    const smemW = W - smemX - 18;
    const smemH = 282;
    roundRect(ctx, smemX, smemY, smemW, smemH, 8);
    ctx.fillStyle = "#fdfaf2";
    ctx.fill();
    ctx.strokeStyle = P.smem;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = P.smem;
    ctx.fillText(
      useAnalogy ? "2. Shared Prep Counter (SMEM) — reached by all 4 stations" : "2. Shared Memory (SMEM) — shared across all 4 SMSPs",
      smemX + 16,
      smemY + 22
    );
    ctx.font = "11px sans-serif";
    ctx.fillStyle = P.muted;
    ctx.fillText(`Row k=${ki} active; green = exact 2+2 floats read by T(${tr},${tc})`, smemX + 16, smemY + 39);

    const sc = 24;
    const asX = smemX + 26;
    const asY = smemY + 72;
    ctx.font = "bold 11px monospace";
    ctx.fillStyle = P.smem;
    ctx.fillText("As[BK][BM] (transposed)", asX, asY - 9);

    const asSrcX = asX + tr * 2 * sc + sc;
    const asSrcY = asY + ki * sc + sc / 2;
    for (let k = 0; k < 4; k++) {
      for (let m = 0; m < 8; m++) {
        const x = asX + m * sc;
        const y = asY + k * sc;
        const isK = k === ki;
        const hit = isK && (m === tr * 2 || m === tr * 2 + 1);
        ctx.fillStyle = hit
          ? "rgba(44, 122, 75, 0.42)"
          : isK
          ? "rgba(183, 121, 31, 0.24)"
          : "#ffffff";
        ctx.fillRect(x, y, sc - 2, sc - 2);
        ctx.strokeStyle = hit ? P.reg : isK ? P.smem : P.rule;
        ctx.lineWidth = hit ? 2 : 1;
        ctx.strokeRect(x, y, sc - 2, sc - 2);
      }
      ctx.font = "9px monospace";
      ctx.fillStyle = k === ki ? P.smem : P.faint;
      ctx.textAlign = "right";
      ctx.fillText(`k${k}`, asX - 5, asY + k * sc + 15);
    }

    const bsX = smemX + 258;
    const bsY = smemY + 72;
    ctx.textAlign = "left";
    ctx.font = "bold 11px monospace";
    ctx.fillStyle = P.teal;
    ctx.fillText("Bs[BK][BN] (row-major)", bsX, bsY - 9);

    const bsSrcX = bsX + tc * 2 * sc + sc;
    const bsSrcY = bsY + ki * sc + sc / 2;
    for (let k = 0; k < 4; k++) {
      for (let n = 0; n < 8; n++) {
        const x = bsX + n * sc;
        const y = bsY + k * sc;
        const isK = k === ki;
        const hit = isK && (n === tc * 2 || n === tc * 2 + 1);
        ctx.fillStyle = hit
          ? "rgba(44, 122, 75, 0.42)"
          : isK
          ? "rgba(29, 122, 130, 0.24)"
          : "#ffffff";
        ctx.fillRect(x, y, sc - 2, sc - 2);
        ctx.strokeStyle = hit ? P.reg : isK ? P.teal : P.rule;
        ctx.lineWidth = hit ? 2 : 1;
        ctx.strokeRect(x, y, sc - 2, sc - 2);
      }
    }

    // 32 SMEM banks (showing real consecutive bank mapping for the 8 floats in row ki)
    const bankY = smemY + 202;
    ctx.textAlign = "left";
    ctx.font = "bold 10px monospace";
    ctx.fillStyle = P.muted;
    ctx.fillText("32 SMEM banks: Bank = (float_index) % 32", smemX + 20, bankY - 6);
    const bw = (smemW - 40) / 32;
    const baseBank = (ki * 8) % 32;
    for (let b = 0; b < 32; b++) {
      const inSlice = b >= baseBank && b < baseBank + 8;
      const inThr = b === baseBank + tr * 2 || b === baseBank + tr * 2 + 1;
      ctx.fillStyle = inThr ? "rgba(44, 122, 75, 0.45)" : inSlice ? "rgba(183, 121, 31, 0.28)" : "#ffffff";
      ctx.fillRect(smemX + 20 + b * bw, bankY, bw - 1.5, 22);
      ctx.strokeStyle = inThr ? P.reg : P.rule;
      ctx.lineWidth = 0.8;
      ctx.strokeRect(smemX + 20 + b * bw, bankY, bw - 1.5, 22);
    }
    ctx.font = "10px sans-serif";
    ctx.fillStyle = P.muted;
    ctx.fillText("Contiguous floats land on distinct banks → served in 1 cycle (no bank conflict).", smemX + 20, bankY + 40);

    // ===== BOTTOM: 4 SMSPs =====
    const botY = 316;
    const botH = 268;
    roundRect(ctx, 18, botY, W - 36, botH, 8);
    ctx.fillStyle = P.tint;
    ctx.fill();
    ctx.strokeStyle = P.warp;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = P.warp;
    ctx.fillText(
      useAnalogy
        ? "3. Four Cooking Stations (4 SMSPs) inside this SM — private cutting boards & stoves"
        : "3. Four SM Sub-Partitions (4 SMSPs) inside this SM — independent Schedulers, Registers & Cores",
      32,
      botY + 22
    );

    const gap = 12;
    const cardW = (W - 36 - 28 - gap * 3) / 4;
    const cardY = botY + 36;
    const cardH = 216;
    let selSmspX = 0;

    for (let s = 0; s < 4; s++) {
      const x = 32 + s * (cardW + gap);
      const isSel = s === selWarp;
      if (isSel) selSmspX = x + cardW / 2;

      roundRect(ctx, x, cardY, cardW, cardH, 6);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = isSel ? P.reg : WARP_STROKE[s];
      ctx.lineWidth = isSel ? 2.4 : 1.1;
      ctx.stroke();

      ctx.textAlign = "center";
      ctx.font = "bold 11px monospace";
      ctx.fillStyle = WARP_STROKE[s];
      ctx.fillText(
        useAnalogy ? `Station ${s} (SMSP ${s})` : `SMSP ${s} (Warp ${s})`,
        x + cardW / 2,
        cardY + 19
      );

      // Scheduler
      roundRect(ctx, x + 10, cardY + 28, cardW - 20, 28, 4);
      ctx.fillStyle = P.tint;
      ctx.fill();
      ctx.strokeStyle = P.rule;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.font = "10px monospace";
      ctx.fillStyle = P.ink;
      ctx.fillText(useAnalogy ? "Station Mgr (Warp Sched)" : "Warp Scheduler", x + cardW / 2, cardY + 46);

      // Register File
      roundRect(ctx, x + 10, cardY + 64, cardW - 20, 86, 5);
      ctx.fillStyle = isSel ? "#f0f8f3" : P.tint;
      ctx.fill();
      ctx.strokeStyle = isSel ? P.reg : P.rule;
      ctx.stroke();

      ctx.font = "bold 10px sans-serif";
      ctx.fillStyle = P.reg;
      ctx.fillText(
        useAnalogy ? "Cutting Board (64 KB Regs)" : "Private Register File (64 KB)",
        x + cardW / 2,
        cardY + 80
      );

      if (isSel) {
        ctx.font = "10px monospace";
        ctx.fillStyle = P.smem;
        ctx.fillText(`a_frag = As[${ki}][${tr * 2}..${tr * 2 + 1}]`, x + cardW / 2, cardY + 101);
        ctx.fillStyle = P.teal;
        ctx.fillText(`b_frag = Bs[${ki}][${tc * 2}..${tc * 2 + 1}]`, x + cardW / 2, cardY + 118);
        ctx.fillStyle = P.ink;
        ctx.font = "bold 10px monospace";
        ctx.fillText(`accum[2×2] += a ⊗ b`, x + cardW / 2, cardY + 137);
      } else {
        ctx.font = "10px sans-serif";
        ctx.fillStyle = P.faint;
        ctx.fillText("Private to this SMSP", x + cardW / 2, cardY + 112);
        ctx.fillText("(other SMSPs can't read)", x + cardW / 2, cardY + 128);
      }

      // FP32 Cores
      roundRect(ctx, x + 10, cardY + 158, cardW - 20, 46, 5);
      ctx.fillStyle = isSel ? WARP_FILL[s] : P.tint;
      ctx.fill();
      ctx.strokeStyle = WARP_STROKE[s];
      ctx.stroke();
      ctx.font = "bold 10px sans-serif";
      ctx.fillStyle = P.ink;
      ctx.fillText(useAnalogy ? "Stove (FP32 CUDA Cores)" : "FP32 CUDA Cores", x + cardW / 2, cardY + 178);
      ctx.font = "9px monospace";
      ctx.fillStyle = isSel ? P.reg : P.muted;
      ctx.fillText(isSel ? "4 FMAs from 2+2 regs" : `Running Warp ${s}`, x + cardW / 2, cardY + 194);
    }

    const animT = (nowMs % 1400) / 1400;
    drawArrow(ctx, asSrcX, asSrcY + 10, selSmspX - 18, cardY + 64, P.smem, 1.9);
    drawDotPacket(ctx, asSrcX, asSrcY + 10, selSmspX - 18, cardY + 64, animT, P.smem, "a_frag");

    drawArrow(ctx, bsSrcX, bsSrcY + 10, selSmspX + 18, cardY + 64, P.teal, 1.9);
    drawDotPacket(ctx, bsSrcX, bsSrcY + 10, selSmspX + 18, cardY + 64, (animT + 0.32) % 1, P.teal, "b_frag");
  }

  // =========================================================================
  // TAB 3: LATENCY HIDING & OCCUPANCY
  // =========================================================================
  const latCanvas = document.getElementById("latency-canvas");
  const lctx = latCanvas.getContext("2d");

  const TOTAL_CYCLES = 48;
  const MEM_WAIT = 7;

  const latState = {
    numWarps: 4,
    cycle: 0,
    playing: true,
    accumMs: 0,
    schedule: [],
  };

  function buildLatencySchedule(numWarps) {
    const warps = Array.from({ length: numWarps }, () => ({ pc: 0, waitUntil: 0 }));
    const sched = [];
    let rr = 0;

    for (let cyc = 0; cyc < TOTAL_CYCLES; cyc++) {
      let chosen = -1;
      let chosenOp = "STALL";
      for (let off = 0; off < numWarps; off++) {
        const w = (rr + off) % numWarps;
        if (warps[w].waitUntil <= cyc) {
          chosen = w;
          chosenOp = warps[w].pc === 0 ? "LD" : "FMA";
          if (warps[w].pc === 0) {
            warps[w].waitUntil = cyc + 1 + MEM_WAIT;
            warps[w].pc = 1;
          } else {
            warps[w].pc = (warps[w].pc + 1) % 4;
          }
          rr = (w + 1) % numWarps;
          break;
        }
      }
      const states = warps.map((w, idx) => {
        if (idx === chosen) return chosenOp;
        return w.waitUntil > cyc ? "WAIT" : "READY";
      });
      sched.push({ chosen, chosenOp, states });
    }
    return sched;
  }

  function updateLatencyCopy() {
    document.getElementById("lat-narration-what").innerHTML = useAnalogy
      ? `Watch one Station Manager (SMSP Warp Scheduler) issue work each cycle. When Squad 0 goes to wait on the freezer, another ready squad steps up to the stove in <strong>0 cycles</strong>.`
      : `Watch one SMSP's Warp Scheduler issue 1 instruction per cycle. When Warp 0 stalls on a memory load, the hardware switches to another eligible warp with <strong>0-cycle overhead</strong>.`;
    document.getElementById("lat-narration-why").innerHTML =
      `Try clicking <strong>1 warp / SMSP</strong> above: the pipe turns mostly red (idle stove). With <strong>4 warps</strong>, memory wait gets hidden behind other warps' math.`;
  }

  function resetLatency(numWarps) {
    latState.numWarps = numWarps;
    latState.schedule = buildLatencySchedule(numWarps);
    latState.cycle = 0;
  }

  document.querySelectorAll("#warps-selector .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#warps-selector .pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      resetLatency(parseInt(btn.dataset.warps, 10));
    });
  });

  document.getElementById("btn-lat-play").addEventListener("click", () => {
    latState.playing = !latState.playing;
    document.getElementById("btn-lat-play").textContent = latState.playing ? "Pause" : "Play";
  });

  document.getElementById("btn-lat-reset").addEventListener("click", () => {
    latState.cycle = 0;
  });

  function drawLatencyCanvas() {
    const ctx = lctx;
    const W = latCanvas.width;
    const H = latCanvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = P.paper;
    ctx.fillRect(0, 0, W, H);

    const cur = Math.min(latState.cycle, TOTAL_CYCLES - 1);
    const leftX = 112;
    const colW = (W - leftX - 28) / TOTAL_CYCLES;

    ctx.textAlign = "left";
    ctx.font = "bold 12px sans-serif";
    ctx.fillStyle = P.ink;
    ctx.fillText("Cycle timeline →", leftX, 26);

    const legItems = [
      { color: P.smem, label: "Issue Load (LD)" },
      { color: P.reg, label: "Issue Math (FMA)" },
      { color: "#d6d0c4", label: "Waiting on Memory" },
      { color: P.hbm, label: "Stall Bubble (Idle!)" },
    ];
    let lx = leftX;
    for (const item of legItems) {
      ctx.fillStyle = item.color;
      ctx.fillRect(lx, 36, 12, 12);
      ctx.font = "11px sans-serif";
      ctx.fillStyle = P.muted;
      ctx.fillText(item.label, lx + 17, 46);
      lx += ctx.measureText(item.label).width + 38;
    }

    const trackTop = 72;
    const rowH = 54;
    for (let w = 0; w < 4; w++) {
      const y = trackTop + w * rowH;
      const enabled = w < latState.numWarps;

      ctx.textAlign = "right";
      ctx.font = "bold 12px monospace";
      ctx.fillStyle = enabled ? WARP_STROKE[w] : P.faint;
      ctx.fillText(useAnalogy ? `Squad ${w}` : `Warp ${w}`, leftX - 14, y + 24);

      roundRect(ctx, leftX, y, W - leftX - 28, 36, 5);
      ctx.fillStyle = enabled ? P.tint : "#f5f4f1";
      ctx.fill();
      ctx.strokeStyle = P.rule;
      ctx.stroke();

      if (!enabled) {
        ctx.textAlign = "center";
        ctx.font = "italic 11px sans-serif";
        ctx.fillStyle = P.faint;
        ctx.fillText("Not resident on SMSP (lower occupancy)", leftX + (W - leftX - 28) / 2, y + 22);
        continue;
      }

      for (let c = 0; c <= cur; c++) {
        const st = latState.schedule[c].states[w];
        const cx = leftX + c * colW + 1;
        let fill = "transparent";
        if (st === "LD") fill = P.smem;
        else if (st === "FMA") fill = P.reg;
        else if (st === "WAIT") fill = "#d6d0c4";
        else if (st === "READY") fill = "rgba(43, 91, 132, 0.14)";
        ctx.fillStyle = fill;
        ctx.fillRect(cx, y + 5, colW - 2, 26);
      }
    }

    const pipeY = trackTop + 4 * rowH + 22;
    ctx.textAlign = "right";
    ctx.font = "bold 12px monospace";
    ctx.fillStyle = P.sm;
    ctx.fillText(useAnalogy ? "Stove Pipe" : "SMSP Pipe", leftX - 14, pipeY + 24);
    ctx.font = "10px sans-serif";
    ctx.fillStyle = P.muted;
    ctx.fillText("(actual work)", leftX - 14, pipeY + 38);

    roundRect(ctx, leftX, pipeY, W - leftX - 28, 44, 5);
    ctx.fillStyle = P.tint;
    ctx.fill();
    ctx.strokeStyle = P.sm;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    let busy = 0;
    let stalls = 0;
    for (let c = 0; c <= cur; c++) {
      const slot = latState.schedule[c];
      const cx = leftX + c * colW + 1;
      if (slot.chosen === -1) {
        stalls++;
        ctx.fillStyle = P.hbm;
        ctx.fillRect(cx, pipeY + 5, colW - 2, 34);
      } else {
        busy++;
        ctx.fillStyle = slot.chosenOp === "LD" ? P.smem : WARP_STROKE[slot.chosen];
        ctx.fillRect(cx, pipeY + 5, colW - 2, 34);
        if (colW > 13) {
          ctx.textAlign = "center";
          ctx.font = "bold 9px monospace";
          ctx.fillStyle = "#ffffff";
          ctx.fillText(`W${slot.chosen}`, cx + (colW - 2) / 2, pipeY + 25);
        }
      }
    }

    const px = leftX + cur * colW + colW / 2;
    ctx.strokeStyle = P.ink;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, trackTop - 8);
    ctx.lineTo(px, pipeY + 50);
    ctx.stroke();

    const total = busy + stalls;
    const busyPct = total > 0 ? Math.round((busy / total) * 100) : 0;
    const curSlot = latState.schedule[cur];
    document.getElementById("lat-cycle").textContent = `${cur + 1} / ${TOTAL_CYCLES}`;
    document.getElementById("lat-busy").textContent = `${busyPct}%`;
    document.getElementById("lat-stall").textContent = `${100 - busyPct}%`;
    document.getElementById("lat-active").textContent =
      curSlot.chosen === -1 ? "STALLED" : `Warp ${curSlot.chosen} (${curSlot.chosenOp})`;
  }

  // =========================================================================
  // ANIMATION LOOP
  // =========================================================================
  let lastTime = performance.now();

  function tick(now) {
    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;

    if (activeTab === "flow") {
      if (flowState.playing) {
        flowState.progress += dt * 0.55 * flowState.speed;
        if (flowState.progress >= 1) {
          if (flowState.stepIdx < flowState.steps.length - 1) {
            flowState.stepIdx++;
            flowState.progress = 0;
            updateFlowUI();
          } else {
            flowState.progress = 1;
            flowState.playing = false;
            document.getElementById("btn-play").textContent = "Replay";
          }
        }
      }
      drawFlowCanvas();
    } else if (activeTab === "sm") {
      if (smState.playing) {
        smState.accumT += dt;
        if (smState.accumT > 1.1) {
          smState.accumT = 0;
          smState.kInner = (smState.kInner + 1) % 4;
          document.querySelectorAll("#kinner-selector .pill").forEach((b) => {
            b.classList.toggle("active", parseInt(b.dataset.ki, 10) === smState.kInner);
          });
          updateThreadInspector();
        }
      }
      drawSmCanvas(now);
    } else if (activeTab === "latency") {
      if (latState.playing) {
        latState.accumMs += dt * 1000;
        if (latState.accumMs > 180) {
          latState.accumMs = 0;
          latState.cycle = (latState.cycle + 1) % TOTAL_CYCLES;
        }
      }
      drawLatencyCanvas();
    }

    requestAnimationFrame(tick);
  }

  // Boot
  initFlowMode("register");
  resetLatency(4);
  updateAnalogyChrome();
  requestAnimationFrame(tick);
})();
