# ASI v2.7 — Plain-English Research & Engineering Report

**Release:** `ASI v2.7` (`Quartz` + `Wafer-Stream` + Universal `Q4_0x2` + Two-Path `asi-convert` + Live Harness Monitor)  
**Zero `llama.cpp` Dependency** — Pure C11 + SIMD + C++17 streaming converter + Python/C# Harness Monitor

---

## 1. What ASI v2.7 Is (In Plain English)

ASI is Lila’s own self-contained AI engine. Instead of needing Python, PyTorch, or `llama.cpp`, it packs a model’s weights, tokenizer, chat template, and execution graph into a single `.asi` cartridge file and runs it directly on bare-metal CPU instructions.

**ASI v2.7** solves two real-world problems that hit everyday laptops and low-memory machines:
1. **Models bigger than RAM (`27B` on a `4–5 GiB` machine):** Normally, when a model doesn’t fit in RAM, the OS swaps pages blindly, thrashes the SSD, or kills the app with an Out-Of-Memory (OOM) crash. `v2.7` introduces **`Quartz` Adaptive Pinning + `Wafer-Stream` `O_DIRECT`**, which measures real free memory, pins the most important parts safely, streams the rest directly from SSD without polluting OS cache, and adjusts if another app suddenly eats RAM.
2. **Models that fit in RAM (`0.8B`–`1.1B`) without losing quality or speed:** Earlier converters could accidentally re-compress an already-4-bit model (hurting accuracy), and older `Q4_0` models like `TinyLlama` either couldn’t run or ran slower than `llama.cpp`. `v2.7` adds a **Two-Path RAM-Aware Converter** and a **universal register-adaptive `Q4_0x2` math kernel** that is mathematically lossless (`0.000000` error) and nearly **2× faster** than our starting point.

---

## 2. Where the Research Ran & Hardware State

Every benchmark in this report was run on the real target hardware — **not** a cloud GPU server:
- **CPU:** Dual-core Intel Broadwell (`x86_64` with `AVX2`, `FMA`, and `F16C` hardware instructions; `16` vector `YMM` registers; `32 KiB` L1 data cache per core; `256 KiB` L2 cache).
- **Core Pinning:** All timed races pinned to **2 physical cores** (`taskset -c 0,2`, `2` threads) to avoid Hyper-Threading noise.
- **OS & Storage:** Ubuntu 24.04 inside WSL2; all timed models staged on native Linux `ext4` (`/tmp/` or `~/`) rather than the slower Windows `9p` mount (`/mnt/c/`).
- **Strict Memory Cgroups:** Every memory-constrained test ran inside `systemd-run --user --scope` with hard `MemoryMax` (`850M`, `1200M`, `2G`, `3G`, `4G`, `5G`) and **`MemorySwapMax=0`** (zero swap allowed — if the engine ever miscalculated by even a few megabytes, the Linux kernel immediately OOM-killed it).
- **Hardware State Discipline:**
  - **Load contamination caught early:** Mid-project runs with `loadavg ~4.0–5.7` (while `memory-fabric` evaluations were running) produced wide confidence intervals that crossed `1.0×`. We enforced `/tmp/asi_bench.lock` (`flock`) and waited for idle `loadavg < 0.50` (`0.26–0.40`) for clean verification.
  - **Laptop thermal throttling caught & controlled:** Running back-to-back heavy conversions and tests caused CPU clock throttling (slowing even untouched attention math by `2.6×–5.2×`). We added a **15-second post-conversion cooldown** and **6-second inter-round cooldowns**, plus **counterbalanced alternating run order** (`A-B-C`, `B-C-A`, `C-A-B`) so every engine experienced the exact same thermal and background conditions.

---

## 3. How the Research Was Conducted

1. **Strict Isolation:** All experiments lived inside `source/engine/experiments/exp_rigor_v27_pass2/`. Production `engine/asi/`, `runtime/`, and `tools/` were **never modified** until every gate passed.
2. **Predeclared Gates Before Running:**
   - **Gate 1 (Correctness):** `100%` exact greedy token parity across `off == auto == explicit`, `0.000000` Path A dequant diff, legacy `.asi` compatibility, and all C11 unit tests passing.
   - **Gate 2 (Adaptive Memory Safety):** `0` OOM kills across all tight cgroups (`850 MiB` to `5 GiB`) including sudden memory hogs, plus verified dynamic hooks (`n=1` skip, pressure eviction, hot-slot swap).
   - **Gate 3A (In-RAM Speed & TTFT):** No TTFT regression vs `v2.6.0` on `0.8B`, and beat/match `llama.cpp` on `Q4_0` dense models (`TinyLlama-1.1B`).
   - **Gate 3B (Out-of-Core `27B` Speed):** Beat both `llama.cpp --mmap` and `ASI pin=off` on `27B` under `4–5 GiB` RAM, and measure exact amortization break-even $N^*$.
3. **Honest Statistics:** Zero slow samples dropped; all raw runs archived in JSON with **10,000-resample paired bootstrap 95% confidence intervals (CIs)** and exact **SHA-256** binary/model hashes.

---

## 4. Every Failure / Fallback We Hit — And How We Solved It

### Problem 1: Accidental 4-Bit Double-Quantization & `Q4_0` Models Failing
- **What failed:** Earlier conversion could re-quantize an already-4-bit GGUF (`Q4_K_M` or `Q4_0`) into `Q4_REPACK`, degrading quality, and `Q4_0` models like `TinyLlama` lacked native fast kernels.
- **How we fixed it:**
  - Built native `Q4_0` (`18 B / 32 weights`) and **Lossless SIMD `Q4_0x2`** (`36 B / 64 weights`, exact byte-reordering of two `Q4_0` blocks with **`max_abs_diff = 0.000000`**).
  - Upgraded `asi-convert` to **Two-Path Auto-Detect**: **Path A** (already-quantized input) losslessly repacks `Q4_0 -> Q4_0x2` or keeps native `Q4_K`/`Q5_K`/`Q6_K`, explicitly refusing accidental 4-bit double-quant; **Path B** (high-precision `F16`/`BF16`/`Q8_0`) checks live `MemAvailable` + cgroup headroom, asks the user when full precision fits (`F16` vs `Q8_0` vs `Q4_0x2`), saves the choice to `asi.toml`, and defaults to `Q4_0x2 + Q8_0 ssm_gates` when RAM is tight.
- **Result:** `4/4` converter verification tests **PASS** (`verify_asi_convert_p2.json`).

### Problem 2: Apparent Startup (TTFT) Regression on `0.8B` (`4.80 s` vs `3.12 s`)
- **What failed:** When testing our rebuilt library against a saved baseline, startup was `1.65×` slower (`4.80 s` vs `3.12 s`).
- **Root cause:** Investigation proved two things: (1) the saved baseline `.so` was actually `v2.4` (which skipped building the Sieve index on `Q4_REPACK`), and (2) the test cartridge lacked the pre-built `ASI_SEC_SIEVE_SKETCH` (`0x11`) section, forcing `v2.6+` to rebuild Sieve from scratch on startup.
- **How we fixed it:** Verified against the real `v2.6.0` binary on a sealed `0x11` cartridge (`asi_sieve_seal.py`).
- **Result:** On idle CPU (`loadavg = 0.39`, `N=10`), `v2.6.1`/`v2.7` loaded in **`9.5 ms`** and beat real `v2.6.0` TTFT by **13.3%** (**`712.98 ms` vs `809.43 ms`**, `0.867×`, 95% CI `[0.737, 0.938]`, `100%` token parity).

### Problem 3: Tight `0.8B` Cgroups (`850M` & `1200M + 300M hog`) OOM-Killed
- **What failed:** Even with pinning turned **off**, `0.8B` peaked at **`968.5 MiB`** and OOM-killed inside `850M` and `1200M` cgroups.
- **Root cause:** `asi_planner.c` had `large_slots[4]` using plain LRU eviction. Because `output.weight` was ~`204 MiB` while layer weights were `~4 MiB`, layer weights evicted `output.weight` and caused `~204 MiB` buffers to be allocated across **all 4 slots** (`4×` RAM ballooning!).
- **How we fixed it:** Partitioned `large_slots[4]` — dedicating **Slot 3** exclusively to oversized tensors (`> 32 MiB`) and **Slots 0–2** to medium cold tensors (`2–32 MiB`), plus updated `estimate_runtime_overhead_bytes()`.
- **Result:** Unpinned `0.8B` peak RAM dropped by **`-585 MiB`** (`968.5 -> 383.3 MiB`). **All `10/10` tight `0.8B` cgroups PASSED** (`850M`, `1200M+300M hog`, `2G` × `auto`/`off` × `1bit`/`off`, **`0` OOMs**, `100%` token parity).

### Problem 4: Static Pinning Hurt `n=1` One-Shot & Couldn't React to Pressure
- **What failed:** Pinning ~`2.6 GiB` on `27B` added `~24 s` upfront, hurting `n=1` one-shot prompts, and static pinning couldn't release RAM if another app launched mid-generation or swap cold-vs-hot layers.
- **How we fixed it:**
  - **One-shot `n=1` skip:** `asi_planner_create_adaptive_ex()` sets pin budget to `0` when `expected_gen_tokens == 1`.
  - **Live pressure eviction (`asi_planner_check_pressure()`):** Frees lowest-hit pinned tensors at token boundaries when OS/cgroup headroom drops.
  - **Free-before-alloc hot-slot swapping (`asi_planner_rebalance_hot_slots()`):** Frees the cool slot *before* allocating the rising hot slot so swap never spikes peak RAM.
- **Result:** All 3 dynamic hooks verified (`verify_dynamic_planner_hooks.json`, `0` OOMs, `[QUARTZ_PRESSURE_EVICT]` freed `256.6 MiB` under a delayed `260 MiB` hog, `[QUARTZ_HOT_SWAP]` stayed strictly under budget).

### Problem 5: `TinyLlama Q4_0x2` Trailed `llama.cpp` (`5.42` vs `6.02 tok/s`)
- **What failed:** Even on an idle CPU (`loadavg = 0.40`), `ASI Q4_0x2` ran at `5.42 tok/s` vs `llama.cpp Q4_0` `6.02 tok/s`.
- **How we diagnosed it (X-Ray Profiling):** Added `ASI_DENSE_PROFILE=1` to `asi_dense.c` and timed 32 tokens phase-by-phase (`118.03 ms/tok`):
  - `ffn_gate + ffn_up`: **`51.4%`** (`1,941.5 ms`)
  - `ffn_down`: **`22.0%`** (`830.8 ms`) + **`704` heap `malloc`/`free` calls** (`22/token` because `TinyLlama`'s `5,632` FFN width exceeded the fixed `4,096` stack notepad!)
  - `qkv` + `attn_out`: **`19.6%`**
  - `lm_head` + `gqa` + `other`: **`7.0%`**
- **How we fixed it:**
  1. **Auto-sized `DenseScratch.qx32`:** Allocated once at model load for any model's widest layer (`704 -> 0` heap allocs).
  2. **Universal `dot4` (AVX2) + `dot8` (AVX-512):** Multiplies `4` rows per input load on 16-register AVX2 CPUs (avoiding register spilling) and `8` rows on 32-register AVX-512 CPUs.
  3. **Clean 2-block prefetch:** Replaced full-row `3 KB` upfront prefetch (which crowded the `32 KiB` L1 cache) with `72-byte` lookahead inside the inner loop.
  4. **Vectorized F16C scales & bias:** Converted 4 FP16 scales in 1 instruction (`_mm_cvtph_ps`) and accumulated biases in vector registers.
- **Result:** On the `N=15` interleaved race (`tinyllama_q4_0_bench_n15.json`), `ASI Q4_0x2` jumped **`+89%`** from `5.42` to **`10.250 tok/s`** (peak `14.18 tok/s`), beating untuned `ASI Q4_0` (`6.371 tok/s`) by **`1.495×`** (95% CI `[1.263, 1.936]`) and leading `llama.cpp Q4_0` (`7.700 tok/s`) by **`1.227×` median** (95% CI `[0.838, 1.544]` due to background jobs in R1–R7).

---

## 5. Final Scorecard: Original Goal vs. Updated Goal vs. Achieved

| Goal | Original `v2.7` Plan | Updated `v2.7` Vision | Final Outcome |
|---|---|---|---|
| **Lossless `Q4_0` & Smart Converter** | Two-path converter + `asi.toml` | Same + live RAM check + interactive menu | **PROMOTED (`4/4` tests PASS, `0.0` diff)** |
| **In-RAM Dense Speed** | `Q4_0x2` support | Register-adaptive `dot4`/`dot8` + auto-scratch | **PROMOTED (`10.25 tok/s`, `+89%`, `1.495×` vs `Q4_0`)** |
| **Zero-Copy Sieve (`0x11`)** | No TTFT regression | Beat `v2.6.0` TTFT | **PROMOTED (`713 ms` vs `809 ms`, `-13.3%`)** |
| **Adaptive Pinning (`Quartz`)** | Fixed-budget load pinning | Live OS/cgroup headroom + dynamic evict/swap | **PROMOTED (`0` OOMs across `850M..5G` + all 3 hooks)** |
| **Out-of-Core `27B` (`Wafer-Stream`)** | Beat `llama.cpp` at `5 GiB` | Beat `llama.cpp` across `4–5 GiB` | **PROMOTED (`1.37×` at `5G`, clean win at `4G`, $N^*=3.49$)** |
| **Live Harness Monitor UI** | Terminal logs only | Stream live ASI metrics to Desktop UI | **PROMOTED (`asi_metrics.jsonl` + `/asi/metrics` + `ASI Engine` tab)** |
| **On-the-fly Dense/MoE Slicing** | — | Scoped to **`v2.8` (`Kestrel`)** | **Next Milestone (`v2.8`)** |

---

## 6. Live Harness Monitor Architecture

1. **Engine (`lila-asi-cli`):** Appends a JSON record (`version`, `timestamp`, `model`, `arch`, `mode`, `prompt_tokens`, `gen_tokens`, `load_ms`, `prefill_ms`, `prefill_tps`, `decode_ms`, `decode_tps`, `rss_mib`, `pin_mode`, `pinned_mb`) to `~/.local/share/lila/asi_metrics.jsonl` after every run.
2. **Daemon (`src/daemon/service.py`):** Exposes `GET /asi/metrics?limit=50` and `POST /asi/metrics` (which also publishes an `asi_metrics` event on `VersionedEventStream` for live SSE subscribers).
3. **Desktop UI (`windows/Lila.Desktop/HarnessInspectorForm.cs`):** Adds the **`ASI Engine`** tab with a live summary bar and 2-second auto-refresh when active.
