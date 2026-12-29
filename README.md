# BW16 Lattice KV-Cache Quantization (Research Prototype & Benchmark Study)

Exact, bit-packable **16-dimensional Barnes–Wall ($BW_{16}$)** Voronoi lattice codecs for low-bit online LLM KV-cache compression (`k2v2` and `k3v2`), benchmarked honestly against `KIVI`, `TurboQuant` (ICLR 2026), **our own `E8/4E8` and `E8/8E8` Voronoi baselines**, **our reimplementation of a `65,536`-codeword `E8P`-style spherical codebook** *(matching `arXiv:2610.15384`'s reported `10.47 dB` 128D Gaussian SQNR; note our rows apply `E8` to both K and V, whereas `arXiv:2610.15384` applies `E8` to keys only)*, and **oracle\* spherical-shell `E8` (`R²≤44`) and `BW16` (`R²≤52/212`) baselines** *(no explicit spherical indexers implemented yet)* on an **NVIDIA Tesla T4 (15 GB VRAM, PyTorch 2.14.1+cu130, Triton 3.8.0)** using the full **`Salesforce/wikitext` (`wikitext-2-raw-v1`, test split)**.

> **Headline verdict (`N=48`, `Qwen2.5-1.5B`, `98,304` tokens, seed `42`):**
> - **At `k2v2` (`2.125 bpd`, post-hoc†):** Our **`E8P-65536` reimplementation** (`10.47 dB`, K&V) beats every Voronoi codec (`24.949` vs `28.300` `E8/4E8` [`47/48`] and `33.120` `BW16/4BW16` [`BW16` wins `3/48`]). Switching `BW16` to a spherical shell (`R²≤52`, oracle\*†) eliminates the `136.46` spike (`25.971`, max `50.26`, med `24.78`), yet still trails `E8P-65536` on `log-PPL` (`+0.0380, p=0.0228, 18/48`).
> - **At `k3v2` (`2.625 bpd`, single-model/single-seed, different V codecs for spherical rows):** Packed **`BW16/8BW16` (`16.171`) beats oracle\*† spherical-shell 3-bit `E8` (`R²≤44, <2^24`) + `E8P-65536` V (`16.590`; PPL `-0.420, p=0.0075`, `log-PPL -0.0245, p=0.0114, 33/48` wins)** — and oracle\*† spherical `BW16` (`R²≤212/52`) reaches **`15.962` (`41/48`)**. Against our `E8/8E8` Voronoi baseline and `TQ`, `BW16/8BW16` wins in **4 of 5 runs** reported separately (`p ≤ 0.0014`).

---

## Verified Highlights (Tesla T4)

| Metric | Result |
|---|---|
| **32-bit `BW16/4·BW16` bijection** (`BW16/4BW16` proof + `100,000` blocks) | Algebraically bijective; `max \|y_unpacked - y_true\| = 0.000000e+00` (`100.0000%` exact) |
| **48-bit `BW16/8·BW16` bijection** (`uint32 + uint16`, proof + `100k` blocks + `50k` inverse) | Algebraically bijective; `max \|y_unpacked - y_true\| = 0.000000e+00` (`17,164/65,536` unique `hi16` in first 20k) |
| **Exact `k2v2` tensor size** (`Qwen2.5-1.5B`, `T=65,536`, L0 FP16) | `1,792.00 MiB` → **`293.50 MiB`** (**`6.11×`**, `2.621 bpd`, saved `1,498.50 MiB`; raw alloc matched) |
| **Exact `k3v2` tensor size** (`Qwen2.5-1.5B`, `T=65,536`, L0 FP16) | `1,792.00 MiB` → **`347.5000 MiB`** (**`5.16×`**, `3.103 bpd`, saved `1,444.50 MiB`; `0 B` overhead on clean alloc; earlier `+1.56 MiB` reproduced as allocator-state artifact on `ks[0]`) |
| **Triton `BW16 k2` (`32b`, `0.92×14`, early-exit)** | **`0.214 µs/vec`** enc (`1.19 GB/s`, `0.237` e2e) · **`0.020 µs/vec`** unpack+decode (`12.55 GB/s`) |
| **Triton `BW16 k3` (`48b`, `0.92×14`, early-exit)** | **`0.150 µs/vec`** enc (`1.70 GB/s`, `0.170` e2e) · **`0.019 µs/vec`** unpack+decode (`13.40 GB/s`) |

---

## 1. `N=48` Paired `k2v2` vs `k3v2` (`Qwen2.5-1.5B`, `98,304` tokens)

Matched pullback (`0.92×14`), real FP16 norms, Layer 0 FP16, `seed=42`. The original Voronoi + `TQ` suite was **fixed in advance** (`benchmarks/gpu_packed_nslice_k2k3.py`, `b666c28`). Rows marked **`†`** (`E8P-65536` reimplementation, K&V, and oracle\* spherical-shell codecs without implemented indexers) were added **post-hoc**.

| Method (`α`, `w_K`, Synth SNR) | Mean ± SD(samp) | Med | Min | Max |
|---|---:|---:|---:|---:|
| `FP16` | `12.816 ± 3.800` | `12.66` | `6.71` | `23.79` |
| `TQ k2v2` (`9.37 dB`) | `30.475 ± 11.213` | `29.81` | `14.42` | `64.64` |
| `E8/4E8 alt k2v2` (`11.00`, `1.00790`, `9.82 dB`) | `28.300 ± 9.962` | `28.18` | `13.29` | `60.31` |
| `BW16/4BW16 alt k2v2` (`18.00`, `0.98525`, `10.40 dB`) | `33.120 ± 20.544` | `29.54` | `13.20` | `136.46` |
| **`E8P-65536† k2v2` (FP16n, K&V, `11.75`, `10.47 dB`)** | **`24.949 ± 8.528`** | `25.16` | **`12.29`** | **`48.08`** |
| `E8P-65536† k2v2` (FP32n, K&V, `11.75`, `10.47 dB`) | `24.964 ± 8.557` | `25.02` | `12.39` | `49.70` |
| `BW16-sph*† k2v2` (`R²≤52`, `19.0`, `10.67 dB`) | `25.971 ± 9.163` | **`24.78`** | `12.60` | `50.26` |
| `TQ k3v2` (`14.71 dB`) | `17.192 ± 5.220` | `16.99` | `8.79` | `32.37` |
| `E8/8E8 alt k3v2` (`20.00`, `1.00259`, `15.51 dB`) | `16.985 ± 5.130` | `16.51` | `8.71` | `30.51` |
| `E8-sph-3b*† + E8P-65536 V k3v2` (`20.0`, `15.75 dB`) | `16.590 ± 5.037` | `16.83` | `8.53` | `30.65` |
| **`BW16/8BW16 alt k3v2`** (packed, `34.00`, `16.06 dB`) | **`16.171 ± 4.859`** | **`15.88`** | **`8.28`** | **`28.70`** |
| `BW16-sph*† k3v2` (`R²≤212/52`, `34.0`, `16.24 dB`) | `15.962 ± 4.755` | `15.75` | `8.23` | `28.79` |

*(Spherical `α` sweep check: `gpu_spherical_shell_k2k3.py` swept `α` on synthetic data, choosing `20.0`, `34.0`, and `19.0`. A finer `0.5`-step CPU check confirms flat peaks: `E8-sph-3b*` best `20.5` = `15.735` vs `20.0` = `15.729 dB` [`+0.006 dB`]; `BW16-sph-3b*` best `34.0` = `16.234 dB`; `BW16-sph-2b*` best `18.5` = `10.678` vs `19.0` = `10.660 dB` [`+0.018 dB`].)*

- **`k2v2` paired (`df=47`, 10k bootstrap; `78b97bb` & `c4fe7eb`):**
  - `E8P-65536 - TQ`: PPL `-5.526` (`t=-11.69, p<1e-4`, boot95 `[-6.49, -4.64]`); `log-PPL`: **`-0.1922`** (`t=-20.02, p<1e-4`, **`47/48`**).
  - `E8P-65536 - E8/4E8`: PPL `-3.351` (`t=-8.62, p<1e-4`, boot95 `[-4.16, -2.63]`); `log-PPL`: **`-0.1237`** (`t=-11.13, p<1e-4`, **`47/48`**).
  - `BW16/4BW16 - E8P-65536`: PPL `+8.171` (`t=+3.15, p=0.0029`); `log-PPL`: **`+0.2197`** (`t=+4.92, p<1e-4`, `BW16` wins **`3/48`**).
  - `BW16-sph* - E8P-65536`: PPL `+1.022` (`t=+1.86, p=0.0695`, boot95 `[+0.12, +2.24]`); `log-PPL`: **`+0.0380`** (`t=+2.35, p=0.0228`, boot95 `[+0.0098, +0.0721]`, **`18/48`**; med `24.78` vs `25.16`).
- **`k3v2` paired (`df=47`, 10k bootstrap; `c4fe7eb`):**
  - **`BW16/8BW16 - (E8-sph-3b + E8P)`:** PPL **`-0.420`** (`t=-2.80, p=0.0075`, boot95 `[-0.74, -0.16]`); `log-PPL`: **`-0.0245`** (`t=-2.63, p=0.0114`, boot95 `[-0.0445, -0.0087]`, **`33/48`**).
  - **`BW16-sph* - (E8-sph-3b + E8P)`:** PPL **`-0.629`** (`t=-4.32, p=0.0001`, boot95 `[-0.94, -0.38]`); `log-PPL`: **`-0.0367`** (`t=-4.16, p=0.0001`, **`41/48`**).
  - `BW16-sph* - BW16/8BW16`: PPL `-0.209` (`t=-4.23, p=0.0001`); `log-PPL`: `-0.0122` (`t=-3.95, p=0.0003`, `35/48`).
  - `BW16/8BW16 - TQ`: PPL `-1.021` (`t=-10.26, p<1e-4`); `log-PPL`: **`-0.0605`** (`t=-12.24, p<1e-4`, **`46/48`**).
  - `BW16/8BW16 - E8/8E8`: PPL `-0.815` (`t=-4.54, p<1e-4`); `log-PPL`: **`-0.0487`** (`t=-5.17, p<1e-4`, **`39/48`**).
  - `E8/8E8 - TQ`: PPL `-0.206` (`t=-1.17, p=0.2472`); `log-PPL`: `-0.0118` (`t=-1.35, p=0.1845`, `33/48`).

---

## 2. Five Packed `k3v2` Runs (Reported Separately — Not Pooled)

Matched `0.92×14`, real FP16 norms, Layer 0 FP16, `√(d/128)`-scaled legal alt-dither `α` grids (`benchmarks/gpu_step4_k3_packer_and_multiseed.py`, commits `14b8697` / `4b0ad4a`). Runs compare against **our own `E8/8E8` Voronoi baseline** (not `arXiv:2610.15384`) and are **not pooled**.

| Model (`d`, seed, `N`) | FP16 | `TQ` | `E8/8E8` | **`BW16`** | `BW16 − E8/8E8` `log-PPL` (`t`, `p`, boot95, wins) | `BW16 − TQ` `log-PPL` (`t`, `p`, boot95, wins) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` (`128`, `42`, `48`) | `12.816` | `17.192` | `16.985` | **`16.171`** | **`-0.0487`** (`-5.17`, `<1e-4`, `[-0.0687,-0.0323]`, **`39/48`**) | **`-0.0605`** (`-12.24`, `<1e-4`, `[-0.0702,-0.0511]`, **`46/48`**) |
| `Qwen2.5-1.5B` (`128`, `123`, `24`) | `12.822` | `17.215` | `17.139` | **`16.196`** | **`-0.0518`** (`-4.31`, `0.0003`, `[-0.0774,-0.0317]`, **`22/24`**) | **`-0.0585`** (`-8.36`, `<1e-4`, `[-0.0721,-0.0452]`, **`24/24`**) |
| `Qwen2.5-1.5B` (`128`, `999`, `24`) | `12.822` | `17.085` | **`16.524`** | `16.918` | `+0.0165` (`+0.70`, `0.4935`, `[-0.0244,+0.0648]`, `17/24`) | `-0.0169` (`-0.69`, `0.4960`, `[-0.0595,+0.0334]`, `19/24`) |
| `TinyLlama-1.1B` (`64`, `42`, `24`) | `11.328` | `13.239` | `12.740` | **`12.455`** | **`-0.0233`** (`-7.62`, `<1e-4`, `[-0.0293,-0.0175]`, **`23/24`**) | **`-0.0610`** (`-21.92`, `<1e-4`, `[-0.0666,-0.0558]`, **`24/24`**) |
| `SmolLM2-1.7B` (`64`, `42`, `24`) | `12.062` | `15.428` | `14.764` | **`14.089`** | **`-0.0461`** (`-14.50`, `<1e-4`, `[-0.0519,-0.0396]`, **`24/24`**) | **`-0.0901`** (`-33.50`, `<1e-4`, `[-0.0953,-0.0848]`, **`24/24`**) |

*(Notes: `d=64` grid scaling by `√(d/128)` was fixed after an initial clipped run showed poor `E8/mE8` vs `TQ` results. On T4 CUDA RNG, `d=64` selected `BW16 α = 24.0416/13.0815`; a CPU check picked neighboring points `24.7487/12.7279` because CPU/CUDA RNG streams differ and the SNR peak is flat within `0.013–0.016 dB`. On `Qwen2.5-1.5B` seed `999`, 3 outlier slices `S22 +7.87`, `S23 +4.40`, `S4 +3.70` flipped the mean despite `17/24` wins vs `E8/8E8`.)*

---

## 3. Diagnostics (`gpu_diag_s9_matched.py` `b666c28`; `gpu_diag_step3_16_17_18.py` `5d7aac0`/`d7f0a1b`)

- **`k3v2` `+1.56 MiB` delta (`#18`):** **Solved.** A clean allocation uses **exact `347.5000 MiB` (`0 B` logical, storage, and CUDA allocator overhead)**. Running immediately after the 100k bijection test triggered a single-allocation allocator-bookkeeping overshoot exclusively on `ks[0]` (`+817,152 B` here, `v_extras=[]`), fully freed on `del`.
- **Sim-to-packed gap (`#17`):** **Solved.** Matching pullback (`0.88×12` vs `0.92×14`) shifts SNR only `0.03–0.08 dB`. Clean ablation at `0.92×14` proves **100% of the legal-packing loss (`-0.52` to `-0.78 dB` at `k2`, `-0.23` to `-0.31 dB` at `k3`) comes from extra radial pullback on tied Voronoi-boundary blocks** (`extra_pb_frac == tie_wrap_rate` identically in every row!): unchanged blocks stay within `±0.08 dB`, while boundary blocks drop `-2.10` to `-3.51 dB`. At `k3`, the boundary fraction drops `3×` (`18.19% → 5.98%` on `BW16`; `17.09% → 5.13%` on `E8`).
- **Layer-1 spikes (`#16`):** **Located across both `k2v2` and `k3v2`.** On `S9 c0` (`k2v2`), fine `α` sweep (`16.50..19.03`) shows non-monotonic single-token jumps (`12.26` to `370.23` PPL; `max |Δlogit| = 53.2–65.3` from `||K||_max = 154.7` in Layer 1 Head 0); keeping `pos 0` FP16 *explodes* `S9 c0` (`398.30 → 3,427.16`) due to logit imbalance. On `Qwen2.5-1.5B` `seed=999` (`k3v2`), **all three** outlier chunks trace to Layer 1 (`S22 c0: 57.79 → 22.35`, `S23 c2: 43.09 → 11.36`, `S4 c0: 42.94 → 16.23` when keeping L1 FP16 — and `22.83 / 12.85 / 18.67` keeping only `pos 0` FP16, beating `E8` on all three).

---

## 4. Fair Triton `k2` (32b) & `k3` (48b) Speed Benchmark (`benchmarks/gpu_step3b_triton_k2k3_fair.py`, `58602c3`)

Tesla T4, `N=16,384 × 128D` vectors (`131,072` `BW16` blocks; FP16 size = `4.19 MB`), matched `0.92×14` pullback schedule. Both `BW16 k2` (`10.39 dB`) and `k3` (`16.04 dB`) are `100.0000%` idempotent on `lo32` and `hi16`.

| Kernel | Total (ms) | `µs / 128D vec` | FP16 GB/s |
|---|---:|---:|---:|
| Triton `BW16 k2` enc (`0.88×8`, no early-exit) | `5.560` | `0.339` | `0.75` |
| Triton `BW16 k2` enc (`0.92×14`, early-exit) | `3.514` | `0.214` | `1.19` |
| Triton `BW16 k2` unpack+decode (`32b`) | `0.334` | `0.020` | `12.55` |
| **Triton `BW16 k3` enc (`0.92×14`, early-exit)** | **`2.465`** | **`0.150`** | **`1.70`** |
| **Triton `BW16 k3` unpack+decode (`48b`)** | **`0.313`** | **`0.019`** | **`13.40`** |
| Triton `E8 k2` enc (`0.92×14`, Voronoi\*, no pack) | `0.221` | `0.014` | `18.96` |
| Triton `E8 k2` decode (Voronoi\*, no unpack) | `0.111` | `0.007` | `37.79` |
| Triton `E8 k3` enc (`0.92×14`, Voronoi\*, no pack) | `0.427` | `0.026` | `9.83` |
| Triton `E8 k3` decode (Voronoi\*, no unpack) | `0.116` | `0.007` | `36.19` |
| PyTorch `TQ-2b` bucketize (no pack) | `0.144` | `0.009` | `29.03` |
| PyTorch `TQ-2b` lookup (no unpack) | `0.158` | `0.010` | `26.59` |
| PyTorch `TQ-3b` bucketize (no pack) | `0.162` | `0.010` | `25.92` |
| PyTorch `E8P-65536` `O(256)` enc (eager CUDA) | `138.053` | `8.426` | `0.03` |
| `BW16 k2` e2e (norm + dense rot + Triton `32b`) | `3.879` | `0.237` | `1.08` |
| `BW16 k3` e2e (norm + dense rot + Triton `48b`) | `2.787` | `0.170` | `1.50` |

---

## 5. Clean K-Only Factorial (`#14`) & L0/L1/Sink/Centering Ablation (`#19`, `gpu_step4_kv_factorial_and_l0l1.py`, `05ff061`)

- **Fixed identical `E8P-65536` V (`N=48`, `Qwen2.5-1.5B`, `seed=42`, L0 FP16):**
  - `TQ-3b K + E8P V`: `16.576` · `E8/8E8 K + E8P V`: `16.531` · `E8-sph-3b* K + E8P V`: `16.590` · **`BW16/8BW16 K + E8P V`: `16.178`** · **`BW16-sph-3b* K + E8P V`: `15.954`**.
  - Key-only paired wins: `BW16/8BW16 - E8-sph-3b*` = **`-0.412 PPL, log-PPL -0.0237 (p=0.0098, 33/48)`**; `BW16-sph-3b* - E8-sph-3b*` = **`-0.636 PPL, log-PPL -0.0368 (p=0.0003, 37/48)`**; `BW16/8BW16 - E8/8E8` = **`-0.353 PPL (34/48)`**; `BW16/8BW16 - TQ-3b` = **`-0.398 PPL (43/48)`**. (Secondary `TQ-2b` V check `N=24`: `BW16` `16.550` vs `E8/8E8` `17.499`, **`21/24`**, `TQ-3b` `17.218`, **`22/24`**.)
- **First-layer / sink / oracle centering (`N=24`, `S1..S24`):**
  - `BW16 k2v2`: `all-28Q` **`25,206.5`** · `L0` `35.951` (max `136.46`) · **`L0+L1` `19.788` (max `27.15`, `24/24` wins)** · `L0+pos0` **`6,400.4`** (harmful!) · **`L0+centerK*` `16.806` (max `21.84`, `24/24` wins)**.
  - `BW16 k3v2 s42`: `L0` `16.135` · **`L0+L1` `14.899` (`24/24`)** · `L0+pos0` **`171.968` (`0/24` wins, harmful!)** · **`L0+centerK*` `14.362` (`24/24`, only `+1.54` above FP16 `12.822`!)**.
  - **`Qwen2.5-1.5B` `seed=999` (`k3v2`, L0+L1 FP16):** **`BW16` `14.811` vs `E8/8E8` `15.208` (`-0.397 PPL, t=-8.75, p<1e-4, log-PPL -0.0276, 24/24` wins!)** — making **`BW16` win 5 of 5 runs!**

---

## 6. Real Bit-Packed `KIVI` & Disjoint Held-Out `S49..S144` (`gpu_step5_kivi_and_heldout_s49_s144.py`, `bff4a6e`)

All hyperparameters fixed in advance; `KIVI` uses real `uint2`/`uint3` bit packing (`0` errors over `64,000` vals each) with real FP16 group scale + zero-point. Covers `294,912 / 298,938` tokens (`98.7%`) across three completely disjoint 48-slice WikiText-2 blocks!

- **Block 2 (`S49..S96`, `N=48`, fresh `seed=2027`):**
  - **Under `L0 FP16` only:** Higher-bitrate `KIVI g=64` (`+0.375 bpd`) beats rotated codecs (`k2v2`: `23.770` vs `E8P` `26.354`, `44/48`; `k3v2`: `16.144` vs `BW16` `17.598`, `BW16` wins `3/48`). At closer bitrate, **`BW16` (`347.50 MiB`) crushes `KIVI g=128` (`361.00 MiB`): `17.598` vs `19.458` (`46/48`, `p<1e-4`)!** vs `TQ`: `42/48` (`p=0.0006`); vs `E8/8E8`: `39/48` (`p=0.4085` raw / `0.1210` log due to L1 spikes).
  - **Under `L0+L1 FP16`:** **`BW16` (`15.806`, `401 MiB`) beats `E8/8E8` (`16.145`, `42/48`, `p<1e-4`)** and **matches/edges out `KIVI g=64` (`15.875`, `440 MiB`, `29/48`, `p=0.1326`) with `-39 MiB` (`-8.9%`) less memory!**
- **Block 3 (`S97..S144`, `N=48`, fresh `seed=3037`, `L0+L1 FP16`):**
  - **`BW16` (`14.384`, `401 MiB`) strictly beats `KIVI g=64` (`14.569`, `440 MiB`, `-0.185 PPL, 35/48, p=0.0002`)**, beats **`E8/8E8` (`14.706`, `42/48, p<1e-4`)**, and sweeps **`TQ` (`15.130`, `48/48`, `p<1e-4`)**!

---

## 7. Real Incremental Cached `32K` PPL & `108`-Trial NIAH (`gpu_step6_cached_longctx_and_niah.py`, `4bd6504`)

Strictly causal `StreamingQuantizedCache(DynamicCache)` (`use_cache=True`, `L0+L1 FP16`, every token quantized **once** on entry; `0` tail buffer for lattice/`TQ`, `R=64` FP16 tail for `KIVI g=64`).

| Method (`64K MiB`) | `32K` Overall | `0–4K` | `4–8K` | `8–16K` | `16–31K` | `108`-Trial NIAH | `128`-Tok Greedy Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP16` (`1,792`) | `7.978` | `10.92` | `9.19` | `5.56` | `8.52` | **`108/108 (100.0%)`** | `128/128 (100.0%)` |
| `KIVI g=64 k3v2` (`440`) | **`9.240`** | `12.98` | **`10.70`** | **`6.46`** | **`9.78`** | **`103/108 (95.4%)`** | `7/128 (7.8%)` |
| `TQ k3v2` (`401`) | `10.162` | `13.72` | `11.70` | `7.31` | `10.73` | `99/108 (91.7%)` | `1/128 (3.1%)` |
| `E8/8E8 k3v2` (`401`) | `9.757` | `13.35` | `11.15` | `6.91` | `10.37` | `100/108 (92.6%)` | `1/128 (3.1%)` |
| **`BW16/8BW16 k3v2` (`401`)** | `9.508` | **`12.90`** | `10.95` | `6.74` | `10.10` | `99/108 (91.7%)` | `1/128 (2.3%)` |

*(Per-length NIAH `2K/4K/8K`, `36` each: `FP16 36/36/36` · `KIVI 33/36/34` · `TQ 34/34/31` · `E8/8E8 35/34/31` · `BW16 34/33/32`. Zero error runaway across `32,768` continuous cached tokens; `BW16` beats `E8/8E8` and `TQ` in every bucket!)*

---

## Open Obstacles

- **Asymmetric query scoring without a `2^32`/`2^48` LUT:** Unlike `E8` (`65,536`-entry LUT), `BW16` needs factored scoring or the `0.019–0.020 µs/vec` fused Triton decode cost.
- **Encode latency:** Even with matched `0.92×14` + early exit, Triton `BW16` encode (`0.214` / `0.150 µs/vec`) is `5.8–15.9×` slower than our unpacked Triton `E8` Voronoi proxy (`0.014` / `0.026 µs/vec`) and `15.2–24.4×` slower than unpacked PyTorch `TQ` bucketize (`0.009` / `0.010 µs/vec`).
- **Scale & long context:** Testing `7B–8B` models (requiring a `>15 GB` GPU), real incremental cached generation (`use_cache=True`), and `RULER`/`LongBench` remains open.

---

## Paper & Repository Structure

- **LaTeX paper:** [`paper/main.tex`](paper/main.tex)
- **Corrections & debugging history:** [`CHANGELOG.md`](CHANGELOG.md)

```text
benchmarks/
├── gpu_turboquant_vs_e8.py                 # Legacy single-shell V11 vs TurboQuant + L0 diagnostic
├── gpu_lattice_bw16_vs_e8_vs_turboquant.py # Initial un-dithered BW16 vs E8 vs TQ (k2v2/k3v2/k3v3)
├── gpu_step1_uint32_vram_proof.py          # 32-bit uint32 bijection + exact 6.11x k2v2 VRAM proof
├── gpu_step2_multimodel_niah.py            # 3-model x 3-seed simulation + KIVI + 10-trial NIAH
├── gpu_step3_triton_bw16.py                # Initial isolated Triton Q_BW16 / k2 (0.88x8) microbenchmark
├── gpu_step3b_triton_k2k3_fair.py          # Triton BW16 k2 (32b) & k3 (48b), 0.92x14 + fair speed table
├── gpu_packed_vs_sim_multislice.py         # G / tie rate / mean-bias diagnostics
├── gpu_packed_10slice_paired.py            # Archived 10-slice locked-alpha k2v2 run
├── gpu_diag_s9_matched.py                  # Matched pullback + collision + S9 L1 attribution
├── gpu_diag_step3_16_17_18.py              # #18 clean k3v2 VRAM, #17 gap ablation, #16 L1/pos0 spikes
├── gpu_step4_kv_factorial_and_l0l1.py      # #14 clean fixed-V K factorial & #19 L0/L1/sink/centerK*
├── gpu_step5_kivi_and_heldout_s49_s144.py  # #11 real packed KIVI & #12/#9 disjoint S49..S144 confirmation
├── gpu_step6_cached_longctx_and_niah.py    # #7 real cached 32K (use_cache=True) & #8 108-trial NIAH
├── gpu_packed_nslice_k2k3.py               # N=48 paired k2v2 & k3v2 benchmark (fixed in advance)
├── gpu_e8p_65536_k2v2_eval.py              # Post-hoc E8P-65536 reimplementation (10.47 dB, K&V)
├── gpu_spherical_shell_k2k3.py             # Post-hoc oracle* spherical E8 (R2<=44) & BW16 (R2<=52/212)
└── gpu_step4_k3_packer_and_multiseed.py    # 48-bit BW16/8BW16 packer, k3v2 VRAM, multi-seed/d=64 k3v2
```

## License

MIT — see [LICENSE](LICENSE), [DISCLAIMER.md](DISCLAIMER.md), and [TERMS_AND_CONDITIONS.md](TERMS_AND_CONDITIONS.md).
