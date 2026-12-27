# Changelog & Measurement Corrections

This file records internal benchmark labels, measurement corrections, and debugging notes supporting [`paper/main.tex`](paper/main.tex) and [`README.md`](README.md).

---

## Spherical-Shell Lattice Comparison (`gpu_spherical_shell_k2k3.py`, `c4fe7eb`)
- Evaluated exact theta-series spherical-shell baselines on `N=48` (`Qwen2.5-1.5B`, Layer 0 FP16, real FP16 norms, fresh second T4 VM):
  - `E8-sph-3b` (`||y||^2 <= 44`, `16,702,321 < 2^24` exact 24b K) + `E8P-65536` V: `16.590 ± 5.037` PPL (`15.75 / 10.47 dB`).
  - `BW16-sph*` oracle (`||y||^2 <= 52`, `4.027e9 < 2^32`; `<= 212`, `2.513e14 < 2^48`; explicit indexer TBD): `25.971 ± 9.163` (`k2v2`, med `24.78`, max `50.26`) and `15.962 ± 4.755` (`k3v2`).
  - **Cross-VM reproduction:** `BW16/8BW16 alt k3v2` (`16.171 ± 4.859`) and `E8P-65536 k2v2` (`24.949 ± 8.528`) reproduced identically across two separate T4 VMs and Google accounts.
  - **Key outcomes:** Packed `BW16/8BW16 k3v2` beat `E8-sph-3b + E8P-65536` (`PPL -0.420, p=0.0075`, `log-PPL -0.0245, p=0.0114, 33/48`); oracle `BW16-sph* k3v2` reached `15.962` (`41/48`). At `k2v2`, spherical shaping cured the `136.46` spike (`25.971`, max `50.26`), yet still trailed `E8P-65536` on `log-PPL` (`+0.0380, p=0.0228, 18/48`).

---

## `E8` Baseline Labeling Correction & `E8P-65536` Reproduction (`arXiv:2610.15384`)
- Earlier drafts referred to our `E8/4E8` (`k2`) and `E8/8E8` (`k3`) Voronoi baselines as `E8 (arXiv:2610.15384)`.
- Implemented the exact 65,536-codeword `E8P`-style norm-ordered spherical codebook (`gpu_e8p_65536_k2v2_eval.py`, commit `78b97bb`, exact `O(256)` prototype search verified `max_err = 0.0` vs. brute-force 65,536): achieved **`10.47 dB`** 128D Gaussian SQNR (matching `arXiv:2610.15384`'s reported `10.47 dB`) and **`24.949` PPL** at `k2v2` (`N=48`, FP16 norms), beating `E8/4E8` Voronoi (`28.300`, `47/48`), `TQ` (`30.475`, `47/48`), and `BW16/4BW16` Voronoi (`33.120`, `45/48`; `BW16` wins `3/48`, `log-PPL +0.2197, t=+4.92, p<1e-4`).
- All current documents now distinguish `E8P-65536` from **our `E8/4E8` and `E8/8E8` Voronoi baselines**, and include paired `log-PPL` `t`-tests + 10,000-resample bootstrap CIs.
- Also retired stale `paper/research_paper.md` (replaced with a pointer to `paper/main.tex`).

---

## `d=64` Alpha Grid-Clipping Fix (`gpu_step4_k3_packer_and_multiseed.py`)
- **Initial run (`14b8697`):** Reused the `d=128` $\alpha$-tuning grids for `TinyLlama-1.1B` (`d=64`) and `SmolLM2-1.7B` (`d=64`), causing both lattices to clip at the lower bound ($\alpha = 19.0/9.0$ for `E8`, $32.0/16.0$ for `BW16`) and artificially degrading `E8` vs. `TurboQuant` (`5/24` and `3/24` wins).
- **Fix (`4b0ad4a`, applied after seeing those bad results):** Scaled the tuning grid by $\sqrt{d/128}$ and added edge-hit warnings. Re-running `--only-d64` on T4 CUDA produced strictly interior optima (`E8`: $14.1421/7.7782$, `BW16`: $24.0416/13.0815$), recovering clean `E8 > TQ` wins (`24/24` on both models) while `BW16` still beat `E8` (`23/24` `TinyLlama`, `24/24` `SmolLM2`) and `TQ` (`24/24` on both).
- **Note on CPU vs. CUDA `BW16` `d=64` `α` difference:** Local CPU check with `seed=999` selected `BW16` `12.7279 / 24.7487` vs. T4 CUDA `13.0815 / 24.0416`. PyTorch CPU and CUDA RNG streams differ even for the same seed, and the `BW16` SNR curve is flat across those neighboring points (`10.509` vs. `10.496 dB` at 2-bit; `16.284` vs. `16.268 dB` at 3-bit).
- **Action:** The clipped `14b8697` `d=64` rows are discarded and excluded from the paper and README.

---

## `k3v2` Memory Figure Note (`gpu_step4_k3_packer_and_multiseed.py`)
- **Exact tensor bytes (`Qwen2.5-1.5B`, `T=65,536`, L0 FP16):** `L0 FP16` (`64.00 MiB`) + `27 × K` (`50 B/vec`, `168.75 MiB`) + `27 × V` (`34 B/vec`, `114.75 MiB`) = **`347.50 MiB` (`3.103 bpd`, `5.16×`, saved `1,444.50 MiB`)**. Every individual tensor is an exact multiple of `512 B`.
- **Raw CUDA allocation log:** `torch.cuda.memory_allocated()` logged `349.06 MiB` (`3.117 bpd`, `5.13×`) — **`+1.56 MiB` (`+0.45%`)** above exact tensor size; exact cause not yet isolated. Both `paper/main.tex` and `README.md` headline the exact tensor-size calculation (`347.50 MiB`) and disclose the `349.06 MiB` raw log transparently.

---

## CUDA `Long` Matmul Fix (`gpu_diag_s9_matched.py`)
- **Initial run (`ed4e430`):** Part 1 completed cleanly, then Part 2 failed inside `_rm_from_pivots` with `NotImplementedError: "addmm_cuda" not implemented for 'Long'`.
- **Fix (`b666c28`):** Cast the `{0,1}` matmul (max sum 4, exact in FP32) to float32 before rounding back to `int64`, added `BW16 alt a=17.0` to Part 2, and targeted Part 3 specifically at S9 chunk `c0`.

---

## VRAM Baseline Correction (`gpu_step1_uint32_vram_proof.py`)
- **Initial run (`3299bc7`–`8005881`):** Reported `1,816.80 MB → 293.50 MB` (`6.19×`) for `Qwen2.5-1.5B` at `T = 65,536` tokens (Layer 0 FP16).
- **Root cause:** `fp16_mb` measured `torch.cuda.memory_allocated()` without subtracting `~24.8 MiB` of pre-existing tensors from the preceding bijection test.
- **Fix (`b0d4279`):** Subtracted `base0_mb` before measuring the FP16 baseline.
- **Corrected exact result:** **`1,792.00 MiB → 293.50 MiB` (`6.11×`, `1,498.50 MiB` saved, `2.621 bpd`)**, matching `28 × 2 × 2 × 65,536 × 128 × 2 B = 1,792.00 MiB` exactly.

---

## Internal Run Labels & Slice 1 `BW16` Discrepancy
- **"Step 1" (`gpu_step1_uint32_vram_proof.py`, commit `b0d4279`):**
  - Tuned radial gain `α` on `sub[:1024]` of synthetic unit-sphere vectors, selecting **`α = 19.0273`** (`wiener ≈ 1.02`) for `BW16` K and V, quantized norms to **FP16**, and called `pack_bw16_uint32 → unpack_bw16_uint32`.
  - Reported Slice 1 (`[512:2560]`, `Qwen2.5-1.5B`) packed `BW16`: **`42.110`** (biased `+eps`, earlier commit `8005881`) and **`32.670`** (alt `±eps`, `b0d4279`).
- **"Check 5" (`gpu_packed_vs_sim_multislice.py`, commit `8197cfa`):**
  - Tuned `α` on `sub[:2048]` of synthetic unit-sphere vectors, selecting **`α = 18.0000`** (`wiener ≈ 0.989`) for biased K/V and alt V (and **`α = 19.03`** for alt K), kept norms in **FP32**, and called `z - 4.0 * q_bw16(z * 0.25 + eps)`.
  - Reported Slice 1 packed `BW16`: **`33.723`** (biased `+eps`) and **`33.244`** (alt `±eps`).
- **Resolution (`gpu_packed_10slice_paired.py`, commit `bddda00`):**
  - Locking `α` explicitly with real FP16 norms **approximately reproduces** both sets on Slice 1 (within `~1.8` PPL, reflecting Wiener batch size and FP16/FP32 norm differences):
    - `α = 19.0273`: `43.89` biased vs. `32.47` alt (cf. `42.110` vs. `32.670`).
    - `α = 18.0000`: `32.10` biased vs. `32.20` alt (cf. `33.723` vs. `33.244`).
  - The 10-slice locked-`α` table is now the primary packed result in the paper; the earlier single-slice and 3-slice tables are retained in Appendix A for completeness.

---

## Auxiliary Diagnostic Updates
- **Normalized second moments (`gpu_packed_vs_sim_multislice.py`, `8197cfa`):** Updated earlier draft values (`0.07156` / `0.06833`) to T4-logged `G(E8) = 0.07173` (theory `0.07168`) and `G(BW16) = 0.06840` (theory `0.06830`).
- **Voronoi boundary tie rate:** Updated earlier `15.28%` to T4-logged `16.18%` for `BW16` (`15.09%` for `E8`).
- **Dither mean-bias reduction:** Updated earlier `"nearly 4×"` (`0.00110 → 0.000295`) to T4-logged **`3.3×`** (`0.001016 → 0.000312` at unchanged `10.39 dB` SNR).

---

## Legacy Single-Shell `E8` Diagnosis (`gpu_turboquant_vs_e8.py`)
Moved out of `paper/main.tex` to keep the main paper focused on `BW16`:
- Benchmarking the repository's earlier single-shell `E8` prototype (`V11`) against `TurboQuant` on `Qwen2.5-1.5B` showed single-shell `E8` lagged by `4–9.5 dB` on Gaussian data (`10.77` vs. `14.69 dB` at `~3 bpd`) because each stage paid `log2(240)/8 ≈ 0.988 bpd` plus per-chunk scalar norms.
- Controlled ablation also exposed a double-divide bug in `V11Engine` (fixed in commit `1588d33`) that accidentally dampened Layer 0's `321.25` key outliers and dropped perplexity from `3,519.151 → 41.035` (`TurboQuant-4b`) and `17,824.780 → 44.676` (`E8-V12-4.25b`).
