# Changelog & Measurement Corrections

This file records internal benchmark labels, measurement corrections, and debugging notes moved out of the main paper text to keep [`paper/main.tex`](paper/main.tex) and [`paper/research_paper.md`](paper/research_paper.md) concise.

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
