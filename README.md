# BW16 Lattice KV-Cache Quantization (Research Prototype & Tradeoff Study)

An exact, bit-packable **16-dimensional Barnes-Wall ($BW_{16}$)** Voronoi lattice codec for low-bit online LLM KV-cache compression, benchmarked honestly against `KIVI`, `TurboQuant` (ICLR 2026), and 8D `E8` (`arXiv:2610.15384`) on an **NVIDIA Tesla T4 (15 GB VRAM, PyTorch 2.14.1+cu130, Triton 3.8.0)** using real **`Salesforce/wikitext` (`wikitext-2-raw-v1`, test split)**.

> **Headline verdict:** Packed $E_8$ had lower mean perplexity than every packed $BW_{16}$ configuration, though these paired differences were not clearly distinguishable from zero over 10 slices ($t \approx 1.13$–$1.77$, $df=9$). $BW_{16}$ showed no packed advantage.

---

## Verified Highlights (Tesla T4)

| Metric | Result |
|---|---|
| **Bit-exact `uint32` bijection** (`100,000` random 16D blocks) | `max \|y_unpacked - y_true\| = 0.000000e+00` (`100.0000%` exact) |
| **Exact KV-cache size** (`Qwen2.5-1.5B`, `65,536` tokens, Layer 0 FP16) | `1,792.00 MiB` → **`293.50 MiB`** (**`6.11×`**, `1,498.50 MiB` saved, `2.621 bpd`) |
| **Single quantized layer** (`2.125 bpd` vs `16.0 bpd` FP16) | `1,024.0 KB` → **`136.0 KB`** (**`7.53×`**) |
| **Triton fused `q_bw16` vs our eager PyTorch ref** | **`~158×` faster** (`157.9×`, `159.2×`; `0.016 µs / 128D vec`) |
| **Triton fused `unpack + decode`** | **`0.019–0.020 µs / 128D vec`** |
| **End-to-end `BW16-2b` encode (Triton + rot + norm)** | **`0.352 µs / 128D vec`** *(vs `0.028 µs` PyTorch `TurboQuant-2b` — `~12.6×` slower)* |

*(See [`CHANGELOG.md`](CHANGELOG.md) for measurement corrections and earlier exploratory run notes.)*

---

## 1. Primary Packed Benchmark: 10-Slice Locked-`alpha` Paired Test (`k2v2`)

[`benchmarks/gpu_packed_10slice_paired.py`](benchmarks/gpu_packed_10slice_paired.py) (commit `bddda00`) evaluates **10 non-overlapping 2048-token `Salesforce/wikitext` slices (`20,480` tokens)** on `Qwen2.5-1.5B` (Layer 0 FP16) with locked `alpha` and real FP16 norms. Best values among the two simulated rows and among the six packed rows are bolded separately.

| Method (`alpha`, K SNR) | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | S10 | Mean ± Std (10) | No-S9 Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FP16 Baseline` | 13.41 | 16.36 | 16.40 | 11.29 | 13.42 | 7.28 | 7.77 | 10.36 | 14.88 | 12.06 | 12.324 ± 3.049 | 12.039 |
| `TQ k2v2` (`9.37`) | 33.93 | 39.29 | 38.50 | 27.22 | 34.75 | 20.54 | 17.48 | 24.07 | 32.65 | 26.97 | 29.541 ± 7.068 | 29.194 |
| `E8 sim` (`11.0`, `10.51`) | 28.51 | 31.57 | **30.13** | 20.87 | 26.82 | 15.24 | **14.79** | 19.45 | **27.14** | 22.64 | **23.716 ± 5.710** | 23.336 |
| `E8 biased` (`11.0`, `9.83`) | **30.98** | 35.35 | 39.01 | **24.64** | 29.93 | 17.40 | 16.92 | 22.03 | **31.81** | 26.64 | **27.472 ± 6.953** | **26.989** |
| `E8 alt` (`11.0`, `9.82`) | 33.15 | 35.22 | 38.98 | 25.89 | **29.74** | 18.41 | 17.24 | 21.96 | 32.42 | 26.40 | 27.943 ± 6.876 | 27.443 |
| `BW16 sim` (`19.03`, `10.94`) | **27.33** | **30.76** | 31.63 | **20.30** | **25.68** | **14.42** | 16.58 | **18.99** | 44.50 | **22.23** | 25.243 ± 8.433 | **23.102** |
| `BW16 biased` (`18.0`, `10.41`) | 32.10 | 33.79 | 38.33 | 27.36 | 30.11 | 16.90 | **16.85** | 23.32 | 45.83 | 33.35 | 29.794 ± 8.634 | 28.012 |
| `BW16 alt` (`18.0`, `10.40`) | 32.20 | 33.89 | 36.13 | 27.12 | 36.39 | 18.33 | 22.01 | 33.72 | 59.17 | 29.76 | 32.871 ± 10.436 | 29.950 |
| `BW16 biased` (`19.03`, `10.40`) | 43.89 | **32.51** | 38.53 | 25.59 | 36.66 | **16.21** | 35.97 | **20.70** | 62.74 | **23.00** | 33.581 ± 12.809 | 30.340 |
| `BW16 alt` (`19.03`, `10.40`) | 32.47 | 35.94 | **34.18** | 27.44 | 29.87 | 16.93 | 25.05 | 22.14 | 59.66 | 27.98 | 31.166 ± 10.922 | 28.000 |

**Key paired findings (A − B; negative = A lower PPL; `±` = population SD `ddof=0`; `t` uses sample SD `df=9`, crit `≈2.26`):**
- **`E8` vs `TQ`:** `E8 biased − TQ = -2.069 ± 1.635` (**`t=-3.80`**, **`9/10`** wins); `E8 alt − TQ = -1.599 ± 1.677` (**`t=-2.86`**, **`9/10`**).
- **`BW16` vs `E8` (packed):** `BW16` loses mean PPL on all 4 packed configs (**`+2.32` to `+6.11`**, `3–5/10` wins; `t = +1.13` to `+1.77`, not clearly distinguishable from zero) and still trails **without S9** (`+1.02` biased `18.0`, `+2.51` alt `18.0`, `+3.35` biased `19.03`, `+0.56` alt `19.03`).
- **Simulated-to-packed gap (same `alpha`; mixes packing, dither, and pullback `0.88×`/12 vs `0.92×`/14):** `BW16 alt (19.03) − sim (19.03) = +5.923 ± 3.581` (`0/10`); `biased (19.03) − sim (19.03) = +8.338 ± 7.026` (`0/10`).
- **Alternating dither:** Reduces 16D block mean bias `3.3×` (`0.001016 → 0.000312`) at unchanged SNR (`10.39 dB`), **but does not consistently improve perplexity across slices**.
- **`alpha` sensitivity:** Biased `BW16` on S1 shifts from `43.89` (`19.03`) to `32.10` (`18.0`) while Gaussian SNR barely moves (`10.40` vs `10.41 dB`).

---

## 2. Multi-Model × 3-Seed *Simulated* Evaluation (`mean ± std`, Layer 0 FP16)

Measured in [`benchmarks/gpu_step2_multimodel_niah.py`](benchmarks/gpu_step2_multimodel_niah.py) (`b0d4279`, `seeds = [42, 123, 999]`, **un-dithered simulation**).

- **vs `KIVI` (`+0.250 bpd` metadata):** `KIVI` wins simulated K SNR `6/6` and KL `5/6` (`BW16` lower on `TinyLlama k2v2`); `BW16` wins simulated PPL `6/6`.
- **vs `TurboQuant` (simulated):** `BW16` wins K SNR, KL, and *simulated* PPL `6/6`.
- **vs `E8` (simulated):** `BW16` wins K SNR (`+0.27` to `+0.55 dB`) and KL `6/6`; **`3–3` split on simulated PPL**.
- **`k3v2` vs `k2v2`:** `k3v2` is the usable operating point (`BW16` PPL **`11.966–16.947`**, `100%` NIAH vs `80%` `KIVI`). `k2v2` degrades PPL severely.

| Model (`head_dim`, FP16 PPL) | Metric | `KIVI` (1 run, +0.250 bpd) | `TurboQuant` | `E8` (`arXiv:2610.15384`) | **`BW16`** |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-1.5B** (`128`, `13.409`) | `k3v2` K SNR / KL | **20.15 / 0.0422** | 14.61±0.15 / 0.1034 | 15.54±0.18 / 0.0836 | 16.09±0.07 / 0.0782 |
| | `k3v2` PPL | 18.827 | 18.445±0.443 | **16.890±0.056** | 16.947±0.366 |
| | `k2v2` K SNR / KL | **12.73 / 0.2435** | 9.29±0.06 / 0.3264 | 10.43±0.13 / 0.2651 | 10.75±0.05 / 0.2632 |
| | `k2v2` PPL | 31.528 | 37.282±3.123 | **26.969±0.640** | 27.014±1.182 |
| **SmolLM2-1.7B** (`64`, `12.405`) | `k3v2` K SNR / KL | **20.63 / 0.0443** | 14.75±0.03 / 0.0962 | 15.87±0.05 / 0.0765 | 16.33±0.05 / 0.0694 |
| | `k3v2` PPL | 15.064 | 16.211±0.051 | 14.714±0.159 | **14.529±0.228** |
| | `k2v2` K SNR / KL | **13.16 / 0.2344** | 9.39±0.03 / 0.3576 | 10.59±0.03 / 0.2759 | 10.86±0.02 / 0.2699 |
| | `k2v2` PPL | 29.121 | 32.658±1.727 | 22.886±0.836 | **21.246±0.377** |
| **TinyLlama-1.1B** (`64`, `10.804`) | `k3v2` K SNR / KL | **19.50 / 0.0224** | 14.74±0.06 / 0.0472 | 15.88±0.04 / 0.0361 | 16.42±0.02 / 0.0316 |
| | `k3v2` PPL | 12.114 | 12.775±0.116 | **11.915±0.076** | 11.966±0.110 |
| | `k2v2` K SNR / KL | **12.04** / 0.1404 | 9.40±0.03 / 0.1902 | 10.61±0.01 / 0.1389 | 10.90±0.01 / **0.1320** |
| | `k2v2` PPL | 16.718 | 23.097±1.424 | 16.021±0.166 | **15.439±0.042** |

---

## Exact `BW16 / 4·BW16` Bit Layout (32 bits per 16D block)

$$BW_{16} = \left\{ y \in \mathbb{Z}^{16} : (y \bmod 2) \in RM(1, 4),\;\; \sum_{i=1}^{16} y_i \equiv 0 \pmod{4} \right\}$$

| Bits | Count | Meaning |
|---|---|---|
| `[0..4]` | 5 | `c_idx ∈ {0..31}` — `RM(1,4)` affine codeword index |
| `[5..19]` | 15 | `b[0..14]` of `((y − c) / 2) mod 2` (`b[15]` recovered by parity) |
| `[20..30]` | 11 | Non-pivot bits of `u = (y − c − 2b) / 4 mod RM(1,4)` |
| `[31]` | 1 | Mod-4 parity `p = ((sum(u) − sum(v0)) // 2) & 1` |

---

## Open Obstacles & Next Experiment

- **Asymmetric query scoring without a `2^32` LUT:** Unlike `E8` (`2^16 = 65,536`-entry LUT), `BW16` cannot use a flat lookup table; it needs factored scoring or the `0.020 µs/vec` fused Triton decode cost.
- **S9 tail spike (appears even in simulation):** Next experiment should log **per-layer overload, pullback, and zero-fallback counts on S9** for both `BW16 sim` and `E8 sim`.
- **Encode latency:** Triton fused `BW16-2b` encode (`0.352 µs/vec`) is `~12.6×` slower than PyTorch `TurboQuant-2b` (`0.028 µs/vec`).

---

## Paper & Changelog

- **Markdown paper:** [`paper/research_paper.md`](paper/research_paper.md)
- **Single-column arXiv LaTeX:** [`paper/main.tex`](paper/main.tex)
- **Corrections & debugging history:** [`CHANGELOG.md`](CHANGELOG.md)

## Repository Structure

```text
benchmarks/
├── gpu_turboquant_vs_e8.py                 # Original V11 vs TurboQuant + Layer 0 outlier diagnostic
├── gpu_lattice_bw16_vs_e8_vs_turboquant.py # BW16 vs E8 vs TurboQuant (k2v2 / k3v2 / k3v3)
├── gpu_step1_uint32_vram_proof.py          # Bit-exact uint32 packer + exact 6.11x KV-cache proof
├── gpu_step2_multimodel_niah.py            # 3-model x 3-seed + KIVI + Needle-in-a-Haystack
├── gpu_step3_triton_bw16.py                # Fused Triton GPU kernel (~158x vs eager ref)
├── gpu_packed_vs_sim_multislice.py         # G/tie/bias diagnostics + archived 3-slice run
└── gpu_packed_10slice_paired.py            # Primary 10-slice locked-alpha paired test (FP16 norms)
```

## License

MIT — see [LICENSE](LICENSE), [DISCLAIMER.md](DISCLAIMER.md), and [TERMS_AND_CONDITIONS.md](TERMS_AND_CONDITIONS.md).
