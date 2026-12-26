# BW16 Lattice KV-Cache Quantization (Research Prototype)

Exact **16-dimensional Barnes-Wall ($BW_{16}$)** Voronoi lattice quantization for low-bit online LLM KV-cache compression, with a **bit-exact `uint32` codec** (`5 + 15 + 11 + 1 = 32` bits per 16D block = exact `2.000 bpd` payload + FP16 vector norm) and a **fused Triton GPU kernel**.

All numbers below were measured directly on an **NVIDIA Tesla T4 (15 GB VRAM, PyTorch 2.14.1+cu130, Triton 3.8.0)** against real LLMs and **real `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split)** — no synthetic-only claims, no hidden metadata.

---

## Verified Highlights (Tesla T4)

| Metric | Result |
|---|---|
| **Bit-exact `uint32` bijection** (`100,000` random 16D blocks) | `max \|y_unpacked - y_true\| = 0.000000e+00` (`100.0000%` exact) |
| **Real GPU VRAM** (`Qwen2.5-1.5B`, `65,536` tokens, Layer 0 FP16) | `1,816.80 MB` → **`293.50 MB`** (**`6.19×` smaller**, `1,523.30 MB` saved) |
| **Single quantized layer** (`2.125 bpd` vs `16.0 bpd` FP16) | `1,024.0 KB` → **`136.0 KB`** (**`7.53×` smaller**) |
| **Triton fused `q_bw16` vs PyTorch eager** | **`157.9×` faster** (`2.552 µs` → `0.016 µs / 128D vec`) |
| **Triton fused `unpack + decode`** | **`0.020 µs / 128D vec`** (`0.322 ms` for `16,384` vectors) |
| **End-to-end `BW16-2b` encode (incl. rotation + norm)** | **`0.352 µs / 128D vec`** *(down from `~10.9 µs` eager)* |

---

## Head-to-Head Benchmarks (All Methods Evaluated Equally)

### 1. TRUE Bit-Exact Packed `k2v2` (`Qwen2.5-1.5B-Instruct`, `Salesforce/wikitext`)
Zero-bias alternating-sign dither (`±eps` per block index, 0 extra bits) fixes Voronoi boundary-face bias completely. **All methods run through real packed representations** on the exact same held-out slice (Layer 0 kept FP16 for all):

| Method | Exact bpd (all layers / Q layers) | Bit-Exact Gaussian SNR | WikiText-2 PPL *(FP16 = `13.409`)* |
|---|---:|---:|---:|
| `FP16 Baseline` | 16.000 | — | **13.409** |
| `TurboQuant k2v2` *(Google ICLR 2026)* | 2.621 / 2.125 | 9.37 dB | 33.662 |
| `E8 k2v2` *(`uint16`, `arXiv:2610.15384`)* | 2.621 / 2.125 | 9.81 dB | 34.012 |
| **`BW16 k2v2` *(`uint32`, this repo)* ** | **2.621 / 2.125** | **10.40 dB** | **32.670** |

*Note: `BW16`'s fused Triton kernel with 8-step `0.88×` pullback achieves `10.31 dB` SNR (`100.0000%` idempotence `pack(unpack(code)) == code`).*

### 2. Multi-Model × 3-Seed Evaluation (`mean ± std`, Layer 0 FP16)
Measured in [`benchmarks/gpu_step2_multimodel_niah.py`](benchmarks/gpu_step2_multimodel_niah.py) across `seeds = [42, 123, 999]` (note: Step 2 uses the un-dithered Voronoi simulation, which reports ~`0.35–0.7 dB` higher SNR than strictly dithered zero-tie packing for both `E8` and `BW16`; see Step 1 above for exact packed bytes):

| Model (`head_dim`) | Mode | `KIVI` *(+0.250 bpd)* | `TurboQuant` | `E8` (`arXiv:2610.15384`) | **`BW16`** |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-1.5B** (`128`), *FP16 = `13.409`* | `k2v2` K SNR | 12.73 | 9.29 ± 0.06 | 10.43 ± 0.13 | **10.75 ± 0.05** |
| | `k2v2` PPL | 31.528 | 37.282 ± 3.123 | **26.969 ± 0.640** | 27.014 ± 1.182 |
| | `k3v2` K SNR | 20.15 | 14.61 ± 0.15 | 15.54 ± 0.18 | **16.09 ± 0.07** |
| | `k3v2` PPL | 18.827 | 18.445 ± 0.443 | **16.890 ± 0.056** | 16.947 ± 0.366 |
| **SmolLM2-1.7B** (`64`), *FP16 = `12.405`* | `k2v2` K SNR | 13.16 | 9.39 ± 0.03 | 10.59 ± 0.03 | **10.86 ± 0.02** |
| | `k2v2` PPL | 29.121 | 32.658 ± 1.727 | 22.886 ± 0.836 | **21.246 ± 0.377** |
| | `k3v2` K SNR | 20.63 | 14.75 ± 0.03 | 15.87 ± 0.05 | **16.33 ± 0.05** |
| | `k3v2` PPL | 15.064 | 16.211 ± 0.051 | 14.714 ± 0.159 | **14.529 ± 0.228** |
| **TinyLlama-1.1B** (`64`), *FP16 = `10.804`* | `k2v2` K SNR | 12.04 | 9.40 ± 0.03 | 10.61 ± 0.01 | **10.90 ± 0.01** |
| | `k2v2` PPL | 16.718 | 23.097 ± 1.424 | 16.021 ± 0.166 | **15.439 ± 0.042** |
| | `k3v2` K SNR | 19.50 | 14.74 ± 0.06 | 15.88 ± 0.04 | **16.42 ± 0.02** |
| | `k3v2` PPL | 12.114 | 12.775 ± 0.116 | **11.915 ± 0.076** | 11.966 ± 0.110 |

- **Needle-in-a-Haystack (`Qwen2.5-1.5B`, ~2K tokens, 10 trials, 1 seed):**
  - `k3v2`: FP16 `100%` | `KIVI` `80%` | `TurboQuant` `100%` | `E8` `100%` | **`BW16` `100%`**
  - `k2v2`: FP16 `100%` | `KIVI` `20%` | `TurboQuant` `80%` | `E8` `80%` | `BW16` `60%` *(needs larger multi-seed retrieval test)*

---

## Exact `BW16 / 4·BW16` Bit Layout (32 bits per 16D block)

We use the canonical Barnes-Wall lattice construction:

$$BW_{16} = \left\{ y \in \mathbb{Z}^{16} : (y \bmod 2) \in RM(1, 4),\;\; \sum_{i=1}^{16} y_i \equiv 0 \pmod{4} \right\}$$

Because $16$ divides `head_dim=64, 128, 256` evenly, there is **zero padding overhead**. Each 16D block maps bijectively onto one `uint32`:

| Bits | Count | Meaning |
|---|---|---|
| `[0..4]` | 5 | `c_idx ∈ {0..31}` — `RM(1,4)` affine codeword index |
| `[5..19]` | 15 | `b[0..14]` of `((y − c) / 2) mod 2` (`b[15]` recovered by parity) |
| `[20..30]` | 11 | Non-pivot bits of `u = (y − c − 2b) / 4 mod RM(1,4)` |
| `[31]` | 1 | Mod-4 parity `p = ((sum(u) − sum(v0)) // 2) & 1` |

**Unpack:** `y_rep = c + 2b + 4(v0 + 2p·e₀)`, reduced to the unique zero-bias dithered Voronoi representative `y = y_rep − 4·Q_BW16(y_rep/4 ± eps)`.

---

## Honest Trade-offs & Open Work

- **Encode speed:** `BW16` Triton fused encode (`0.352 µs/vec`) is ~`31×` faster than eager PyTorch (`~10.9 µs`), but still slower than PyTorch `TurboQuant-2b` (`0.028 µs/vec`) because of the 8-step pullback loop. Decode (`0.020 µs/vec`) is already faster than `TurboQuant`.
- **Voronoi boundary loss:** Strict tie-free `BW16 / 4·BW16` drops ~`0.53 dB` vs un-dithered simulation (`10.93 → 10.40 dB`). Replacing Voronoi pullback with a **spherical-shell index** over the $2^{32}$ smallest-norm `BW16` points is the clearest next win.
- **Layer 0 outliers:** Like `TurboQuant`, `KIVI`, `KVQuant`, and `RotateKV`, modern models such as `Qwen2.5-1.5B` exhibit extreme Layer 0 Key outliers (`max|K| = 321.25` vs median `1.34`, `240×`), so Layer 0 is kept in FP16 for all compared methods.

---

## Related Work Checked on arXiv

- **TurboQuant** (Zandieh et al., ICLR 2026) — random rotation + Lloyd-Max scalar quantization + 1-bit QJL.
- **E8 Lattice KV-Cache** (Nedelkoski et al., [`arXiv:2610.15384`](https://arxiv.org/abs/2610.15384)) — 8D $E_8$ lattice KV compression (`k2v2`).
- **Leech Lattice $\Lambda_{24}$ (Weights only)** — [`arXiv:2603.11021`](https://arxiv.org/abs/2603.11021), [`arXiv:2609.02652`](https://arxiv.org/abs/2609.02652), [`arXiv:2609.35465`](https://arxiv.org/abs/2609.35465).

No arXiv paper was found combining **16D Barnes-Wall ($BW_{16}$)** with online **KV-cache quantization**.

---

## Quick Start (Reproduce on Colab T4 or any CUDA GPU)

```bash
pip install torch transformers accelerate datasets matplotlib triton

# 1. Original V11 vs TurboQuant & outlier diagnostic (proves Layer 0 outlier effect)
python benchmarks/gpu_turboquant_vs_e8.py

# 2. BW16 vs E8 vs TurboQuant on Qwen2.5-1.5B (k2v2 / k3v2 / k3v3)
python benchmarks/gpu_lattice_bw16_vs_e8_vs_turboquant.py

# 3. 3-model x 3-seed + KIVI + Needle-in-a-Haystack
python benchmarks/gpu_step2_multimodel_niah.py

# 4. Bit-exact uint32 packer + real GPU VRAM proof (6.19x reduction)
python benchmarks/gpu_step1_uint32_vram_proof.py

# 5. Fused Triton GPU kernel (157.9x speedup, exactness & throughput)
python benchmarks/gpu_step3_triton_bw16.py
```

---

## Paper

- **Markdown version:** [`paper/research_paper.md`](paper/research_paper.md)
- **IEEE/arXiv LaTeX source (Overleaf-ready):** [`paper/main.tex`](paper/main.tex)

## Repository Structure

```text
benchmarks/
├── gpu_turboquant_vs_e8.py                 # Original V11 vs TurboQuant + Layer 0 outlier diagnostic
├── gpu_lattice_bw16_vs_e8_vs_turboquant.py # BW16 vs E8 vs TurboQuant (k2v2 / k3v2 / k3v3)
├── gpu_step1_uint32_vram_proof.py          # Bit-exact uint32 packer + real 6.19x GPU VRAM proof
├── gpu_step2_multimodel_niah.py            # 3-model x 3-seed + KIVI + Needle-in-a-Haystack
└── gpu_step3_triton_bw16.py                # Fused Triton GPU kernel (157.9x speedup)
```

*(Earlier Higman-Sims / single-shell E8 `V11` prototypes, drafts, and scratch logs were removed during cleanup and remain recoverable in git history, e.g., `git show 1588d33:src/higman_sims_quant_v11.py`.)*

## License

MIT — see [LICENSE](LICENSE), [DISCLAIMER.md](DISCLAIMER.md), and [TERMS_AND_CONDITIONS.md](TERMS_AND_CONDITIONS.md).
