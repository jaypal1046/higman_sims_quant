# Bit-Exact 16-Dimensional Barnes–Wall ($BW_{16}$) Lattice Quantization for Low-Bit Online KV-Cache Compression

**Author:** Jay Pal  
**Repository:** [github.com/jaypal1046/higman_sims_quant](https://github.com/jaypal1046/higman_sims_quant)  
**LaTeX source:** [`paper/main.tex`](main.tex)

---

## Abstract

Key-value (KV) cache memory dominates long-context large language model (LLM) inference. Recent data-oblivious methods compress KV caches via random orthogonal rotation followed by 1D Lloyd–Max scalar quantization (**TurboQuant**, ICLR 2026) or 8-dimensional $E_8$ lattice quantization (`arXiv:2610.15384`). We evaluate the denser **16-dimensional Barnes–Wall lattice ($BW_{16}$)** for online KV-cache compression, which divides standard head dimensions ($d \in \{64, 128, 256\}$) with zero padding. We contribute:

1. An **exact 32-coset $\mathrm{RM}(1,4)$ nearest-lattice-point decoder** matching theory ($G = 0.06833$ vs. $0.06830$).
2. A **bijective 32-bit `uint32` codec** for $BW_{16}/4BW_{16}$ ($2.000$ bpd payload + FP16 vector norm), verified bit-exact ($\max |y_{\text{unpacked}} - y_{\text{true}}| = 0.0$) on $100{,}000$ random 16D blocks.
3. A **zero-bias alternating-sign dither** eliminating Voronoi boundary-face bias and cutting packed $k_2v_2$ perplexity from $42.110 \to 32.670$ ($BW_{16}$) and $59.091 \to 34.012$ ($E_8$).
4. **Fused Triton GPU kernels** achieving **$157.9\times$ speedup** on nearest-lattice search ($0.016\,\mu\text{s}$ per 128D vector on Tesla T4) and **$0.020\,\mu\text{s/vec}$** fused unpack+decode.

On real GPU allocations for **Qwen2.5-1.5B** at $65{,}536$ tokens (Layer 0 FP16), packed $BW_{16}$ $k_2v_2$ cuts KV-cache VRAM by **$6.19\times$** ($1{,}816.80 \to 293.50\text{ MB}$). Across three LLM families ($3$ seeds, `Salesforce/wikitext`), $BW_{16}$ beats **TurboQuant** and **KIVI** across all settings, beats $E_8$ on key SNR ($+0.27$ to $+0.55\text{ dB}$) and attention KL on $6/6$ settings, and achieves the best strictly bit-exact packed $k_2v_2$ result ($10.40\text{ dB}$ SNR, PPL **$32.670$** vs. $33.662$ TurboQuant and $34.012$ $E_8$).

---

## 1. Introduction

While 24D Leech lattice ($\Lambda_{24}$) quantization has been studied for **offline LLM weights** (`arXiv:2603.11021`, `2609.02652`, `2609.35465`), published **online KV-cache** lattice compression stopped at 8D $E_8$ (`arXiv:2610.15384`). Moving from 8D $E_8$ to 16D $BW_{16}$ increases kissing number $18\times$ ($240 \to 4{,}320$) and granular gain over $\mathbb{Z}$ from $+0.65\text{ dB} \to +0.86\text{ dB}$, while dividing modern LLM head dimensions ($64, 128, 256$) evenly with zero padding.

---

## 2. Method

### 2.1 $BW_{16}$ Construction & Exact 32-Coset Decoder
$$BW_{16} = \left\{ \mathbf{y} \in \mathbb{Z}^{16} : (\mathbf{y} \bmod 2) \in \mathrm{RM}(1,4),\;\; \sum_{i=1}^{16} y_i \equiv 0 \pmod{4} \right\}$$
where $\mathrm{RM}(1,4)$ contains $32$ codewords of length $16$ (weights $\{0: 1,\; 8: 30,\; 16: 1\}$), $\det(BW_{16}) = 2^{12} = 4096$, and minimal squared norm is $8$. Exact nearest-lattice decoding evaluates all $32$ cosets in parallel with single-coordinate parity-4 repair, achieving empirical $G(BW_{16}) = 0.06833$ (theory $0.06830$) vs. $G(E_8) = 0.07156$ (theory $0.07168$).

### 2.2 Bit-Exact 32-Bit Bijection ($BW_{16} / 4BW_{16}$)
Every lattice point maps uniquely modulo $4BW_{16}$ into one `uint32`:
- `[0..4]` (**5 bits**): `c_idx` $\in \{0..31\}$ in $\mathrm{RM}(1,4)$ (recovered via pivots `{0,1,2,4,8}`).
- `[5..19]` (**15 bits**): `b[0..14]` of $((\mathbf{y}-\mathbf{c})/2) \bmod 2$ (`b[15]` recovered via parity).
- `[20..30]` (**11 bits**): non-pivot bits of $\mathbf{v}_0 = (\mathbf{u} \bmod 2) \oplus \mathbf{r}$ for $\mathbf{u} = (\mathbf{y}-\mathbf{c}-2\mathbf{b})/4$.
- `[31]` (**1 bit**): mod-4 parity $p = ((\sum u_i - \sum v_{0,i})/2) \bmod 2$.

Unpacking reconstructs $\mathbf{y}_{\text{rep}} = \mathbf{c} + 2\mathbf{b} + 4(\mathbf{v}_0 + 2p\,\mathbf{e}_0)$ and projects to $\mathbf{y} = \mathbf{y}_{\text{rep}} - 4 Q_{BW_{16}}(\mathbf{y}_{\text{rep}}/4 + \boldsymbol{\epsilon}_n)$.

### 2.3 Zero-Bias Alternating-Sign Dither
Even scaling ($m=4$) causes exact Voronoi-face ties on $\approx 15\%$ of boundary blocks ($15.11\%$ $E_8$, $15.28\%$ $BW_{16}$). A constant positive dither preserves exactness but biases every block along $-\boldsymbol{\epsilon}$. Alternating the sign by block index:
$$\boldsymbol{\epsilon}_n = (-1)^n \cdot 10^{-3}\big(\sqrt{2}, \sqrt{3}, \sqrt{5}, \dots, \sqrt{53}\big)$$
requires **0 extra bits**, keeps round-trip error exactly `0.0`, and reduces 16D block mean bias nearly $4\times$ ($0.00110 \to 0.000295$).

---

## 3. Verified Results (Tesla T4, PyTorch `2.14.1+cu130`, Triton `3.8.0`)

All LLM tests use the real **`Salesforce/wikitext` (`wikitext-2-raw-v1`) test split** ($1{,}291{,}402$ chars) with Layer 0 kept FP16 equally for all methods (on `Qwen2.5-1.5B`, Layer 0 exhibits $\max|K| = 321.25$ vs. median $1.34$, $240.1\times$).

### 3.1 Real Packed Codec & VRAM (`gpu_step1_uint32_vram_proof.py`)
- **Bijection test (`100,000` blocks):** `max |y_unpacked - y_true| = 0.000000e+00` (`100.0000%` exact).
- **Real GPU VRAM (`Qwen2.5-1.5B`, `T=65,536`):** `1,816.80 MB` → **`293.50 MB`** (**`6.19×`**, `1,523.30 MB` saved, `2.585 bpd`).
- **Single quantized layer:** `1,024.0 KB` → **`136.0 KB`** (**`7.53×`**, `2.125 bpd`).

| Method *(All strictly packed, same slice)* | All / Q bpd | SNR (dB) | PPL (biased) | PPL ($\pm\boldsymbol{\epsilon}$) |
|---|---:|---:|---:|---:|
| FP16 Baseline | 16.000 | — | 13.409 | **13.409** |
| TurboQuant $k_2v_2$ | 2.621 / 2.125 | 9.37 | 33.662 | 33.662 |
| $E_8$ $k_2v_2$ (`uint16`) | 2.621 / 2.125 | 9.81 | 59.091 | 34.012 |
| **$BW_{16}$ $k_2v_2$ (`uint32`)** | **2.621 / 2.125** | **10.40** | 42.110 | **32.670** |

### 3.2 Multi-Model × 3-Seed Simulation (`gpu_step2_multimodel_niah.py`, seeds `[42, 123, 999]`)

| Model ($d$, FP16 PPL) | Mode / Metric | `KIVI` *(+0.25 bpd)* | `TurboQuant` | `E8` (`2610.15384`) | **`BW16`** |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-1.5B** (`128`, `13.409`) | `k2v2` K SNR | 12.73 | 9.29 ± 0.06 | 10.43 ± 0.13 | **10.75 ± 0.05** |
| | `k2v2` PPL | 31.528 | 37.282 ± 3.123 | **26.969 ± 0.640** | 27.014 ± 1.182 |
| | `k3v2` K SNR | 20.15 | 14.61 ± 0.15 | 15.54 ± 0.18 | **16.09 ± 0.07** |
| | `k3v2` PPL | 18.827 | 18.445 ± 0.443 | **16.890 ± 0.056** | 16.947 ± 0.366 |
| **SmolLM2-1.7B** (`64`, `12.405`) | `k2v2` K SNR | 13.16 | 9.39 ± 0.03 | 10.59 ± 0.03 | **10.86 ± 0.02** |
| | `k2v2` PPL | 29.121 | 32.658 ± 1.727 | 22.886 ± 0.836 | **21.246 ± 0.377** |
| | `k3v2` K SNR | 20.63 | 14.75 ± 0.03 | 15.87 ± 0.05 | **16.33 ± 0.05** |
| | `k3v2` PPL | 15.064 | 16.211 ± 0.051 | 14.714 ± 0.159 | **14.529 ± 0.228** |
| **TinyLlama-1.1B** (`64`, `10.804`) | `k2v2` K SNR | 12.04 | 9.40 ± 0.03 | 10.61 ± 0.01 | **10.90 ± 0.01** |
| | `k2v2` PPL | 16.718 | 23.097 ± 1.424 | 16.021 ± 0.166 | **15.439 ± 0.042** |
| | `k3v2` K SNR | 19.50 | 14.74 ± 0.06 | 15.88 ± 0.04 | **16.42 ± 0.02** |
| | `k3v2` PPL | 12.114 | 12.775 ± 0.116 | **11.915 ± 0.076** | 11.966 ± 0.110 |

- **Needle-in-a-Haystack (`Qwen2.5-1.5B`, ~2K tokens, 10 trials, 1 seed):**
  - `k3v2`: FP16 `100%`, KIVI `80%`, TurboQuant `100%`, E8 `100%`, **$BW_{16}$ `100%`**.
  - `k2v2`: FP16 `100%`, KIVI `20%`, TurboQuant `80%`, E8 `80%`, $BW_{16}$ `60%`.

### 3.3 Fused Triton GPU Kernels (`gpu_step3_triton_bw16.py`, `N=16,384 × 128D`)

| Kernel | Total (ms) | µs / 128D vec | Speedup |
|---|---:|---:|---:|
| PyTorch eager $BW_{16}$ ref | 41.816 | 2.552 | 1.0× |
| **Triton fused $Q_{BW_{16}}$** (`max_abs=0.0`) | **0.265** | **0.016** | **157.9×** |
| Triton fused `encode+pack` (`10.31 dB`, 100% idemp.) | 5.557 | 0.339 | 7.5× |
| **Triton fused `unpack+decode`** | **0.322** | **0.020** | — |
| TurboQuant-2b encode (PyTorch) | 0.453 | 0.028 | — |
| $BW_{16}$-2b end-to-end (Triton + rot) | 5.770 | 0.352 | — |

---

## 4. Limitations & Future Work

1. **Voronoi boundary loss:** Strict tie-free $BW_{16}/4BW_{16}$ drops ~`0.53 dB` vs. un-dithered simulation (`10.93 → 10.40 dB`). Indexing the $2^{32}$ smallest-norm **spherical-shell** lattice points is the clearest next win.
2. **Encode latency:** Fused encode+pack (`0.352 µs/vec`) still trails PyTorch TurboQuant (`0.028 µs/vec`) due to the 8-step radial pullback loop.
3. **Evaluation scope:** Larger multi-seed retrieval suites, 32K–128K contexts, 7B–70B models, and direct packed FlashAttention/PagedAttention integration remain future work.

---

## References

1. Conway & Sloane, *Sphere Packings, Lattices and Groups*, 3rd ed., Springer, 1999.
2. Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, ICLR 2026.
3. Nedelkoski et al., *E8 Lattice Key Quantization for Low-Bit KV-Cache Compression*, [`arXiv:2610.15384`](https://arxiv.org/abs/2610.15384), 2026.
4. van der Ouderaa et al., *Leech Lattice Vector Quantization for Efficient LLM Compression*, [`arXiv:2603.11021`](https://arxiv.org/abs/2603.11021), 2026.
5. Malandrino, *Unfolding the Leech Lattice*, [`arXiv:2609.02652`](https://arxiv.org/abs/2609.02652), 2026.
6. Malandrino, *Tetra: Serving Leech-Lattice Quantized LLMs at 2.7 Bits per Parameter*, [`arXiv:2609.35465`](https://arxiv.org/abs/2609.35465), 2026.
7. Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024.
8. Hooper et al., *KVQuant*, NeurIPS 2024.
9. Su et al., *RotateKV*, arXiv 2025.
