# An Exact, Packable 16-Dimensional Barnes–Wall ($BW_{16}$) Codec for Low-Bit Online KV-Cache Compression: Design and Measured Tradeoffs

**Author:** Jayprakash Pal  
**Repository:** [github.com/jaypal1046/higman_sims_quant](https://github.com/jaypal1046/higman_sims_quant)  
**LaTeX source:** [`paper/main.tex`](main.tex) | **Corrections & notes:** [`CHANGELOG.md`](../CHANGELOG.md)

---

## Abstract

We design, pack, and benchmark an exact **16-dimensional Barnes–Wall ($BW_{16}$) lattice codec** for low-bit online key-value (KV) cache compression, comparing it against **KIVI**, **TurboQuant** (ICLR 2026), and 8D **$E_8$** (`arXiv:2610.15384`) as a careful tradeoff and negative-result study. Because $16$ divides standard transformer head dimensions ($d \in \{64, 128, 256\}$) evenly, $BW_{16}$ requires zero padding. We implement:

1. An **exact 32-coset $\mathrm{RM}(1,4)$ nearest-lattice-point decoder** matching theory ($G = 0.06840$ vs. $0.06830$).
2. A **bijective 32-bit `uint32` codec** for $BW_{16}/4BW_{16}$ ($2.000$ bpd payload + FP16 vector norm), verified bit-exact ($\max |y_{\text{unpacked}} - y_{\text{true}}| = 0.0$) on $100{,}000$ random 16D blocks, yielding **$6.11\times$** exact KV-cache memory reduction at $65{,}536$ tokens on Qwen2.5-1.5B with Layer 0 in FP16 ($1{,}792.00 \to 293.50\text{ MiB}$, $2.621\text{ bpd}$).
3. An **alternating-sign dither**: alternating the dither sign reduces block mean bias about $3.3\times$ ($0.001016 \to 0.000312$) at unchanged SNR ($10.39\text{ dB}$), but does not consistently improve perplexity across slices.
4. **Fused Triton GPU kernels** achieving $\sim 158\times$ speedup over our eager PyTorch reference for $Q_{BW_{16}}$ ($157.9\times$ and $159.2\times$ across two runs; $0.016\,\mu\text{s/vec}$) and $0.019$--$0.020\,\mu\text{s/vec}$ fused unpack+decode on Tesla T4; end-to-end encode ($0.352\,\mu\text{s/vec}$) remains **$\sim 12.6\times$ slower** than PyTorch TurboQuant-2b ($0.028\,\mu\text{s/vec}$).

In **un-dithered simulation** across three LLM families ($3$ seeds, `Salesforce/wikitext`, Layer 0 FP16): **$k_3v_2$** is the practically usable operating point ($100\%$ NIAH across all rotated methods vs. $80\%$ KIVI; $BW_{16}$ PPL **$11.966$–$16.947$**), while **$k_2v_2$** degrades perplexity substantially. Across $6/6$ simulated cells, **KIVI achieves higher K SNR ($6/6$) and lower KL ($5/6$; $BW_{16}$ is lower on TinyLlama $k_2v_2$)** with $+0.250$ bpd extra metadata, while $BW_{16}$ achieves lower simulated PPL ($6/6$). In simulation, $BW_{16}$ beats TurboQuant on SNR, KL, and PPL ($6/6$), and splits **$3$–$3$ with $E_8$ on PPL** despite $+0.27$ to $+0.55\text{ dB}$ K SNR and lower KL ($6/6$). In a **10-slice locked-$\alpha$ paired *packed* $k_2v_2$ evaluation** ($20{,}480$ tokens, real FP16 norms), packed $E_8$ clearly beats TurboQuant ($t = -3.80$ biased, $-2.86$ alt; $9/10$ slices) and had lower mean perplexity than every packed $BW_{16}$ configuration ($27.472$–$27.943$ vs. $29.794$–$33.581$), though these paired differences were not clearly distinguishable from zero over 10 slices ($t \approx 1.13$–$1.77$, $df=9$). **$BW_{16}$ showed no packed advantage.**

---

## 1. Introduction

While 24D Leech lattice ($\Lambda_{24}$) quantization has been studied for **offline LLM weights** (`arXiv:2603.11021`, `2609.02652`, `2609.35465`), published **online KV-cache** lattice compression uses 8D $E_8$ (`arXiv:2610.15384`), which supports lookup-table query scoring over $2^{16}=65{,}536$ codewords. Moving from 8D $E_8$ to 16D $BW_{16}$ increases kissing number $18\times$ ($240 \to 4{,}320$) and asymptotic granular gain over $\mathbb{Z}$ from $+0.65\text{ dB} \to +0.86\text{ dB}$ ($+0.208\text{ dB}$ over $E_8$), while dividing modern head dimensions ($64, 128, 256$) evenly. A quick arXiv search turned up no prior $BW_{16}$ KV-cache paper, though that alone is insufficient to establish novelty.

---

## 2. Method

### 2.1 $BW_{16}$ Construction & Exact 32-Coset Decoder
$$BW_{16} = \left\{ \mathbf{y} \in \mathbb{Z}^{16} : (\mathbf{y} \bmod 2) \in \mathrm{RM}(1,4),\;\; \sum_{i=1}^{16} y_i \equiv 0 \pmod{4} \right\}$$
where $\mathrm{RM}(1,4)$ contains $32$ codewords of length $16$ (weights $\{0: 1,\; 8: 30,\; 16: 1\}$), $\det(BW_{16}) = 2^{12} = 4096$, and minimal squared norm is $8$. Exact nearest-lattice decoding evaluates all $32$ cosets in parallel with single-coordinate parity-4 repair. Empirical verification achieves $G(BW_{16}) = 0.06840$ (theory $0.06830$) vs. $G(E_8) = 0.07173$ (theory $0.07168$).

### 2.2 Radial Gain $\alpha$ and Wiener Shrinkage Factor $w$
Each rotated unit-sphere block $\mathbf{s}$ is scaled by a global gain $\alpha > 0$ prior to lattice quantization, $\mathbf{z} = Q_\Lambda(\alpha\,\mathbf{s})$, balancing granular error (favors larger $\alpha$) against Voronoi overload ($Q_\Lambda(\mathbf{z}/m + \boldsymbol{\epsilon}) \neq \mathbf{0}$; favors smaller $\alpha$). Overloaded blocks are pulled back radially along $\mathbf{s}$ and zeroed if still outside $\mathcal{V}(m\Lambda)$. Three pullback schedules exist in this repository: Python simulation uses `0.88×` for `12` steps, Python packed evaluation uses `0.92×` for `14` steps, and the fused Triton `encode+pack` kernel uses `0.88×` for `8` steps. In preliminary scripts, $\alpha$ was chosen by grid search maximizing Gaussian SNR on $256$ synthetic rotated unit-sphere vectors (seed `999`; first `1,024` or `2,048` blocks). In the primary 10-slice benchmark, $\alpha$ is **locked identically** across biased and alternating modes (`E8: 11.0`; `BW16: 18.0` and `19.0273`).

Reconstruction multiplies $\hat{\mathbf{s}} = \mathbf{z}/\alpha$ by the global MMSE Wiener scalar estimated on a fixed synthetic unit-sphere batch (`512 × 128`, first `4,096` blocks, seed `999`):
$$w = \frac{\sum_j \langle \mathbf{s}_j, \hat{\mathbf{s}}_j \rangle}{\sum_j \|\hat{\mathbf{s}}_j\|_2^2 + 10^{-12}}.$$
For reference (`K` seed `42`): `E8 sim w=0.97026`, `biased/alt w=1.00715/1.00790`; `BW16 sim w=0.98491`, `biased/alt (18.0) w=0.98434/0.98525`, `biased/alt (19.0273) w=1.01808/1.01939`.

### 2.3 Bit-Exact 32-Bit Bijection ($BW_{16} / 4BW_{16}$)
Every lattice point maps uniquely modulo $4BW_{16}$ into one `uint32`:
- `[0..4]` (**5 bits**): `c_idx` $\in \{0..31\}$ in $\mathrm{RM}(1,4)$ (recovered via pivots `{0,1,2,4,8}`).
- `[5..19]` (**15 bits**): `b[0..14]` of $((\mathbf{y}-\mathbf{c})/2) \bmod 2$ (`b[15]` recovered via parity).
- `[20..30]` (**11 bits**): non-pivot bits of $\mathbf{v}_0 = (\mathbf{u} \bmod 2) \oplus \mathbf{r}$ for $\mathbf{u} = (\mathbf{y}-\mathbf{c}-2\mathbf{b})/4$.
- `[31]` (**1 bit**): mod-4 parity $p = ((\sum u_i - \sum v_{0,i})/2) \bmod 2$.

Unpacking reconstructs $\mathbf{y}_{\text{rep}} = \mathbf{c} + 2\mathbf{b} + 4(\mathbf{v}_0 + 2p\,\mathbf{e}_0)$ and projects to $\mathbf{y} = \mathbf{y}_{\text{rep}} - 4 Q_{BW_{16}}(\mathbf{y}_{\text{rep}}/4 + \boldsymbol{\epsilon}_n)$.

### 2.4 Alternating-Sign Dither
Even scaling ($m=4$) creates exact Voronoi-face ties on $\approx 15$–$16\%$ of boundary blocks ($15.09\%$ $E_8$, $16.18\%$ $BW_{16}$). A constant positive dither preserves exactness but biases every block along $-\boldsymbol{\epsilon}$. Alternating the sign by block index:
$$\boldsymbol{\epsilon}_n = (-1)^n \cdot 10^{-3}\big(\sqrt{2}, \sqrt{3}, \sqrt{5}, \dots, \sqrt{53}\big)$$
requires **0 extra bits** and keeps round-trip error exactly `0.0`. Alternating the dither sign reduces block mean bias about $3.3\times$ ($0.001016 \to 0.000312$) at unchanged SNR ($10.39\text{ dB}$), but does not consistently improve perplexity across slices (Section 3.3).

---

## 3. Verified Results (Tesla T4, PyTorch `2.14.1+cu130`, Triton `3.8.0`)

All LLM tests use the real **`Salesforce/wikitext` (`wikitext-2-raw-v1`) test split** ($1{,}291{,}402$ chars) with Layer 0 kept FP16 equally for all methods (on `Qwen2.5-1.5B`, Layer 0 exhibits $\max|K| = 321.25$ vs. median $1.34$, $240.1\times$).

### 3.1 Multi-Model × 3-Seed *Simulated* Evaluation (`b0d4279`, seeds `[42, 123, 999]`)

Un-dithered Voronoi simulation on `tokens[:, 512:2560]`. Quantized-layer **Q bpd** is `2.125`/`2.625` on `Qwen2.5-1.5B` (`d=128`) and `2.250`/`2.750` on `SmolLM2`/`TinyLlama` (`d=64`). All `6/6` wins below are **simulated** only.

| Model ($d$, FP16 PPL) | Metric | `KIVI` (1 run, +0.250 bpd) | `TurboQuant` | `E8` (`2610.15384`) | **`BW16`** |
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

- **Needle-in-a-Haystack (`Qwen2.5-1.5B`, ~2K tokens, 10 trials, 1 seed — too few to rank):** `k3v2`: FP16 `100%`, KIVI `80%`, TQ/$E_8$/$BW_{16}$ `100%`; `k2v2`: FP16 `100%`, KIVI `20%`, TQ `80%`, $E_8$ `80%`, $BW_{16}$ `60%`.

### 3.2 Synthetic Gaussian & Single-Model `k3v3` (`tokens[:, 1024:3072]`, FP16 `13.081`)

| Result | `TurboQuant` | `E8` | **`BW16`** |
|---|---:|---:|---:|
| Gaussian SNR, 2-bit (`2.125 bpd`) | 9.36 dB | 10.54 dB | **10.93 dB** |
| Gaussian SNR, 3-bit (`3.125 bpd`) | 14.69 dB | 15.73 dB | **16.17 dB** |
| Overload rate, 2-bit | 0.00% | **23.69%** | 32.26% |
| Overload rate, 3-bit | 0.00% | **7.86%** | 8.73% |
| Qwen2.5-1.5B `k3v3` PPL (`FP16 = 13.081`)* | 16.076 | **15.079** | 15.705 |

*\*Different token slice than Table 3.1 (`FP16 = 13.409`); do not mix PPL across tables.*

### 3.3 Exact Memory Savings & Primary 10-Slice Packed Evaluation (`bddda00`)
- **Bijection test (`100,000` blocks):** `max |y_unpacked - y_true| = 0.000000e+00` (`100.0000%` exact).
- **Exact GPU KV-cache size (`Qwen2.5-1.5B`, `T=65,536`, Layer 0 FP16):** **`1,792.00 MiB → 293.50 MiB`** (**`6.11×`**, `1,498.50 MiB` saved, `2.621 bpd`); single layer: `1,024.0 KB → 136.0 KB` (**`7.53×`**, `2.125 bpd`). *(Baseline correction note in [`CHANGELOG.md`](../CHANGELOG.md).)*

**All 10 non-overlapping 2048-token `Salesforce/wikitext` slices (`20,480` tokens, real FP16 norms, Layer 0 FP16; simulated and packed rows bolded separately):**

| Method ($\alpha$, K SNR) | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | S10 | Mean ± Std (10) | No-S9 Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 Baseline | 13.41 | 16.36 | 16.40 | 11.29 | 13.42 | 7.28 | 7.77 | 10.36 | 14.88 | 12.06 | 12.324 ± 3.049 | 12.039 |
| `TQ k2v2` (`9.37`) | 33.93 | 39.29 | 38.50 | 27.22 | 34.75 | 20.54 | 17.48 | 24.07 | 32.65 | 26.97 | 29.541 ± 7.068 | 29.194 |
| `E8 sim` (`11.0`, `10.51`) | 28.51 | 31.57 | **30.13** | 20.87 | 26.82 | 15.24 | **14.79** | 19.45 | **27.14** | 22.64 | **23.716 ± 5.710** | 23.336 |
| `E8 biased` (`11.0`, `9.83`) | **30.98** | 35.35 | 39.01 | **24.64** | 29.93 | 17.40 | 16.92 | 22.03 | **31.81** | 26.64 | **27.472 ± 6.953** | **26.989** |
| `E8 alt` (`11.0`, `9.82`) | 33.15 | 35.22 | 38.98 | 25.89 | **29.74** | 18.41 | 17.24 | 21.96 | 32.42 | 26.40 | 27.943 ± 6.876 | 27.443 |
| `BW16 sim` (`19.03`, `10.94`) | **27.33** | **30.76** | 31.63 | **20.30** | **25.68** | **14.42** | 16.58 | **18.99** | 44.50 | **22.23** | 25.243 ± 8.433 | **23.102** |
| `BW16 biased` (`18.0`, `10.41`) | 32.10 | 33.79 | 38.33 | 27.36 | 30.11 | 16.90 | **16.85** | 23.32 | 45.83 | 33.35 | 29.794 ± 8.634 | 28.012 |
| `BW16 alt` (`18.0`, `10.40`) | 32.20 | 33.89 | 36.13 | 27.12 | 36.39 | 18.33 | 22.01 | 33.72 | 59.17 | 29.76 | 32.871 ± 10.436 | 29.950 |
| `BW16 biased` (`19.03`, `10.40`) | 43.89 | **32.51** | 38.53 | 25.59 | 36.66 | **16.21** | 35.97 | **20.70** | 62.74 | **23.00** | 33.581 ± 12.809 | 30.340 |
| `BW16 alt` (`19.03`, `10.40`) | 32.47 | 35.94 | **34.18** | 27.44 | 29.87 | 16.93 | 25.05 | 22.14 | 59.66 | 27.98 | 31.166 ± 10.922 | 28.000 |

**Paired per-slice differences (A − B; negative = A lower PPL; `±` = population SD, `ddof=0`; paired `t` uses sample SD, `df=9`, critical `≈ 2.26`):**
- **`E8` vs. `TQ`:** `E8 biased − TQ = -2.069 ± 1.635` (**`t=-3.80`**, **`9/10`** wins); `E8 alt − TQ = -1.599 ± 1.677` (**`t=-2.86`**, **`9/10`**); `E8 sim − TQ = -5.824 ± 1.698` (`10/10`).
- **Packed `BW16` vs. packed `E8` (all 10 slices):** `BW16 biased (18.0) − E8 biased = +2.322 ± 4.482` (`t=+1.55`, `4/10`); `BW16 alt (18.0) − E8 alt = +4.929 ± 8.375` (`t=+1.77`, `4/10`); `BW16 biased (19.03) − E8 biased = +6.109 ± 10.881` (`t=+1.68`, `5/10`); `BW16 alt (19.03) − E8 alt = +3.223 ± 8.545` (`t=+1.13`, `3/10`). None reach `|t| > 2.26`.
- **Simulated-to-packed gap (same `α`; mixes packing, dither, and pullback schedule `0.88×`/12 vs `0.92×`/14):** `BW16 alt (19.03) − BW16 sim (19.03) = +5.923 ± 3.581` (`0/10`); `BW16 biased (19.03) − BW16 sim (19.03) = +8.338 ± 7.026` (`0/10`). Compare `E8 biased − E8 sim = +3.755 ± 1.892` (`0/10`), `E8 alt − E8 sim = +4.225 ± 1.810` (`0/10`).
- **Alternating vs. biased dither:** `BW16 biased − alt = -3.077 ± 5.268` (biased wins `7/10`) at `18.0`, `+2.415 ± 5.554` (`5/10`) at `19.03`; `E8 alt − biased = +0.471 ± 0.753` (`5/10`).
- **No-S9 sensitivity check (keeping S9 in the main result):** Without S9, `BW16 sim` edges out `E8 sim` (`-0.233 ± 1.038`, `7/9`). **S9 is not the whole packed gap:** packed `BW16` still trails packed `E8` by `+1.023 ± 2.336` (`biased 18.0`), `+2.507 ± 4.376` (`alt 18.0`), `+3.351 ± 7.449` (`biased 19.03`), and `+0.557 ± 3.151` (`alt 19.03`).
- **`α` sensitivity vs. Gaussian SNR:** On S1, biased `BW16` shifts from `43.89` (`α=19.0273`) to `32.10` (`α=18.0000`) while Gaussian SNR barely changes (`10.40` vs. `10.41 dB`). Gaussian SNR alone is a poor guide to LLM PPL here.

### 3.4 Fused Triton GPU Kernels (`gpu_step3_triton_bw16.py`, `N=16,384 × 128D`)

| Kernel | Total (ms) | µs / 128D vec | Speedup vs. eager |
|---|---:|---:|---:|
| PyTorch eager $BW_{16}$ ref | 41.816 | 2.552 | 1.0× |
| Triton fused $Q_{BW_{16}}$ (`max_abs=0.0`) | **0.265** | **0.016** | 157.9× |
| Triton fused `encode+pack` (`10.31 dB`, 100% idemp.) | 5.557 | 0.339 | 7.5× |
| Triton fused `unpack+decode` | **0.322** | **0.020** | — |
| TurboQuant-2b encode (PyTorch) | 0.453 | 0.028 | — |
| $BW_{16}$-2b end-to-end (Triton + rot) | 5.770 | 0.352 | — |

---

## 4. Open Obstacles & Limitations

1. **Asymmetric query scoring without a $2^{32}$ LUT (biggest obstacle):** `E8` (`arXiv:2610.15384`) precomputes query dot products with all $65{,}536$ codewords. A flat $2^{32}$ table for $BW_{16}$ is infeasible; a practical kernel must either factor scoring or pay the `0.020 µs/vec` fused Triton decode cost.
2. **Slice 9 spike appears even in simulation:** `BW16 sim` spikes to `44.50` on S9 (vs. `27.14` for `E8 sim`), so packing alone cannot explain it. The next diagnostic should record per-layer overload, pullback, and zero-fallback counts on S9 for both `BW16 sim` and `E8 sim`.
3. **Why `+0.27` to `+0.55 dB` simulated SNR over $E_8$?** High-rate granular gain is only `+0.208 dB`; low-rate shaping gain and overload distortion likely explain the rest.
4. **Encode latency:** End-to-end Triton encode (`0.352 µs/vec`) remains `~12.6×` slower than PyTorch TurboQuant-2b (`0.028 µs/vec`), likely due in part to the `8`-step `0.88×` pullback loop.
5. **Statistical power & novelty:** Multi-seed packed `k3v2`, longer contexts (32K–128K), and larger models (7B–70B) remain open. Absence of arXiv hits alone does not establish novelty.

---

## Appendix A: Archived Exploratory Packed Runs

| Method | 1-Slice (biased / alt) | 3-Slice Mean (`[512:6656]`, FP32 norms) |
|---|---:|---:|
| FP16 Baseline | 13.409 | 15.391 ± 1.402 |
| `TurboQuant k2v2` | 33.662 | 37.681 ± 2.991 |
| `E8 sim` (un-dithered) | — | 28.492 ± 2.215 |
| `E8 packed` (biased / alt) | 59.091 / 34.012 | 48.140 ± 7.961 / 41.080 ± 7.639 |
| `BW16 sim` (un-dithered) | — | 28.875 ± 1.571 |
| `BW16 packed` (biased / alt) | 42.110 / 32.670 | 33.725 ± 0.029 / 34.348 ± 0.893 |

*See [`CHANGELOG.md`](../CHANGELOG.md) for the exact `α`/norm differences behind the Slice 1 shift.*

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
