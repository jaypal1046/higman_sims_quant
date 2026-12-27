# An Exact, Packable 16-Dimensional Barnes–Wall ($BW_{16}$) Codec for Low-Bit Online KV-Cache Compression: Design and Measured Tradeoffs

**Author:** Jayprakash Pal  
**Repository:** [github.com/jaypal1046/higman_sims_quant](https://github.com/jaypal1046/higman_sims_quant)  
**LaTeX source:** [`paper/main.tex`](main.tex)

---

## Abstract

We design, pack, and benchmark an exact **16-dimensional Barnes–Wall ($BW_{16}$) lattice codec** for low-bit online key-value (KV) cache compression, comparing it honestly against **KIVI**, **TurboQuant** (ICLR 2026), and 8D **$E_8$** (`arXiv:2610.15384`). Because $16$ divides standard transformer head dimensions ($d \in \{64, 128, 256\}$) evenly, $BW_{16}$ requires zero padding. We contribute:

1. An **exact 32-coset $\mathrm{RM}(1,4)$ nearest-lattice-point decoder** matching theory ($G = 0.06840$ vs. $0.06830$).
2. A **bijective 32-bit `uint32` codec** for $BW_{16}/4BW_{16}$ ($2.000$ bpd payload + FP16 vector norm), verified bit-exact ($\max |y_{\text{unpacked}} - y_{\text{true}}| = 0.0$) on $100{,}000$ random 16D blocks, yielding **$6.11\times$** exact KV-cache memory reduction at $65{,}536$ tokens on Qwen2.5-1.5B with Layer 0 in FP16 ($1{,}792.00 \to 293.50\text{ MiB}$, $2.621\text{ bpd}$).
3. A **reduced-bias alternating-sign dither**: alternating the dither sign reduces block mean bias about $3.3\times$ ($0.001016 \to 0.000312$) at unchanged SNR ($10.39\text{ dB}$), but does not consistently improve perplexity across slices.
4. **Fused Triton GPU kernels** achieving $\sim 158\times$ speedup over our eager PyTorch reference for $Q_{BW_{16}}$ ($157.9\times$ and $159.2\times$ across two runs; $0.016\,\mu\text{s/vec}$) and $0.019$--$0.020\,\mu\text{s/vec}$ fused unpack+decode on Tesla T4; end-to-end encode ($0.352\,\mu\text{s/vec}$) remains **$\sim 12.6\times$ slower** than PyTorch TurboQuant-2b ($0.028\,\mu\text{s/vec}$).

Across three LLM families ($3$ seeds, `Salesforce/wikitext`, Layer 0 FP16): **$k_3v_2$** is the practically usable operating point ($100\%$ NIAH across all rotated methods vs. $80\%$ KIVI; PPL $14.529$–$16.947$), while **$k_2v_2$** degrades perplexity severely ($13.409 \to 32.670$ single-slice packed on Qwen2.5-1.5B; $60\%$ NIAH for $BW_{16}$ vs. $80\%$ for TurboQuant/$E_8$ over only $10$ single-seed trials, too few to rank methods). **KIVI achieves higher K SNR ($6/6$) and lower KL ($5/6$; $BW_{16}$ is lower on TinyLlama $k_2v_2$)** with $+0.250$ bpd extra metadata, while $BW_{16}$ achieves lower PPL ($6/6$). $BW_{16}$ beats TurboQuant on SNR, KL, and PPL ($6/6$), and **$BW_{16}$ vs. $E_8$ is a $3$–$3$ split on PPL** despite consistent $+0.27$ to $+0.55\text{ dB}$ K SNR and lower KL ($6/6$). Crucially, in a **10-slice locked-$\alpha$ paired *packed* $k_2v_2$ test** ($20{,}480$ tokens, real FP16 norms), the 3-slice packed $BW_{16}$ advantage **does not hold**: packed $E_8$ ($27.472 \pm 6.953$ biased; $27.943 \pm 6.876$ alt) achieves lower mean PPL and variance than both TurboQuant ($29.541 \pm 7.068$) and packed $BW_{16}$ ($29.794$–$33.581$), driven by severe $BW_{16}$ tail spikes on Slice 9 (up to $62.74$ vs. $32.42$ for $E_8$ and $14.88$ FP16). Reproducible from commits `b0d4279`, `8197cfa`, and `bddda00`.

---

## 1. Introduction

While 24D Leech lattice ($\Lambda_{24}$) quantization has been studied for **offline LLM weights** (`arXiv:2603.11021`, `2609.02652`, `2609.35465`), published **online KV-cache** lattice compression uses 8D $E_8$ (`arXiv:2610.15384`), which supports lookup-table query scoring over $2^{16}=65{,}536$ codewords. Moving from 8D $E_8$ to 16D $BW_{16}$ increases kissing number $18\times$ ($240 \to 4{,}320$) and asymptotic granular gain over $\mathbb{Z}$ from $+0.65\text{ dB} \to +0.86\text{ dB}$ ($+0.208\text{ dB}$ over $E_8$), while dividing modern head dimensions ($64, 128, 256$) evenly. A quick arXiv search turned up no prior $BW_{16}$ KV-cache paper, though that alone is insufficient to establish novelty.

---

## 2. Method

### 2.1 $BW_{16}$ Construction & Exact 32-Coset Decoder
$$BW_{16} = \left\{ \mathbf{y} \in \mathbb{Z}^{16} : (\mathbf{y} \bmod 2) \in \mathrm{RM}(1,4),\;\; \sum_{i=1}^{16} y_i \equiv 0 \pmod{4} \right\}$$
where $\mathrm{RM}(1,4)$ contains $32$ codewords of length $16$ (weights $\{0: 1,\; 8: 30,\; 16: 1\}$), $\det(BW_{16}) = 2^{12} = 4096$, and minimal squared norm is $8$. Exact nearest-lattice decoding evaluates all $32$ cosets in parallel with single-coordinate parity-4 repair, Empirical verification achieves $G(BW_{16}) = 0.06840$ (theory $0.06830$) vs. $G(E_8) = 0.07173$ (theory $0.07168$).

### 2.2 Bit-Exact 32-Bit Bijection ($BW_{16} / 4BW_{16}$)
Every lattice point maps uniquely modulo $4BW_{16}$ into one `uint32`:
- `[0..4]` (**5 bits**): `c_idx` $\in \{0..31\}$ in $\mathrm{RM}(1,4)$ (recovered via pivots `{0,1,2,4,8}`).
- `[5..19]` (**15 bits**): `b[0..14]` of $((\mathbf{y}-\mathbf{c})/2) \bmod 2$ (`b[15]` recovered via parity).
- `[20..30]` (**11 bits**): non-pivot bits of $\mathbf{v}_0 = (\mathbf{u} \bmod 2) \oplus \mathbf{r}$ for $\mathbf{u} = (\mathbf{y}-\mathbf{c}-2\mathbf{b})/4$.
- `[31]` (**1 bit**): mod-4 parity $p = ((\sum u_i - \sum v_{0,i})/2) \bmod 2$.

Unpacking reconstructs $\mathbf{y}_{\text{rep}} = \mathbf{c} + 2\mathbf{b} + 4(\mathbf{v}_0 + 2p\,\mathbf{e}_0)$ and projects to $\mathbf{y} = \mathbf{y}_{\text{rep}} - 4 Q_{BW_{16}}(\mathbf{y}_{\text{rep}}/4 + \boldsymbol{\epsilon}_n)$.

### 2.3 Reduced-Bias Alternating-Sign Dither
Even scaling ($m=4$) creates exact Voronoi-face ties on $\approx 15$–$16\%$ of boundary blocks ($15.09\%$ $E_8$, $16.18\%$ $BW_{16}$). A constant positive dither preserves exactness but biases every block along $-\boldsymbol{\epsilon}$. Alternating the sign by block index:
$$\boldsymbol{\epsilon}_n = (-1)^n \cdot 10^{-3}\big(\sqrt{2}, \sqrt{3}, \sqrt{5}, \dots, \sqrt{53}\big)$$
requires **0 extra bits** and keeps round-trip error exactly `0.0`. Alternating the dither sign reduces block mean bias about $3.3\times$ ($0.001016 \to 0.000312$) at unchanged SNR ($10.39\text{ dB}$), but does not consistently improve perplexity across slices (see Section 3.2c).

---

## 3. Verified Results (Tesla T4, PyTorch `2.14.1+cu130`, Triton `3.8.0`)

All LLM tests use the real **`Salesforce/wikitext` (`wikitext-2-raw-v1`) test split** ($1{,}291{,}402$ chars) with Layer 0 kept FP16 equally for all methods (on `Qwen2.5-1.5B`, Layer 0 exhibits $\max|K| = 321.25$ vs. median $1.34$, $240.1\times$).

### 3.1 Multi-Model × 3-Seed Simulation (`gpu_step2_multimodel_niah.py`, commit `b0d4279`, seeds `[42, 123, 999]`)

Note: Quantized-layer **Q bpd** is `2.125`/`2.625` on `Qwen2.5-1.5B` (`d=128`) and `2.250`/`2.750` on `SmolLM2-1.7B` and `TinyLlama-1.1B` (`d=64`) because the FP16 vector norm costs `16/d` bpd. **KIVI achieves higher K SNR in `6/6` rows and lower attention KL in `5/6` rows** (`BW16` is lower on `TinyLlama k2v2`: `0.1320` vs `0.1404`), using `+0.250` bpd extra metadata. Evaluation slice: `tokens[:, 512:2560]`.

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

### 3.1b Synthetic Gaussian & Single-Model `k3v3` (`gpu_lattice_bw16_vs_e8_vs_turboquant.py`, slice `tokens[:, 1024:3072]`, FP16 `13.081`)

| Result | `TurboQuant` | `E8` | **`BW16`** |
|---|---:|---:|---:|
| Gaussian SNR, 2-bit (`2.125 bpd`) | 9.36 dB | 10.54 dB | **10.93 dB** |
| Gaussian SNR, 3-bit (`3.125 bpd`) | 14.69 dB | 15.73 dB | **16.17 dB** |
| Overload rate, 2-bit | 0.00% | **23.69%** | 32.26% |
| Overload rate, 3-bit | 0.00% | **7.86%** | 8.73% |
| Qwen2.5-1.5B `k3v3` PPL (`FP16 = 13.081`)* | 16.076 | **15.079** | 15.705 |

*\*Different token slice (`tokens[:, 1024:3072]`) than Table 3.1 (`tokens[:, 512:2560]`, FP16 `13.409`); do not mix PPL across tables.*

- **Needle-in-a-Haystack (`Qwen2.5-1.5B`, ~2K tokens, 10 trials, 1 seed — too few to rank):**
  - `k3v2`: FP16 `100%`, KIVI `80%`, TurboQuant `100%`, $E_8$ `100%`, $BW_{16}$ `100%`.
  - `k2v2`: FP16 `100%`, KIVI `20%`, TurboQuant `80%`, $E_8$ `80%`, $BW_{16}$ `60%`.

### 3.2 Real Packed Codec & Corrected Memory Savings (`gpu_step1_uint32_vram_proof.py`)
- **Bijection test (`100,000` blocks):** `max |y_unpacked - y_true| = 0.000000e+00` (`100.0000%` exact).
- **Exact GPU KV-cache size (`Qwen2.5-1.5B`, `T=65,536`, Layer 0 FP16):**
  - FP16: `28 × 2 × 2 × 65,536 × 128 × 2 B =` **`1,792.00 MiB`** (`16.000 bpd`).
  - $BW_{16}$ `k2v2` + L0 FP16: `64.00 + 27 × 8.50 =` **`293.50 MiB`** (`2.621 bpd`).
  - **Exact reduction: `6.11×`** (`1,498.50 MiB` saved). *(Correction: initial script output reported `1,816.80 MB` / `6.19×` because `~24.8 MiB` of pre-existing tensors from the bijection test were not subtracted from the FP16 baseline; fixed in `gpu_step1_uint32_vram_proof.py`.)*
- **Single quantized layer:** `1,024.0 KB` → **`136.0 KB`** (**`7.53×`**, `2.125 bpd`).

| Method *(All strictly packed, 1 slice, 1 seed)* | All / Q bpd | SNR (dB) | PPL (biased) | PPL ($\pm\boldsymbol{\epsilon}$) |
|---|---:|---:|---:|---:|
| FP16 Baseline | 16.000 | — | 13.409 | 13.409 |
| TurboQuant $k_2v_2$ | 2.621 / 2.125 | 9.37 | 33.662 | 33.662 |
| $E_8$ $k_2v_2$ (`uint16`) | 2.621 / 2.125 | 9.81 | 59.091 | 34.012 |
| $BW_{16}$ $k_2v_2$ (`uint32`) | 2.621 / 2.125 | **10.40** | 42.110 | 32.670 |

*Note: `32.670`, `33.662`, and `34.012` above are from a single slice/seed. See Section 3.2b for the full 3-slice packed-vs-simulated test.*

### 3.2b Diagnostics & 3-Slice Packed-vs-Simulated Test (`gpu_packed_vs_sim_multislice.py`, commit `8197cfa`)
- **Empirical second moments (T4):** $G(E_8) = 0.07173$ (theory $0.07168$, $+0.651\text{ dB}$ vs $\mathbb{Z}$); $G(BW_{16}) = 0.06840$ (theory $0.06830$, $+0.858\text{ dB}$ vs $\mathbb{Z}$).
- **Voronoi boundary tie rates (T4):** `E8 15.09%`, `BW16 16.18%`.
- **16D block mean bias (T4, `10.39 dB`):** biased `+eps` `0.001016` → alternating `±eps` `0.000312` (`3.3×` lower).

| Method (`Qwen2.5-1.5B`, Layer 0 FP16) | S1 `[512:2560]` | S2 `[2560:4608]` | S3 `[4608:6656]` | Mean ± Std |
|---|---:|---:|---:|---:|
| FP16 Baseline | 13.409 | 16.360 | 16.405 | 15.391 ± 1.402 |
| TurboQuant `k2v2` | 33.662 | 40.834 | 38.547 | 37.681 ± 2.991 |
| `E8 k2v2` sim (un-dithered) | 25.505 | 30.802 | 29.169 | 28.492 ± 2.215 |
| `E8 k2v2` packed biased (`+eps`) | 59.091 | 44.925 | 40.403 | 48.140 ± 7.961 |
| `E8 k2v2` packed alt (`±eps`) | 34.012 | 51.690 | 37.537 | 41.080 ± 7.639 |
| `BW16 k2v2` sim (un-dithered) | 26.683 | 30.287 | 29.654 | 28.875 ± 1.571 |
| `BW16 k2v2` packed biased (`+eps`) | 33.723 | **33.692** | **33.762** | **33.725 ± 0.029** |
| `BW16 k2v2` packed alt (`±eps`) | **33.244** | 35.431 | 34.370 | 34.348 ± 0.893 |

**3-slice note:** The 3-slice packed `BW16` advantage above did **not** hold up on 10 slices with locked $\alpha$ and FP16 norms (Section 3.2c). It also exposed an apparent Slice 1 discrepancy for `BW16` between Step 1 (`42.110` biased / `32.670` alt) and Check 5 (`33.723` biased / `33.244` alt), caused by $\alpha$/Wiener drift (`sub[:1024]`: `a=19.0273, w≈1.02` + FP16 norms vs. `sub[:2048]`: `a=18.0000, w≈0.989` for biased K/V + FP32 norms).

### 3.2c 10-Slice Locked-$\alpha$ Paired Test (`gpu_packed_10slice_paired.py`, commit `bddda00`)
All codecs use real FP16 norms and the exact same 10 non-overlapping 2048-token `Salesforce/wikitext` slices (`20,480` tokens). Locking $\alpha$ reproduces Slice 1 cleanly: `a=19.0273` gives `43.89` biased / `32.47` alt (matching Step 1's `42.110` / `32.670`), while `a=18.0000` gives `32.10` biased / `32.20` alt (matching Check 5's `33.723` / `33.244`).

| Method ($\alpha$, K Gauss SNR) | S1 | S9 (outlier) | Mean ± Std (10 slices) | Min | Max |
|---|---:|---:|---:|---:|---:|
| FP16 Baseline | 13.41 | 14.88 | 12.324 ± 3.049 | 7.28 | 16.40 |
| `TurboQuant k2v2` (`9.37 dB`) | 33.93 | 32.65 | 29.541 ± 7.068 | 17.48 | 39.29 |
| `E8 sim` (`11.00`, `10.51 dB`) | 28.51 | **27.14** | **23.716 ± 5.710** | 14.79 | 31.57 |
| `E8 biased +eps` (`11.00`, `9.83 dB`) | **30.98** | **31.81** | **27.472 ± 6.953** | 16.92 | 39.01 |
| `E8 alt ±eps` (`11.00`, `9.82 dB`) | 33.15 | 32.42 | 27.943 ± 6.876 | 17.24 | 38.98 |
| `BW16 sim` (`19.03`, `10.94 dB`) | **27.33** | 44.50 | 25.243 ± 8.433 | 14.42 | 44.50 |
| `BW16 biased +eps` (`18.00`, `10.41 dB`) | 32.10 | 45.83 | 29.794 ± 8.634 | 16.85 | 45.83 |
| `BW16 alt ±eps` (`18.00`, `10.40 dB`) | 32.20 | 59.17 | 32.871 ± 10.436 | 18.33 | 59.17 |
| `BW16 biased +eps` (`19.03`, `10.40 dB`) | 43.89 | 62.74 | 33.581 ± 12.809 | 16.21 | 62.74 |
| `BW16 alt ±eps` (`19.03`, `10.40 dB`) | 32.47 | 59.66 | 31.166 ± 10.922 | 16.93 | 59.66 |

**Paired per-slice differences (A − B; negative = A lower PPL):**
- `BW16 alt (18.0)` − `TQ k2v2`: `+3.331 ± 8.712` (A wins `5/10`); `(19.03)`: `+1.625 ± 9.132` (`6/10`).
- `BW16 alt (18.0)` − `E8 alt`: `+4.929 ± 8.375` (`4/10`); `(19.03)`: `+3.223 ± 8.545` (`3/10`).
- `BW16 biased (18.0)` − `E8 biased`: `+2.322 ± 4.482` (`4/10`).
- `BW16 biased` − `BW16 alt`: `-3.077 ± 5.268` (biased wins `7/10`) at `18.0`; `+2.415 ± 5.554` (`5/10`) at `19.03`.
- `E8 alt` − `E8 biased`: `+0.471 ± 0.753` (`5/10`).
- `BW16 sim` − `E8 sim`: `+1.527 ± 5.368` (`BW16` wins `7/10` slices, loses mean due to S9 `44.50`).
- `BW16 alt` − `BW16 sim`: `+7.629 ± 4.083` (`0/10`) at `18.0`; `+5.923 ± 3.581` (`0/10`) at `19.03`.

### 3.3 Fused Triton GPU Kernels (`gpu_step3_triton_bw16.py`, `N=16,384 × 128D`)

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

1. **Asymmetric query scoring without a $2^{32}$ LUT (biggest obstacle):** `E8` (`arXiv:2610.15384`) precomputes query dot products with all $65{,}536$ codewords to avoid dequantization. A flat $2^{32}$ table for $BW_{16}$ is infeasible; a practical attention kernel must either factor scoring across the $32$ $\mathrm{RM}(1,4)$ cosets / two 8D sub-blocks or pay the `0.020 µs/vec` fused Triton decode cost.
2. **`k2v2` quality loss & S9 tail spikes:** On `Qwen2.5-1.5B`, `k2v2` degrades PPL severely (`k3v2` is far more usable). In the 10-slice test, `BW16` spikes sharply on S9 (`44.50` sim, up to `62.74` packed vs `27.14–32.42` for `E8`). An unverified plausible hypothesis is `BW16`'s higher 2-bit overload rate (`32.26%` vs `23.69%` for `E8`) triggering more aggressive pullback/zeroing fallbacks.
3. **Why `+0.27` to `+0.55 dB` over $E_8$?** High-rate granular gain is only `+0.208 dB`; low-rate shaping gain and overload/pullback distortion likely explain the rest, requiring an explicit ablation.
4. **Encode latency & speedup framing:** `157.9×` is vs. our eager PyTorch reference; end-to-end encode (`0.352 µs/vec`) remains `~12.6×` slower than PyTorch TurboQuant-2b (`0.028 µs/vec`).
5. **Statistical power & novelty:** Multi-seed packed runs, larger NIAH suites, longer contexts (32K–128K), and larger models (7B–70B) remain open. Absence of arXiv hits alone does not establish novelty.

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
