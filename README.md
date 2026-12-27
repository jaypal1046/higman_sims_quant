# BW16 Lattice KV-Cache Quantization (Research Prototype)

An exact, bit-packable **16-dimensional Barnes-Wall ($BW_{16}$)** Voronoi lattice codec for low-bit online LLM KV-cache compression, with measured tradeoffs on an **NVIDIA Tesla T4 (15 GB VRAM, PyTorch 2.14.1+cu130, Triton 3.8.0)** against real LLMs and **real `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split)**.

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

*(Correction note: an earlier run printed `1,816.80 MB` / `6.19×` because `~24.8 MiB` of pre-existing tensors were not subtracted from the FP16 baseline; fixed in [`benchmarks/gpu_step1_uint32_vram_proof.py`](benchmarks/gpu_step1_uint32_vram_proof.py).)*

---

## Head-to-Head Benchmarks

### 1. Multi-Model × 3-Seed Simulation (`mean ± std`, Layer 0 FP16)
Measured in [`benchmarks/gpu_step2_multimodel_niah.py`](benchmarks/gpu_step2_multimodel_niah.py) across `seeds = [42, 123, 999]` (un-dithered Voronoi simulation).

**Honest summary:**
- **vs `KIVI` (`+0.250 bpd` metadata):** `KIVI` achieves **higher K SNR in `6/6` rows and lower KL in `5/6` rows** (`BW16` is lower on `TinyLlama k2v2`: `0.1320` vs `0.1404`); `BW16` achieves lower PPL in all `6/6` rows.
- **vs `TurboQuant`:** `BW16` wins K SNR, KL, and PPL in all `6/6` rows.
- **vs `E8` (`arXiv:2610.15384`):** `BW16` wins K SNR (`+0.27` to `+0.55 dB`) and KL in all `6/6` rows, and is a **`3–3` split on PPL**.
- **`Q bpd` by `head_dim`:** `2.125`/`2.625` on `Qwen2.5-1.5B` (`d=128`), `2.250`/`2.750` on `SmolLM2`/`TinyLlama` (`d=64`) due to `16/d` FP16 norm cost. All results reproduce from commit `b0d4279`.
- **`k3v2` vs `k2v2`:** `k3v2` is the practical operating point (`100%` NIAH); `k2v2` severely degrades PPL (`13.409 → 32.670` packed on Qwen2.5-1.5B).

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

- **Needle-in-a-Haystack (`Qwen2.5-1.5B`, ~2K tokens, 10 trials, 1 seed — too few to rank):**
  - `k3v2`: FP16 `100%` | `KIVI` `80%` | `TurboQuant` `100%` | `E8` `100%` | `BW16` `100%`
  - `k2v2`: FP16 `100%` | `KIVI` `20%` | `TurboQuant` `80%` | `E8` `80%` | `BW16` `60%`

### 2. Strictly Bit-Exact Packed `k2v2` (`1 slice, 1 seed`, Layer 0 FP16)
Reduced-bias alternating-sign dither (`±eps` per block index, 0 extra bits) cuts 16D block mean bias `3.3×` (`0.001016 → 0.000312`, not zero).

| Method | All / Q bpd | Bit-Exact Gaussian SNR | PPL (biased) | PPL (`±eps`) |
|---|---:|---:|---:|---:|
| `FP16 Baseline` | 16.000 | — | 13.409 | 13.409 |
| `TurboQuant k2v2` | 2.621 / 2.125 | 9.37 dB | 33.662 | 33.662 |
| `E8 k2v2` (`uint16`) | 2.621 / 2.125 | 9.81 dB | 59.091 | 34.012 |
| `BW16 k2v2` (`uint32`) | 2.621 / 2.125 | **10.40 dB** | 42.110 | 32.670 |

*Note: `32.670`, `33.662`, and `34.012` come from a single slice/seed and sit inside `TurboQuant`'s `±3.123` seed spread; multi-seed packed runs are needed to establish a winner. The Triton fused pack kernel with 8-step `0.88×` pullback achieves `10.31 dB` SNR (`100.0000%` idempotence).*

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

## Open Obstacles & Tradeoffs

- **Asymmetric query scoring (biggest obstacle):** Unlike `E8` (`arXiv:2610.15384`, `2^16 = 65,536`-entry LUT), `BW16` has `2^32` codewords — a flat table is infeasible. A practical kernel must either factor scoring over `RM(1,4)` cosets / sub-blocks or pay the `0.020 µs/vec` fused Triton decode cost.
- **Encode latency:** Triton fused `BW16-2b` encode (`0.352 µs/vec`) is `~12.6×` slower than PyTorch `TurboQuant-2b` (`0.028 µs/vec`).
- **SNR gap vs `E8`:** Observed `+0.27` to `+0.55 dB` exceeds asymptotic granular gain (`+0.208 dB`); overload/clipping ablation is needed to explain the rest.
- **Voronoi boundary loss:** Strict tie-free `BW16 / 4·BW16` drops ~`0.53 dB` vs un-dithered simulation (`10.93 → 10.40 dB`).

---

## Paper

- **Markdown version:** [`paper/research_paper.md`](paper/research_paper.md)
- **Single-column arXiv LaTeX (Overleaf-ready):** [`paper/main.tex`](paper/main.tex)

## Repository Structure

```text
benchmarks/
├── gpu_turboquant_vs_e8.py                 # Original V11 vs TurboQuant + Layer 0 outlier diagnostic
├── gpu_lattice_bw16_vs_e8_vs_turboquant.py # BW16 vs E8 vs TurboQuant (k2v2 / k3v2 / k3v3)
├── gpu_step1_uint32_vram_proof.py          # Bit-exact uint32 packer + exact 6.11x KV-cache proof
├── gpu_step2_multimodel_niah.py            # 3-model x 3-seed + KIVI + Needle-in-a-Haystack
├── gpu_step3_triton_bw16.py                # Fused Triton GPU kernel (~158x vs eager ref)
└── gpu_packed_vs_sim_multislice.py         # G/tie/bias diagnostics + 3-slice packed vs sim
```

*(Earlier Higman-Sims / single-shell E8 `V11` prototypes, drafts, and scratch logs remain recoverable in git history, e.g., `git show 1588d33:src/higman_sims_quant_v11.py`.)*

## License

MIT — see [LICENSE](LICENSE), [DISCLAIMER.md](DISCLAIMER.md), and [TERMS_AND_CONDITIONS.md](TERMS_AND_CONDITIONS.md).
