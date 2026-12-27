"""
Step 4 Verification:
  1. Explicit 48-bit (uint32 + uint16) bijection for BW16 / 8*BW16 (3.000 bpd payload)
     verified bit-exact (max err = 0.0) over 100,000 random 16D blocks + uniform hi16 coverage.
  2. Real GPU VRAM proof for Qwen2.5-1.5B k3v2 (Layer 0 FP16, T=65,536 tokens).
  3. Fair synthetic k3 alpha sweep (overload %, Wiener w, SNR) for E8 and BW16.
  4. Multi-seed packed k3v2 check on Qwen2.5-1.5B (seeds [123, 999], complementing seed=42 N=48)
     + cross-model packed k3v2 on SmolLM2-1.7B (d=64) and TinyLlama-1.1B (d=64) [N=24 slices].
  5. Prints top spike slice(s) from packed_nslice_k2k3_results.json if present.
"""

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NON_PIVOTS = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)
NON_PIVOTS_10 = NON_PIVOTS[:10]
LAST_NP = NON_PIVOTS[10]  # 15


def snr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    xf = x.float()
    return float(10.0 * torch.log10((xf.pow(2).mean() + 1e-12) / ((xf - x_hat.float()).pow(2).mean() + 1e-12)).item())


def random_orthogonal(dim: int, seed: int, device: str) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float32))
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    return (q * d.unsqueeze(0)).to(device=device, dtype=torch.float32)


def build_rm14(device: str = DEVICE) -> Tuple[torch.Tensor, torch.Tensor]:
    bits = np.array([[((i >> b) & 1) for b in range(4)] for i in range(16)], dtype=np.float32)
    rm = [(a0 + bits @ np.array([(m >> b) & 1 for b in range(4)], dtype=np.float32)) % 2 for a0 in (0, 1) for m in range(16)]
    return (
        torch.tensor(np.stack(rm), dtype=torch.float32, device=device),
        torch.tensor(bits, dtype=torch.int64, device=device),
    )


def _rm_from_pivots(v_mod2: torch.Tensor, bits_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    a0 = v_mod2[:, 0]
    m1 = v_mod2[:, 1] ^ a0
    m2 = v_mod2[:, 2] ^ a0
    m3 = v_mod2[:, 4] ^ a0
    m4 = v_mod2[:, 8] ^ a0
    m_idx = m1 | (m2 << 1) | (m3 << 2) | (m4 << 3)
    c_idx = (a0 << 4) | m_idx
    m_vec = torch.stack([m1, m2, m3, m4], dim=1)
    # Float32 matmul avoids CUDA Long addmm NotImplementedError (entries in {0,1}, max sum=4, exact)
    c = (a0.unsqueeze(1) + torch.round(m_vec.float() @ bits_mat.float().T).to(torch.int64)) & 1
    return c_idx, c


def q_d8(x: torch.Tensor) -> torch.Tensor:
    z = torch.round(x)
    odd = (z.sum(dim=-1).long() & 1) == 1
    if odd.any():
        xo = x[odd]
        zo = z[odd].clone()
        diff = xo - zo
        idx = diff.abs().argmax(dim=-1, keepdim=True)
        zo.scatter_add_(-1, idx, torch.where(diff.gather(-1, idx) >= 0, 1.0, -1.0))
        z = z.clone()
        z[odd] = zo
    return z


def q_e8(x: torch.Tensor) -> torch.Tensor:
    p1 = q_d8(x)
    p2 = q_d8(x - 0.5) + 0.5
    return torch.where((x - p1).pow(2).sum(dim=-1, keepdim=True) <= (x - p2).pow(2).sum(dim=-1, keepdim=True), p1, p2)


def q_bw16(x: torch.Tensor, rm: torch.Tensor, max_blocks: int = 8192) -> torch.Tensor:
    n = x.shape[0]
    if n > max_blocks:
        return torch.cat([q_bw16(x[i : i + max_blocks], rm, max_blocks) for i in range(0, n, max_blocks)], dim=0)
    c = rm.unsqueeze(0)
    xv = x.unsqueeze(1)
    z = 2.0 * torch.round((xv - c) * 0.5) + c
    bad = (torch.round(z.sum(dim=-1)).long() & 3) == 2
    if bad.any():
        xb = xv.expand(n, 32, 16)[bad]
        zb = z[bad]
        diff = xb - zb
        step = torch.where(diff >= 0, 2.0, -2.0)
        idx = (4.0 - 4.0 * diff.abs()).argmin(dim=-1, keepdim=True)
        zb = zb.scatter_add(-1, idx, step.gather(-1, idx))
        z[bad] = zb
    return z[torch.arange(n, device=x.device), (xv - z).pow(2).sum(dim=-1).argmin(dim=-1)]


def make_dither(dim: int, n_blocks: int, alternating: bool, device: str) -> torch.Tensor:
    primes = (2, 3, 5, 7, 11, 13, 17, 19) if dim == 8 else (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
    base = torch.tensor([math.sqrt(p) * 1e-3 for p in primes], dtype=torch.float32, device=device).unsqueeze(0)
    if not alternating:
        return base.expand(n_blocks, -1)
    s = torch.where((torch.arange(n_blocks, device=device) & 1) == 0, 1.0, -1.0).unsqueeze(1)
    return s * base


def _reconstruct_y4_rep(lo32: torch.Tensor, rm: torch.Tensor) -> torch.Tensor:
    code = lo32.to(torch.int64) & 0xFFFFFFFF
    n = code.shape[0]
    dev = code.device
    c = rm[code & 0x1F].to(torch.int64)
    b = torch.zeros(n, 16, dtype=torch.int64, device=dev)
    for j in range(15):
        b[:, j] = (code >> (5 + j)) & 1
    b[:, 15] = ((c.sum(dim=1) >> 1) & 1) ^ (b[:, :15].sum(dim=1) & 1)
    v0 = torch.zeros(n, 16, dtype=torch.int64, device=dev)
    for j, col in enumerate(NON_PIVOTS):
        v0[:, col] = (code >> (20 + j)) & 1
    u = v0
    u[:, 0] = u[:, 0] + (((code >> 31) & 1) << 1)
    return c + (b << 1) + (u << 2)


def pack_bw16_48bit(y_int: torch.Tensor, rm: torch.Tensor, bits_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact bijection BW16 / 8*BW16 -> (lo32: int32, hi16: int16) [48 bits/16D = 3.000 bpd].
      lo32: y mod 4*BW16 [5 c_idx + 15 b + 11 v0 + 1 p = 32 bits]
      hi16: w = (y - y4_rep)/4 mod 2*BW16 [5 c_w + 10 b_w0 non-pivots + 1 q_w = 16 bits]
    """
    y = torch.round(y_int).to(torch.int64)
    # 1. lo32 (BW16 / 4*BW16)
    c_idx, c = _rm_from_pivots(y & 1, bits_mat)
    t = (y - c) >> 1
    b = t & 1
    u = (t - b) >> 1
    _, r = _rm_from_pivots(u & 1, bits_mat)
    v0 = (u & 1) ^ r
    p = ((u.sum(dim=1) - v0.sum(dim=1)) >> 1) & 1
    code = c_idx.clone()
    for j in range(15):
        code = code | (b[:, j] << (5 + j))
    for j, col in enumerate(NON_PIVOTS):
        code = code | (v0[:, col] << (20 + j))
    code = code | (p << 31)
    lo32 = code.to(torch.int32)
    # 2. hi16 (BW16 / 2*BW16 on w = (y - y4_rep) / 4)
    y4_rep = _reconstruct_y4_rep(lo32, rm)
    w = (y - y4_rep) >> 2
    cw_idx, cw = _rm_from_pivots(w & 1, bits_mat)
    tw = (w - cw) >> 1
    _, rw = _rm_from_pivots(tw & 1, bits_mat)
    bw0 = (tw & 1) ^ rw
    qw = ((tw.sum(dim=1) - bw0.sum(dim=1)) >> 1) & 1
    hi = cw_idx.clone()
    for j, col in enumerate(NON_PIVOTS_10):
        hi = hi | (bw0[:, col] << (5 + j))
    hi = hi | (qw << 15)
    return lo32, (hi & 0xFFFF).to(torch.int16)


def unpack_bw16_48bit(lo32: torch.Tensor, hi16: torch.Tensor, rm: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    y4_rep = _reconstruct_y4_rep(lo32, rm)
    hi = hi16.to(torch.int64) & 0xFFFF
    n = hi.shape[0]
    dev = hi.device
    cw = rm[hi & 0x1F].to(torch.int64)
    bw0 = torch.zeros(n, 16, dtype=torch.int64, device=dev)
    for j, col in enumerate(NON_PIVOTS_10):
        bw0[:, col] = (hi >> (5 + j)) & 1
    bw0[:, LAST_NP] = bw0[:, :LAST_NP].sum(dim=1) & 1
    qw = (hi >> 15) & 1
    tw_rep = bw0
    tw_rep[:, 0] = tw_rep[:, 0] + (qw << 1)
    w_rep = cw + (tw_rep << 1)
    y_rep = (y4_rep + (w_rep << 2)).to(torch.float32)
    return y_rep - 8.0 * q_bw16(y_rep * 0.125 + eps, rm)


def compute_lloyd_max_beta(dim: int, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    k = 1 << bits
    hi = min(1.0, 6.5 / math.sqrt(dim))
    grid = np.linspace(-hi, hi, 20001, dtype=np.float64)
    alpha = (dim - 1.0) / 2.0
    lp = (alpha - 1.0) * np.log(np.maximum(1.0 - grid * grid, 1e-300))
    pdf = np.exp(lp - lp.max())
    pdf /= pdf.sum()
    c = np.interp((np.arange(k) + 0.5) / k, np.cumsum(pdf), grid)
    for _ in range(100):
        b = 0.5 * (c[:-1] + c[1:])
        idx = np.clip(np.searchsorted(np.concatenate(([-hi - 1], b, [hi + 1])), grid, side="right") - 1, 0, k - 1)
        nc = np.array([np.sum(grid[idx == j] * pdf[idx == j]) / pdf[idx == j].sum() if (idx == j).any() else c[j] for j in range(k)])
        nc = 0.5 * (nc - nc[::-1])
        if np.max(np.abs(nc - c)) < 1e-12:
            c = nc
            break
        c = nc
    return torch.tensor(c, dtype=torch.float32), torch.tensor(0.5 * (c[:-1] + c[1:]), dtype=torch.float32)


class TQFP16:
    def __init__(self, dim: int, bits: int, seed: int):
        self.dim, self.bits = dim, bits
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        c, b = compute_lloyd_max_beta(dim, bits)
        self.c, self.b = c.to(DEVICE), b.to(DEVICE)

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_fp16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        return (self.c[torch.bucketize(rot.contiguous(), self.b)] @ self.Pi) * nrm_fp16


class LatticeAltCodec:
    def __init__(self, lattice: str, dim: int, bits: int, rm: torch.Tensor, seed: int, alpha: Optional[float] = None, decay: float = 0.92, steps: int = 14):
        self.lattice, self.dim, self.bits, self.rm = lattice, dim, bits, rm
        self.m = float(1 << bits)
        self.inv_m = 1.0 / self.m
        self.bd = 8 if lattice == "E8" else 16
        self.decay, self.steps = decay, steps
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        g = torch.Generator(device=DEVICE).manual_seed(999)
        X = torch.randn(512, dim, generator=g, device=DEVICE)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ self.PiT).reshape(-1, self.bd)[:4096]
        if alpha is None:
            sc = math.sqrt(dim / 128.0)
            base_grid = (
                [9.0, 10.0, 10.5, 11.0, 11.5, 12.0] if bits == 2 else [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]
            ) if lattice == "E8" else (
                [16.0, 17.0, 17.5, 18.0, 18.5, 19.0] if bits == 2 else [31.0, 32.0, 33.0, 34.0, 35.0, 36.0]
            )
            grid = [round(a * sc, 4) for a in base_grid]
            best_a, best_s = grid[0], -1e9
            for a in grid:
                z = self._quant(sub, a)
                zh = z / a
                w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
                s = snr_db(sub, zh * w)
                if s > best_s:
                    best_s, best_a = s, a
            if best_a in (grid[0], grid[-1]):
                print(f"  [WARN] {lattice} d={dim} b={bits} alpha={best_a} hit grid edge [{grid[0]}, {grid[-1]}]")
            self.alpha = float(best_a)
        else:
            self.alpha = float(alpha)
        z = self._quant(sub, self.alpha)
        zh = z / self.alpha
        self.wiener = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _quant(self, blk: torch.Tensor, a: float, return_ov: bool = False):
        eps = make_dither(self.bd, blk.shape[0], True, blk.device)
        z = self._ql(blk * a)
        ok = self._ql(z * self.inv_m + eps).pow(2).sum(dim=-1) < 1e-6
        ov = float((~ok).float().mean().item()) if return_ov else 0.0
        cs = a
        for _ in range(self.steps):
            if ok.all():
                break
            bad = ~ok
            cs *= self.decay
            zb = self._ql(blk[bad] * cs)
            z = z.clone()
            z[bad] = zb
            ok = ok.clone()
            ok[bad] = self._ql(zb * self.inv_m + eps[bad]).pow(2).sum(dim=-1) < 1e-6
        if not ok.all():
            z[~ok] = 0.0
        z = z - self.m * self._ql(z * self.inv_m + eps)
        return (z, ov) if return_ov else z

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_fp16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm_fp16


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t_val = mean / se if se > 0 else 0.0
    try:
        from scipy import stats as sp_stats
        p_val = float(2.0 * sp_stats.t.sf(abs(t_val), df=n - 1))
        tc = float(sp_stats.t.ppf(0.975, df=n - 1))
    except Exception:
        p_val = float(math.erfc(abs(t_val) / math.sqrt(2.0)))
        tc = 1.96
    return {"n": n, "mean": mean, "sd": sd, "t": t_val, "p": p_val, "ci95": [mean - tc * se, mean + tc * se], "wins": int((d < 0).sum())}


def eval_slice(model, ids: torch.Tensor, kq, vq) -> float:
    orig = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    def q_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if kq is None or i == 0:
            return orig(q, k, v, *args, **kwargs)
        B, H, T, D = k.shape
        kd = kq.round_trip(k.reshape(-1, D)).reshape(B, H, T, D).to(k.dtype)
        vd = vq.round_trip(v.reshape(-1, D)).reshape(B, H, T, D).to(v.dtype)
        return orig(q, kd, vd, *args, **kwargs)
    nll, ntok = 0.0, 0
    F.scaled_dot_product_attention = q_sdpa
    try:
        with torch.no_grad():
            for st in range(0, ids.shape[1] - 1, 512):
                en = min(st + 512, ids.shape[1])
                ctr["idx"] = 0
                inp = ids[:, st:en]
                lg = model(input_ids=inp, use_cache=False).logits
                nll += float(F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), inp[:, 1:].reshape(-1), reduction="sum").item())
                ntok += int(inp[:, 1:].numel())
    finally:
        F.scaled_dot_product_attention = orig
    return float(math.exp(nll / max(1, ntok)))


def main():
    import sys
    only_d64 = "--only-d64" in sys.argv
    t0 = time.time()
    print("=" * 96)
    print("  STEP 4: EXPLICIT 48-BIT BW16/8*BW16 PACKER + MULTI-SEED & CROSS-MODEL PACKED k3v2" + (" [--only-d64]" if only_d64 else ""))
    print("=" * 96)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm, bits_mat = build_rm14(DEVICE)

    n_test, max_err_all, exact_all, uniq_hi, vram, sweep, k2_spikes = 0, 0.0, 0, set(), {}, {}, None
    if not only_d64:
        # --- PART 1: 48-bit bijection proof (100,000 random 16D blocks) ---
        print("\n[1/4] Testing explicit 48-bit (uint32 + uint16) BW16/8*BW16 bijection on 100,000 blocks...")
        g = torch.Generator(device=DEVICE).manual_seed(2026)
        n_test = 100_000
        for off in range(0, n_test, 20_000):
            m = 20_000
            eps = make_dither(16, m, True, DEVICE)
            raw = q_bw16(torch.randn(m, 16, generator=g, device=DEVICE) * 12.0, rm)
            y_true = raw - 8.0 * q_bw16(raw * 0.125 + eps, rm)
            shift = 8.0 * q_bw16(torch.randn(m, 16, generator=g, device=DEVICE) * 3.0, rm)
            lo32, hi16 = pack_bw16_48bit(y_true + shift, rm, bits_mat)
            y_rec = unpack_bw16_48bit(lo32, hi16, rm, eps)
            err = (y_rec - y_true).abs()
            max_err_all = max(max_err_all, float(err.max().item()))
            exact_all += int((err.max(dim=1).values == 0).sum().item())
            if off == 0:
                uniq_hi.update(torch.unique(hi16).cpu().tolist())
        print(f"  Total blocks tested       : {n_test:,}")
        print(f"  max |y_unpacked - y_true| : {max_err_all:.6e}  (MUST BE 0.0!)")
        print(f"  Exact vector match rate   : {exact_all / n_test * 100:.4f}%")
        print(f"  Unique hi16 in first 20k  : {len(uniq_hi):,} / 65,536 (expected ~17,234 uniform)")

        # --- PART 2: Real GPU VRAM measurement for k3v2 (T=65,536, Layer 0 FP16) ---
        print("\n[2/4] Measuring REAL VRAM for Qwen2.5-1.5B k3v2 (28L, 2 KV heads, d=128, T=65,536, L0 FP16)...")
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            base0 = torch.cuda.memory_allocated() / (1024 ** 2)
            T, H, D, L = 65536, 2, 128, 28
            fp16_buf = [torch.zeros(H, T, D, dtype=torch.float16, device=DEVICE) for _ in range(2 * L)]
            fp16_mb = torch.cuda.memory_allocated() / (1024 ** 2) - base0
            del fp16_buf
            torch.cuda.empty_cache()
            l0 = [torch.zeros(H, T, D, dtype=torch.float16, device=DEVICE) for _ in range(2)]
            ks = [(torch.zeros(H * T, D // 16, dtype=torch.int32, device=DEVICE),
                   torch.zeros(H * T, D // 16, dtype=torch.int16, device=DEVICE),
                   torch.zeros(H * T, 1, dtype=torch.float16, device=DEVICE)) for _ in range(L - 1)]
            vs = [(torch.zeros(H * T, D // 16, dtype=torch.int32, device=DEVICE),
                   torch.zeros(H * T, 1, dtype=torch.float16, device=DEVICE)) for _ in range(L - 1)]
            k3v2_mb = torch.cuda.memory_allocated() / (1024 ** 2) - base0
            del l0, ks, vs
            torch.cuda.empty_cache()
            vram = {"fp16_mib": fp16_mb, "k3v2_mib": k3v2_mb, "ratio": fp16_mb / k3v2_mb, "saved_mib": fp16_mb - k3v2_mb, "bpd": 16.0 * k3v2_mb / fp16_mb}
            print(f"  FP16 KV cache (real alloc)        : {fp16_mb:8.2f} MiB (16.000 bpd)")
            print(f"  BW16 k3v2 + L0 FP16 (real alloc)  : {k3v2_mb:8.2f} MiB ({vram['bpd']:6.3f} bpd)")
            print(f"  REAL GPU VRAM REDUCTION           : {vram['ratio']:7.2f}x (saved {vram['saved_mib']:.2f} MiB!)")

        # --- PART 3: Synthetic k3 alpha sweep (overload %, Wiener w, SNR) ---
        print("\n[3/4] Synthetic k3 (m=8) legal alt-dither alpha sweep (d=128, 4096 blocks, seed=999):")
        for lat, grid in [("E8", [18.0, 19.0, 20.0, 21.0, 22.0, 23.0]), ("BW16", [31.0, 32.0, 33.0, 34.0, 35.0, 36.0])]:
            bd = 8 if lat == "E8" else 16
            Pi = random_orthogonal(128, 42, DEVICE)
            gs = torch.Generator(device=DEVICE).manual_seed(999)
            X = torch.randn(512, 128, generator=gs, device=DEVICE)
            X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
            sub = (X @ Pi.T).reshape(-1, bd)[:4096]
            codec = LatticeAltCodec(lat, 128, 3, rm, 42, alpha=grid[0])
            sweep[lat] = []
            for a in grid:
                z, ov = codec._quant(sub, a, return_ov=True)
                zh = z / a
                w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
                s = snr_db(sub, zh * w)
                sweep[lat].append({"alpha": a, "ov": ov, "w": w, "snr_db": s})
                print(f"  {lat:<4} k3 a={a:5.1f} | ov={ov*100:5.2f}% | w={w:.5f} | SNR={s:.2f} dB")

        if os.path.exists("packed_nslice_k2k3_results.json"):
            prev = json.load(open("packed_nslice_k2k3_results.json"))
            bw = np.array(prev["results"]["BW16 alt k2v2"])
            e8 = np.array(prev["results"]["E8 alt k2v2"])
            tq = np.array(prev["results"]["TQ k2v2"])
            top5 = np.argsort(-bw)[:5].tolist()
            k2_spikes = [{"slice": i + 1, "BW16": float(bw[i]), "E8": float(e8[i]), "TQ": float(tq[i])} for i in top5]
            print("\n  Top 5 BW16 alt k2v2 spike slices from packed_nslice_k2k3_results.json:")
            for r in k2_spikes:
                print(f"    S{r['slice']:<2}: BW16={r['BW16']:6.2f} | E8={r['E8']:5.2f} | TQ={r['TQ']:5.2f}")

    # Inspect Qwen seed=999 outlier slice(s) if prior Step 4 JSON exists
    if only_d64 and os.path.exists("step4_k3_packer_multiseed_results.json"):
        prev4 = json.load(open("step4_k3_packer_multiseed_results.json"))
        q999 = prev4["runs"]["Qwen/Qwen2.5-1.5B-Instruct"]["seeds"]["999"]
        bw9, e89, tq9 = np.array(q999["BW16"]), np.array(q999["E8"]), np.array(q999["TQ"])
        diff9 = bw9 - e89
        print("\n  Top 5 Qwen2.5-1.5B k3v2 seed=999 (BW16 - E8) spike slices:")
        for idx in np.argsort(-diff9)[:5]:
            print(f"    S{idx+1:<2}: BW16={bw9[idx]:6.2f} | E8={e89[idx]:5.2f} | TQ={tq9[idx]:5.2f} | BW16-E8={diff9[idx]:+6.2f}")

    # --- PART 4: Multi-seed Qwen2.5 + Cross-model packed k3v2 (N=24 slices) ---
    print("\n[4/4] Multi-seed & cross-model packed k3v2 (N=24 slices = 49,152 tokens, matched 0.92x14, FP16 norms)")
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    n_slices = 24

    runs = (
        [
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", [42]),
            ("HuggingFaceTB/SmolLM2-1.7B-Instruct", [42]),
        ]
        if only_d64
        else [
            ("Qwen/Qwen2.5-1.5B-Instruct", [123, 999]),
            ("HuggingFaceTB/SmolLM2-1.7B-Instruct", [42]),
            ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", [42]),
        ]
    )
    all_out = {}
    for model_id, seeds in runs:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(DEVICE).eval()
        d = int(model.config.hidden_size // model.config.num_attention_heads)
        ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)
        slices = [ids[:, 512 + i * 2048 : 512 + (i + 1) * 2048] for i in range(n_slices)]
        fp16_vals = np.array([eval_slice(model, sl, None, None) for sl in slices])
        print(f"\n  === {model_id} (d={d}, FP16 mean={fp16_vals.mean():.3f}+-{fp16_vals.std(ddof=1):.3f}) ===")
        all_out[model_id] = {"d": d, "fp16": fp16_vals.tolist(), "seeds": {}}
        for sd in seeds:
            tq = (TQFP16(d, 3, sd), TQFP16(d, 2, sd + 1))
            e8 = (LatticeAltCodec("E8", d, 3, rm, sd), LatticeAltCodec("E8", d, 2, rm, sd + 1))
            bw = (LatticeAltCodec("BW16", d, 3, rm, sd), LatticeAltCodec("BW16", d, 2, rm, sd + 1))
            vtq = np.array([eval_slice(model, sl, *tq) for sl in slices])
            ve8 = np.array([eval_slice(model, sl, *e8) for sl in slices])
            vbw = np.array([eval_slice(model, sl, *bw) for sl in slices])
            p_bw_tq = paired_stats(vbw, vtq)
            p_bw_e8 = paired_stats(vbw, ve8)
            p_e8_tq = paired_stats(ve8, vtq)
            all_out[model_id]["seeds"][str(sd)] = {
                "alphas": {"E8_k3": e8[0].alpha, "E8_k2": e8[1].alpha, "BW16_k3": bw[0].alpha, "BW16_k2": bw[1].alpha},
                "TQ": vtq.tolist(), "E8": ve8.tolist(), "BW16": vbw.tolist(),
                "BW16-TQ": p_bw_tq, "BW16-E8": p_bw_e8, "E8-TQ": p_e8_tq,
            }
            print(f"    seed={sd} (a: E8={e8[0].alpha}/{e8[1].alpha}, BW16={bw[0].alpha}/{bw[1].alpha}):")
            print(f"      TQ   = {vtq.mean():.3f} +- {vtq.std(ddof=1):.3f} | E8 = {ve8.mean():.3f} +- {ve8.std(ddof=1):.3f} | BW16 = {vbw.mean():.3f} +- {vbw.std(ddof=1):.3f}")
            print(f"      BW16-TQ: {p_bw_tq['mean']:+.3f} (t={p_bw_tq['t']:+.2f}, p={p_bw_tq['p']:.4f}, {p_bw_tq['wins']}/{n_slices})")
            print(f"      BW16-E8: {p_bw_e8['mean']:+.3f} (t={p_bw_e8['t']:+.2f}, p={p_bw_e8['p']:.4f}, {p_bw_e8['wins']}/{n_slices})")
            print(f"      E8-TQ  : {p_e8_tq['mean']:+.3f} (t={p_e8_tq['t']:+.2f}, p={p_e8_tq['p']:.4f}, {p_e8_tq['wins']}/{n_slices})", flush=True)
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    out_path = "step4b_d64_fair_k3v2_results.json" if only_d64 else "step4_k3_packer_multiseed_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "bijection": None if n_test == 0 else {"n": n_test, "max_err": max_err_all, "exact_rate": exact_all / n_test, "unique_hi16_20k": len(uniq_hi)},
                "vram": vram,
                "sweep": sweep,
                "k2_spikes": k2_spikes,
                "runs": all_out,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
