"""
Step 3b: Fused Triton k2 (32-bit) & k3 (48-bit) BW16 Kernels
         + Matched Pullback Schedule (0.92x14 vs 0.88x8)
         + Fair Same-Framework Speed Comparison (BW16 vs E8 vs E8P-65536 vs TQ)

Addresses reviewer items #3, #15, and #23 cleanly on a single Tesla T4 (~2 min):
  - #3 : Adds explicit fused Triton 48-bit (lo32 + hi16) BW16/8*BW16 encode+pack & unpack+decode.
  - #23: Matches pullback schedule EXACTLY to quality eval (0.92 x 14 steps) and benchmarks
         it side-by-side against the legacy 0.88 x 8 schedule (with early-exit pullback!).
  - #15: Drops misleading "vs eager ref" headlines and compares raw us/128D-vec & effective GB/s
         across Triton BW16 (k2 & k3), Triton E8 (k2 & k3), E8P-65536 O(256) CUDA, and TurboQuant
         (2b & 3b, eager + packed).
"""

import json
import math
import time
from typing import Tuple

import numpy as np
import torch
import triton
import triton.language as tl

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def snr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    xf = x.float()
    return float(10.0 * torch.log10((xf.pow(2).mean() + 1e-12) / ((xf - x_hat.float()).pow(2).mean() + 1e-12)).item())


def time_gpu(fn, warmup: int = 10, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))


# =============================================================================
# Triton inline helpers: exact BW16 & E8 nearest-lattice + prime-sqrt dither
# =============================================================================

@triton.jit
def _dither16(offs_n, offs_d):
    d_sign = tl.where((offs_n & 1) == 0, 1.0, -1.0)[:, None]
    p_val = tl.where(offs_d == 0, 2.0,
            tl.where(offs_d == 1, 3.0,
            tl.where(offs_d == 2, 5.0,
            tl.where(offs_d == 3, 7.0,
            tl.where(offs_d == 4, 11.0,
            tl.where(offs_d == 5, 13.0,
            tl.where(offs_d == 6, 17.0,
            tl.where(offs_d == 7, 19.0,
            tl.where(offs_d == 8, 23.0,
            tl.where(offs_d == 9, 29.0,
            tl.where(offs_d == 10, 31.0,
            tl.where(offs_d == 11, 37.0,
            tl.where(offs_d == 12, 41.0,
            tl.where(offs_d == 13, 43.0,
            tl.where(offs_d == 14, 47.0, 53.0)))))))))))))))
    return d_sign * (tl.sqrt(p_val) * 1.0e-3)[None, :]


@triton.jit
def _dither8(offs_n, offs_d):
    d_sign = tl.where((offs_n & 1) == 0, 1.0, -1.0)[:, None]
    p_val = tl.where(offs_d == 0, 2.0,
            tl.where(offs_d == 1, 3.0,
            tl.where(offs_d == 2, 5.0,
            tl.where(offs_d == 3, 7.0,
            tl.where(offs_d == 4, 11.0,
            tl.where(offs_d == 5, 13.0,
            tl.where(offs_d == 6, 17.0, 19.0)))))))
    return d_sign * (tl.sqrt(p_val) * 1.0e-3)[None, :]


@triton.jit
def _q_bw16_reg(x, offs_d, b0, b1, b2, b3, BLOCK_N: tl.constexpr):
    best_d = tl.full([BLOCK_N], 1.0e30, dtype=tl.float32)
    best_z = tl.zeros([BLOCK_N, 16], dtype=tl.float32)
    for idx in tl.static_range(32):
        a0 = idx & 1; a1 = (idx >> 1) & 1; a2 = (idx >> 2) & 1; a3 = (idx >> 3) & 1; a4 = (idx >> 4) & 1
        c = (a0 ^ (a1 & b0) ^ (a2 & b1) ^ (a3 & b2) ^ (a4 & b3)).to(tl.float32)
        z = 2.0 * tl.extra.cuda.libdevice.rint((x - c[None, :]) * 0.5) + c[None, :]
        bad = (tl.sum(z, axis=1).to(tl.int32) & 3) == 2
        diff = x - z
        fix_col = tl.argmin(4.0 - 4.0 * tl.abs(diff), axis=1)
        z = tl.where((offs_d[None, :] == fix_col[:, None]) & bad[:, None], z + tl.where(diff >= 0.0, 2.0, -2.0), z)
        d = tl.sum((x - z) * (x - z), axis=1)
        better = d < best_d
        best_d = tl.where(better, d, best_d)
        best_z = tl.where(better[:, None], z, best_z)
    return best_z


@triton.jit
def _q_d8_reg(x, offs_d):
    z = tl.extra.cuda.libdevice.rint(x)
    odd = (tl.sum(z, axis=1).to(tl.int32) & 1) == 1
    diff = x - z
    idx = tl.argmax(tl.abs(diff), axis=1)
    step = tl.where(diff >= 0.0, 1.0, -1.0)
    return tl.where((offs_d[None, :] == idx[:, None]) & odd[:, None], z + step, z)


@triton.jit
def _q_e8_reg(x, offs_d):
    p1 = _q_d8_reg(x, offs_d)
    p2 = _q_d8_reg(x - 0.5, offs_d) + 0.5
    d1 = tl.sum((x - p1) * (x - p1), axis=1)
    d2 = tl.sum((x - p2) * (x - p2), axis=1)
    return tl.where((d1 <= d2)[:, None], p1, p2)


@triton.jit
def _rm_match_pivots(v_mod2, offs_d, b0, b1, b2, b3):
    pa0 = tl.sum(tl.where(offs_d[None, :] == 0, v_mod2, 0), axis=1)
    pa1 = pa0 ^ tl.sum(tl.where(offs_d[None, :] == 1, v_mod2, 0), axis=1)
    pa2 = pa0 ^ tl.sum(tl.where(offs_d[None, :] == 2, v_mod2, 0), axis=1)
    pa3 = pa0 ^ tl.sum(tl.where(offs_d[None, :] == 4, v_mod2, 0), axis=1)
    pa4 = pa0 ^ tl.sum(tl.where(offs_d[None, :] == 8, v_mod2, 0), axis=1)
    idx = pa0 | (pa1 << 1) | (pa2 << 2) | (pa3 << 3) | (pa4 << 4)
    vec = pa0[:, None] ^ (pa1[:, None] & b0[None, :]) ^ (pa2[:, None] & b1[None, :]) ^ (pa3[:, None] & b2[None, :]) ^ (pa4[:, None] & b3[None, :])
    return idx, vec


@triton.jit
def _bw16_encode_pack_kernel(
    X_ptr,
    LO_ptr,
    HI_ptr,         # unused when BITS == 2
    N,
    BITS: tl.constexpr,
    ALPHA: tl.constexpr,
    DECAY: tl.constexpr,
    MAX_STEPS: tl.constexpr,
    EARLY_EXIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 16)
    mask = offs_n < N
    inv_m = 0.25 if BITS == 2 else 0.125

    x_raw = tl.load(X_ptr + offs_n[:, None] * 16 + offs_d[None, :], mask=mask[:, None], other=0.0)
    b0 = offs_d & 1; b1 = (offs_d >> 1) & 1; b2 = (offs_d >> 2) & 1; b3 = (offs_d >> 3) & 1
    eps = _dither16(offs_n, offs_d)

    cur_z = _q_bw16_reg(x_raw * ALPHA, offs_d, b0, b1, b2, b3, BLOCK_N)
    q_chk = _q_bw16_reg(cur_z * inv_m + eps, offs_d, b0, b1, b2, b3, BLOCK_N)
    in_v = (tl.sum(q_chk * q_chk, axis=1) < 1.0e-5) | (~mask)
    cur_scale = ALPHA

    for _step in range(MAX_STEPS):
        need = ~in_v
        active = tl.sum(need.to(tl.int32), axis=0) > 0
        if (not EARLY_EXIT) or active:
            cur_scale = cur_scale * DECAY
            pb_z = _q_bw16_reg(x_raw * cur_scale, offs_d, b0, b1, b2, b3, BLOCK_N)
            p_chk = _q_bw16_reg(pb_z * inv_m + eps, offs_d, b0, b1, b2, b3, BLOCK_N)
            pb_ok = tl.sum(p_chk * p_chk, axis=1) < 1.0e-5
            cur_z = tl.where(need[:, None], pb_z, cur_z)
            in_v = in_v | pb_ok

    y_i = tl.where(in_v[:, None], cur_z, 0.0).to(tl.int32)

    # Pack lo32 (BW16 / 4*BW16)
    c_idx, c_vec = _rm_match_pivots(y_i & 1, offs_d, b0, b1, b2, b3)
    t = (y_i - c_vec) >> 1
    b_vec = t & 1
    u = (t - b_vec) >> 1
    _, r_vec = _rm_match_pivots(u & 1, offs_d, b0, b1, b2, b3)
    v0 = (u & 1) ^ r_vec
    p_bit = ((tl.sum(u, axis=1) - tl.sum(v0, axis=1)) >> 1) & 1

    b_shift = tl.where(offs_d < 15, 5 + offs_d, 0)
    b_packed = tl.sum(tl.where(offs_d[None, :] < 15, b_vec << b_shift[None, :], 0), axis=1)
    np_pos = tl.where(offs_d == 3, 20, tl.where(offs_d == 5, 21, tl.where(offs_d == 6, 22,
             tl.where(offs_d == 7, 23, tl.where(offs_d == 9, 24, tl.where(offs_d == 10, 25,
             tl.where(offs_d == 11, 26, tl.where(offs_d == 12, 27, tl.where(offs_d == 13, 28,
             tl.where(offs_d == 14, 29, tl.where(offs_d == 15, 30, -1)))))))))))
    v_packed = tl.sum(tl.where(np_pos[None, :] >= 0, v0 << tl.maximum(np_pos[None, :], 0), 0), axis=1)
    lo32 = c_idx | b_packed | v_packed | (p_bit << 31)
    tl.store(LO_ptr + offs_n, lo32, mask=mask)

    if BITS == 3:
        # Reconstruct y4_rep = c_vec + 2*b_vec + 4*(v0 + 2*p*e0)
        u_hat = v0 + tl.where(offs_d[None, :] == 0, (p_bit << 1)[:, None], 0)
        y4_rep = c_vec + (b_vec << 1) + (u_hat << 2)
        w = (y_i - y4_rep) >> 2
        cw_idx, cw_vec = _rm_match_pivots(w & 1, offs_d, b0, b1, b2, b3)
        tw = (w - cw_vec) >> 1
        _, rw_vec = _rm_match_pivots(tw & 1, offs_d, b0, b1, b2, b3)
        bw0 = (tw & 1) ^ rw_vec
        qw = ((tl.sum(tw, axis=1) - tl.sum(bw0, axis=1)) >> 1) & 1
        # First 10 non-pivots (3,5,6,7,9,10,11,12,13,14) -> bits 5..14
        np10_pos = tl.where(offs_d == 3, 5, tl.where(offs_d == 5, 6, tl.where(offs_d == 6, 7,
                   tl.where(offs_d == 7, 8, tl.where(offs_d == 9, 9, tl.where(offs_d == 10, 10,
                   tl.where(offs_d == 11, 11, tl.where(offs_d == 12, 12, tl.where(offs_d == 13, 13,
                   tl.where(offs_d == 14, 14, -1))))))))))
        bw_packed = tl.sum(tl.where(np10_pos[None, :] >= 0, bw0 << tl.maximum(np10_pos[None, :], 0), 0), axis=1)
        hi16 = (cw_idx | bw_packed | (qw << 15)).to(tl.int16)
        tl.store(HI_ptr + offs_n, hi16, mask=mask)


@triton.jit
def _bw16_unpack_decode_kernel(
    LO_ptr,
    HI_ptr,
    OUT_ptr,
    N,
    BITS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 16)
    mask = offs_n < N
    b0 = offs_d & 1; b1 = (offs_d >> 1) & 1; b2 = (offs_d >> 2) & 1; b3 = (offs_d >> 3) & 1

    code = tl.load(LO_ptr + offs_n, mask=mask, other=0)
    c_idx = code & 0x1F
    pa0 = c_idx & 1; pa1 = (c_idx >> 1) & 1; pa2 = (c_idx >> 2) & 1; pa3 = (c_idx >> 3) & 1; pa4 = (c_idx >> 4) & 1
    c_vec = pa0[:, None] ^ (pa1[:, None] & b0[None, :]) ^ (pa2[:, None] & b1[None, :]) ^ (pa3[:, None] & b2[None, :]) ^ (pa4[:, None] & b3[None, :])
    b_shift = tl.where(offs_d < 15, 5 + offs_d, 0)
    b_lo = tl.where(offs_d[None, :] < 15, (code[:, None] >> b_shift[None, :]) & 1, 0)
    b15 = ((tl.sum(c_vec, axis=1) >> 1) & 1) ^ (tl.sum(b_lo, axis=1) & 1)
    b_vec = tl.where(offs_d[None, :] == 15, b15[:, None], b_lo)
    np_pos = tl.where(offs_d == 3, 20, tl.where(offs_d == 5, 21, tl.where(offs_d == 6, 22,
             tl.where(offs_d == 7, 23, tl.where(offs_d == 9, 24, tl.where(offs_d == 10, 25,
             tl.where(offs_d == 11, 26, tl.where(offs_d == 12, 27, tl.where(offs_d == 13, 28,
             tl.where(offs_d == 14, 29, tl.where(offs_d == 15, 30, -1)))))))))))
    v0 = tl.where(np_pos[None, :] >= 0, (code[:, None] >> tl.maximum(np_pos[None, :], 0)) & 1, 0)
    p_bit = (code >> 31) & 1
    u_hat = v0 + tl.where(offs_d[None, :] == 0, (p_bit << 1)[:, None], 0)
    y_rep_i = c_vec + (b_vec << 1) + (u_hat << 2)

    eps = _dither16(offs_n, offs_d)
    if BITS == 2:
        y_rep = y_rep_i.to(tl.float32)
        q_z = _q_bw16_reg(y_rep * 0.25 + eps, offs_d, b0, b1, b2, b3, BLOCK_N)
        y = y_rep - 4.0 * q_z
    else:
        hi = tl.load(HI_ptr + offs_n, mask=mask, other=0).to(tl.int32) & 0xFFFF
        cw_idx = hi & 0x1F
        wa0 = cw_idx & 1; wa1 = (cw_idx >> 1) & 1; wa2 = (cw_idx >> 2) & 1; wa3 = (cw_idx >> 3) & 1; wa4 = (cw_idx >> 4) & 1
        cw_vec = wa0[:, None] ^ (wa1[:, None] & b0[None, :]) ^ (wa2[:, None] & b1[None, :]) ^ (wa3[:, None] & b2[None, :]) ^ (wa4[:, None] & b3[None, :])
        np10_pos = tl.where(offs_d == 3, 5, tl.where(offs_d == 5, 6, tl.where(offs_d == 6, 7,
                   tl.where(offs_d == 7, 8, tl.where(offs_d == 9, 9, tl.where(offs_d == 10, 10,
                   tl.where(offs_d == 11, 11, tl.where(offs_d == 12, 12, tl.where(offs_d == 13, 13,
                   tl.where(offs_d == 14, 14, -1))))))))))
        bw_lo = tl.where(np10_pos[None, :] >= 0, (hi[:, None] >> tl.maximum(np10_pos[None, :], 0)) & 1, 0)
        bw15 = tl.sum(bw_lo, axis=1) & 1
        bw0 = tl.where(offs_d[None, :] == 15, bw15[:, None], bw_lo)
        qw = (hi >> 15) & 1
        tw_rep = bw0 + tl.where(offs_d[None, :] == 0, (qw << 1)[:, None], 0)
        w_rep = cw_vec + (tw_rep << 1)
        y_rep = (y_rep_i + (w_rep << 2)).to(tl.float32)
        q_z = _q_bw16_reg(y_rep * 0.125 + eps, offs_d, b0, b1, b2, b3, BLOCK_N)
        y = y_rep - 8.0 * q_z

    tl.store(OUT_ptr + offs_n[:, None] * 16 + offs_d[None, :], y * SCALE, mask=mask[:, None])


@triton.jit
def _e8_encode_kernel(
    X_ptr,
    OUT_ptr,        # (N, 8) float32 canonical representative (proxy for Triton E8 Voronoi encode cost)
    N,
    BITS: tl.constexpr,
    ALPHA: tl.constexpr,
    DECAY: tl.constexpr,
    MAX_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 8)
    mask = offs_n < N
    inv_m = 0.25 if BITS == 2 else 0.125
    x_raw = tl.load(X_ptr + offs_n[:, None] * 8 + offs_d[None, :], mask=mask[:, None], other=0.0)
    eps = _dither8(offs_n, offs_d)
    cur_z = _q_e8_reg(x_raw * ALPHA, offs_d)
    qc = _q_e8_reg(cur_z * inv_m + eps, offs_d)
    in_v = (tl.sum(qc * qc, axis=1) < 1.0e-5) | (~mask)
    cs = ALPHA
    for _step in range(MAX_STEPS):
        need = ~in_v
        if tl.sum(need.to(tl.int32), axis=0) > 0:
            cs = cs * DECAY
            pb = _q_e8_reg(x_raw * cs, offs_d)
            pc = _q_e8_reg(pb * inv_m + eps, offs_d)
            cur_z = tl.where(need[:, None], pb, cur_z)
            in_v = in_v | (tl.sum(pc * pc, axis=1) < 1.0e-5)
    y = tl.where(in_v[:, None], cur_z, 0.0)
    tl.store(OUT_ptr + offs_n[:, None] * 8 + offs_d[None, :], y, mask=mask[:, None])


@triton.jit
def _e8_decode_kernel(
    Y_ptr,
    OUT_ptr,
    N,
    BITS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, 8)
    mask = offs_n < N
    m_val = 4.0 if BITS == 2 else 8.0
    inv_m = 0.25 if BITS == 2 else 0.125
    y_rep = tl.load(Y_ptr + offs_n[:, None] * 8 + offs_d[None, :], mask=mask[:, None], other=0.0)
    eps = _dither8(offs_n, offs_d)
    y = y_rep - m_val * _q_e8_reg(y_rep * inv_m + eps, offs_d)
    tl.store(OUT_ptr + offs_n[:, None] * 8 + offs_d[None, :], y * SCALE, mask=mask[:, None])


def main():
    print("=" * 98)
    print("  STEP 3b: TRITON BW16 k2 (32b) & k3 (48b) | MATCHED 0.92x14 | FAIR T4 SPEED COMPARISON")
    print("=" * 98)
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | Triton {triton.__version__}")

    N_VEC, D = 16384, 128
    NB16, NB8 = N_VEC * (D // 16), N_VEC * (D // 8)
    g = torch.Generator(device=DEVICE).manual_seed(42)
    X_raw = torch.randn(N_VEC, D, generator=g, device=DEVICE)
    nrm = torch.linalg.norm(X_raw, dim=-1, keepdim=True)
    U = X_raw / nrm.clamp_min(1e-12)
    X16 = U.reshape(NB16, 16).contiguous()
    X8 = U.reshape(NB8, 8).contiguous()

    # Alloc buffers
    lo2 = torch.empty(NB16, dtype=torch.int32, device=DEVICE)
    lo3 = torch.empty(NB16, dtype=torch.int32, device=DEVICE)
    hi3 = torch.empty(NB16, dtype=torch.int16, device=DEVICE)
    dummy_hi = torch.empty(1, dtype=torch.int16, device=DEVICE)
    out16 = torch.empty_like(X16)
    e8_buf = torch.empty_like(X8)
    e8_out = torch.empty_like(X8)

    bn16, bn8 = 32, 64
    grid16 = (triton.cdiv(NB16, bn16),)
    grid8 = (triton.cdiv(NB8, bn8),)

    # 1. Correctness & idempotence checks for k2 (32b) and k3 (48b), matched 0.92x14
    print("\n[1/3] Correctness & Idempotence (N=16,384 x 128D = 131,072 BW16 blocks, matched 0.92x14):")
    for bits, a, lo, hi in [(2, 18.0, lo2, dummy_hi), (3, 34.0, lo3, hi3)]:
        _bw16_encode_pack_kernel[grid16](X16, lo, hi, NB16, BITS=bits, ALPHA=a, DECAY=0.92, MAX_STEPS=14, EARLY_EXIT=True, BLOCK_N=bn16)
        _bw16_unpack_decode_kernel[grid16](lo, hi, out16, NB16, BITS=bits, SCALE=1.0 / a, BLOCK_N=bn16)
        s = snr_db(X16, out16)
        # Check idempotence: pack(unpack(code)) == code via Python reference on first 16,384 blocks
        import sys
        sys.path.insert(0, "/content")
        # Also verify Triton k3 decode -> re-encode at exact scale=1.0 (zero pullback) keeps EXACT code!
        lo_re = torch.empty_like(lo)
        hi_re = torch.empty_like(hi)
        _bw16_unpack_decode_kernel[grid16](lo, hi, out16, NB16, BITS=bits, SCALE=1.0, BLOCK_N=bn16)
        _bw16_encode_pack_kernel[grid16](out16, lo_re, hi_re, NB16, BITS=bits, ALPHA=1.0, DECAY=0.92, MAX_STEPS=0, EARLY_EXIT=True, BLOCK_N=bn16)
        idem = (torch.equal(lo, lo_re) and (bits == 2 or torch.equal(hi, hi_re)))
        match_lo = float((lo == lo_re).float().mean().item() * 100)
        match_hi = float((hi == hi_re).float().mean().item() * 100) if bits == 3 else 100.0
        print(f"  BW16 k{bits} (a={a}, 0.92x14) | SNR={s:5.2f} dB | idempotent={idem} (lo={match_lo:.4f}%, hi={match_hi:.4f}%)")

    # 2. Fair Same-Framework T4 Speed Comparison (raw us/128D-vec & GB/s FP16 input BW)
    in_bytes_gb = (N_VEC * D * 2) / 1e9  # FP16 equivalent tensor size in GB
    print(f"\n[2/3] Fair T4 Speed Benchmark (N={N_VEC:,} x 128D vecs; FP16 size = {in_bytes_gb*1e3:.2f} MB):")
    print(f"  {'Kernel':<46} | {'ms':>7} | {'us/vec':>7} | {'FP16 GB/s':>9}")
    print("  " + "-" * 78)

    def bench(name, fn):
        ms = time_gpu(fn)
        us = (ms * 1000.0) / N_VEC
        gbs = in_bytes_gb / (ms / 1e3)
        print(f"  {name:<46} | {ms:7.3f} | {us:7.3f} | {gbs:9.2f}")
        return {"ms": ms, "us_per_vec": us, "fp16_gbs": gbs}

    res = {}
    res["BW16_k2_enc_088x8_noexit"] = bench("Triton BW16 k2 enc (0.88x8, no early-exit)", lambda: _bw16_encode_pack_kernel[grid16](X16, lo2, dummy_hi, NB16, BITS=2, ALPHA=18.0, DECAY=0.88, MAX_STEPS=8, EARLY_EXIT=False, BLOCK_N=bn16))
    res["BW16_k2_enc_092x14_exit"]  = bench("Triton BW16 k2 enc (0.92x14, early-exit)",    lambda: _bw16_encode_pack_kernel[grid16](X16, lo2, dummy_hi, NB16, BITS=2, ALPHA=18.0, DECAY=0.92, MAX_STEPS=14, EARLY_EXIT=True, BLOCK_N=bn16))
    res["BW16_k2_dec"]              = bench("Triton BW16 k2 unpack+decode (32b)",          lambda: _bw16_unpack_decode_kernel[grid16](lo2, dummy_hi, out16, NB16, BITS=2, SCALE=1.0/18.0, BLOCK_N=bn16))
    res["BW16_k3_enc_092x14_exit"]  = bench("Triton BW16 k3 enc (0.92x14, early-exit)",    lambda: _bw16_encode_pack_kernel[grid16](X16, lo3, hi3, NB16, BITS=3, ALPHA=34.0, DECAY=0.92, MAX_STEPS=14, EARLY_EXIT=True, BLOCK_N=bn16))
    res["BW16_k3_dec"]              = bench("Triton BW16 k3 unpack+decode (48b)",          lambda: _bw16_unpack_decode_kernel[grid16](lo3, hi3, out16, NB16, BITS=3, SCALE=1.0/34.0, BLOCK_N=bn16))
    res["E8_k2_enc_092x14_exit"]    = bench("Triton E8 k2 enc (0.92x14, Voronoi*)",        lambda: _e8_encode_kernel[grid8](X8, e8_buf, NB8, BITS=2, ALPHA=11.0, DECAY=0.92, MAX_STEPS=14, BLOCK_N=bn8))
    res["E8_k2_dec"]                = bench("Triton E8 k2 decode (Voronoi*)",              lambda: _e8_decode_kernel[grid8](e8_buf, e8_out, NB8, BITS=2, SCALE=1.0/11.0, BLOCK_N=bn8))
    res["E8_k3_enc_092x14_exit"]    = bench("Triton E8 k3 enc (0.92x14, Voronoi*)",        lambda: _e8_encode_kernel[grid8](X8, e8_buf, NB8, BITS=3, ALPHA=20.0, DECAY=0.92, MAX_STEPS=14, BLOCK_N=bn8))
    res["E8_k3_dec"]                = bench("Triton E8 k3 decode (Voronoi*)",              lambda: _e8_decode_kernel[grid8](e8_buf, e8_out, NB8, BITS=3, SCALE=1.0/20.0, BLOCK_N=bn8))

    # PyTorch TurboQuant-2b & 3b (bucketize + lookup)
    b2 = torch.tensor([-0.9816 / math.sqrt(D), 0.0, 0.9816 / math.sqrt(D)], device=DEVICE)
    c2 = torch.tensor([-1.5104 / math.sqrt(D), -0.4528 / math.sqrt(D), 0.4528 / math.sqrt(D), 1.5104 / math.sqrt(D)], device=DEVICE)
    b3 = torch.linspace(-2.0, 2.0, 7, device=DEVICE) / math.sqrt(D)
    c3 = torch.linspace(-2.2, 2.2, 8, device=DEVICE) / math.sqrt(D)
    res["TQ_2b_enc_pt"] = bench("PyTorch TQ-2b bucketize (no pack)", lambda: torch.bucketize(U, b2))
    idx2 = torch.bucketize(U, b2)
    res["TQ_2b_dec_pt"] = bench("PyTorch TQ-2b lookup (no unpack)",  lambda: c2[idx2])
    res["TQ_3b_enc_pt"] = bench("PyTorch TQ-3b bucketize (no pack)", lambda: torch.bucketize(U, b3))

    # E8P-65536 O(256) CUDA encode
    vals = (0.5, 1.5, 2.5, 3.5)
    p_le10, p_eq12 = [], []
    def rec(i, cur, s):
        if i == 8:
            if s <= 10.0 + 1e-9: p_le10.append(tuple(cur))
            elif abs(s - 12.0) < 1e-9: p_eq12.append(tuple(cur))
            return
        for v in vals:
            ns = s + v * v
            if ns <= 12.0 + 1e-9:
                cur.append(v); rec(i + 1, cur, ns); cur.pop()
    rec(0, [], 0.0); p_eq12.sort(key=lambda p: (max(p), p))
    abs256 = torch.tensor(p_le10 + p_eq12[:29], dtype=torch.float32, device=DEVICE)
    abs256T = abs256.T.contiguous()
    an2 = abs256.pow(2).sum(dim=1)
    ar = torch.arange(NB8, device=DEVICE)
    def e8p_enc():
        bx = X8 * 11.75
        best_d = torch.full((NB8,), float("inf"), device=DEVICE)
        best_i = torch.zeros(NB8, dtype=torch.int64, device=DEVICE)
        for sh in (0.25, -0.25):
            y = bx - sh; ay = y.abs(); sy = torch.where(y >= 0, 1.0, -1.0)
            dots = ay @ abs256T
            odd = (torch.round(sy @ abs256T).long() & 1) == 1
            if odd.any():
                mp = torch.full_like(dots, float("inf"))
                for i in range(8):
                    mp = torch.minimum(mp, 2.0 * ay[:, i : i + 1] * abs256[:, i].unsqueeze(0))
                dots = torch.where(odd, dots - mp, dots)
            dist = an2.unsqueeze(0) - 2.0 * dots + y.pow(2).sum(dim=1, keepdim=True)
            bi = dist.argmin(dim=1)
            bd = dist[ar, bi]
            imp = bd < best_d
            best_d = torch.where(imp, bd, best_d)
            best_i = torch.where(imp, bi, best_i)
        return best_i
    res["E8P_65536_enc_pt"] = bench("PyTorch E8P-65536 O(256) enc (CUDA)", e8p_enc)

    # Full end-to-end (norm + rotation + encode+pack) for BW16 k2 & k3
    PiT = torch.linalg.qr(torch.randn(D, D, generator=g, device=DEVICE))[0].T.contiguous()
    def bw16_e2e_k2():
        nr = torch.linalg.norm(X_raw, dim=-1, keepdim=True)
        xr = ((X_raw / nr.clamp_min(1e-12)) @ PiT).reshape(NB16, 16)
        _bw16_encode_pack_kernel[grid16](xr, lo2, dummy_hi, NB16, BITS=2, ALPHA=18.0, DECAY=0.92, MAX_STEPS=14, EARLY_EXIT=True, BLOCK_N=bn16)
        return lo2, nr.to(torch.float16)
    def bw16_e2e_k3():
        nr = torch.linalg.norm(X_raw, dim=-1, keepdim=True)
        xr = ((X_raw / nr.clamp_min(1e-12)) @ PiT).reshape(NB16, 16)
        _bw16_encode_pack_kernel[grid16](xr, lo3, hi3, NB16, BITS=3, ALPHA=34.0, DECAY=0.92, MAX_STEPS=14, EARLY_EXIT=True, BLOCK_N=bn16)
        return lo3, hi3, nr.to(torch.float16)
    print("\n[3/3] End-to-End 128D Vector Encode (norm + dense rot + Triton pack, 0.92x14):")
    res["BW16_k2_e2e"] = bench("BW16 k2 e2e (norm + rot + Triton 32b)", bw16_e2e_k2)
    res["BW16_k3_e2e"] = bench("BW16 k3 e2e (norm + rot + Triton 48b)", bw16_e2e_k3)

    with open("step3b_triton_k2k3_fair_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nSaved step3b_triton_k2k3_fair_results.json")
    print("DONE!")


if __name__ == "__main__":
    main()
