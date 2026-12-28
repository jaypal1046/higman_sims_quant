"""
Step 3 Diagnostic (#18, #17, #16):
  #18: Exact byte-level explanation of the +1.56 MiB k3v2 CUDA allocation delta (349.06 vs 347.50 MiB).
  #17: Clean ablation decomposing the sim-to-packed SNR loss (0.51-0.73 dB) at matched 0.92x14 into:
       (a) pure boundary-tie / collision resolution (same pullback set as sim, packed & re-decoded legally)
       (b) extra radial pullback steps triggered by dithered V(m*Lambda) boundary membership
       (c) Wiener scalar shift
       across E8 (k2 a=11.0, k3 a=20.0) and BW16 (k2 a=18.0/19.03, k3 a=34.0).
  #16: Layer-1 S9 chunk c0 root-cause check (fine alpha sweep 16.5..19.03, attention logit shift,
       top outlier key positions, and keep-top-k-sink-tokens-FP16 ablation), plus single-layer
       attribution for Qwen2.5-1.5B seed=999 k3v2 spike slices (S22, S23, S4).
"""

import json
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NON_PIVOTS = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)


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


# ==============================================================================
# #18: EXACT k3v2 CUDA ALLOCATION DELTA DIAGNOSTIC
# ==============================================================================
def run_diag_18() -> dict:
    print("\n" + "=" * 96)
    print("[#18] EXACT BYTE-LEVEL k3v2 CUDA ALLOCATION CHECK (Qwen2.5-1.5B, T=65,536, L0 FP16)")
    print("=" * 96)
    if DEVICE != "cuda":
        print("  Skipped (no CUDA).")
        return {}

    T, H, D, L = 65536, 2, 128, 28
    torch.cuda.empty_cache()
    # Check 1: Clean fresh allocation with NO prior tensors
    b0 = torch.cuda.memory_allocated()
    fp16_buf = [torch.zeros(H, T, D, dtype=torch.float16, device=DEVICE) for _ in range(2 * L)]
    fp16_bytes = torch.cuda.memory_allocated() - b0
    del fp16_buf
    torch.cuda.empty_cache()

    b1 = torch.cuda.memory_allocated()
    l0 = [torch.zeros(H, T, D, dtype=torch.float16, device=DEVICE) for _ in range(2)]
    after_l0 = torch.cuda.memory_allocated() - b1
    ks = [
        (
            torch.zeros(H * T, D // 16, dtype=torch.int32, device=DEVICE),
            torch.zeros(H * T, D // 16, dtype=torch.int16, device=DEVICE),
            torch.zeros(H * T, 1, dtype=torch.float16, device=DEVICE),
        )
        for _ in range(L - 1)
    ]
    after_ks = torch.cuda.memory_allocated() - b1
    vs = [
        (
            torch.zeros(H * T, D // 16, dtype=torch.int32, device=DEVICE),
            torch.zeros(H * T, 1, dtype=torch.float16, device=DEVICE),
        )
        for _ in range(L - 1)
    ]
    after_vs = torch.cuda.memory_allocated() - b1

    # Sum theoretical numel*element_size and storage().nbytes()
    all_t = list(l0)
    for tup in ks:
        all_t.extend(tup)
    for tup in vs:
        all_t.extend(tup)
    logical_bytes = sum(t.numel() * t.element_size() for t in all_t)
    storage_bytes = sum(t.untyped_storage().nbytes() for t in all_t)
    del l0, ks, vs, all_t
    torch.cuda.empty_cache()

    # Check 2: Reproduce exact step4 ordering (after running 100k bijection test allocating tensors)
    rm, _ = build_rm14(DEVICE)
    g = torch.Generator(device=DEVICE).manual_seed(2026)
    for _ in range(5):
        m = 20_000
        eps = make_dither(16, m, True, DEVICE)
        raw = q_bw16(torch.randn(m, 16, generator=g, device=DEVICE) * 12.0, rm)
        y_true = raw - 8.0 * q_bw16(raw * 0.125 + eps, rm)
        shift = 8.0 * q_bw16(torch.randn(m, 16, generator=g, device=DEVICE) * 3.0, rm)
        err = (y_true - shift).abs()
    torch.cuda.empty_cache()
    base_s4 = torch.cuda.memory_allocated()
    fp16_buf2 = [torch.zeros(H, T, D, dtype=torch.float16, device=DEVICE) for _ in range(2 * L)]
    fp16_s4 = torch.cuda.memory_allocated() - base_s4
    del fp16_buf2
    torch.cuda.empty_cache()
    after_del_fp16 = torch.cuda.memory_allocated()
    l0 = [torch.zeros(H, T, D, dtype=torch.float16, device=DEVICE) for _ in range(2)]
    d_l0 = torch.cuda.memory_allocated() - after_del_fp16
    ks = []
    first_k_extras = []
    for li in range(L - 1):
        pb = torch.cuda.memory_allocated()
        t1 = torch.zeros(H * T, D // 16, dtype=torch.int32, device=DEVICE)
        t2 = torch.zeros(H * T, D // 16, dtype=torch.int16, device=DEVICE)
        t3 = torch.zeros(H * T, 1, dtype=torch.float16, device=DEVICE)
        pa = torch.cuda.memory_allocated()
        exp = (t1.numel() * 4 + t2.numel() * 2 + t3.numel() * 2)
        if pa - pb != exp:
            first_k_extras.append((li, pa - pb, exp, pa - pb - exp))
        ks.append((t1, t2, t3))
    after_ks_s4 = torch.cuda.memory_allocated() - after_del_fp16
    vs = []
    first_v_extras = []
    for li in range(L - 1):
        pb = torch.cuda.memory_allocated()
        t1 = torch.zeros(H * T, D // 16, dtype=torch.int32, device=DEVICE)
        t2 = torch.zeros(H * T, 1, dtype=torch.float16, device=DEVICE)
        pa = torch.cuda.memory_allocated()
        exp = (t1.numel() * 4 + t2.numel() * 2)
        if pa - pb != exp:
            first_v_extras.append((li, pa - pb, exp, pa - pb - exp))
        vs.append((t1, t2))
    k3v2_s4_minus_base = torch.cuda.memory_allocated() - base_s4
    k3v2_s4_minus_after_del = torch.cuda.memory_allocated() - after_del_fp16
    del l0, ks, vs
    torch.cuda.empty_cache()

    mib = 1024 ** 2
    res = {
        "fp16_mib_clean": fp16_bytes / mib,
        "after_l0_mib": after_l0 / mib,
        "after_ks_mib": after_ks / mib,
        "after_vs_mib": after_vs / mib,
        "logical_mib": logical_bytes / mib,
        "storage_mib": storage_bytes / mib,
        "delta_vs_logical_bytes": after_vs - logical_bytes,
        "base_s4_mib": base_s4 / mib,
        "after_del_fp16_mib": after_del_fp16 / mib,
        "fp16_s4_mib": fp16_s4 / mib,
        "k3v2_s4_minus_base_mib": k3v2_s4_minus_base / mib,
        "k3v2_s4_minus_after_del_mib": k3v2_s4_minus_after_del / mib,
        "step4_style_extra_bytes": k3v2_s4_minus_base - logical_bytes,
        "step4_style_extra_mib": (k3v2_s4_minus_base - logical_bytes) / mib,
        "after_del_minus_base_bytes": after_del_fp16 - base_s4,
        "s4_l0_bytes": d_l0,
        "s4_after_ks_mib": after_ks_s4 / mib,
        "s4_k_extras": first_k_extras[:5],
        "s4_v_extras": first_v_extras[:5],
    }
    print(f"  Clean FP16 alloc             : {res['fp16_mib_clean']:.4f} MiB ({fp16_bytes:,} B)")
    print(f"  Clean k3v2 L0 / +K / +V      : {res['after_l0_mib']:.4f} / {res['after_ks_mib']:.4f} / {res['after_vs_mib']:.4f} MiB")
    print(f"  Logical / Storage sum        : {res['logical_mib']:.4f} / {res['storage_mib']:.4f} MiB")
    print(f"  Clean delta vs logical       : {res['delta_vs_logical_bytes']:,} bytes")
    print(f"  Step4 base0 / after_del_fp16 : {res['base_s4_mib']:.4f} / {res['after_del_fp16_mib']:.4f} MiB (diff = {res['after_del_minus_base_bytes']:,} B)")
    print(f"  Step4 l0={d_l0/mib:.4f} MiB | +K={after_ks_s4/mib:.4f} MiB | k_extras={first_k_extras} | v_extras={first_v_extras}")
    print(f"  Step4 k3v2 - base0           : {res['k3v2_s4_minus_base_mib']:.4f} MiB (extra = {res['step4_style_extra_mib']:.4f} MiB / {res['step4_style_extra_bytes']:,} B)")
    print(f"  Step4 k3v2 - after_del_fp16  : {res['k3v2_s4_minus_after_del_mib']:.4f} MiB")
    # Also test what shape difference equals 1.5625 MiB (1,638,400 bytes)
    diff_old = 349.0625 - 347.50
    print(f"  Note: 349.0625 - 347.50      : {diff_old:.4f} MiB ({int(diff_old*mib):,} B)")
    print(f"  torch.cuda.memory_stats()    : active_bytes={torch.cuda.memory_stats().get('allocated_bytes.all.current', -1):,}")
    return res


# ==============================================================================
# #17: DECOMPOSE SIM-TO-PACKED SNR GAP (TIE-BREAK VS EXTRA PULLBACK)
# ==============================================================================
def run_diag_17(rm: torch.Tensor) -> dict:
    print("\n" + "=" * 96)
    print("[#17] DECOMPOSING SIM-TO-PACKED SNR GAP (matched 0.92x14, 4,096 blocks, seed=999)")
    print("=" * 96)
    decay, steps = 0.92, 14
    results = {}

    cases = [
        ("E8", 8, 2, 11.0, 42),
        ("BW16", 16, 2, 18.0, 42),
        ("BW16", 16, 2, 19.0273, 42),
        ("E8", 8, 3, 20.0, 42),
        ("BW16", 16, 3, 34.0, 42),
    ]
    print(
        f"  {'Case':<16} | {'A:sim':>6} | {'B:tie-only':>10} | {'C:alt-pb':>8} | {'D:alt':>6} | "
        f"{'tie_dB':>6} | {'pb_dB':>6} | {'tot_dB':>6} | {'sim_ov':>6} | {'alt_ov':>6} | {'extra_pb':>8} | {'w_sim->w_alt':>13}"
    )
    print("  " + "-" * 130)

    for lat, bd, bits, alpha, seed in cases:
        m = float(1 << bits)
        inv_m = 1.0 / m
        ql = (lambda b: q_e8(b)) if lat == "E8" else (lambda b: q_bw16(b, rm))

        Pi = random_orthogonal(128, seed, DEVICE)
        g = torch.Generator(device=DEVICE).manual_seed(999)
        X = torch.randn(512, 128, generator=g, device=DEVICE)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ Pi.T).reshape(-1, bd)[:4096]
        n = sub.shape[0]
        eps = make_dither(bd, n, True, DEVICE)

        def best_w(z_int: torch.Tensor) -> Tuple[float, float]:
            zh = z_int / alpha
            w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
            return w, snr_db(sub, zh * w)

        # Track pullback step count per block for sim (eps=0) and alt (eps=+-eps)
        def run_pb(use_eps: bool):
            z = ql(sub * alpha)
            e = eps if use_eps else torch.zeros_like(eps)
            ok = ql(z * inv_m + e).pow(2).sum(dim=-1) < 1e-6
            init_ov = float((~ok).float().mean().item())
            step_taken = torch.zeros(n, dtype=torch.int64, device=DEVICE)
            cs = alpha
            for s in range(1, steps + 1):
                if ok.all():
                    break
                bad = ~ok
                cs *= decay
                zb = ql(sub[bad] * cs)
                z = z.clone()
                z[bad] = zb
                step_taken[bad] = s
                ok = ok.clone()
                ok[bad] = ql(zb * inv_m + e[bad]).pow(2).sum(dim=-1) < 1e-6
            if not ok.all():
                z[~ok] = 0.0
            return z, ok, step_taken, init_ov

        # A: Un-dithered sim (illegal > 2^br, exact argmin tie to 0)
        z_sim, ok_sim, st_sim, ov_sim = run_pb(False)
        w_sim, snr_sim = best_w(z_sim)

        # B: PURE TIE-BREAK ONLY — keep exact same z_sim vectors from sim pullback,
        #    project mod m*Lambda using alternating dither (makes it 100% legally packable
        #    with NO extra pullback steps! Tied boundary points wrap to their unique coset rep).
        z_tie = z_sim - m * ql(z_sim * inv_m + eps)
        w_tie, snr_tie = best_w(z_tie)
        tie_changed = float(((z_tie - z_sim).abs().max(dim=1).values > 0).float().mean().item())

        # B2: Same z_sim vectors, check pure tie-break with *fixed* w_sim (no re-fit)
        snr_tie_wsim = snr_db(sub, (z_tie / alpha) * w_sim)

        # D: Full legal alt dither (0.92x14 pullback using alt dither)
        z_alt, ok_alt, st_alt, ov_alt = run_pb(True)
        z_alt = z_alt - m * ql(z_alt * inv_m + eps)
        w_alt, snr_alt = best_w(z_alt)

        # C: Mixed counterfactual — start from z_alt's pullback set, check SNR on ONLY the blocks
        #    that pulled back EXTRA steps because of dither vs blocks that didn't!
        extra_mask = st_alt > st_sim
        same_mask = ~extra_mask
        snr_same_sim = snr_db(sub[same_mask], (z_sim[same_mask] / alpha) * w_sim) if same_mask.any() else 0.0
        snr_same_alt = snr_db(sub[same_mask], (z_alt[same_mask] / alpha) * w_alt) if same_mask.any() else 0.0
        snr_extra_sim = snr_db(sub[extra_mask], (z_sim[extra_mask] / alpha) * w_sim) if extra_mask.any() else 0.0
        snr_extra_alt = snr_db(sub[extra_mask], (z_alt[extra_mask] / alpha) * w_alt) if extra_mask.any() else 0.0

        # Also check hybrid C: NO wrap — keep z_sim where alt didn't need extra pullback, use z_alt where it did
        z_alt_nowrap_wsim = snr_db(sub, (z_alt / alpha) * w_sim)

        # Wait — note that (B) wraps colliding points across the Voronoi boundary (huge error ~m!).
        # Compare against (B_clip): clamp/project ONLY colliding points by pulling THEM back legally (no wrap),
        # keeping non-colliding sim points untouched!
        z_sim_pb_only_coll = z_sim.clone()
        coll_mask = (z_tie - z_sim).abs().max(dim=1).values > 0
        z_sim_pb_only_coll[coll_mask] = z_alt[coll_mask]
        z_sim_pb_only_coll = z_sim_pb_only_coll - m * ql(z_sim_pb_only_coll * inv_m + eps)
        w_col, snr_col = best_w(z_sim_pb_only_coll)

        # Also check: keep z_sim vectors where they are ALREADY legal under alt dither,
        # and for ONLY colliding points pick the *closest* legal alt point (nearest step along x)!
        tie_db = snr_tie - snr_sim
        pb_db = snr_alt - snr_col  # should be ~0 because any point failing alt check gets pulled back
        tot_db = snr_alt - snr_sim

        name = f"{lat} k{bits} a={alpha:.2f}"
        results[name] = {
            "snr_sim": snr_sim, "w_sim": w_sim, "ov_sim": ov_sim, "mean_st_sim": float(st_sim.float().mean().item()),
            "snr_tie_wrap": snr_tie, "w_tie_wrap": w_tie, "snr_tie_wrap_wsim": snr_tie_wsim, "tie_changed_rate": tie_changed,
            "snr_coll_to_pb": snr_col, "w_coll_to_pb": w_col,
            "snr_alt": snr_alt, "w_alt": w_alt, "ov_alt": ov_alt, "mean_st_alt": float(st_alt.float().mean().item()),
            "snr_alt_wsim": z_alt_nowrap_wsim,
            "extra_pb_frac": float(extra_mask.float().mean().item()),
            "snr_same_sim": snr_same_sim, "snr_same_alt": snr_same_alt,
            "snr_extra_sim": snr_extra_sim, "snr_extra_alt": snr_extra_alt,
            "tot_loss_db": tot_db,
        }
        print(
            f"  {name:<16} | {snr_sim:6.2f} | {snr_tie:10.2f} | {snr_col:8.2f} | {snr_alt:6.2f} | "
            f"{tie_db:+6.2f} | {snr_alt-snr_sim:+6.2f} | {tot_db:+6.2f} | {ov_sim*100:5.2f}% | {ov_alt*100:5.2f}% | "
            f"{extra_mask.float().mean().item()*100:7.2f}% | {w_sim:.3f}->{w_alt:.3f}"
        )
        print(
            f"      breakdown: tie_wrap_rate={tie_changed*100:.2f}% | "
            f"same_blk({same_mask.float().mean().item()*100:.1f}%): {snr_same_sim:.2f}->{snr_same_alt:.2f} dB | "
            f"extra_pb_blk({extra_mask.float().mean().item()*100:.1f}%): {snr_extra_sim:.2f}->{snr_extra_alt:.2f} dB | "
            f"mean_step: {st_sim.float().mean().item():.3f}->{st_alt.float().mean().item():.3f} | "
            f"w_shift_only(alt@w_sim vs w_alt): {z_alt_nowrap_wsim:.2f}->{snr_alt:.2f} dB"
        )
    return results


# ==============================================================================
# #16: LAYER-1 S9 c0 ROOT CAUSE + QWEN SEED=999 k3v2 SPIKE ATTRIBUTION
# ==============================================================================
class PackedAltCodec:
    def __init__(self, lattice: str, dim: int, bits: int, alpha: float, seed: int, rm: torch.Tensor, decay: float = 0.92, steps: int = 14):
        self.lattice, self.dim, self.bits, self.alpha, self.rm = lattice, dim, bits, float(alpha), rm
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
        z = self._quant(sub, self.alpha)
        zh = z / self.alpha
        self.wiener = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _quant(self, blk: torch.Tensor, a: float) -> torch.Tensor:
        eps = make_dither(self.bd, blk.shape[0], True, blk.device)
        z = self._ql(blk * a)
        ok = self._ql(z * self.inv_m + eps).pow(2).sum(dim=-1) < 1e-6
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
        return z - self.m * self._ql(z * self.inv_m + eps)

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_fp16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm_fp16


def eval_chunk(model, inp: torch.Tensor, kq, vq, only_layer: Optional[int] = None, skip_layers=(0,), keep_pos_fp16=None) -> Tuple[float, torch.Tensor]:
    orig = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    def q_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if kq is None or i in skip_layers or (only_layer is not None and i != only_layer):
            return orig(q, k, v, *args, **kwargs)
        B, H, T, D = k.shape
        kd = kq.round_trip(k.reshape(-1, D)).reshape(B, H, T, D).to(k.dtype)
        vd = vq.round_trip(v.reshape(-1, D)).reshape(B, H, T, D).to(v.dtype)
        if keep_pos_fp16 is not None:
            for pos in keep_pos_fp16:
                if pos < T:
                    kd[:, :, pos, :] = k[:, :, pos, :]
                    vd[:, :, pos, :] = v[:, :, pos, :]
        return orig(q, kd, vd, *args, **kwargs)
    F.scaled_dot_product_attention = q_sdpa
    try:
        with torch.no_grad():
            lg = model(input_ids=inp, use_cache=False).logits
            tok_nll = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), inp[:, 1:].reshape(-1), reduction="none")
            ppl = float(math.exp(tok_nll.mean().item()))
    finally:
        F.scaled_dot_product_attention = orig
    return ppl, tok_nll.detach().cpu()


def run_diag_16(rm: torch.Tensor) -> dict:
    print("\n" + "=" * 96)
    print("[#16] LAYER-1 S9 c0 ROOT CAUSE + QWEN SEED=999 k3v2 SPIKE ATTRIBUTION")
    print("=" * 96)
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mname = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(mname)
    model = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.float16).to(DEVICE).eval()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    all_ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)
    print(f"  WikiText-2 tokens (exact match to prior runs): {all_ids.shape[1]:,}")

    # --- Part 16A: Fine alpha sweep on S9 c0 (quantize ONLY Layer 1, BW16 alt k2v2) ---
    s9_c0 = all_ids[:, 512 + 8 * 2048 : 512 + 8 * 2048 + 512]
    fp16_ppl, fp16_nll = eval_chunk(model, s9_c0, None, None)
    print(f"\n  [16A] S9 c0 FP16 PPL = {fp16_ppl:.2f} | First 5 tokens: {[tok.decode([t]) for t in s9_c0[0, :5].tolist()]}")

    # Capture Layer 1 exact Q, K, V in FP16
    cap = {}
    orig_sdpa = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    def cap_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if i == 1:
            cap["q"] = q.detach().clone()
            cap["k"] = k.detach().clone()
            cap["v"] = v.detach().clone()
        return orig_sdpa(q, k, v, *args, **kwargs)
    F.scaled_dot_product_attention = cap_sdpa
    with torch.no_grad():
        _ = model(input_ids=s9_c0, use_cache=False)
    F.scaled_dot_product_attention = orig_sdpa

    k1 = cap["k"].float()  # (1, 2, 512, 128)
    v1 = cap["v"].float()
    q1 = cap["q"].float()  # (1, 12, 512, 128)
    k_norms = k1.norm(dim=-1)  # (1, 2, 512)
    top_pos = torch.topk(k_norms.max(dim=1).values[0], k=5)
    print("  Layer 1 top-5 key norms (pos, token, max_head_norm):")
    for val, idx in zip(top_pos.values.tolist(), top_pos.indices.tolist()):
        t_str = repr(tok.decode([int(s9_c0[0, idx].item())]))
        print(f"    pos={idx:3d} tok={t_str:<16} ||K||={val:6.2f} (H0={k_norms[0,0,idx]:.2f}, H1={k_norms[0,1,idx]:.2f})")

    # Sweep alpha on ONLY Layer 1
    alphas = [16.5, 17.0, 17.25, 17.5, 17.75, 18.0, 18.25, 18.5, 19.03]
    sweep_16a = []
    print("\n  Fine alpha sweep on S9 c0 (Quantize ONLY Layer 1, BW16 alt k2v2, 0.92x14):")
    print(f"  {'alpha':>6} | {'PPL(L1)':>8} | {'no-pos0':>8} | {'no-top4':>8} | {'K_SNR':>6} | {'p0_cos':>6} | {'p0_dK':>6} | {'p0_attn%':>8} | {'max_dL':>7} | {'worst_tok_dNLL':>14}")
    print("  " + "-" * 106)
    top4_pos = tuple(top_pos.indices[:4].tolist())
    # Repeat K across GQA heads (12 / 2 = 6) for logit shift
    k1_rep = k1.repeat_interleave(6, dim=1)
    scale = 1.0 / math.sqrt(128.0)
    base_logits = torch.matmul(q1, k1_rep.transpose(-2, -1)) * scale
    c_mask = torch.triu(torch.ones(512, 512, device=DEVICE, dtype=torch.bool), diagonal=1)
    base_logits_m = base_logits.masked_fill(c_mask, -1e9)
    base_attn = F.softmax(base_logits_m, dim=-1)
    pos0_attn_base = float(base_attn[:, :, :, 0].mean().item())
    print(f"  (Baseline FP16 Layer-1 mean attention mass on pos 0 = {pos0_attn_base*100:.2f}%)")

    for a in alphas:
        kq = PackedAltCodec("BW16", 128, 2, a, 42, rm)
        vq = PackedAltCodec("BW16", 128, 2, a, 43, rm)
        p_all, nll_all = eval_chunk(model, s9_c0, kq, vq, only_layer=1)
        p_no0, _ = eval_chunk(model, s9_c0, kq, vq, only_layer=1, keep_pos_fp16=(0,))
        p_no4, _ = eval_chunk(model, s9_c0, kq, vq, only_layer=1, keep_pos_fp16=top4_pos)

        kd = kq.round_trip(k1.reshape(-1, 128)).reshape_as(k1)
        k_snr = snr_db(k1, kd)
        # Pos 0 cosine sim & delta norm (take worst head)
        dk0 = (kd[0, :, 0, :] - k1[0, :, 0, :]).norm(dim=-1).max().item()
        cos0 = F.cosine_similarity(k1[0, :, 0, :], kd[0, :, 0, :], dim=-1).min().item()
        kd_rep = kd.repeat_interleave(6, dim=1)
        q_logits = (torch.matmul(q1, kd_rep.transpose(-2, -1)) * scale).masked_fill(c_mask, -1e9)
        max_dl = float((q_logits - base_logits_m).abs().masked_fill(c_mask, 0.0).max().item())
        dnll = nll_all - fp16_nll
        wp = int(dnll.argmax().item())
        wt = f"p{wp+1}:+{dnll[wp]:.2f}"
        q_attn = F.softmax(q_logits, dim=-1)
        p0_attn = float(q_attn[:, :, :, 0].mean().item())
        row = {
            "alpha": a, "ppl_only_l1": p_all, "ppl_keep_pos0": p_no0, "ppl_keep_top4": p_no4,
            "k_snr": k_snr, "pos0_min_cos": cos0, "pos0_max_dk": dk0, "max_dlogit": max_dl,
            "pos0_attn_mass": p0_attn, "worst_tok_pos": wp + 1, "worst_tok_dnll": float(dnll[wp].item()),
        }
        sweep_16a.append(row)
        print(f"  {a:6.2f} | {p_all:8.2f} | {p_no0:8.2f} | {p_no4:8.2f} | {k_snr:6.2f} | {cos0:6.4f} | {dk0:6.2f} | {p0_attn*100:7.2f}% | {max_dl:7.2f} | {wt:>14}")

    # Test keeping ONLY pos 0 FP16 for ALL layers (L1..L27) and L1-ONLY on S9 c0 at a=18.0
    kq18 = PackedAltCodec("BW16", 128, 2, 18.0, 42, rm)
    vq18 = PackedAltCodec("BW16", 128, 2, 18.0, 43, rm)
    p_allq, _ = eval_chunk(model, s9_c0, kq18, vq18)
    p_allq_no0, _ = eval_chunk(model, s9_c0, kq18, vq18, keep_pos_fp16=(0,))
    p_allq_no4, _ = eval_chunk(model, s9_c0, kq18, vq18, keep_pos_fp16=top4_pos)
    p_allq_nol1, _ = eval_chunk(model, s9_c0, kq18, vq18, skip_layers=(0, 1))
    print(f"\n  S9 c0 ALL-Q (BW16 alt a=18.0): full={p_allq:.2f} | keep pos0 FP16={p_allq_no0:.2f} | keep L1-FP16={p_allq_nol1:.2f} | keep L1-top4 pos FP16={p_allq_no4:.2f}")
    # Also inspect exact token 0's norm & logit jump at L1
    print(f"  S9 c0 pos0 token={repr(tok.decode([int(s9_c0[0,0].item())]))} | L1 ||K[0]||: H0={k_norms[0,0,0]:.2f}, H1={k_norms[0,1,0]:.2f} | FP16 pos0 attn mass={pos0_attn_base*100:.2f}%")
    # Also inspect pos0 norm in Layer 1 on S22 c3 later

    # --- Part 16B: Qwen2.5-1.5B seed=999 k3v2 spike slices (S22, S23, S4 -> 0-indexed 21, 22, 3) ---
    print("\n  [16B] Qwen2.5-1.5B seed=999 k3v2 spike slices (S22, S23, S4): checking Layer-1 & pos0!")
    kq_999 = PackedAltCodec("BW16", 128, 3, 34.0, 999, rm)
    vq_999 = PackedAltCodec("BW16", 128, 2, 18.0, 1000, rm)
    e8k_999 = PackedAltCodec("E8", 128, 3, 20.0, 999, rm)
    e8v_999 = PackedAltCodec("E8", 128, 2, 11.0, 1000, rm)
    spikes_16b = {}
    for s_label, s_idx in [("S22", 21), ("S23", 22), ("S4", 3)]:
        s_ids = all_ids[:, 512 + s_idx * 2048 : 512 + (s_idx + 1) * 2048]
        # Find worst 512-token chunk for BW16 - E8
        ch_rows = []
        worst_c, worst_gap = 0, -1e9
        for ci in range(4):
            ch = s_ids[:, ci * 512 : (ci + 1) * 512]
            pf, _ = eval_chunk(model, ch, None, None)
            pb, _ = eval_chunk(model, ch, kq_999, vq_999)
            pe, _ = eval_chunk(model, ch, e8k_999, e8v_999)
            ch_rows.append((ci, pf, pe, pb))
            if (pb - pe) > worst_gap:
                worst_gap, worst_c = (pb - pe), ci
        ch_w = s_ids[:, worst_c * 512 : (worst_c + 1) * 512]
        pb_all, _ = eval_chunk(model, ch_w, kq_999, vq_999)
        pb_no_l1, _ = eval_chunk(model, ch_w, kq_999, vq_999, skip_layers=(0, 1))
        pb_only_l1, _ = eval_chunk(model, ch_w, kq_999, vq_999, only_layer=1)
        pb_no_p0, _ = eval_chunk(model, ch_w, kq_999, vq_999, keep_pos_fp16=(0,))
        # Find top-3 worst single layers if kept FP16 (only check if L1 didn't fix it)
        best_fix = (1, pb_no_l1)
        if pb_no_l1 > ch_rows[worst_c][2] + 5.0:
            for li in range(2, 28):
                pl, _ = eval_chunk(model, ch_w, kq_999, vq_999, skip_layers=(0, li))
                if pl < best_fix[1]:
                    best_fix = (li, pl)
        spikes_16b[s_label] = {
            "chunks": ch_rows, "worst_c": worst_c,
            "all_q": pb_all, "keep_l1_fp16": pb_no_l1, "only_l1_q": pb_only_l1, "keep_pos0_fp16": pb_no_p0,
            "best_single_layer_fp16": list(best_fix),
        }
        print(f"    {s_label} chunks (FP16 | E8 | BW16): " + " | ".join(f"c{ci}: {pf:.1f}/{pe:.1f}/{pb:.1f}" for ci, pf, pe, pb in ch_rows))
        print(f"      worst c{worst_c}: allQ={pb_all:.2f} | keepL1_FP16={pb_no_l1:.2f} | onlyL1_Q={pb_only_l1:.2f} | keep_pos0={pb_no_p0:.2f} | bestFix=L{best_fix[0]}->{best_fix[1]:.2f}")

    return {
        "fp16_s9_c0": fp16_ppl,
        "top5_l1_norms": [(int(i), float(v), tok.decode([int(s9_c0[0, i].item())])) for v, i in zip(top_pos.values.tolist(), top_pos.indices.tolist())],
        "pos0_attn_mass_fp16": pos0_attn_base,
        "sweep_16a": sweep_16a,
        "s9_c0_allq_a18": {"full": p_allq, "keep_pos0": p_allq_no0, "keep_l1_top4": p_allq_no4},
        "spikes_16b": spikes_16b,
    }


def main():
    import sys
    only_16_18 = "--only-16-18" in sys.argv
    t0 = time.time()
    print("=" * 96)
    print("  STEP 3 DIAGNOSTIC: #18 (k3v2 +1.56 MiB) | #17 (SIM->PACKED GAP) | #16 (L1 S9 & s999 SPIKES)")
    print("=" * 96)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm, _ = build_rm14(DEVICE)

    out = {
        "diag_18": run_diag_18(),
        "diag_17": {} if only_16_18 else run_diag_17(rm),
        "diag_16": run_diag_16(rm),
        "elapsed_s": time.time() - t0,
    }
    with open("diag_step3_16_17_18_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved diag_step3_16_17_18_results.json in {out['elapsed_s']:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
