"""
Step 5 (#11 + #12 + #9): Real Bit-Packed KIVI + Disjoint Held-Out Confirmation (S49..S96 & S97..S144)

Fixes ALL hyperparameters in advance (NO tuning on S49..S144!):
  - E8/8E8 alt k3v2:   alpha_K = 20.0, alpha_V = 11.0, pullback 0.92x14, real FP16 norms
  - BW16/8BW16 alt k3v2: alpha_K = 34.0, alpha_V = 18.0, pullback 0.92x14, real FP16 norms
  - E8P-65536 k2v2:    alpha = 11.75 (K&V), real FP16 norms
  - TQ-2b / TQ-3b:     exact Beta Lloyd-Max, real FP16 norms
  - KIVI (g=64, g=128): REAL bit-packed asymmetric INT2/INT3 (per-channel K, per-token V),
                        real FP16 scale + FP16 zero-point, verified max_err = 0.0 unpack round-trip.

Two completely disjoint, never-before-seen 48-slice confirmation blocks (98,304 tokens each,
zero overlap with S1..S48 or with each other, fresh rotation seeds 2027 and 3037):
  - Block 2: S49..S96  (indices 48..95,  seed=2027) -> L0 FP16 + L0+L1 FP16
  - Block 3: S97..S144 (indices 96..143, seed=3037) -> L0+L1 FP16 core comparison
"""

import json
import math
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def random_orthogonal(dim: int, seed: int, device: str) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float32))
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    return (q * d.unsqueeze(0)).to(device=device, dtype=torch.float32)


def build_rm14(device: str = DEVICE) -> torch.Tensor:
    bits = np.array([[((i >> b) & 1) for b in range(4)] for i in range(16)], dtype=np.float32)
    rm = [(a0 + bits @ np.array([(m >> b) & 1 for b in range(4)], dtype=np.float32)) % 2 for a0 in (0, 1) for m in range(16)]
    return torch.tensor(np.stack(rm), dtype=torch.float32, device=device)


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


def make_dither(dim: int, n_blocks: int, device: str) -> torch.Tensor:
    primes = (2, 3, 5, 7, 11, 13, 17, 19) if dim == 8 else (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
    base = torch.tensor([math.sqrt(p) * 1e-3 for p in primes], dtype=torch.float32, device=device).unsqueeze(0)
    s = torch.where((torch.arange(n_blocks, device=device) & 1) == 0, 1.0, -1.0).unsqueeze(1)
    return s * base


# ==============================================================================
# REAL BIT-PACKED KIVI (UINT8 2-BIT & 3-BIT PACKER + EXACT ROUND-TRIP PROOF)
# ==============================================================================
def pack_uint2(q: torch.Tensor) -> torch.Tensor:
    """Pack last dim (multiple of 4) of uint8 values in [0,3] into uint8 bytes."""
    r = q.reshape(*q.shape[:-1], -1, 4)
    return (r[..., 0] | (r[..., 1] << 2) | (r[..., 2] << 4) | (r[..., 3] << 6)).to(torch.uint8)


def unpack_uint2(p: torch.Tensor) -> torch.Tensor:
    out = torch.stack([(p >> 0) & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], dim=-1)
    return out.reshape(*p.shape[:-1], -1).to(torch.uint8)


def pack_uint3(q: torch.Tensor) -> torch.Tensor:
    """Pack last dim (multiple of 8) of uint8 values in [0,7] into 3 uint8 bytes per 8 codes."""
    r = q.reshape(*q.shape[:-1], -1, 8).to(torch.int32)
    w = (
        r[..., 0] | (r[..., 1] << 3) | (r[..., 2] << 6) | (r[..., 3] << 9)
        | (r[..., 4] << 12) | (r[..., 5] << 15) | (r[..., 6] << 18) | (r[..., 7] << 21)
    )
    b0 = (w & 0xFF).to(torch.uint8)
    b1 = ((w >> 8) & 0xFF).to(torch.uint8)
    b2 = ((w >> 16) & 0xFF).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=-1).reshape(*q.shape[:-1], -1)


def unpack_uint3(p: torch.Tensor) -> torch.Tensor:
    b = p.reshape(*p.shape[:-1], -1, 3).to(torch.int32)
    w = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    out = torch.stack([(w >> (3 * j)) & 7 for j in range(8)], dim=-1)
    return out.reshape(*p.shape[:-1], -1).to(torch.uint8)


def verify_kivi_bitpack() -> dict:
    g = torch.Generator(device=DEVICE).manual_seed(2027)
    q2 = torch.randint(0, 4, (1000, 64), generator=g, device=DEVICE, dtype=torch.uint8)
    p2 = pack_uint2(q2)
    u2 = unpack_uint2(p2)
    e2 = int((q2 != u2).sum().item())
    q3 = torch.randint(0, 8, (1000, 64), generator=g, device=DEVICE, dtype=torch.uint8)
    p3 = pack_uint3(q3)
    u3 = unpack_uint3(p3)
    e3 = int((q3 != u3).sum().item())
    assert e2 == 0 and e3 == 0, f"KIVI pack mismatch: e2={e2}, e3={e3}"
    print(f"  KIVI bit-pack check: uint2 ({q2.numel()} vals -> {p2.numel()} B, errs={e2}) | uint3 ({q3.numel()} vals -> {p3.numel()} B, errs={e3})")
    return {"u2_errs": e2, "u3_errs": e3}


class KIVIPackedCodec:
    """Real bit-packed asymmetric KIVI with FP16 group scale + FP16 zero-point."""

    def __init__(self, k_bits: int, v_bits: int, group_size: int = 64):
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.g = group_size

    def _quant_pack_unpack_groups(self, x: torch.Tensor, bits: int) -> torch.Tensor:
        # x: (..., g) float32
        qmax = float((1 << bits) - 1)
        mn = x.amin(dim=-1, keepdim=True).to(torch.float16)
        mx = x.amax(dim=-1, keepdim=True).to(torch.float16)
        scale = ((mx.float() - mn.float()) / qmax).clamp_min(1e-8).to(torch.float16)
        q = torch.round((x - mn.float()) / scale.float()).clamp(0.0, qmax).to(torch.uint8)
        if bits == 2:
            q_rec = unpack_uint2(pack_uint2(q))
        elif bits == 3:
            q_rec = unpack_uint3(pack_uint3(q))
        else:
            raise ValueError(bits)
        return q_rec.float() * scale.float() + mn.float()

    def quantize_kv(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, T, D = k.shape
        g = self.g
        assert T % g == 0 and D % g == 0, f"T={T}, D={D} must be divisible by g={g}"
        # Keys: per-channel along token dimension T in groups of g
        kc = k.float().permute(0, 1, 3, 2).reshape(B, H, D, T // g, g)
        kd = self._quant_pack_unpack_groups(kc, self.k_bits).reshape(B, H, D, T).permute(0, 1, 3, 2).to(k.dtype)
        # Values: per-token along head-dim D in groups of g
        vc = v.float().reshape(B, H, T, D // g, g)
        vd = self._quant_pack_unpack_groups(vc, self.v_bits).reshape(B, H, T, D).to(v.dtype)
        return kd, vd


def compute_lloyd_max_beta(dim: int, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    from scipy.special import beta as beta_fn
    k = 1 << bits
    hi = min(1.0, 6.0 / math.sqrt(dim))
    grid = np.linspace(-hi, hi, 4001)
    pdf = np.power(np.maximum(1.0 - grid * grid, 0.0), (dim - 3) / 2.0) / beta_fn(0.5, (dim - 1) / 2.0)
    pdf = pdf / (pdf.sum() + 1e-30)
    c = np.linspace(-0.75 * hi, 0.75 * hi, k)
    for _ in range(200):
        b = 0.5 * (c[:-1] + c[1:])
        idx = np.clip(np.searchsorted(np.concatenate(([-hi - 1], b, [hi + 1])), grid, side="right") - 1, 0, k - 1)
        nc = np.array([np.sum(grid[idx == j] * pdf[idx == j]) / pdf[idx == j].sum() if (idx == j).any() else c[j] for j in range(k)])
        nc = 0.5 * (nc - nc[::-1])
        if np.max(np.abs(nc - c)) < 1e-12:
            c = nc
            break
        c = nc
    return torch.tensor(c, dtype=torch.float32), torch.tensor(0.5 * (c[:-1] + c[1:]), dtype=torch.float32)


def build_e8p_abs256(device: str = DEVICE) -> Tuple[torch.Tensor, torch.Tensor]:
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
    rec(0, [], 0.0)
    p_eq12.sort(key=lambda p: (max(p), p))
    abs256 = torch.tensor(p_le10 + p_eq12[:29], dtype=torch.float32, device=device)
    return abs256, abs256.pow(2).sum(dim=1)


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
        nrm16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        return (self.c[torch.bucketize(rot.contiguous(), self.b)] @ self.Pi) * nrm16


class E8P65536Fast:
    def __init__(self, dim: int, abs256: torch.Tensor, an2: torch.Tensor, seed: int, alpha: float = 11.75):
        self.dim, self.abs256, self.abs256T, self.an2, self.alpha = dim, abs256, abs256.T.contiguous(), an2, alpha
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()

    def _nearest(self, blk: torch.Tensor) -> torch.Tensor:
        best_d = torch.full((blk.shape[0],), float("inf"), device=blk.device)
        best_c = torch.zeros_like(blk)
        ar = torch.arange(blk.shape[0], device=blk.device)
        for sh in (0.25, -0.25):
            y = blk - sh
            yn2 = y.pow(2).sum(dim=1)
            ay = y.abs()
            sy = torch.where(y >= 0, 1.0, -1.0)
            dots = ay @ self.abs256T
            odd = (torch.round(sy @ self.abs256T).long() & 1) == 1
            if odd.any():
                mp = torch.full_like(dots, float("inf"))
                for i in range(8):
                    mp = torch.minimum(mp, 2.0 * ay[:, i : i + 1] * self.abs256[:, i].unsqueeze(0))
                dots = torch.where(odd, dots - mp, dots)
            dist = yn2.unsqueeze(1) + self.an2.unsqueeze(0) - 2.0 * dots
            bi = dist.argmin(dim=1)
            bd = dist[ar, bi]
            wa = self.abs256[bi]
            wc = sy * wa
            wo = (torch.round(wc.sum(dim=1)).long() & 1) == 1
            if wo.any():
                co = wc[wo].clone()
                fl = (ay[wo] * wa[wo]).argmin(dim=1, keepdim=True)
                co.scatter_(1, fl, -co.gather(1, fl))
                wc[wo] = co
            wc = wc + sh
            imp = bd < best_d
            best_d = torch.where(imp, bd, best_d)
            best_c = torch.where(imp.unsqueeze(1), wc, best_c)
        return best_c

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        return ((self._nearest(rot.reshape(-1, 8) * self.alpha) / self.alpha).reshape(-1, self.dim) @ self.Pi) * nrm16


class LatticeVoronoiAlt:
    def __init__(self, lattice: str, dim: int, bits: int, alpha: float, rm: torch.Tensor, seed: int, decay: float = 0.92, steps: int = 14):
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
        eps = make_dither(self.bd, blk.shape[0], blk.device)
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
        nrm16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm16


def eval_slice(model, ids: torch.Tensor, kq, vq, kivi=None, skip_layers=(0,)) -> float:
    orig = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    def q_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if (kq is None and kivi is None) or i in skip_layers:
            return orig(q, k, v, *args, **kwargs)
        if kivi is not None:
            kd, vd = kivi.quantize_kv(k, v)
            return orig(q, kd, vd, *args, **kwargs)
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


def paired_report(label: str, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    from scipy import stats as sp
    dp, dl = a - b, np.log(a) - np.log(b)
    n = len(dp)
    idx = rng.integers(0, n, size=(10000, n))
    mp, sp_sd = float(dp.mean()), float(dp.std(ddof=1))
    tp = mp / (sp_sd / math.sqrt(n)) if sp_sd > 0 else 0.0
    pp = float(2.0 * sp.t.sf(abs(tp), df=n - 1))
    bplo, bphi = np.percentile(dp[idx].mean(axis=1), [2.5, 97.5]).tolist()
    ml, sl_sd = float(dl.mean()), float(dl.std(ddof=1))
    tl = ml / (sl_sd / math.sqrt(n)) if sl_sd > 0 else 0.0
    pl = float(2.0 * sp.t.sf(abs(tl), df=n - 1))
    bllo, blhi = np.percentile(dl[idx].mean(axis=1), [2.5, 97.5]).tolist()
    wins = int((dl < 0).sum())
    print(
        f"  {label:<44} | PPL {mp:+6.3f} (t={tp:+5.2f}, p={pp:.4f}) "
        f"| logPPL {ml:+.4f} (t={tl:+5.2f}, p={pl:.4f}, boot[{bllo:+.4f},{blhi:+.4f}]) | wins {wins}/{n}"
    )
    return {"ppl": {"mean": mp, "sd": sp_sd, "t": tp, "p": pp, "boot95": [bplo, bphi]},
            "log_ppl": {"mean": ml, "sd": sl_sd, "t": tl, "p": pl, "boot95": [bllo, blhi]}, "wins": wins, "n": n}


def main():
    t0 = time.time()
    print("=" * 98)
    print("  STEP 5 (#11 + #12 + #9): REAL BIT-PACKED KIVI + DISJOINT HELD-OUT S49..S96 & S97..S144")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    kivi_check = verify_kivi_bitpack()
    rm = build_rm14(DEVICE)
    abs256, an2 = build_e8p_abs256(DEVICE)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mname = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(mname)
    model = AutoModelForCausalLM.from_pretrained(
        mname, dtype=torch.float16 if DEVICE == "cuda" else torch.float32, attn_implementation="sdpa"
    ).to(DEVICE).eval()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    all_ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)
    print(f"  WikiText-2 tokens: {all_ids.shape[1]:,} | max 2048-tok slices from 512: {(all_ids.shape[1]-512)//2048}")
    s_b2 = [all_ids[:, 512 + i * 2048 : 512 + (i + 1) * 2048] for i in range(48, 96)]    # S49..S96
    s_b3 = [all_ids[:, 512 + i * 2048 : 512 + (i + 1) * 2048] for i in range(96, 144)]   # S97..S144
    rng = np.random.default_rng(2027)

    # Exact T=65,536 VRAM summary (Qwen2.5-1.5B: 28L, H=2, D=128)
    print("\n  Exact T=65,536 Qwen2.5-1.5B KV-cache sizes (L0 FP16 / L0+L1 FP16):")
    print("    FP16 baseline          : 1792.00 MiB (16.000 bpd, 1.00x)")
    print("    BW16/E8/TQ k2v2        :  293.50 MiB ( 2.621 bpd, 6.11x) /  349.00 MiB (3.116 bpd, 5.13x) [Q=2.125 bpd]")
    print("    BW16/E8/TQ k3v2        :  347.50 MiB ( 3.103 bpd, 5.16x) /  401.00 MiB (3.580 bpd, 4.47x) [Q=2.625 bpd]")
    print("    KIVI g=64  k2v2 (real) :  334.00 MiB ( 2.982 bpd, 5.37x) /  388.00 MiB (3.464 bpd, 4.62x) [Q=2.500 bpd]")
    print("    KIVI g=64  k3v2 (real) :  388.00 MiB ( 3.464 bpd, 4.62x) /  440.00 MiB (3.929 bpd, 4.07x) [Q=3.000 bpd]")
    print("    KIVI g=128 k3v2 (real) :  361.00 MiB ( 3.223 bpd, 4.96x) /  414.00 MiB (3.696 bpd, 4.33x) [Q=2.750 bpd]")

    # --- BLOCK 2: S49..S96 (N=48, completely disjoint, fresh seed=2027) ---
    print("\n[BLOCK 2] DISJOINT HELD-OUT S49..S96 (N=48, 98,304 tokens, fresh seed=2027)")
    b2_cfgs = [
        ("FP16", None, None, None, (0,)),
        ("KIVI k2v2 g=64 L0", None, None, KIVIPackedCodec(2, 2, 64), (0,)),
        ("KIVI k3v2 g=64 L0", None, None, KIVIPackedCodec(3, 2, 64), (0,)),
        ("KIVI k3v2 g=128 L0", None, None, KIVIPackedCodec(3, 2, 128), (0,)),
        ("E8P-65536 k2v2 L0", E8P65536Fast(128, abs256, an2, 2027, 11.75), E8P65536Fast(128, abs256, an2, 2028, 11.75), None, (0,)),
        ("TQ k3v2 L0", TQFP16(128, 3, 2027), TQFP16(128, 2, 2028), None, (0,)),
        ("E8/8E8 alt k3v2 L0", LatticeVoronoiAlt("E8", 128, 3, 20.0, rm, 2027), LatticeVoronoiAlt("E8", 128, 2, 11.0, rm, 2028), None, (0,)),
        ("BW16/8BW16 alt k3v2 L0", LatticeVoronoiAlt("BW16", 128, 3, 34.0, rm, 2027), LatticeVoronoiAlt("BW16", 128, 2, 18.0, rm, 2028), None, (0,)),
        ("KIVI k3v2 g=64 L0+L1", None, None, KIVIPackedCodec(3, 2, 64), (0, 1)),
        ("E8/8E8 alt k3v2 L0+L1", LatticeVoronoiAlt("E8", 128, 3, 20.0, rm, 2027), LatticeVoronoiAlt("E8", 128, 2, 11.0, rm, 2028), None, (0, 1)),
        ("BW16/8BW16 alt k3v2 L0+L1", LatticeVoronoiAlt("BW16", 128, 3, 34.0, rm, 2027), LatticeVoronoiAlt("BW16", 128, 2, 18.0, rm, 2028), None, (0, 1)),
    ]
    b2 = {}
    for nm, kq, vq, kv, sk in b2_cfgs:
        ts = time.time()
        vals = np.array([eval_slice(model, s, kq, vq, kivi=kv, skip_layers=sk) for s in s_b2], dtype=np.float64)
        b2[nm] = vals.tolist()
        print(f"  {nm:<28} | {vals.mean():6.3f} +- {vals.std(ddof=1):5.3f} | med {np.median(vals):5.2f} | min {vals.min():5.2f} | max {vals.max():6.2f} | {time.time()-ts:5.1f}s", flush=True)

    print("\n  PAIRED BLOCK 2 DIFFERENCES (S49..S96, N=48, df=47, seed=2027):")
    b2_pairs = {}
    for lbl, ka, kb in [
        ("KIVI k2v2 g=64 - E8P-65536 (L0)", "KIVI k2v2 g=64 L0", "E8P-65536 k2v2 L0"),
        ("BW16 k3v2 - KIVI k3v2 g=64 (L0)", "BW16/8BW16 alt k3v2 L0", "KIVI k3v2 g=64 L0"),
        ("BW16 k3v2 - KIVI k3v2 g=128 (L0)", "BW16/8BW16 alt k3v2 L0", "KIVI k3v2 g=128 L0"),
        ("BW16 k3v2 - E8/8E8 (L0)", "BW16/8BW16 alt k3v2 L0", "E8/8E8 alt k3v2 L0"),
        ("BW16 k3v2 - TQ k3v2 (L0)", "BW16/8BW16 alt k3v2 L0", "TQ k3v2 L0"),
        ("BW16 k3v2 - KIVI k3v2 g=64 (L0+L1)", "BW16/8BW16 alt k3v2 L0+L1", "KIVI k3v2 g=64 L0+L1"),
        ("BW16 k3v2 - E8/8E8 (L0+L1)", "BW16/8BW16 alt k3v2 L0+L1", "E8/8E8 alt k3v2 L0+L1"),
    ]:
        b2_pairs[lbl] = paired_report(lbl, np.array(b2[ka]), np.array(b2[kb]), rng)

    # --- BLOCK 3: S97..S144 (N=48, completely disjoint, fresh seed=3037, L0+L1 FP16 core) ---
    print("\n[BLOCK 3] DISJOINT HELD-OUT S97..S144 (N=48, 98,304 tokens, fresh seed=3037, L0+L1 FP16)")
    b3_cfgs = [
        ("FP16", None, None, None, (0, 1)),
        ("KIVI k3v2 g=64 L0+L1", None, None, KIVIPackedCodec(3, 2, 64), (0, 1)),
        ("TQ k3v2 L0+L1", TQFP16(128, 3, 3037), TQFP16(128, 2, 3038), None, (0, 1)),
        ("E8/8E8 alt k3v2 L0+L1", LatticeVoronoiAlt("E8", 128, 3, 20.0, rm, 3037), LatticeVoronoiAlt("E8", 128, 2, 11.0, rm, 3038), None, (0, 1)),
        ("BW16/8BW16 alt k3v2 L0+L1", LatticeVoronoiAlt("BW16", 128, 3, 34.0, rm, 3037), LatticeVoronoiAlt("BW16", 128, 2, 18.0, rm, 3038), None, (0, 1)),
    ]
    b3 = {}
    for nm, kq, vq, kv, sk in b3_cfgs:
        ts = time.time()
        vals = np.array([eval_slice(model, s, kq, vq, kivi=kv, skip_layers=sk) for s in s_b3], dtype=np.float64)
        b3[nm] = vals.tolist()
        print(f"  {nm:<28} | {vals.mean():6.3f} +- {vals.std(ddof=1):5.3f} | med {np.median(vals):5.2f} | min {vals.min():5.2f} | max {vals.max():6.2f} | {time.time()-ts:5.1f}s", flush=True)

    print("\n  PAIRED BLOCK 3 DIFFERENCES (S97..S144, N=48, df=47, seed=3037, L0+L1 FP16):")
    b3_pairs = {}
    for lbl, ka, kb in [
        ("BW16 k3v2 - KIVI k3v2 g=64 (L0+L1)", "BW16/8BW16 alt k3v2 L0+L1", "KIVI k3v2 g=64 L0+L1"),
        ("BW16 k3v2 - E8/8E8 (L0+L1)", "BW16/8BW16 alt k3v2 L0+L1", "E8/8E8 alt k3v2 L0+L1"),
        ("BW16 k3v2 - TQ k3v2 (L0+L1)", "BW16/8BW16 alt k3v2 L0+L1", "TQ k3v2 L0+L1"),
    ]:
        b3_pairs[lbl] = paired_report(lbl, np.array(b3[ka]), np.array(b3[kb]), rng)

    out = {
        "kivi_check": kivi_check,
        "block2_s49_s96_seed2027": b2, "block2_pairs": b2_pairs,
        "block3_s97_s144_seed3037": b3, "block3_pairs": b3_pairs,
        "elapsed_s": time.time() - t0,
    }
    with open("step5_kivi_and_heldout_s49_s144_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved step5_kivi_and_heldout_s49_s144_results.json in {out['elapsed_s']:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
