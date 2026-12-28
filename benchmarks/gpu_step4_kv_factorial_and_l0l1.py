"""
Step 4 (#14 + #19):
  #14 (Part A): Clean K-only factorial on Qwen2.5-1.5B (N=48, 98,304 tokens, seed=42, L0 FP16)
                holding the EXACT SAME V codec (E8P-65536 V, alpha=11.75, seed=43) fixed across
                every k3v2 K codec (TQ-3b, E8/8E8 Voronoi, E8-sph-3b*, BW16/8BW16 Voronoi, BW16-sph-3b*),
                so K-codec gains are strictly isolated from V-codec changes.
                Also compares TQ-3b, E8/8E8, and BW16/8BW16 with fixed TQ-2b V (fast secondary check).
  #19 (Part B): First-layer / sink-token / centering ablation (N=24, S1..S24 = 49,152 tokens,
                which includes S4, S9, S13, S22, S23):
                  - all-28Q (quantize Layer 0 too)
                  - L0 FP16 (baseline)
                  - L0+L1 FP16 (and exact T=65,536 VRAM formula noted)
                  - L0 FP16 + 1 FP16 sink token (pos 0) per quantized layer
                  - L0 FP16 + per-head mean centering (oracle diagnostic for Layer-1 DC offset)
                tested on BW16 k2v2 (seed=42), BW16 k3v2 (seed=42), and Qwen seed=999 k3v2
                (BW16 vs E8/8E8 under L0+L1 FP16).
"""

import json
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def snr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    xf = x.float()
    return float(10.0 * torch.log10((xf.pow(2).mean() + 1e-12) / ((xf - x_hat.float()).pow(2).mean() + 1e-12)).item())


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


class LatticeSphereCodec:
    def __init__(self, lattice: str, dim: int, R2: float, alpha: float, rm: torch.Tensor, seed: int, decay: float = 0.92, steps: int = 16):
        self.lattice, self.dim, self.R2, self.alpha, self.rm = lattice, dim, float(R2), float(alpha), rm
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
        z = self._ql(blk * a)
        ok = z.pow(2).sum(dim=-1) <= self.R2 + 1e-6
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
            ok[bad] = zb.pow(2).sum(dim=-1) <= self.R2 + 1e-6
        if not ok.all():
            z[~ok] = 0.0
        return z

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm16


def eval_slice(model, ids: torch.Tensor, kq, vq, skip_layers=(0,), keep_pos0=False, center_k=False) -> float:
    orig = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    def q_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if kq is None or i in skip_layers:
            return orig(q, k, v, *args, **kwargs)
        B, H, T, D = k.shape
        if center_k:
            mu = k.float().mean(dim=2, keepdim=True)
            kc = (k.float() - mu).reshape(-1, D)
            kd = (kq.round_trip(kc).reshape(B, H, T, D) + mu).to(k.dtype)
        else:
            kd = kq.round_trip(k.reshape(-1, D)).reshape(B, H, T, D).to(k.dtype)
        vd = v if vq is None else vq.round_trip(v.reshape(-1, D)).reshape(B, H, T, D).to(v.dtype)
        if keep_pos0:
            kd[:, :, 0, :] = k[:, :, 0, :]
            if vq is not None:
                vd[:, :, 0, :] = v[:, :, 0, :]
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
        f"  {label:<40} | PPL {mp:+6.3f} (t={tp:+5.2f}, p={pp:.4f}) "
        f"| logPPL {ml:+.4f} (t={tl:+5.2f}, p={pl:.4f}, boot[{bllo:+.4f},{blhi:+.4f}]) | wins {wins}/{n}"
    )
    return {"ppl": {"mean": mp, "sd": sp_sd, "t": tp, "p": pp, "boot95": [bplo, bphi]},
            "log_ppl": {"mean": ml, "sd": sl_sd, "t": tl, "p": pl, "boot95": [bllo, blhi]}, "wins": wins, "n": n}


def main():
    t0 = time.time()
    print("=" * 98)
    print("  STEP 4 (#14 + #19): CLEAN K/V FACTORIAL (FIXED V) + L0/L1/SINK/CENTERING ABLATION")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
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
    slices48 = [all_ids[:, 512 + i * 2048 : 512 + (i + 1) * 2048] for i in range(48)]
    slices24 = slices48[:24]
    rng = np.random.default_rng(2026)

    # ==========================================================================
    # PART A (#14): CLEAN K-ONLY FACTORIAL (FIXED E8P-65536 V, N=48, seed=42)
    # ==========================================================================
    print("\n[PART A: #14] CLEAN k3v2 K-ONLY FACTORIAL — FIXED IDENTICAL E8P-65536 V (N=48, seed=42, L0 FP16)")
    e8p_v = E8P65536Fast(128, abs256, an2, 43, alpha=11.75)
    tq_k3 = TQFP16(128, 3, 42)
    e8_k3 = LatticeVoronoiAlt("E8", 128, 3, 20.0, rm, 42)
    e8s_k3 = LatticeSphereCodec("E8", 128, 44.0, 20.0, rm, 42)
    bw_k3 = LatticeVoronoiAlt("BW16", 128, 3, 34.0, rm, 42)
    bws_k3 = LatticeSphereCodec("BW16", 128, 212.0, 34.0, rm, 42)

    part_a_cfg = [
        ("TQ-3b K + E8P V", tq_k3, e8p_v),
        ("E8/8E8 K + E8P V", e8_k3, e8p_v),
        ("E8-sph-3b* K + E8P V", e8s_k3, e8p_v),
        ("BW16/8BW16 K + E8P V", bw_k3, e8p_v),
        ("BW16-sph-3b* K + E8P V", bws_k3, e8p_v),
    ]
    part_a = {}
    for nm, kq, vq in part_a_cfg:
        ts = time.time()
        vals = np.array([eval_slice(model, s, kq, vq) for s in slices48], dtype=np.float64)
        part_a[nm] = vals.tolist()
        print(f"  {nm:<28} | {vals.mean():6.3f} +- {vals.std(ddof=1):5.3f} | med {np.median(vals):5.2f} | min {vals.min():5.2f} | max {vals.max():6.2f} | {time.time()-ts:5.1f}s", flush=True)

    print("\n  PAIRED K-ONLY DIFFERENCES (FIXED IDENTICAL E8P-65536 V, N=48, df=47):")
    a_pairs = {}
    for lbl, ka, kb in [
        ("BW16/8BW16 - E8-sph-3b* (same E8P V)", "BW16/8BW16 K + E8P V", "E8-sph-3b* K + E8P V"),
        ("BW16-sph-3b* - E8-sph-3b* (same E8P V)", "BW16-sph-3b* K + E8P V", "E8-sph-3b* K + E8P V"),
        ("BW16/8BW16 - E8/8E8 (same E8P V)", "BW16/8BW16 K + E8P V", "E8/8E8 K + E8P V"),
        ("BW16/8BW16 - TQ-3b (same E8P V)", "BW16/8BW16 K + E8P V", "TQ-3b K + E8P V"),
        ("E8-sph-3b* - E8/8E8 (same E8P V)", "E8-sph-3b* K + E8P V", "E8/8E8 K + E8P V"),
        ("BW16-sph-3b* - BW16/8BW16 (same E8P V)", "BW16-sph-3b* K + E8P V", "BW16/8BW16 K + E8P V"),
    ]:
        a_pairs[lbl] = paired_report(lbl, np.array(part_a[ka]), np.array(part_a[kb]), rng)

    # Also test fixed TQ-2b V (fast: ~23s for TQ, ~100s for E8/BW16) on N=24 to confirm V-invariance
    print("\n[PART A2: #14] K-ONLY CHECK WITH FIXED TQ-2b V (N=24, S1..S24, seed=42, L0 FP16)")
    tq_v2 = TQFP16(128, 2, 43)
    part_a2 = {}
    for nm, kq, vq in [
        ("TQ-3b K + TQ-2b V", tq_k3, tq_v2),
        ("E8/8E8 K + TQ-2b V", e8_k3, tq_v2),
        ("BW16/8BW16 K + TQ-2b V", bw_k3, tq_v2),
    ]:
        ts = time.time()
        vals = np.array([eval_slice(model, s, kq, vq) for s in slices24], dtype=np.float64)
        part_a2[nm] = vals.tolist()
        print(f"  {nm:<28} | {vals.mean():6.3f} +- {vals.std(ddof=1):5.3f} | med {np.median(vals):5.2f} | min {vals.min():5.2f} | max {vals.max():6.2f} | {time.time()-ts:5.1f}s", flush=True)
    a2_pairs = {
        "BW16/8BW16 - E8/8E8 (TQ-2b V)": paired_report("BW16/8BW16 - E8/8E8 (TQ-2b V)", np.array(part_a2["BW16/8BW16 K + TQ-2b V"]), np.array(part_a2["E8/8E8 K + TQ-2b V"]), rng),
        "BW16/8BW16 - TQ-3b (TQ-2b V)": paired_report("BW16/8BW16 - TQ-3b (TQ-2b V)", np.array(part_a2["BW16/8BW16 K + TQ-2b V"]), np.array(part_a2["TQ-3b K + TQ-2b V"]), rng),
    }

    # ==========================================================================
    # PART B (#19): L0/L1/SINK/CENTERING ABLATION (N=24, S1..S24, Qwen2.5-1.5B)
    # ==========================================================================
    print("\n[PART B: #19] FIRST-LAYER / SINK-TOKEN / CENTERING ABLATION (N=24, S1..S24)")
    bw_k2 = LatticeVoronoiAlt("BW16", 128, 2, 18.0, rm, 42)
    bw_v2 = LatticeVoronoiAlt("BW16", 128, 2, 18.0, rm, 43)
    bw_k3_999 = LatticeVoronoiAlt("BW16", 128, 3, 34.0, rm, 999)
    bw_v2_999 = LatticeVoronoiAlt("BW16", 128, 2, 18.0, rm, 1000)
    e8_k3_999 = LatticeVoronoiAlt("E8", 128, 3, 20.0, rm, 999)
    e8_v2_999 = LatticeVoronoiAlt("E8", 128, 2, 11.0, rm, 1000)

    part_b_cfg = [
        ("BW16 k2v2 all-28Q", bw_k2, bw_v2, (), False, False),
        ("BW16 k2v2 L0 FP16", bw_k2, bw_v2, (0,), False, False),
        ("BW16 k2v2 L0+L1 FP16", bw_k2, bw_v2, (0, 1), False, False),
        ("BW16 k2v2 L0 + pos0 FP16", bw_k2, bw_v2, (0,), True, False),
        ("BW16 k2v2 L0 + centerK*", bw_k2, bw_v2, (0,), False, True),
        ("BW16 k3v2 s42 L0 FP16", bw_k3, bw_v2, (0,), False, False),
        ("BW16 k3v2 s42 L0+L1 FP16", bw_k3, bw_v2, (0, 1), False, False),
        ("BW16 k3v2 s42 L0 + pos0 FP16", bw_k3, bw_v2, (0,), True, False),
        ("BW16 k3v2 s42 L0 + centerK*", bw_k3, bw_v2, (0,), False, True),
        ("BW16 k3v2 s999 L0+L1 FP16", bw_k3_999, bw_v2_999, (0, 1), False, False),
        ("E8/8E8 k3v2 s999 L0+L1 FP16", e8_k3_999, e8_v2_999, (0, 1), False, False),
    ]
    part_b = {}
    for nm, kq, vq, sk, kp0, ck in part_b_cfg:
        ts = time.time()
        vals = np.array([eval_slice(model, s, kq, vq, skip_layers=sk, keep_pos0=kp0, center_k=ck) for s in slices24], dtype=np.float64)
        part_b[nm] = vals.tolist()
        print(f"  {nm:<30} | {vals.mean():7.3f} +- {vals.std(ddof=1):6.3f} | med {np.median(vals):6.2f} | min {vals.min():5.2f} | max {vals.max():7.2f} | {time.time()-ts:5.1f}s", flush=True)

    print("\n  PAIRED L0/L1/SINK CHECKS (N=24, df=23):")
    b_pairs = {
        "k2v2 L0+L1 - L0": paired_report("k2v2 BW16: L0+L1 FP16 - L0 FP16", np.array(part_b["BW16 k2v2 L0+L1 FP16"]), np.array(part_b["BW16 k2v2 L0 FP16"]), rng),
        "k2v2 centerK* - L0": paired_report("k2v2 BW16: centerK* - L0 FP16", np.array(part_b["BW16 k2v2 L0 + centerK*"]), np.array(part_b["BW16 k2v2 L0 FP16"]), rng),
        "k3v2 s42 L0+L1 - L0": paired_report("k3v2 s42 BW16: L0+L1 FP16 - L0 FP16", np.array(part_b["BW16 k3v2 s42 L0+L1 FP16"]), np.array(part_b["BW16 k3v2 s42 L0 FP16"]), rng),
        "k3v2 s42 pos0 - L0": paired_report("k3v2 s42 BW16: pos0 FP16 - L0 FP16", np.array(part_b["BW16 k3v2 s42 L0 + pos0 FP16"]), np.array(part_b["BW16 k3v2 s42 L0 FP16"]), rng),
        "k3v2 s42 centerK* - L0": paired_report("k3v2 s42 BW16: centerK* - L0 FP16", np.array(part_b["BW16 k3v2 s42 L0 + centerK*"]), np.array(part_b["BW16 k3v2 s42 L0 FP16"]), rng),
        "k3v2 s999 L0+L1: BW16 - E8": paired_report("k3v2 s999 L0+L1 FP16: BW16 - E8/8E8", np.array(part_b["BW16 k3v2 s999 L0+L1 FP16"]), np.array(part_b["E8/8E8 k3v2 s999 L0+L1 FP16"]), rng),
    }

    # Exact T=65,536 VRAM comparison for L0 FP16 vs L0+L1 FP16 (Qwen2.5-1.5B, 28L, H=2, D=128)
    print("\n  Exact T=65,536 VRAM for Qwen2.5-1.5B:")
    print("    FP16 baseline   : 1792.00 MiB (16.000 bpd, 1.00x)")
    print("    k2v2 L0 FP16    :  293.50 MiB ( 2.621 bpd, 6.11x) | L0+L1 FP16: 349.00 MiB (3.116 bpd, 5.13x)")
    print("    k3v2 L0 FP16    :  347.50 MiB ( 3.103 bpd, 5.16x) | L0+L1 FP16: 401.00 MiB (3.580 bpd, 4.47x)")

    out = {
        "part_a": part_a, "part_a_pairs": a_pairs,
        "part_a2": part_a2, "part_a2_pairs": a2_pairs,
        "part_b": part_b, "part_b_pairs": b_pairs,
        "elapsed_s": time.time() - t0,
    }
    with open("step4_kv_factorial_and_l0l1_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved step4_kv_factorial_and_l0l1_results.json in {out['elapsed_s']:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
