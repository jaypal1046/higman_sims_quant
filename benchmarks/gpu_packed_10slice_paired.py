"""
Definitive 10-Slice Paired Packed-vs-Simulated Comparison (Locked Alpha + FP16 Norms)

Resolves the Step 1 (42.110 / 32.670) vs Check 5 (33.723 / 33.244) BW16 difference:
  - Step 1 tuned on sub[:1024] -> alpha=19.0273 (wiener~1.02) + FP16 norms + uint32 pack/unpack
  - Check 5 tuned on sub[:2048] -> alpha=18.0000 (wiener~0.989) for biased + FP32 norms
Here we LOCK alpha explicitly (identical between biased and alt!), compute each mode's Wiener
scalar on a fixed 512x128 synthetic sphere batch, use REAL FP16 norms, canonicalize mod 4*Lambda
(identical to uint32 pack->unpack under the same prime-sqrt dither), and evaluate ALL methods on
the exact same 10 non-overlapping 2048-token Salesforce/wikitext slices (20,480 tokens total),
printing all 10 per-slice PPLs, paired per-slice differences, and win counts!
"""

import math
from typing import List, Tuple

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
    d = torch.sign(torch.diag(r)); d[d == 0] = 1.0
    return (q * d.unsqueeze(0)).to(device=device, dtype=torch.float32)


def build_rm14(device: str = DEVICE) -> torch.Tensor:
    bits = np.array([[((i >> b) & 1) for b in range(4)] for i in range(16)], dtype=np.float32)
    rm = [(a0 + bits @ np.array([(m >> b) & 1 for b in range(4)], dtype=np.float32)) % 2 for a0 in (0, 1) for m in range(16)]
    return torch.tensor(np.stack(rm), dtype=torch.float32, device=device)


def q_d8(x: torch.Tensor) -> torch.Tensor:
    z = torch.round(x)
    odd = (z.sum(dim=-1).long() & 1) == 1
    if odd.any():
        xo = x[odd]; zo = z[odd].clone()
        diff = xo - zo
        idx = diff.abs().argmax(dim=-1, keepdim=True)
        zo.scatter_add_(-1, idx, torch.where(diff.gather(-1, idx) >= 0, 1.0, -1.0))
        z = z.clone(); z[odd] = zo
    return z


def q_e8(x: torch.Tensor) -> torch.Tensor:
    p1 = q_d8(x); p2 = q_d8(x - 0.5) + 0.5
    return torch.where((x - p1).pow(2).sum(dim=-1, keepdim=True) <= (x - p2).pow(2).sum(dim=-1, keepdim=True), p1, p2)


def q_bw16(x: torch.Tensor, rm: torch.Tensor, max_blocks: int = 8192) -> torch.Tensor:
    n = x.shape[0]
    if n > max_blocks:
        return torch.cat([q_bw16(x[i : i + max_blocks], rm, max_blocks) for i in range(0, n, max_blocks)], dim=0)
    c = rm.unsqueeze(0); xv = x.unsqueeze(1)
    z = 2.0 * torch.round((xv - c) * 0.5) + c
    bad = (torch.round(z.sum(dim=-1)).long() & 3) == 2
    if bad.any():
        xb = xv.expand(n, 32, 16)[bad]; zb = z[bad]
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


class LockedLatticeK2:
    """Locked alpha (identical for biased vs alt), REAL FP16 norms."""
    def __init__(self, lattice: str, dim: int, mode: str, alpha: float, seed: int, rm: torch.Tensor):
        self.lattice, self.dim, self.mode, self.alpha, self.rm = lattice, dim, mode, alpha, rm
        self.bd = 8 if lattice == "E8" else 16
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        # Compute Wiener scalar on identical fixed synthetic sphere batch
        g = torch.Generator(device=DEVICE).manual_seed(999)
        X = torch.randn(512, dim, generator=g, device=DEVICE)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ self.PiT).reshape(-1, self.bd)[:4096]
        zh = self._quant(sub, self.alpha) / self.alpha
        self.wiener = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _quant(self, blk: torch.Tensor, a: float) -> torch.Tensor:
        z = self._ql(blk * a)
        if self.mode == "sim":
            ok = self._ql(z * 0.25).pow(2).sum(dim=-1) < 1e-6
            cs = a
            for _ in range(12):
                if ok.all(): break
                bad = ~ok; cs *= 0.88
                zb = self._ql(blk[bad] * cs)
                z = z.clone(); z[bad] = zb
                ok = ok.clone(); ok[bad] = self._ql(zb * 0.25).pow(2).sum(dim=-1) < 1e-6
            if not ok.all(): z[~ok] = 0.0
            return z
        eps = make_dither(self.bd, blk.shape[0], self.mode == "alt", blk.device)
        ok = self._ql(z * 0.25 + eps).pow(2).sum(dim=-1) < 1e-6
        cs = a
        for _ in range(14):
            if ok.all(): break
            bad = ~ok; cs *= 0.92
            zb = self._ql(blk[bad] * cs)
            z = z.clone(); z[bad] = zb
            ok = ok.clone(); ok[bad] = self._ql(zb * 0.25 + eps[bad]).pow(2).sum(dim=-1) < 1e-6
        if not ok.all(): z[~ok] = 0.0
        return z - 4.0 * self._ql(z * 0.25 + eps)

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_fp16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm_fp16


class TQ2FP16Norm:
    def __init__(self, dim: int, seed: int):
        self.dim = dim
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        s = 1.0 / math.sqrt(dim)
        self.c = torch.tensor([-1.5104 * s, -0.4528 * s, 0.4528 * s, 1.5104 * s], device=DEVICE)
        self.b = torch.tensor([-0.9816 * s, 0.0, 0.9816 * s], device=DEVICE)

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_fp16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        return (self.c[torch.bucketize(rot.contiguous(), self.b)] @ self.Pi) * nrm_fp16


def main():
    print("=" * 96)
    print("  10-SLICE LOCKED-ALPHA PAIRED TEST (FP16 NORMS, EXACT SAME 20,480 WIKITEXT-2 TOKENS)")
    print("=" * 96)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm = build_rm14(DEVICE)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-1.5B-Instruct",
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(DEVICE).eval()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    all_ids = tok(text, return_tensors="pt", truncation=True, max_length=22000)["input_ids"].to(DEVICE)

    n_slices = 10
    slices = [all_ids[:, 512 + i * 2048 : 512 + (i + 1) * 2048] for i in range(n_slices)]
    print(f"Loaded {n_slices} non-overlapping 2048-token slices ({n_slices*2048:,} tokens total)\n")

    configs = [
        ("FP16", None, None),
        ("TQ k2v2", TQ2FP16Norm(128, 42), TQ2FP16Norm(128, 43)),
        ("E8 sim (a=11.0)", LockedLatticeK2("E8", 128, "sim", 11.0, 42, rm), LockedLatticeK2("E8", 128, "sim", 11.0, 43, rm)),
        ("E8 biased +eps (a=11.0)", LockedLatticeK2("E8", 128, "biased", 11.0, 42, rm), LockedLatticeK2("E8", 128, "biased", 11.0, 43, rm)),
        ("E8 alt +-eps (a=11.0)", LockedLatticeK2("E8", 128, "alt", 11.0, 42, rm), LockedLatticeK2("E8", 128, "alt", 11.0, 43, rm)),
        ("BW16 sim (a=19.03)", LockedLatticeK2("BW16", 128, "sim", 19.0273, 42, rm), LockedLatticeK2("BW16", 128, "sim", 19.0273, 43, rm)),
        ("BW16 biased +eps (a=18.0)", LockedLatticeK2("BW16", 128, "biased", 18.0, 42, rm), LockedLatticeK2("BW16", 128, "biased", 18.0, 43, rm)),
        ("BW16 alt +-eps (a=18.0)", LockedLatticeK2("BW16", 128, "alt", 18.0, 42, rm), LockedLatticeK2("BW16", 128, "alt", 18.0, 43, rm)),
        ("BW16 biased +eps (a=19.03)", LockedLatticeK2("BW16", 128, "biased", 19.0273, 42, rm), LockedLatticeK2("BW16", 128, "biased", 19.0273, 43, rm)),
        ("BW16 alt +-eps (a=19.03)", LockedLatticeK2("BW16", 128, "alt", 19.0273, 42, rm), LockedLatticeK2("BW16", 128, "alt", 19.0273, 43, rm)),
    ]

    # Print locked Wiener scalars & Gaussian SNR once for full transparency
    g_s = torch.Generator(device=DEVICE).manual_seed(777)
    Xs = torch.randn(4096, 128, generator=g_s, device=DEVICE)
    print("  Locked codec settings (K seed=42, real FP16 norms):")
    for nm, kq, _ in configs:
        if kq is None: continue
        s = snr_db(Xs, kq.round_trip(Xs))
        extra = f"a={kq.alpha:.4f}, w={kq.wiener:.5f}" if isinstance(kq, LockedLatticeK2) else "Lloyd-Max"
        print(f"    {nm:<28} | {extra:<24} | Gauss SNR = {s:.2f} dB")

    def eval_slice(ids, kq, vq) -> float:
        orig = F.scaled_dot_product_attention
        ctr = {"idx": 0}
        def q_sdpa(q, k, v, *args, **kwargs):
            i = ctr["idx"]; ctr["idx"] += 1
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

    results = {}
    print(f"\n  {'Method':<28} | {'S1':>6} | {'Mean+-Std (10 slices)':>22} | {'Min':>6} | {'Max':>6}")
    print("  " + "-" * 78)
    for nm, kq, vq in configs:
        vals = [eval_slice(sl, kq, vq) for sl in slices]
        results[nm] = np.array(vals)
        print(f"  {nm:<28} | {vals[0]:>6.2f} | {np.mean(vals):>8.3f} +- {np.std(vals):<8.3f} | {min(vals):>6.2f} | {max(vals):>6.2f}", flush=True)

    # Full per-slice table for auditability
    print("\n  PER-SLICE PPL TABLE (S1..S10):")
    hdr = f"  {'Method':<28} | " + " ".join(f"{'S'+str(i+1):>6}" for i in range(n_slices))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for nm, _, _ in configs:
        row = " ".join(f"{v:>6.2f}" for v in results[nm])
        print(f"  {nm:<28} | {row}")

    # Paired per-slice differences (negative = first method is better / lower PPL)
    print("\n  PAIRED PER-SLICE DIFFERENCES (A - B; negative = A lower PPL than B):")
    pairs = [
        ("BW16 alt +-eps (a=18.0)", "TQ k2v2"),
        ("BW16 alt +-eps (a=19.03)", "TQ k2v2"),
        ("BW16 biased +eps (a=18.0)", "BW16 alt +-eps (a=18.0)"),
        ("BW16 biased +eps (a=19.03)", "BW16 alt +-eps (a=19.03)"),
        ("BW16 alt +-eps (a=18.0)", "E8 alt +-eps (a=11.0)"),
        ("BW16 alt +-eps (a=19.03)", "E8 alt +-eps (a=11.0)"),
        ("BW16 biased +eps (a=18.0)", "E8 biased +eps (a=11.0)"),
        ("E8 alt +-eps (a=11.0)", "E8 biased +eps (a=11.0)"),
        ("BW16 sim (a=19.03)", "E8 sim (a=11.0)"),
        ("BW16 alt +-eps (a=18.0)", "BW16 sim (a=19.03)"),
        ("BW16 alt +-eps (a=19.03)", "BW16 sim (a=19.03)"),
    ]
    for a, b in pairs:
        d = results[a] - results[b]
        wins = int(np.sum(d < 0))
        print(f"    {a:<28} - {b:<26} : mean={d.mean():>+7.3f} +- {d.std():<6.3f} | A wins {wins:>2}/10")

    print("\nDONE!")


if __name__ == "__main__":
    main()
