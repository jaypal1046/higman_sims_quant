"""
Diagnostics & Multi-Slice Packed-vs-Simulated Comparison (Reviewer Follow-Up)

Reproduces EVERY auxiliary number in the paper in a single clean log:
  [1/3] Empirical normalized second moments G(E8), G(BW16) vs theory
  [2/3] Boundary-face tie rates + constant (+eps) vs alternating (+-eps) 16D block mean bias
  [3/3] EXACT same 3 non-overlapping WikiText-2 slices (2048 tokens each) comparing:
          - FP16 baseline
          - TurboQuant k2v2
          - E8 k2v2:   simulated (un-dithered) | packed biased (+eps) | packed reduced-bias (+-eps)
          - BW16 k2v2: simulated (un-dithered) | packed biased (+eps) | packed reduced-bias (+-eps)
        on Qwen/Qwen2.5-1.5B-Instruct (Layer 0 FP16 for all).
"""

import math
from typing import Tuple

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


class LatticeK2:
    """mode: 'sim' (un-dithered), 'biased' (+eps), 'alt' (+-eps)."""
    def __init__(self, lattice: str, dim: int, mode: str, seed: int, rm: torch.Tensor):
        self.lattice, self.dim, self.mode, self.rm = lattice, dim, mode, rm
        self.bd = 8 if lattice == "E8" else 16
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        self.alpha, self.wiener = self._tune()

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
        # Canonicalize into unique coset representative (exact bijection mod 4*Lambda)
        return z - 4.0 * self._ql(z * 0.25 + eps)

    def _tune(self) -> Tuple[float, float]:
        g = torch.Generator(device=DEVICE).manual_seed(999)
        X = torch.randn(256, self.dim, generator=g, device=DEVICE)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ self.PiT).reshape(-1, self.bd)[:2048]
        cands = [9.5, 10.5, 11.0, 11.5, 12.5] if self.lattice == "E8" else [16.5, 18.0, 19.03, 20.5, 22.0]
        bs, ba, bw = -1e9, cands[2], 1.0
        for a in cands:
            zh = self._quant(sub, a) / a
            w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
            s = snr_db(sub, zh * w)
            if s > bs: bs, ba, bw = s, a, w
        return ba, bw

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm


class TQ2:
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
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        return (self.c[torch.bucketize(rot.contiguous(), self.b)] @ self.Pi) * nrm


def main():
    print("=" * 92)
    print("  DIAGNOSTICS & MULTI-SLICE PACKED-VS-SIMULATED TEST (REVIEWER FOLLOW-UP)")
    print("=" * 92)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm = build_rm14(DEVICE)
    g = torch.Generator(device=DEVICE).manual_seed(0)

    # [1/3] Empirical normalized second moments G(E8) and G(BW16)
    print("\n[1/3] Empirical Normalized Second Moments (Monte Carlo, uniform-scaled Gaussian):")
    xe = torch.randn(50000, 8, generator=g, device=DEVICE) * 10.0
    ge = float((xe - q_e8(xe)).pow(2).sum(dim=-1).mean().item()) / 8.0
    xb = torch.randn(20000, 16, generator=g, device=DEVICE) * 10.0
    det16 = 4096.0 ** (2.0 / 16.0)
    gb = float((xb - q_bw16(xb, rm)).pow(2).sum(dim=-1).mean().item()) / (16.0 * det16)
    print(f"  G(E8)   = {ge:.5f}  (theory: 0.07168, +{10*math.log10((1/12)/ge):.3f} dB over Z)")
    print(f"  G(BW16) = {gb:.5f}  (theory: 0.06830, +{10*math.log10((1/12)/gb):.3f} dB over Z)")

    # [2/3] Boundary-face tie rates & dither bias (constant +eps vs alternating +-eps)
    print("\n[2/3] Voronoi Boundary-Face Tie Rates & 16D Block Mean Bias (d=128, N=4096):")
    X = torch.randn(4096, 128, generator=g, device=DEVICE)
    nrm = torch.linalg.norm(X, dim=-1, keepdim=True)
    Pi = random_orthogonal(128, 42, DEVICE)
    rot = (X / nrm) @ Pi.T

    b8 = rot.reshape(-1, 8); z8 = q_e8(b8 * 11.5)
    e8_pos = make_dither(8, b8.shape[0], False, DEVICE)
    tie8 = ((q_e8(z8 * 0.25).pow(2).sum(dim=-1) < 1e-6) & (q_e8(z8 * 0.25 + e8_pos).pow(2).sum(dim=-1) >= 1e-6)).float().mean().item()

    b16 = rot.reshape(-1, 16); z16 = q_bw16(b16 * 19.0, rm)
    e16_pos = make_dither(16, b16.shape[0], False, DEVICE)
    tie16 = ((q_bw16(z16 * 0.25, rm).pow(2).sum(dim=-1) < 1e-6) & (q_bw16(z16 * 0.25 + e16_pos, rm).pow(2).sum(dim=-1) >= 1e-6)).float().mean().item()
    print(f"  E8   boundary points dropped by dither: {tie8*100:.2f}%")
    print(f"  BW16 boundary points dropped by dither: {tie16*100:.2f}%")

    for label, mode in [("BW16 biased (+eps)", "biased"), ("BW16 alt    (+-eps)", "alt")]:
        c = LatticeK2("BW16", 128, mode, 42, rm)
        R = c.round_trip(X)
        blk_r = ((R / nrm) @ c.PiT).reshape(-1, 16)
        blk_x = ((X / nrm) @ c.PiT).reshape(-1, 16)
        mb = float((blk_r - blk_x).mean(dim=0).abs().max().item())
        print(f"  {label:<22} | SNR = {snr_db(X, R):.2f} dB | max |block mean bias| = {mb:.6f}")

    # [3/3] Multi-slice packed-vs-simulated on REAL Qwen2.5-1.5B + Salesforce/wikitext
    print("\n[3/3] Multi-Slice Packed vs Simulated (Qwen2.5-1.5B, 3 non-overlapping 2048-token slices, L0 FP16):")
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
    all_ids = tok(text, return_tensors="pt", truncation=True, max_length=7000)["input_ids"].to(DEVICE)
    slices = [("S1 [512:2560]", all_ids[:, 512:2560]), ("S2 [2560:4608]", all_ids[:, 2560:4608]), ("S3 [4608:6656]", all_ids[:, 4608:6656])]

    methods = [
        ("FP16 Baseline", None, None),
        ("TurboQuant k2v2", TQ2(128, 42), TQ2(128, 43)),
        ("E8 k2v2 sim (undithered)", LatticeK2("E8", 128, "sim", 42, rm), LatticeK2("E8", 128, "sim", 43, rm)),
        ("E8 k2v2 packed biased (+eps)", LatticeK2("E8", 128, "biased", 42, rm), LatticeK2("E8", 128, "biased", 43, rm)),
        ("E8 k2v2 packed alt (+-eps)", LatticeK2("E8", 128, "alt", 42, rm), LatticeK2("E8", 128, "alt", 43, rm)),
        ("BW16 k2v2 sim (undithered)", LatticeK2("BW16", 128, "sim", 42, rm), LatticeK2("BW16", 128, "sim", 43, rm)),
        ("BW16 k2v2 packed biased (+eps)", LatticeK2("BW16", 128, "biased", 42, rm), LatticeK2("BW16", 128, "biased", 43, rm)),
        ("BW16 k2v2 packed alt (+-eps)", LatticeK2("BW16", 128, "alt", 42, rm), LatticeK2("BW16", 128, "alt", 43, rm)),
    ]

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

    print(f"\n  {'Method':<32} | {'S1 PPL':>7} | {'S2 PPL':>7} | {'S3 PPL':>7} | {'Mean +- Std':>15}")
    print("  " + "-" * 78)
    for name, kq, vq in methods:
        vals = [eval_slice(s, kq, vq) for _, s in slices]
        print(f"  {name:<32} | {vals[0]:>7.3f} | {vals[1]:>7.3f} | {vals[2]:>7.3f} | {np.mean(vals):>7.3f}+-{np.std(vals):<6.3f}")

    print("\nDONE!")


if __name__ == "__main__":
    main()
