"""
Spherical-Shell Lattice Codecs at k2v2 and k3v2 (N=48, Qwen2.5-1.5B, 98,304 tokens)

Directly answers the reviewer question:
  "Does BW16/8BW16 k3v2 still beat a spherical-shell 3-bit E8 (2^24) codebook,
   and does spherical-shell shaping fix BW16's k2v2 failure vs E8P-65536?"

Exact theta-series shell bounds (all strictly below 2^{b*r}, zero dither, zero tie collisions):
  - E8   3-bit (2^24 = 16,777,216):       ||y||^2 <= 44  ->  16,702,321 pts (99.55% of 2^24; exact 24b!)
  - E8   2-bit (2^16 = 65,536):           ||y||^2 <= 10  ->      56,881 pts (86.79% of 2^16)
  - BW16 2-bit (2^32 = 4,294,967,296):    ||y||^2 <= 52  -> 4,026,639,841 pts (93.75% of 2^32) [indexer TBD]
  - BW16 3-bit (2^48 = 2.815e14):         ||y||^2 <= 212 -> 2.513e14 pts (89.29% of 2^48) [indexer TBD]

Also evaluates E8P-65536 (10.47 dB) for V alongside E8-sphere-3b K to give the strongest possible
E8 k3v2 baseline on the exact same N=48 WikiText-2 slices (real FP16 norms, Layer 0 FP16, seed=42).
"""

import json
import math
import os
import time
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


class LatticeSphereCodec:
    """Spherical-shell lattice quantizer: ||z||^2 <= R2 (exact shell bound, real FP16 norms)."""

    def __init__(self, lattice: str, dim: int, R2: float, rm: torch.Tensor, seed: int, grid, decay: float = 0.92, steps: int = 16):
        self.lattice, self.dim, self.R2, self.rm = lattice, dim, float(R2), rm
        self.bd = 8 if lattice == "E8" else 16
        self.decay, self.steps = decay, steps
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        g = torch.Generator(device=DEVICE).manual_seed(999)
        X = torch.randn(512, dim, generator=g, device=DEVICE)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ self.PiT).reshape(-1, self.bd)[:4096]
        best = (-1e9, grid[0], 1.0, 0.0)
        for a in grid:
            z, ov = self._quant(sub, a, return_ov=True)
            zh = z / a
            w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
            s = snr_db(sub, zh * w)
            if s > best[0]:
                best = (s, float(a), w, ov)
        self.alpha, self.wiener, self.synth_ov = best[1], best[2], best[3]

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _quant(self, blk: torch.Tensor, a: float, return_ov: bool = False):
        z = self._ql(blk * a)
        ok = z.pow(2).sum(dim=-1) <= self.R2 + 1e-6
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
            ok[bad] = zb.pow(2).sum(dim=-1) <= self.R2 + 1e-6
        if not ok.all():
            z[~ok] = 0.0
        return (z, ov) if return_ov else z

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm16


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


def paired_report(label: str, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    from scipy import stats as sp
    dp, dl = a - b, np.log(a) - np.log(b)
    n = len(dp)
    idx = rng.integers(0, n, size=(10000, n))
    mp, sp_sd = float(dp.mean()), float(dp.std(ddof=1))
    tp = mp / (sp_sd / math.sqrt(n))
    pp = float(2.0 * sp.t.sf(abs(tp), df=n - 1))
    bplo, bphi = np.percentile(dp[idx].mean(axis=1), [2.5, 97.5]).tolist()
    ml, sl_sd = float(dl.mean()), float(dl.std(ddof=1))
    tl = ml / (sl_sd / math.sqrt(n))
    pl = float(2.0 * sp.t.sf(abs(tl), df=n - 1))
    bllo, blhi = np.percentile(dl[idx].mean(axis=1), [2.5, 97.5]).tolist()
    wins = int((dl < 0).sum())
    print(
        f"  {label:<38} | PPL {mp:+6.3f} (t={tp:+5.2f}, p={pp:.4f}, boot[{bplo:+.2f},{bphi:+.2f}]) "
        f"| logPPL {ml:+.4f} (t={tl:+5.2f}, p={pl:.4f}, boot[{bllo:+.4f},{blhi:+.4f}]) | wins {wins}/{n}"
    )
    return {"ppl": {"mean": mp, "sd": sp_sd, "t": tp, "p": pp, "boot95": [bplo, bphi]},
            "log_ppl": {"mean": ml, "sd": sl_sd, "t": tl, "p": pl, "boot95": [bllo, blhi]}, "wins": wins, "n": n}


def main():
    t0 = time.time()
    print("=" * 98)
    print("  SPHERICAL-SHELL LATTICE CODECS: E8 (R2<=44, <2^24) & BW16 (R2<=52/212) | N=48 Qwen2.5-1.5B")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm = build_rm14(DEVICE)
    abs256, an2 = build_e8p_abs256(DEVICE)

    e8_s2_k = LatticeSphereCodec("E8", 128, 10.0, rm, 42, [10.0, 10.5, 11.0, 11.5])
    e8_s3_k = LatticeSphereCodec("E8", 128, 44.0, rm, 42, [19.0, 20.0, 21.0, 22.0])
    e8p_v = E8P65536Fast(128, abs256, an2, 43, alpha=11.75)
    bw_s2_k = LatticeSphereCodec("BW16", 128, 52.0, rm, 42, [18.0, 19.0, 20.0, 21.0])
    bw_s2_v = LatticeSphereCodec("BW16", 128, 52.0, rm, 43, [18.0, 19.0, 20.0, 21.0])
    bw_s3_k = LatticeSphereCodec("BW16", 128, 212.0, rm, 42, [33.0, 34.0, 35.0, 36.0, 37.0])

    g_s = torch.Generator(device=DEVICE).manual_seed(777)
    Xs = torch.randn(4096, 128, generator=g_s, device=DEVICE)
    print("  128D Gaussian SQNR (real FP16 norms, seed=777):")
    meta = {}
    for nm, c in [
        ("E8-sph-2b (R2<=10, <2^16)", e8_s2_k),
        ("E8-sph-3b (R2<=44, <2^24)", e8_s3_k),
        ("BW16-sph-2b (R2<=52, <2^32*)", bw_s2_k),
        ("BW16-sph-3b (R2<=212, <2^48*)", bw_s3_k),
    ]:
        s = snr_db(Xs, c.round_trip(Xs))
        meta[nm] = {"alpha": c.alpha, "wiener": c.wiener, "ov": c.synth_ov, "gsnr": s}
        print(f"    {nm:<30} | a={c.alpha:4.1f} w={c.wiener:.4f} ov={c.synth_ov*100:5.2f}% | SQNR={s:.2f} dB")
    print("  (*Exact theta count strictly below 2^32 / 2^48; explicit spherical indexer TBD)\n")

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
    all_ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)
    slices = [all_ids[:, 512 + i * 2048 : 512 + (i + 1) * 2048] for i in range(48)]

    configs = [
        ("E8-sph-3b K + E8P-65536 V (k3v2)", e8_s3_k, e8p_v),
        ("BW16-sph k2v2 (R2<=52, oracle*)", bw_s2_k, bw_s2_v),
        ("BW16-sph k3v2 (R2<=212/52, oracle*)", bw_s3_k, bw_s2_v),
    ]
    # Also evaluate BW16/8BW16 alt k3v2 & E8P-65536 k2v2 directly when prior JSONs are absent (fresh VM)
    need_bw_k3 = not os.path.exists("packed_nslice_k2k3_results.json")
    need_e8p_k2 = not os.path.exists("e8p_65536_k2v2_results.json")
    if need_bw_k3:
        from collections import namedtuple
        def _make_dither_alt(dim, n_blk, dev):
            primes = (2,3,5,7,11,13,17,19) if dim == 8 else (2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53)
            base = torch.tensor([math.sqrt(p)*1e-3 for p in primes], dtype=torch.float32, device=dev).unsqueeze(0)
            return torch.where((torch.arange(n_blk, device=dev) & 1) == 0, 1.0, -1.0).unsqueeze(1) * base
        class _BWVoronoi:
            def __init__(self, bits, seed, alpha):
                self.dim, self.m, self.inv_m, self.alpha = 128, float(1 << bits), 1.0 / (1 << bits), alpha
                self.Pi = random_orthogonal(128, seed, DEVICE); self.PiT = self.Pi.T.contiguous()
                gs = torch.Generator(device=DEVICE).manual_seed(999)
                X = torch.randn(512, 128, generator=gs, device=DEVICE)
                X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
                sub = (X @ self.PiT).reshape(-1, 16)[:4096]
                zh = self._q(sub) / self.alpha
                self.wiener = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
            def _q(self, blk):
                eps = _make_dither_alt(16, blk.shape[0], blk.device)
                z = q_bw16(blk * self.alpha, rm)
                ok = q_bw16(z * self.inv_m + eps, rm).pow(2).sum(dim=-1) < 1e-6
                cs = self.alpha
                for _ in range(14):
                    if ok.all(): break
                    bad = ~ok; cs *= 0.92
                    zb = q_bw16(blk[bad] * cs, rm)
                    z = z.clone(); z[bad] = zb
                    ok = ok.clone(); ok[bad] = q_bw16(zb * self.inv_m + eps[bad], rm).pow(2).sum(dim=-1) < 1e-6
                if not ok.all(): z[~ok] = 0.0
                return z - self.m * q_bw16(z * self.inv_m + eps, rm)
            def round_trip(self, X):
                Xf = X.float(); nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
                rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
                return ((self._q(rot.reshape(-1, 16)) * (self.wiener / self.alpha)).reshape(-1, 128) @ self.Pi) * nrm.to(torch.float16).float()
        configs.append(("BW16/8BW16 alt k3v2 (voronoi)", _BWVoronoi(3, 42, 34.0), _BWVoronoi(2, 43, 18.0)))
    if need_e8p_k2:
        configs.append(("E8P-65536 k2v2 (FP16n)", E8P65536Fast(128, abs256, an2, 42, alpha=11.75), e8p_v))

    results = {}
    for nm, kq, vq in configs:
        ts = time.time()
        vals = [eval_slice(model, sl, kq, vq) for sl in slices]
        results[nm] = vals
        arr = np.array(vals)
        print(f"  {nm:<36} | {arr.mean():7.3f} +- {arr.std(ddof=1):6.3f} | med {np.median(arr):5.2f} | min {arr.min():5.2f} | max {arr.max():6.2f} | {time.time()-ts:5.1f}s", flush=True)

    # Always run paired comparisons using local results or saved JSONs
    paired = {}
    bw_k3 = results.get("BW16/8BW16 alt k3v2 (voronoi)") or (json.load(open("packed_nslice_k2k3_results.json"))["results"]["BW16 alt k3v2"] if os.path.exists("packed_nslice_k2k3_results.json") else None)
    e8p_k2 = results.get("E8P-65536 k2v2 (FP16n)") or (json.load(open("e8p_65536_k2v2_results.json"))["results"]["E8P-65536 k2v2 (FP16 norm)"] if os.path.exists("e8p_65536_k2v2_results.json") else None)
    bw_k2 = json.load(open("packed_nslice_k2k3_results.json"))["results"]["BW16 alt k2v2"] if os.path.exists("packed_nslice_k2k3_results.json") else None
    e8_k3 = json.load(open("packed_nslice_k2k3_results.json"))["results"]["E8 alt k3v2"] if os.path.exists("packed_nslice_k2k3_results.json") else None

    rng = np.random.default_rng(0)
    print("\n  PAIRED COMPARISONS (N=48, Qwen2.5-1.5B, seed=42; negative = first method lower):")
    comps = [
        ("BW16/8BW16 k3v2", bw_k3, "E8-sph3b+E8P k3v2", results["E8-sph-3b K + E8P-65536 V (k3v2)"]),
        ("BW16-sph k3v2", results["BW16-sph k3v2 (R2<=212/52, oracle*)"], "E8-sph3b+E8P k3v2", results["E8-sph-3b K + E8P-65536 V (k3v2)"]),
        ("BW16-sph k3v2", results["BW16-sph k3v2 (R2<=212/52, oracle*)"], "BW16/8BW16 k3v2", bw_k3),
        ("BW16-sph k2v2", results["BW16-sph k2v2 (R2<=52, oracle*)"], "E8P-65536 k2v2", e8p_k2),
        ("BW16-sph k2v2", results["BW16-sph k2v2 (R2<=52, oracle*)"], "BW16/4BW16 k2v2", bw_k2),
        ("E8-sph3b+E8P k3v2", results["E8-sph-3b K + E8P-65536 V (k3v2)"], "E8/8E8 Voronoi k3v2", e8_k3),
    ]
    for an, av, bn, bv in comps:
        if av is None or bv is None: continue
        paired[f"{an} - {bn}"] = paired_report(f"{an} - {bn}", np.array(av), np.array(bv), rng)

    out_path = "spherical_shell_k2k3_results.json"
    with open(out_path, "w") as f:
        json.dump({"meta": meta, "results": results, "paired": paired}, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
