"""
Apples-to-Apples k2v2 Comparison Against the 65,536-Codeword E8P-Style Codebook (arXiv:2610.15384)

Constructs the fixed 65,536-codeword E8-derived codebook:
  - 227 abs-value prototypes in (Z + 0.5)^8 with ||a||^2 <= 10
  - +29 abs-value prototypes with ||a||^2 == 12  (=> 256 prototypes total)
  - x 128 even-sum sign assignments
  - x 2 shifted lattice branches (+0.25 and -0.25)
  = 65,536 codewords (16-bit uint16 index per 8D block = 2.000 bpd payload)

Note: arXiv:2610.15384 reports 10.47 dB SQNR on 128D Gaussian vectors at 2 bits (k2v2 only),
storing a 32-bit norm (2.25 bpd). Here we evaluate BOTH FP16 norms (2.125 bpd, matching our
BW16/4BW16, E8/4E8, and TQ k2v2 bitrates) and FP32 norms (2.250 bpd) on the EXACT SAME N=48
non-overlapping 2048-token WikiText-2 slices (Qwen2.5-1.5B, Layer 0 FP16, 98,304 tokens),
and compute paired PPL and log-PPL t-tests + 10k bootstrap CIs against the saved N=48 JSON.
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


def build_e8p_65536(device: str = DEVICE) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (cb: (65536, 8) float32, cn2: (65536,) float32) on device."""
    vals = (0.5, 1.5, 2.5, 3.5)
    p_le10 = []
    p_eq12 = []

    def rec(i, cur, s):
        if i == 8:
            if s <= 10.0 + 1e-9:
                p_le10.append(tuple(cur))
            elif abs(s - 12.0) < 1e-9:
                p_eq12.append(tuple(cur))
            return
        for v in vals:
            ns = s + v * v
            if ns <= 12.0 + 1e-9:
                cur.append(v)
                rec(i + 1, cur, ns)
                cur.pop()

    rec(0, [], 0.0)
    # Prefer lower max-coordinate norm-12 prototypes (1.5^5, 0.5^3) deterministically
    p_eq12.sort(key=lambda p: (max(p), p))
    assert len(p_le10) == 227, f"Expected 227 norm<=10 prototypes, got {len(p_le10)}"
    p_256 = p_le10 + p_eq12[:29]
    abs_t = torch.tensor(p_256, dtype=torch.float32)
    signs_all = torch.tensor([[1.0 if ((m >> b) & 1) else -1.0 for b in range(8)] for m in range(256)], dtype=torch.float32)
    code_e8 = []
    for i in range(256):
        cand = abs_t[i].unsqueeze(0) * signs_all
        even = (torch.round(cand.sum(dim=1)).long() & 1) == 0
        code_e8.append(cand[even])
    base_cb = torch.cat(code_e8, dim=0)  # (32768, 8)
    cb = torch.cat([base_cb + 0.25, base_cb - 0.25], dim=0).contiguous()
    assert cb.shape == (65536, 8)
    return cb.to(device=device), cb.pow(2).sum(dim=1).to(device=device)


class E8P65536Codec:
    """Exact 16-bit indexed 65,536-codeword E8-derived codebook codec (k2), using exact 256-prototype search."""

    def __init__(self, dim: int, cb: torch.Tensor, cn2: torch.Tensor, seed: int, norm_dtype: str = "fp16", alpha: float = None):
        self.dim = dim
        self.cb = cb
        self.cbT = cb.T.contiguous()
        self.cn2 = cn2
        # 256 unique abs-value prototypes (first 32768 rows are +0.25 branch, stride 128)
        self.abs256 = cb[:32768:128].sub(0.25).abs().contiguous()
        self.an2 = self.abs256.pow(2).sum(dim=1).contiguous()
        self.abs256T = self.abs256.T.contiguous()
        self.norm_dtype = norm_dtype
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        if alpha is None:
            g = torch.Generator(device=DEVICE).manual_seed(999)
            X = torch.randn(512, dim, generator=g, device=DEVICE)
            X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
            sub = (X @ self.PiT).reshape(-1, 8)[:4096]
            best_a, best_s = 12.0, -1e9
            for a in [10.5, 11.0, 11.5, 11.75, 12.0, 12.25, 12.5]:
                rec = self._nearest_code(sub * a) / a
                s = snr_db(sub, rec)
                if s > best_s:
                    best_s, best_a = s, a
            self.alpha = float(best_a)
        else:
            self.alpha = float(alpha)

    def _nearest_bruteforce(self, blk: torch.Tensor) -> torch.Tensor:
        d = self.cn2.unsqueeze(0) - 2.0 * (blk @ self.cbT)
        return self.cb[d.argmin(dim=1)]

    def _nearest_code(self, blk: torch.Tensor) -> torch.Tensor:
        """Exact O(256) equivalent of brute-force 65,536-codeword argmin (100% identical, ~100x faster)."""
        best_d = torch.full((blk.shape[0],), float("inf"), device=blk.device)
        best_c = torch.zeros_like(blk)
        arange_n = torch.arange(blk.shape[0], device=blk.device)
        for shift in (0.25, -0.25):
            y = blk - shift
            yn2 = y.pow(2).sum(dim=1)
            ay = y.abs()
            sy = torch.where(y >= 0, 1.0, -1.0)
            dots = ay @ self.abs256T
            ssum = sy @ self.abs256T
            odd = (torch.round(ssum).long() & 1) == 1
            if odd.any():
                min_pen = torch.full_like(dots, float("inf"))
                for i in range(8):
                    pen = 2.0 * ay[:, i : i + 1] * self.abs256[:, i].unsqueeze(0)
                    min_pen = torch.minimum(min_pen, pen)
                dots = torch.where(odd, dots - min_pen, dots)
            dist = yn2.unsqueeze(1) + self.an2.unsqueeze(0) - 2.0 * dots
            b_idx = dist.argmin(dim=1)
            b_dist = dist[arange_n, b_idx]
            win_a = self.abs256[b_idx]
            win_c = sy * win_a
            w_odd = (torch.round(win_c.sum(dim=1)).long() & 1) == 1
            if w_odd.any():
                co = win_c[w_odd].clone()
                flip = (ay[w_odd] * win_a[w_odd]).argmin(dim=1, keepdim=True)
                co.scatter_(1, flip, -co.gather(1, flip))
                win_c[w_odd] = co
            win_c = win_c + shift
            imp = b_dist < best_d
            best_d = torch.where(imp, b_dist, best_d)
            best_c = torch.where(imp.unsqueeze(1), win_c, best_c)
        return best_c

    def round_trip(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_q = nrm.to(torch.float16).float() if self.norm_dtype == "fp16" else nrm
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        rec = (self._nearest_code(rot.reshape(-1, 8) * self.alpha) / self.alpha).reshape(-1, self.dim)
        return (rec @ self.Pi) * nrm_q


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
    dp = a - b
    dl = np.log(a) - np.log(b)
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
        f"  {label:<34} | PPL {mp:+6.3f} (t={tp:+5.2f}, p={pp:.4f}, boot[{bplo:+.2f},{bphi:+.2f}]) "
        f"| logPPL {ml:+.4f} (t={tl:+5.2f}, p={pl:.4f}, boot[{bllo:+.4f},{blhi:+.4f}]) | wins {wins}/{n}"
    )
    return {"ppl": {"mean": mp, "sd": sp_sd, "t": tp, "p": pp, "boot95": [bplo, bphi]},
            "log_ppl": {"mean": ml, "sd": sl_sd, "t": tl, "p": pl, "boot95": [bllo, blhi]}, "wins": wins, "n": n}


def main():
    t0 = time.time()
    print("=" * 98)
    print("  APPLES-TO-APPLES k2v2: 65,536-CODEWORD E8P-STYLE CODEBOOK (arXiv:2610.15384) vs BW16/4BW16")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    cb, cn2 = build_e8p_65536(DEVICE)
    print(f"Built E8P-style codebook: {tuple(cb.shape)} (227 norm<=10 + 29 norm==12, x128 even signs, x2 +-0.25)")

    # Synthetic 128D Gaussian SQNR verification + fast vs brute-force exactness check
    g_s = torch.Generator(device=DEVICE).manual_seed(777)
    Xs = torch.randn(4096, 128, generator=g_s, device=DEVICE)
    k_fp16 = E8P65536Codec(128, cb, cn2, 42, norm_dtype="fp16", alpha=None)
    k_fp32 = E8P65536Codec(128, cb, cn2, 42, norm_dtype="fp32", alpha=k_fp16.alpha)
    chk_x = torch.randn(512, 8, generator=g_s, device=DEVICE) * 1.5
    chk_err = (k_fp16._nearest_bruteforce(chk_x) - k_fp16._nearest_code(chk_x)).abs().max().item()
    print(f"  Exactness check (O(256) vs brute-force 65,536 on 512 blocks): max_err = {chk_err:.6e}")
    assert chk_err == 0.0, f"Mismatch: {chk_err}"
    print(f"  Tuned scale alpha = {k_fp16.alpha:.2f} (synthetic sphere, seed=999)")
    print(f"  128D Gaussian SQNR (FP16 norm, 2.125 bpd): {snr_db(Xs, k_fp16.round_trip(Xs)):.2f} dB")
    print(f"  128D Gaussian SQNR (FP32 norm, 2.250 bpd): {snr_db(Xs, k_fp32.round_trip(Xs)):.2f} dB")
    print("  (Ref: arXiv:2610.15384 reports 10.47 dB at 2.25 bpd; our packed BW16/4BW16=10.40 dB, E8/4E8=9.82 dB)\n")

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
    n_slices = 48
    slices = [all_ids[:, 512 + i * 2048 : 512 + (i + 1) * 2048] for i in range(n_slices)]

    v_fp16 = E8P65536Codec(128, cb, cn2, 43, norm_dtype="fp16", alpha=k_fp16.alpha)
    v_fp32 = E8P65536Codec(128, cb, cn2, 43, norm_dtype="fp32", alpha=k_fp16.alpha)

    results = {}
    for nm, kq, vq in [
        ("E8P-65536 k2v2 (FP16 norm)", k_fp16, v_fp16),
        ("E8P-65536 k2v2 (FP32 norm)", k_fp32, v_fp32),
    ]:
        ts = time.time()
        vals = [eval_slice(model, sl, kq, vq) for sl in slices]
        results[nm] = vals
        arr = np.array(vals)
        print(f"  {nm:<28} | {arr.mean():7.3f} +- {arr.std(ddof=1):6.3f} | med {np.median(arr):5.2f} | min {arr.min():5.2f} | max {arr.max():6.2f} | {time.time()-ts:5.1f}s", flush=True)

    paired = {}
    if os.path.exists("packed_nslice_k2k3_results.json"):
        prev = json.load(open("packed_nslice_k2k3_results.json"))["results"]
        rng = np.random.default_rng(0)
        print("\n  PAIRED COMPARISONS (N=48, Qwen2.5-1.5B, seed=42; negative = first method lower PPL):")
        for a_nm, a_vals, b_nm, b_vals in [
            ("E8P-65536 (FP16n)", results["E8P-65536 k2v2 (FP16 norm)"], "TQ k2v2", prev["TQ k2v2"]),
            ("E8P-65536 (FP16n)", results["E8P-65536 k2v2 (FP16 norm)"], "E8/4E8 Voronoi", prev["E8 alt k2v2"]),
            ("BW16/4BW16 alt", prev["BW16 alt k2v2"], "E8P-65536 (FP16n)", results["E8P-65536 k2v2 (FP16 norm)"]),
            ("BW16/4BW16 alt", prev["BW16 alt k2v2"], "E8P-65536 (FP32n)", results["E8P-65536 k2v2 (FP32 norm)"]),
            ("BW16/8BW16 k3v2", prev["BW16 alt k3v2"], "E8P-65536 k2v2", results["E8P-65536 k2v2 (FP16 norm)"]),
        ]:
            paired[f"{a_nm} - {b_nm}"] = paired_report(f"{a_nm} - {b_nm}", np.array(a_vals), np.array(b_vals), rng)

    out_path = "e8p_65536_k2v2_results.json"
    with open(out_path, "w") as f:
        json.dump({"alpha": k_fp16.alpha, "gsnr_fp16": snr_db(Xs, k_fp16.round_trip(Xs)), "gsnr_fp32": snr_db(Xs, k_fp32.round_trip(Xs)), "results": results, "paired": paired}, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
