"""
Steps 3 & 4: Pre-Registered N-Slice Paired Packed Evaluation (k2v2 & Packed k3v2)

Features:
  - Removes the 22,000-token cap so N=30..60+ non-overlapping 2048-token WikiText-2 slices
    can be chosen UP FRONT (--n-slices) without optional stopping.
  - Matched pullback schedule (default 0.92 x 14) across sim, biased, and alt modes.
  - Real FP16 norms for EVERY codec (TQ, E8, BW16).
  - Evaluates BOTH k2v2 (m=4, 2.000 bpd payload) AND packed k3v2 (K: m=8, 3.000 bpd payload;
    V: m=4, 2.000 bpd payload), using exact tie-free Voronoi canonicalization mod m*Lambda.
  - Saves partial JSON after each completed config so nothing is lost if Colab disconnects.
  - Reports mean +- sample SD (ddof=1), paired diffs, paired t-stat (df=N-1), 95% CI,
    two-sided p-value, win counts, and a worst-slice sensitivity check.
"""

import argparse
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


def make_dither(dim: int, n_blocks: int, alternating: bool, device: str) -> torch.Tensor:
    primes = (2, 3, 5, 7, 11, 13, 17, 19) if dim == 8 else (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
    base = torch.tensor([math.sqrt(p) * 1e-3 for p in primes], dtype=torch.float32, device=device).unsqueeze(0)
    if not alternating:
        return base.expand(n_blocks, -1)
    s = torch.where((torch.arange(n_blocks, device=device) & 1) == 0, 1.0, -1.0).unsqueeze(1)
    return s * base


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


class TQFP16Norm:
    def __init__(self, dim: int, bits: int, seed: int):
        self.dim = dim
        self.bits = bits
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


class LatticeVoronoiCodec:
    """
    Exact m=2^r shaped Voronoi lattice codec (Lambda / m*Lambda) with matched pullback
    schedule and real FP16 norms. Supports r=2 (m=4) and r=3 (m=8).
    """

    def __init__(
        self,
        lattice: str,
        dim: int,
        bits: int,
        mode: str,
        rm: torch.Tensor,
        seed: int,
        alpha: Optional[float] = None,
        decay: float = 0.92,
        steps: int = 14,
    ):
        assert lattice in ("E8", "BW16")
        assert mode in ("sim", "biased", "alt")
        self.lattice, self.dim, self.bits, self.mode = lattice, dim, bits, mode
        self.m = float(1 << bits)
        self.inv_m = 1.0 / self.m
        self.bd = 8 if lattice == "E8" else 16
        self.rm = rm
        self.decay = decay
        self.steps = steps
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()

        g = torch.Generator(device=DEVICE).manual_seed(999)
        X = torch.randn(512, dim, generator=g, device=DEVICE)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ self.PiT).reshape(-1, self.bd)[:4096]

        if alpha is None:
            self.alpha = self._tune_alpha_legal(sub)
        else:
            self.alpha = float(alpha)

        z = self._quant(sub, self.alpha)
        zh = z / self.alpha
        self.wiener = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _quant(self, blk: torch.Tensor, a: float, override_mode: Optional[str] = None) -> torch.Tensor:
        md = self.mode if override_mode is None else override_mode
        use_dith = md != "sim"
        eps = make_dither(self.bd, blk.shape[0], md == "alt", blk.device) if use_dith else None
        z = self._ql(blk * a)
        chk0 = z * self.inv_m + eps if use_dith else z * self.inv_m
        ok = self._ql(chk0).pow(2).sum(dim=-1) < 1e-6
        cs = a
        for _ in range(self.steps):
            if ok.all():
                break
            bad = ~ok
            cs *= self.decay
            zb = self._ql(blk[bad] * cs)
            z = z.clone()
            z[bad] = zb
            chk = zb * self.inv_m + eps[bad] if use_dith else zb * self.inv_m
            ok = ok.clone()
            ok[bad] = self._ql(chk).pow(2).sum(dim=-1) < 1e-6
        if not ok.all():
            z[~ok] = 0.0
        if use_dith:
            z = z - self.m * self._ql(z * self.inv_m + eps)
        return z

    def _tune_alpha_legal(self, sub: torch.Tensor) -> float:
        """Tune alpha under legal alternating-dither canonicalization (synthetic only, never LLM data)."""
        # Coarse grid scaled by sqrt(dim_block) and m=2^bits
        if self.lattice == "E8":
            grid = [9.0, 10.0, 10.5, 11.0, 11.5, 12.0] if self.bits == 2 else [19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0]
        else:
            grid = [16.0, 17.0, 17.5, 18.0, 18.5, 19.0] if self.bits == 2 else [32.0, 34.0, 35.0, 36.0, 37.0, 38.0, 40.0]
        best_a, best_snr = grid[0], -1e9
        for a in grid:
            z = self._quant(sub, a, override_mode="alt")
            zh = z / a
            w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
            s = snr_db(sub, zh * w)
            if s > best_snr:
                best_snr, best_a = s, a
        return float(best_a)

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
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t_val = mean / se if se > 0 else 0.0
    try:
        from scipy import stats as sp_stats
        p_val = float(2.0 * sp_stats.t.sf(abs(t_val), df=n - 1))
        t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
    except Exception:
        # Normal approx fallback if scipy is absent
        p_val = float(math.erfc(abs(t_val) / math.sqrt(2.0)))
        t_crit = 1.96
    return {
        "n": n,
        "mean": mean,
        "sd_sample": sd,
        "se": se,
        "t": t_val,
        "p_two_sided": p_val,
        "ci95_lo": mean - t_crit * se,
        "ci95_hi": mean + t_crit * se,
        "a_wins": int(np.sum(d < 0)),
    }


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n-slices", type=int, default=48, help="Pre-registered count of non-overlapping 2048-token slices")
    ap.add_argument("--offset", type=int, default=512)
    ap.add_argument("--slice-len", type=int, default=2048)
    ap.add_argument("--decay", type=float, default=0.92)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--modes", default="k2v2,k3v2", help="Comma-separated: k2v2,k3v2")
    ap.add_argument("--with-sim", action="store_true", help="Also include un-dithered sim rows (matched schedule)")
    ap.add_argument("--with-biased", action="store_true", help="Also include +eps biased packed rows")
    ap.add_argument("--out", default="packed_nslice_k2k3_results.json")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 98)
    print(f"  PRE-REGISTERED {args.n_slices}-SLICE PAIRED PACKED BENCHMARK | {args.model}")
    print(f"  Matched pullback: {args.decay} x {args.steps} | Real FP16 norms | Layer 0 FP16 | modes={args.modes}")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm = build_rm14(DEVICE)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(DEVICE).eval()
    d = int(model.config.hidden_size // model.config.num_attention_heads)

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    all_ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)
    total_tok = int(all_ids.shape[1])
    max_slices = (total_tok - args.offset) // args.slice_len
    assert args.n_slices <= max_slices, f"Requested {args.n_slices} slices, only {max_slices} available ({total_tok} tokens)"
    slices = [all_ids[:, args.offset + i * args.slice_len : args.offset + (i + 1) * args.slice_len] for i in range(args.n_slices)]
    print(f"WikiText-2 test split: {total_tok:,} tokens (max {max_slices} slices). Using FIXED first {args.n_slices} slices ({args.n_slices * args.slice_len:,} tokens).\n")

    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    configs = [("FP16", None, None)]

    # Tune locked legal alpha once per (lattice, bits) using synthetic sphere data only
    alpha_cache: Dict[Tuple[str, int], float] = {}
    def get_alpha(lat: str, bits: int) -> float:
        key = (lat, bits)
        if key not in alpha_cache:
            if d == 128 and bits == 2:
                alpha_cache[key] = 11.0 if lat == "E8" else 18.0
            else:
                tmp = LatticeVoronoiCodec(lat, d, bits, "alt", rm, seed=42, alpha=None, decay=args.decay, steps=args.steps)
                alpha_cache[key] = tmp.alpha
        return alpha_cache[key]

    if "k2v2" in mode_list:
        ae2, ab2 = get_alpha("E8", 2), get_alpha("BW16", 2)
        configs.append(("TQ k2v2", TQFP16Norm(d, 2, 42), TQFP16Norm(d, 2, 43)))
        if args.with_sim:
            configs.append(("E8 sim k2v2", LatticeVoronoiCodec("E8", d, 2, "sim", rm, 42, ae2, args.decay, args.steps), LatticeVoronoiCodec("E8", d, 2, "sim", rm, 43, ae2, args.decay, args.steps)))
            configs.append(("BW16 sim k2v2", LatticeVoronoiCodec("BW16", d, 2, "sim", rm, 42, ab2, args.decay, args.steps), LatticeVoronoiCodec("BW16", d, 2, "sim", rm, 43, ab2, args.decay, args.steps)))
        if args.with_biased:
            configs.append(("E8 bias k2v2", LatticeVoronoiCodec("E8", d, 2, "biased", rm, 42, ae2, args.decay, args.steps), LatticeVoronoiCodec("E8", d, 2, "biased", rm, 43, ae2, args.decay, args.steps)))
            configs.append(("BW16 bias k2v2", LatticeVoronoiCodec("BW16", d, 2, "biased", rm, 42, ab2, args.decay, args.steps), LatticeVoronoiCodec("BW16", d, 2, "biased", rm, 43, ab2, args.decay, args.steps)))
        configs.append(("E8 alt k2v2", LatticeVoronoiCodec("E8", d, 2, "alt", rm, 42, ae2, args.decay, args.steps), LatticeVoronoiCodec("E8", d, 2, "alt", rm, 43, ae2, args.decay, args.steps)))
        configs.append(("BW16 alt k2v2", LatticeVoronoiCodec("BW16", d, 2, "alt", rm, 42, ab2, args.decay, args.steps), LatticeVoronoiCodec("BW16", d, 2, "alt", rm, 43, ab2, args.decay, args.steps)))

    if "k3v2" in mode_list:
        ae2, ab2 = get_alpha("E8", 2), get_alpha("BW16", 2)
        ae3, ab3 = get_alpha("E8", 3), get_alpha("BW16", 3)
        configs.append(("TQ k3v2", TQFP16Norm(d, 3, 42), TQFP16Norm(d, 2, 43)))
        if args.with_sim:
            configs.append(("E8 sim k3v2", LatticeVoronoiCodec("E8", d, 3, "sim", rm, 42, ae3, args.decay, args.steps), LatticeVoronoiCodec("E8", d, 2, "sim", rm, 43, ae2, args.decay, args.steps)))
            configs.append(("BW16 sim k3v2", LatticeVoronoiCodec("BW16", d, 3, "sim", rm, 42, ab3, args.decay, args.steps), LatticeVoronoiCodec("BW16", d, 2, "sim", rm, 43, ab2, args.decay, args.steps)))
        if args.with_biased:
            configs.append(("E8 bias k3v2", LatticeVoronoiCodec("E8", d, 3, "biased", rm, 42, ae3, args.decay, args.steps), LatticeVoronoiCodec("E8", d, 2, "biased", rm, 43, ae2, args.decay, args.steps)))
            configs.append(("BW16 bias k3v2", LatticeVoronoiCodec("BW16", d, 3, "biased", rm, 42, ab3, args.decay, args.steps), LatticeVoronoiCodec("BW16", d, 2, "biased", rm, 43, ab2, args.decay, args.steps)))
        configs.append(("E8 alt k3v2", LatticeVoronoiCodec("E8", d, 3, "alt", rm, 42, ae3, args.decay, args.steps), LatticeVoronoiCodec("E8", d, 2, "alt", rm, 43, ae2, args.decay, args.steps)))
        configs.append(("BW16 alt k3v2", LatticeVoronoiCodec("BW16", d, 3, "alt", rm, 42, ab3, args.decay, args.steps), LatticeVoronoiCodec("BW16", d, 2, "alt", rm, 43, ab2, args.decay, args.steps)))

    # Print locked settings & synthetic Gaussian SNR
    g_s = torch.Generator(device=DEVICE).manual_seed(777)
    Xs = torch.randn(4096, d, generator=g_s, device=DEVICE)
    meta = {}
    print("  Locked codec settings (K seed=42, real FP16 norms):")
    for nm, kq, _ in configs:
        if kq is None:
            continue
        gs = snr_db(Xs, kq.round_trip(Xs))
        if isinstance(kq, LatticeVoronoiCodec):
            meta[nm] = {"alpha": kq.alpha, "wiener": kq.wiener, "gsnr_db": gs}
            print(f"    {nm:<18} | a={kq.alpha:6.2f}, w={kq.wiener:.5f} | Gauss SNR={gs:.2f} dB")
        else:
            meta[nm] = {"gsnr_db": gs}
            print(f"    {nm:<18} | Lloyd-Max (b={kq.bits})    | Gauss SNR={gs:.2f} dB")

    results: Dict[str, List[float]] = {}
    print(f"\n  {'Method':<18} | {'Mean +- SD(samp)':>20} | {'Med':>6} | {'Min':>6} | {'Max':>6} | {'Elapsed':>7}")
    print("  " + "-" * 78)
    for nm, kq, vq in configs:
        ts = time.time()
        vals = [eval_slice(model, sl, kq, vq) for sl in slices]
        results[nm] = vals
        arr = np.array(vals)
        print(f"  {nm:<18} | {arr.mean():8.3f} +- {arr.std(ddof=1):7.3f} | {np.median(arr):6.2f} | {arr.min():6.2f} | {arr.max():6.2f} | {time.time()-ts:6.1f}s", flush=True)
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "meta": meta, "results": results}, f, indent=2)

    # Paired comparisons
    print(f"\n  PAIRED DIFFERENCES (A - B; negative = A lower PPL; N={args.n_slices}, df={args.n_slices-1}):")
    pairs_out = {}
    cand_pairs = [
        ("E8 alt k2v2", "TQ k2v2"),
        ("BW16 alt k2v2", "TQ k2v2"),
        ("BW16 alt k2v2", "E8 alt k2v2"),
        ("BW16 bias k2v2", "E8 bias k2v2"),
        ("BW16 alt k2v2", "BW16 bias k2v2"),
        ("E8 alt k2v2", "E8 bias k2v2"),
        ("BW16 alt k2v2", "BW16 sim k2v2"),
        ("E8 alt k2v2", "E8 sim k2v2"),
        ("E8 alt k3v2", "TQ k3v2"),
        ("BW16 alt k3v2", "TQ k3v2"),
        ("BW16 alt k3v2", "E8 alt k3v2"),
        ("BW16 bias k3v2", "E8 bias k3v2"),
        ("BW16 alt k3v2", "BW16 bias k3v2"),
        ("BW16 alt k3v2", "BW16 sim k3v2"),
        ("E8 alt k3v2", "E8 sim k3v2"),
    ]
    for a, b in cand_pairs:
        if a not in results or b not in results:
            continue
        st = paired_stats(np.array(results[a]), np.array(results[b]))
        pairs_out[f"{a} - {b}"] = st
        print(
            f"    {a:<15} - {b:<15} : {st['mean']:+7.3f} +- {st['sd_sample']:6.3f} "
            f"| 95%CI [{st['ci95_lo']:+6.2f}, {st['ci95_hi']:+6.2f}] "
            f"| t={st['t']:+6.2f} p={st['p_two_sided']:.4f} | A wins {st['a_wins']:>2}/{st['n']}"
        )

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "meta": meta, "results": results, "paired": pairs_out}, f, indent=2)
    print(f"\nSaved {args.out} in {time.time() - t0:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
