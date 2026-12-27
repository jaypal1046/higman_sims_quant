"""
Steps 1 & 2: Matched Pullback Schedule + S9 Tail-Spike Diagnostic (Qwen2.5-1.5B, WikiText-2)

Answers two reviewer questions cleanly on a single Tesla T4 (~2-3 min):
  1. Matched pullback schedule (0.88x12 vs 0.92x14) across sim, biased (+eps), and alt (+-eps)
     for E8 (a=11.0) and BW16 (a=17.0, 18.0, 19.0273) on both synthetic Gaussian vectors and
     real LLM slices (S1, S7, S9).
  2. Why does S9 spike even in un-dithered BW16 sim (44.50 vs 27.14 E8 sim)?
     - Per-512-chunk PPL decomposition on S1, S7, S9
     - Per-layer (L1..L27) K/V overload rate, mean/max pullback steps, zero-fallback count,
       quantization SNR, vector norm stats, and block kurtosis/outlier ratio
     - Leave-one-layer-out (keep layer i in FP16, quantize all other L1..L27) on S9
     - Quantize-one-layer-only (quantize only layer i, keep rest in FP16) on S9
     - Exact no-dither pack->unpack collision rate on BW16 sim (real S9 activations)
"""

import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIVOTS = (0, 1, 2, 4, 8)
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


def _rm_from_pivots(v_mod2: torch.Tensor, bits_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    a0 = v_mod2[:, 0]
    m1 = v_mod2[:, 1] ^ a0
    m2 = v_mod2[:, 2] ^ a0
    m3 = v_mod2[:, 4] ^ a0
    m4 = v_mod2[:, 8] ^ a0
    m_idx = m1 | (m2 << 1) | (m3 << 2) | (m4 << 3)
    c_idx = (a0 << 4) | m_idx
    m_vec = torch.stack([m1, m2, m3, m4], dim=1)
    c = (a0.unsqueeze(1) + torch.round(m_vec.float() @ bits_mat.float().T).to(torch.int64)) & 1
    return c_idx, c


def bw16_nodith_collision_rate(z: torch.Tensor, rm: torch.Tensor, bits_mat: torch.Tensor) -> Tuple[float, float]:
    """Pack z mod 4*BW16 into uint32, unpack with eps=0, return (mismatch_rate, max_err)."""
    y = torch.round(z).to(torch.int64)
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
    # Unpack with eps = 0
    n = code.shape[0]
    dev = code.device
    c2 = rm[code & 0x1F].to(torch.int64)
    b2 = torch.zeros(n, 16, dtype=torch.int64, device=dev)
    for j in range(15):
        b2[:, j] = (code >> (5 + j)) & 1
    b2[:, 15] = ((c2.sum(dim=1) >> 1) & 1) ^ (b2[:, :15].sum(dim=1) & 1)
    v2 = torch.zeros(n, 16, dtype=torch.int64, device=dev)
    for j, col in enumerate(NON_PIVOTS):
        v2[:, col] = (code >> (20 + j)) & 1
    u2 = v2
    u2[:, 0] = u2[:, 0] + (((code >> 31) & 1) << 1)
    y_rep = (c2 + (b2 << 1) + (u2 << 2)).to(torch.float32)
    z_rec = y_rep - 4.0 * q_bw16(y_rep * 0.25, rm)
    diff = (z_rec - z).abs()
    return float((diff.max(dim=1).values > 0).float().mean().item()), float(diff.max().item())


def make_dither(dim: int, n_blocks: int, alternating: bool, device: str) -> torch.Tensor:
    primes = (2, 3, 5, 7, 11, 13, 17, 19) if dim == 8 else (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
    base = torch.tensor([math.sqrt(p) * 1e-3 for p in primes], dtype=torch.float32, device=device).unsqueeze(0)
    if not alternating:
        return base.expand(n_blocks, -1)
    s = torch.where((torch.arange(n_blocks, device=device) & 1) == 0, 1.0, -1.0).unsqueeze(1)
    return s * base


class DiagLatticeK2:
    """Configurable pullback schedule + full stats logging, REAL FP16 norms."""

    def __init__(self, lattice: str, dim: int, mode: str, alpha: float, decay: float, steps: int, seed: int, rm: torch.Tensor):
        self.lattice, self.dim, self.mode = lattice, dim, mode
        self.alpha, self.decay, self.steps, self.rm = alpha, decay, steps, rm
        self.bd = 8 if lattice == "E8" else 16
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        g = torch.Generator(device=DEVICE).manual_seed(999)
        X = torch.randn(512, dim, generator=g, device=DEVICE)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ self.PiT).reshape(-1, self.bd)[:4096]
        z, _ = self._quant(sub, self.alpha, return_stats=False)
        zh = z / self.alpha
        self.wiener = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _quant(self, blk: torch.Tensor, a: float, return_stats: bool = False):
        n = blk.shape[0]
        use_dith = self.mode != "sim"
        eps = make_dither(self.bd, n, self.mode == "alt", blk.device) if use_dith else None
        z = self._ql(blk * a)
        ok = (self._ql(z * 0.25 + eps) if use_dith else self._ql(z * 0.25)).pow(2).sum(dim=-1) < 1e-6
        init_ov = float((~ok).float().mean().item()) if return_stats else 0.0
        step_used = torch.zeros(n, dtype=torch.int32, device=blk.device) if return_stats else None
        cs = a
        for s in range(1, self.steps + 1):
            if ok.all():
                break
            bad = ~ok
            cs *= self.decay
            zb = self._ql(blk[bad] * cs)
            z = z.clone()
            z[bad] = zb
            if return_stats:
                step_used[bad] = s
            chk = zb * 0.25 + eps[bad] if use_dith else zb * 0.25
            ok = ok.clone()
            ok[bad] = self._ql(chk).pow(2).sum(dim=-1) < 1e-6
        zero_fb = float((~ok).float().mean().item()) if return_stats else 0.0
        if not ok.all():
            z[~ok] = 0.0
        if use_dith:
            z = z - 4.0 * self._ql(z * 0.25 + eps)
        if not return_stats:
            return z, None
        stats = {
            "n_blocks": n,
            "init_ov": init_ov,
            "zero_fb": zero_fb,
            "mean_step": float(step_used.float().mean().item()),
            "max_step": int(step_used.max().item()),
        }
        return z, stats

    def round_trip(self, X: torch.Tensor, return_stats: bool = False):
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_fp16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        blk = rot.reshape(-1, self.bd)
        z, stats = self._quant(blk, self.alpha, return_stats=return_stats)
        out = ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm_fp16
        if not return_stats:
            return out
        # Block energy kurtosis / outlier ratio on rotated unit-vector blocks
        bn = blk.pow(2).sum(dim=-1)
        stats["snr_db"] = snr_db(Xf, out)
        stats["norm_max"] = float(nrm.max().item())
        stats["norm_med"] = float(nrm.median().item())
        stats["blk_e_max_med"] = float((bn.max() / bn.median().clamp_min(1e-12)).item())
        stats["z_raw"] = z
        return out, stats


class TQ2FP16Norm:
    def __init__(self, dim: int, seed: int):
        self.dim = dim
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        s = 1.0 / math.sqrt(dim)
        self.c = torch.tensor([-1.5104 * s, -0.4528 * s, 0.4528 * s, 1.5104 * s], device=DEVICE)
        self.b = torch.tensor([-0.9816 * s, 0.0, 0.9816 * s], device=DEVICE)

    def round_trip(self, X: torch.Tensor):
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm_fp16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        return (self.c[torch.bucketize(rot.contiguous(), self.b)] @ self.Pi) * nrm_fp16


def eval_chunks(model, ids: torch.Tensor, kq, vq, skip_layers=(0,), only_layer=None, collect_layer_stats=False, collect_collision=False, rm=None, bits_mat=None):
    orig = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    layer_logs: Dict[int, List[dict]] = {}

    def q_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        do_q = (kq is not None) and (i not in skip_layers) and (only_layer is None or i == only_layer)
        if not do_q:
            return orig(q, k, v, *args, **kwargs)
        B, H, T, D = k.shape
        if collect_layer_stats and isinstance(kq, DiagLatticeK2):
            kd, ks = kq.round_trip(k.reshape(-1, D), return_stats=True)
            vd, vs = vq.round_trip(v.reshape(-1, D), return_stats=True)
            rec = {"k": {m: v_ for m, v_ in ks.items() if m != "z_raw"}, "v": {m: v_ for m, v_ in vs.items() if m != "z_raw"}}
            if collect_collision and kq.lattice == "BW16" and kq.mode == "sim":
                ck, ek = bw16_nodith_collision_rate(ks["z_raw"], rm, bits_mat)
                cv, ev = bw16_nodith_collision_rate(vs["z_raw"], rm, bits_mat)
                rec["k"]["coll"] = ck
                rec["k"]["coll_maxerr"] = ek
                rec["v"]["coll"] = cv
                rec["v"]["coll_maxerr"] = ev
            layer_logs.setdefault(i, []).append(rec)
            kd = kd.reshape(B, H, T, D).to(k.dtype)
            vd = vd.reshape(B, H, T, D).to(v.dtype)
        else:
            kd = kq.round_trip(k.reshape(-1, D)).reshape(B, H, T, D).to(k.dtype)
            vd = vq.round_trip(v.reshape(-1, D)).reshape(B, H, T, D).to(v.dtype)
        return orig(q, kd, vd, *args, **kwargs)

    chunk_ppls = []
    tot_nll, tot_tok = 0.0, 0
    F.scaled_dot_product_attention = q_sdpa
    try:
        with torch.no_grad():
            for st in range(0, ids.shape[1] - 1, 512):
                en = min(st + 512, ids.shape[1])
                ctr["idx"] = 0
                inp = ids[:, st:en]
                lg = model(input_ids=inp, use_cache=False).logits
                nll = float(F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), inp[:, 1:].reshape(-1), reduction="sum").item())
                ntok = int(inp[:, 1:].numel())
                chunk_ppls.append(float(math.exp(nll / max(1, ntok))))
                tot_nll += nll
                tot_tok += ntok
    finally:
        F.scaled_dot_product_attention = orig
    return float(math.exp(tot_nll / max(1, tot_tok))), chunk_ppls, layer_logs


def summarize_layer_logs(layer_logs: Dict[int, List[dict]]) -> Dict[int, dict]:
    out = {}
    for i, recs in sorted(layer_logs.items()):
        entry = {}
        for side in ("k", "v"):
            keys = [k for k in recs[0][side].keys() if k != "n_blocks"]
            entry[side] = {k: float(np.mean([r[side][k] for r in recs])) for k in keys}
            entry[side]["max_step_any"] = int(max(r[side]["max_step"] for r in recs))
        out[i] = entry
    return out


def main():
    t0 = time.time()
    print("=" * 98)
    print("  STEPS 1 & 2: MATCHED PULLBACK SCHEDULE + S9 TAIL-SPIKE DIAGNOSTIC")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm, bits_mat = build_rm14(DEVICE)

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
    total_tok = int(all_ids.shape[1])
    max_2k_slices = (total_tok - 512) // 2048
    print(f"Full WikiText-2 test split: {total_tok:,} tokens -> max {max_2k_slices} non-overlapping 2048-token slices (from offset 512)\n")

    target_slices = {
        "S1": all_ids[:, 512 + 0 * 2048 : 512 + 1 * 2048],
        "S7": all_ids[:, 512 + 6 * 2048 : 512 + 7 * 2048],
        "S9": all_ids[:, 512 + 8 * 2048 : 512 + 9 * 2048],
    }

    # --- PART 1: Matched pullback schedule comparison on S1, S7, S9 ---
    import sys
    skip_p1 = "--skip-part1" in sys.argv
    part1_results = {}
    if not skip_p1:
        print("[PART 1] MATCHED PULLBACK SCHEDULE (0.88x12 vs 0.92x14) ON S1, S7, S9")
    configs = [
        ("FP16", None, None),
        ("TQ k2v2", TQ2FP16Norm(128, 42), TQ2FP16Norm(128, 43)),
        ("E8 sim a=11 0.88x12", DiagLatticeK2("E8", 128, "sim", 11.0, 0.88, 12, 42, rm), DiagLatticeK2("E8", 128, "sim", 11.0, 0.88, 12, 43, rm)),
        ("E8 sim a=11 0.92x14", DiagLatticeK2("E8", 128, "sim", 11.0, 0.92, 14, 42, rm), DiagLatticeK2("E8", 128, "sim", 11.0, 0.92, 14, 43, rm)),
        ("E8 alt a=11 0.88x12", DiagLatticeK2("E8", 128, "alt", 11.0, 0.88, 12, 42, rm), DiagLatticeK2("E8", 128, "alt", 11.0, 0.88, 12, 43, rm)),
        ("E8 alt a=11 0.92x14", DiagLatticeK2("E8", 128, "alt", 11.0, 0.92, 14, 42, rm), DiagLatticeK2("E8", 128, "alt", 11.0, 0.92, 14, 43, rm)),
        ("BW16 sim a=18 0.92x14", DiagLatticeK2("BW16", 128, "sim", 18.0, 0.92, 14, 42, rm), DiagLatticeK2("BW16", 128, "sim", 18.0, 0.92, 14, 43, rm)),
        ("BW16 sim a=19.03 0.88x12", DiagLatticeK2("BW16", 128, "sim", 19.0273, 0.88, 12, 42, rm), DiagLatticeK2("BW16", 128, "sim", 19.0273, 0.88, 12, 43, rm)),
        ("BW16 sim a=19.03 0.92x14", DiagLatticeK2("BW16", 128, "sim", 19.0273, 0.92, 14, 42, rm), DiagLatticeK2("BW16", 128, "sim", 19.0273, 0.92, 14, 43, rm)),
        ("BW16 bias a=18 0.92x14", DiagLatticeK2("BW16", 128, "biased", 18.0, 0.92, 14, 42, rm), DiagLatticeK2("BW16", 128, "biased", 18.0, 0.92, 14, 43, rm)),
        ("BW16 alt a=18 0.88x12", DiagLatticeK2("BW16", 128, "alt", 18.0, 0.88, 12, 42, rm), DiagLatticeK2("BW16", 128, "alt", 18.0, 0.88, 12, 43, rm)),
        ("BW16 alt a=18 0.92x14", DiagLatticeK2("BW16", 128, "alt", 18.0, 0.92, 14, 42, rm), DiagLatticeK2("BW16", 128, "alt", 18.0, 0.92, 14, 43, rm)),
        ("BW16 alt a=17 0.92x14", DiagLatticeK2("BW16", 128, "alt", 17.0, 0.92, 14, 42, rm), DiagLatticeK2("BW16", 128, "alt", 17.0, 0.92, 14, 43, rm)),
        ("BW16 bias a=19.03 0.92x14", DiagLatticeK2("BW16", 128, "biased", 19.0273, 0.92, 14, 42, rm), DiagLatticeK2("BW16", 128, "biased", 19.0273, 0.92, 14, 43, rm)),
        ("BW16 alt a=19.03 0.88x12", DiagLatticeK2("BW16", 128, "alt", 19.0273, 0.88, 12, 42, rm), DiagLatticeK2("BW16", 128, "alt", 19.0273, 0.88, 12, 43, rm)),
        ("BW16 alt a=19.03 0.92x14", DiagLatticeK2("BW16", 128, "alt", 19.0273, 0.92, 14, 42, rm), DiagLatticeK2("BW16", 128, "alt", 19.0273, 0.92, 14, 43, rm)),
    ]

    # Also log synthetic Gaussian stats once
    g_s = torch.Generator(device=DEVICE).manual_seed(777)
    Xs = torch.randn(4096, 128, generator=g_s, device=DEVICE)
    part1_results = {}
    if not skip_p1:
        print(f"  {'Method':<27} | {'w_K':>6} | {'GSNR':>5} | {'S1':>6} | {'S7':>6} | {'S9':>6} | S9 chunks [c0,c1,c2,c3]")
        print("  " + "-" * 102)
        for nm, kq, vq in configs:
            if kq is None:
                w_s, g_snr = "  -   ", "  -  "
            elif isinstance(kq, DiagLatticeK2):
                _, st = kq.round_trip(Xs, return_stats=True)
                w_s, g_snr = f"{kq.wiener:6.4f}", f"{st['snr_db']:5.2f}"
            else:
                w_s, g_snr = " LM   ", f"{snr_db(Xs, kq.round_trip(Xs)):5.2f}"
            row = {}
            chunks_s9 = []
            for sname, sids in target_slices.items():
                ppl, ch, _ = eval_chunks(model, sids, kq, vq)
                row[sname] = {"ppl": ppl, "chunks": ch}
                if sname == "S9":
                    chunks_s9 = ch
            part1_results[nm] = row
            c_str = "[" + ", ".join(f"{v:5.1f}" for v in chunks_s9) + "]"
            print(f"  {nm:<27} | {w_s} | {g_snr} | {row['S1']['ppl']:6.2f} | {row['S7']['ppl']:6.2f} | {row['S9']['ppl']:6.2f} | {c_str}", flush=True)

    # --- PART 2: Per-layer diagnostics on S9 vs S1 ---
    print("\n[PART 2] PER-LAYER K/V DIAGNOSTICS ON S9 vs S1 (matched 0.92x14)")
    diag_configs = [
        ("E8 sim a=11 0.92x14", configs[3][1], configs[3][2]),
        ("E8 alt a=11 0.92x14", configs[5][1], configs[5][2]),
        ("BW16 sim a=19.03 0.92x14", configs[8][1], configs[8][2]),
        ("BW16 alt a=19.03 0.92x14", configs[15][1], configs[15][2]),
        ("BW16 bias a=18 0.92x14", configs[9][1], configs[9][2]),
        ("BW16 alt a=18 0.92x14", configs[11][1], configs[11][2]),
        ("BW16 alt a=17 0.92x14", configs[12][1], configs[12][2]),
    ]
    part2_stats = {}
    for nm, kq, vq in diag_configs:
        part2_stats[nm] = {}
        print(f"\n  --- {nm} ---")
        for sname in ("S1", "S9"):
            ppl, _, logs = eval_chunks(model, target_slices[sname], kq, vq, collect_layer_stats=True, collect_collision=True, rm=rm, bits_mat=bits_mat)
            summ = summarize_layer_logs(logs)
            part2_stats[nm][sname] = summ
            k_ov = [summ[i]["k"]["init_ov"] for i in sorted(summ)]
            v_ov = [summ[i]["v"]["init_ov"] for i in sorted(summ)]
            k_zf = [summ[i]["k"]["zero_fb"] for i in sorted(summ)]
            v_zf = [summ[i]["v"]["zero_fb"] for i in sorted(summ)]
            k_snr = [summ[i]["k"]["snr_db"] for i in sorted(summ)]
            v_snr = [summ[i]["v"]["snr_db"] for i in sorted(summ)]
            k_ms = [summ[i]["k"]["mean_step"] for i in sorted(summ)]
            k_maxs = max(summ[i]["k"]["max_step_any"] for i in sorted(summ))
            v_maxs = max(summ[i]["v"]["max_step_any"] for i in sorted(summ))
            k_ebm = max(summ[i]["k"]["blk_e_max_med"] for i in sorted(summ))
            v_ebm = max(summ[i]["v"]["blk_e_max_med"] for i in sorted(summ))
            extra = ""
            if "coll" in summ[1]["k"]:
                kc = np.mean([summ[i]["k"]["coll"] for i in sorted(summ)])
                vc = np.mean([summ[i]["v"]["coll"] for i in sorted(summ)])
                extra = f" | coll K={kc*100:.2f}% V={vc*100:.2f}%"
            print(
                f"    {sname} (PPL={ppl:6.2f}) | "
                f"K_ov={np.mean(k_ov)*100:5.2f}% (max {max(k_ov)*100:5.2f}%) V_ov={np.mean(v_ov)*100:5.2f}% | "
                f"zero_fb K={np.mean(k_zf)*100:.4f}% (max {max(k_zf)*100:.4f}%) V={np.mean(v_zf)*100:.4f}% | "
                f"K_SNR={np.mean(k_snr):5.2f} (min {min(k_snr):5.2f}) V_SNR={np.mean(v_snr):5.2f} | "
                f"step_avg={np.mean(k_ms):.2f} max={k_maxs}/{v_maxs} | blk_e_ratio={k_ebm:.1f}/{v_ebm:.1f}{extra}"
            )
            # Print 3 worst SNR layers for K and V on S9
            if sname == "S9":
                worst_k = sorted(summ.items(), key=lambda kv: kv[1]["k"]["snr_db"])[:5]
                worst_v = sorted(summ.items(), key=lambda kv: kv[1]["v"]["snr_db"])[:5]
                print("      Worst K SNR layers: " + ", ".join(f"L{i}:{d['k']['snr_db']:.2f}dB(ov={d['k']['init_ov']*100:.1f}%,zf={d['k']['zero_fb']*100:.2f}%,nmx={d['k']['norm_max']:.1f})" for i, d in worst_k))
                print("      Worst V SNR layers: " + ", ".join(f"L{i}:{d['v']['snr_db']:.2f}dB(ov={d['v']['init_ov']*100:.1f}%,zf={d['v']['zero_fb']*100:.2f}%,nmx={d['v']['norm_max']:.1f})" for i, d in worst_v))

    # --- PART 3: Single-layer attribution on S9 chunk c0 (where the spike lives!) ---
    print("\n[PART 3] S9 CHUNK c0 SINGLE-LAYER ATTRIBUTION (Leave-One-Layer-FP16 & Quantize-One-Layer-Only)")
    attr_results = {}
    s9_c0 = target_slices["S9"][:, :512]
    fp16_c0, _, _ = eval_chunks(model, s9_c0, None, None)
    for nm, kq, vq in [
        ("BW16 sim a=19.03 0.92x14", configs[8][1], configs[8][2]),
        ("BW16 alt a=19.03 0.92x14", configs[15][1], configs[15][2]),
        ("BW16 alt a=18 0.92x14", configs[11][1], configs[11][2]),
        ("BW16 alt a=17 0.92x14", configs[12][1], configs[12][2]),
        ("E8 sim a=11 0.92x14", configs[3][1], configs[3][2]),
    ]:
        base_ppl, _, _ = eval_chunks(model, s9_c0, kq, vq)
        loo = []
        only = []
        for layer_i in range(1, 28):
            p_loo, _, _ = eval_chunks(model, s9_c0, kq, vq, skip_layers=(0, layer_i))
            p_only, _, _ = eval_chunks(model, s9_c0, kq, vq, skip_layers=(0,), only_layer=layer_i)
            loo.append((layer_i, p_loo, p_loo - base_ppl))
            only.append((layer_i, p_only, p_only - fp16_c0))
        top_loo = sorted(loo, key=lambda x: x[2])[:5]      # most negative = biggest drop when kept FP16
        top_only = sorted(only, key=lambda x: -x[2])[:5]   # most positive = biggest spike when quantized alone
        attr_results[nm] = {"base_c0_ppl": base_ppl, "fp16_c0_ppl": fp16_c0, "loo": loo, "only": only}
        print(f"\n  {nm} (all-Q S9 c0 PPL={base_ppl:.2f}, FP16 c0={fp16_c0:.2f}):")
        print("    Biggest LOO drops (keep L_i FP16): " + ", ".join(f"L{i}:{p:.2f}({d:+.2f})" for i, p, d in top_loo))
        print("    Biggest Quant-1 spikes (only L_i): " + ", ".join(f"L{i}:{p:.2f}({d:+.2f})" for i, p, d in top_only))

    out_path = "diag_s9_matched_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "total_wikitext_test_tokens": total_tok,
                "max_2k_slices_from_512": max_2k_slices,
                "part1": part1_results,
                "part2_layer_stats": part2_stats,
                "part3_attribution": attr_results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
