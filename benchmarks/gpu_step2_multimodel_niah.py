"""
Step 2 Kill-or-Confirm Gate: Multi-Model, Multi-Seed & Needle-in-a-Haystack Proof
Compares exact 16D Barnes-Wall (BW16) vs Full 8D E8 vs Google TurboQuant vs KIVI-style

Models (all open, no HF token required, fit easily on T4 in FP16):
  1. Qwen/Qwen2.5-1.5B-Instruct       (head_dim=128, 28L, GQA 12/2)
  2. HuggingFaceTB/SmolLM2-1.7B-Instruct (head_dim=64, 24L, MHA 32/32)
  3. TinyLlama/TinyLlama-1.1B-Chat-v1.0  (head_dim=64, 22L, GQA 32/4)

Strict fairness rules:
  - Layer 0 kept in FP16 for ALL quantized methods identically.
  - 3 random rotation seeds (42, 123, 999) for ALL rotated methods -> mean +- std.
  - Exact same per-vector FP16 norm overhead (+16/head_dim bpd) for TQ, E8, and BW16.
  - KIVI baseline: per-channel Keys (group=64) + per-token Values (honest metadata shown).
  - Real Salesforce/wikitext test split (2048 held-out tokens, chunk=512).
  - Needle-in-a-Haystack (NIAH) exact passcode retrieval on Qwen2.5-1.5B (~2K context,
    5 depths x 2 passcodes = 10 trials per method) at k2v2 and k3v2.

Pass bar:
  BW16 must beat TurboQuant AND E8 consistently across models & seeds (outside std)
  AND match or beat them on NIAH retrieval — otherwise E8/TQ wins on simplicity.
"""

import gc
import json
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 123, 999]


# =============================================================================
# Core Math: E8 (8D) & BW16 (16D) Exact Nearest-Lattice Decoders
# =============================================================================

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
        step = torch.where(diff.gather(-1, idx) >= 0, 1.0, -1.0)
        zo.scatter_add_(-1, idx, step)
        z = z.clone()
        z[odd] = zo
    return z


def q_e8(x: torch.Tensor) -> torch.Tensor:
    p1 = q_d8(x)
    p2 = q_d8(x - 0.5) + 0.5
    d1 = (x - p1).pow(2).sum(dim=-1, keepdim=True)
    d2 = (x - p2).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, p1, p2)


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
    d = (xv - z).pow(2).sum(dim=-1)
    return z[torch.arange(n, device=x.device), d.argmin(dim=-1)]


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


# =============================================================================
# Quantizers
# =============================================================================

class KIVIGroupQuantizer:
    """
    KIVI-style asymmetric quantizer operating on (T, D) per head:
      - Keys:   per-channel min/max along token axis (group_size=64)
      - Values: per-token min/max along head_dim axis
    """
    def __init__(self, bits: int, axis: str, group_size: int = 64):
        assert axis in ("channel", "token")
        self.bits = bits
        self.axis = axis
        self.group_size = group_size
        self.levels = (1 << bits) - 1

    def bpd(self, head_dim: int) -> float:
        meta = 32.0 / self.group_size if self.axis == "channel" else 32.0 / head_dim
        return float(self.bits) + meta

    def quant_dequant_bhtd(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.axis == "token":
            lo = xf.min(dim=-1, keepdim=True).values
            hi = xf.max(dim=-1, keepdim=True).values
            sc = (hi - lo).clamp_min(1e-8)
            return lo + (torch.round((xf - lo) / sc * self.levels).clamp(0, self.levels) / self.levels) * sc
        # Per-channel over groups of tokens along dim=2
        B, H, T, D = xf.shape
        g = self.group_size
        pad = (g - (T % g)) % g
        if pad:
            xf = F.pad(xf, (0, 0, 0, pad))
        xg = xf.view(B, H, -1, g, D)
        lo = xg.min(dim=3, keepdim=True).values
        hi = xg.max(dim=3, keepdim=True).values
        sc = (hi - lo).clamp_min(1e-8)
        yq = lo + (torch.round((xg - lo) / sc * self.levels).clamp(0, self.levels) / self.levels) * sc
        return yq.reshape(B, H, -1, D)[:, :, :T, :]


class TurboQuantMSE:
    def __init__(self, dim: int, bits: int, seed: int, device: str = DEVICE):
        self.dim, self.bits = dim, bits
        self.Pi = random_orthogonal(dim, seed, device)
        self.PiT = self.Pi.T.contiguous()
        c, b = compute_lloyd_max_beta(dim, bits)
        self.c, self.b = c.to(device), b.to(device)

    def bpd(self) -> float:
        return float(self.bits) + 16.0 / self.dim

    def quant_dequant_bhtd(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, D = x.shape
        xf = x.reshape(-1, D).float()
        nrm = torch.linalg.norm(xf, dim=-1, keepdim=True)
        rot = (xf / nrm.clamp_min(1e-12)) @ self.PiT
        idx = torch.bucketize(rot.contiguous(), self.b)
        return ((self.c[idx] @ self.Pi) * nrm).reshape(B, H, T, D)


_ALPHA_CACHE: Dict[Tuple[str, int, int], Tuple[float, float]] = {}

class VoronoiLatticeQ:
    def __init__(self, lattice: str, dim: int, bits: int, seed: int, device: str = DEVICE):
        self.lattice = lattice
        self.bd = 8 if lattice == "E8" else 16
        assert dim % self.bd == 0
        self.dim, self.bits, self.m = dim, bits, float(1 << bits)
        self.Pi = random_orthogonal(dim, seed, device)
        self.PiT = self.Pi.T.contiguous()
        self.rm = build_rm14(device) if lattice == "BW16" else None
        key = (lattice, dim, bits)
        if key not in _ALPHA_CACHE:
            self.alpha, self.wiener = 1.0, 1.0
            self._tune(device)
            _ALPHA_CACHE[key] = (self.alpha, self.wiener)
        else:
            self.alpha, self.wiener = _ALPHA_CACHE[key]

    def bpd(self) -> float:
        return float(self.bits) + 16.0 / self.dim

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _in_v(self, z: torch.Tensor) -> torch.Tensor:
        return self._ql(z / self.m).pow(2).sum(dim=-1) < 1e-6

    def _q_blocks(self, blocks: torch.Tensor, alpha: float) -> torch.Tensor:
        z = self._ql(blocks * alpha)
        ok = self._in_v(z)
        cs = alpha
        for _ in range(12):
            if ok.all():
                break
            bad = ~ok
            cs *= 0.88
            zb = self._ql(blocks[bad] * cs)
            z = z.clone()
            z[bad] = zb
            ok_b = self._in_v(zb)
            ok = ok.clone()
            ok[bad] = ok_b
        if not ok.all():
            z[~ok] = 0.0
        return z / alpha

    def _tune(self, device: str):
        g = torch.Generator(device=device).manual_seed(999)
        X = torch.randn(512, self.dim, generator=g, device=device)
        X = X / torch.linalg.norm(X, dim=-1, keepdim=True).clamp_min(1e-12)
        sub = (X @ self.PiT).reshape(-1, self.bd)[:2048]
        det_root = 1.0 if self.lattice == "E8" else (4096.0 ** (1.0 / 16.0))
        base = self.m * det_root * math.sqrt(self.dim / self.bd)
        best_s, best_a, best_w = -1e9, base * 0.4, 1.0
        for mult in [0.24, 0.32, 0.40, 0.48, 0.56, 0.64, 0.72, 0.82]:
            a = base * mult
            zh = self._q_blocks(sub, a)
            w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
            s = snr_db(sub, zh * w)
            if s > best_s:
                best_s, best_a, best_w = s, a, w
        for mult in [0.92, 0.96, 1.00, 1.04, 1.08]:
            a = best_a * mult
            zh = self._q_blocks(sub, a)
            w = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))
            s = snr_db(sub, zh * w)
            if s > best_s:
                best_s, best_a, best_w = s, a, w
        self.alpha, self.wiener = best_a, best_w

    def quant_dequant_bhtd(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, D = x.shape
        xf = x.reshape(-1, D).float()
        nrm = torch.linalg.norm(xf, dim=-1, keepdim=True)
        rot = (xf / nrm.clamp_min(1e-12)) @ self.PiT
        qh = self._q_blocks(rot.reshape(-1, self.bd), self.alpha) * self.wiener
        return ((qh.reshape(-1, D) @ self.Pi) * nrm).reshape(B, H, T, D)


# =============================================================================
# Evaluation Helpers
# =============================================================================

def eval_ppl_skip0(model, token_ids: torch.Tensor, kq, vq, chunk_size: int = 512) -> float:
    orig = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    def q_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if i == 0:
            return orig(q, k, v, *args, **kwargs)
        k_out = kq.quant_dequant_bhtd(k).to(k.dtype) if kq is not None else k
        v_out = vq.quant_dequant_bhtd(v).to(v.dtype) if vq is not None else v
        return orig(q, k_out, v_out, *args, **kwargs)
    tot_nll, tot_tok = 0.0, 0
    F.scaled_dot_product_attention = q_sdpa
    try:
        with torch.no_grad():
            for st in range(0, token_ids.shape[1] - 1, chunk_size):
                en = min(st + chunk_size, token_ids.shape[1])
                if en - st < 2:
                    continue
                ctr["idx"] = 0
                inp = token_ids[:, st:en]
                logits = model(input_ids=inp, use_cache=False).logits
                tot_nll += float(F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1), reduction="sum").item())
                tot_tok += int(inp[:, 1:].numel())
    finally:
        F.scaled_dot_product_attention = orig
    return float(math.exp(tot_nll / max(1, tot_tok)))


def eval_kv_snr_mid(model, token_ids: torch.Tensor, kq, vq, probe_layers: List[int]) -> Tuple[float, float, float]:
    """Return (K SNR, V SNR, Attn KL) averaged over probe layers."""
    captured = {}
    ctr = {"idx": 0}
    orig = F.scaled_dot_product_attention
    def spy(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if i in probe_layers:
            captured[i] = (q.detach().float(), k.detach().float(), v.detach().float())
        return orig(q, k, v, *args, **kwargs)
    F.scaled_dot_product_attention = spy
    try:
        with torch.no_grad():
            model(input_ids=token_ids, use_cache=False)
    finally:
        F.scaled_dot_product_attention = orig
    ks, vs, kls = [], [], []
    for li in probe_layers:
        q, k, v = captured[li]
        kh = kq.quant_dequant_bhtd(k)
        vh = vq.quant_dequant_bhtd(v)
        ks.append(snr_db(k, kh))
        vs.append(snr_db(v, vh))
        if k.shape[1] != q.shape[1]:
            rep = q.shape[1] // k.shape[1]
            k_e, kh_e = k.repeat_interleave(rep, dim=1), kh.repeat_interleave(rep, dim=1)
        else:
            k_e, kh_e = k, kh
        T, D = q.shape[2], q.shape[3]
        sc = 1.0 / math.sqrt(D)
        lr = torch.matmul(q, k_e.transpose(-2, -1)) * sc
        lh = torch.matmul(q, kh_e.transpose(-2, -1)) * sc
        m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
        pr = F.softmax(lr.masked_fill(m, float("-inf")), dim=-1)
        lph = F.log_softmax(lh.masked_fill(m, float("-inf")), dim=-1)
        kls.append(float(torch.where(pr > 1e-12, pr * (torch.log(pr.clamp_min(1e-12)) - lph), torch.zeros_like(pr)).sum(dim=-1).mean().item()))
    return float(np.mean(ks)), float(np.mean(vs)), float(np.mean(kls))


def eval_niah(model, tok, kq, vq, depths=(0.1, 0.3, 0.5, 0.7, 0.9), n_hay_sentences: int = 85) -> float:
    """Exact passcode retrieval across ~2K-token haystack (5 depths x 2 codes = 10 trials)."""
    filler = "The committee reviewed quarterly operational logistics, archival indexing procedures, and regional maintenance schedules in detail. "
    codes = ["739412", "482905"]
    orig = F.scaled_dot_product_attention
    ctr = {"idx": 0}
    def q_sdpa(q, k, v, *args, **kwargs):
        i = ctr["idx"]
        ctr["idx"] += 1
        if i == 0:
            return orig(q, k, v, *args, **kwargs)
        ko = kq.quant_dequant_bhtd(k).to(k.dtype) if kq is not None else k
        vo = vq.quant_dequant_bhtd(v).to(v.dtype) if vq is not None else v
        return orig(q, ko, vo, *args, **kwargs)
    hits, total = 0, 0
    F.scaled_dot_product_attention = q_sdpa
    try:
        with torch.no_grad():
            for code in codes:
                needle = f"\nIMPORTANT SECRET: The verification passcode is {code}. Remember this exact number.\n"
                for d in depths:
                    pos = int(n_hay_sentences * d)
                    text = (filler * pos) + needle + (filler * (n_hay_sentences - pos)) + "\nQuestion: What is the exact verification passcode mentioned above? Answer with only the 6-digit number:"
                    inp = tok(text, return_tensors="pt").to(DEVICE)
                    # Greedy decode 8 tokens manually resetting layer counter each step
                    gen_ids = inp["input_ids"]
                    for _ in range(10):
                        ctr["idx"] = 0
                        nxt = model(input_ids=gen_ids, use_cache=False).logits[:, -1:, :].argmax(dim=-1)
                        gen_ids = torch.cat([gen_ids, nxt], dim=-1)
                    ans = tok.decode(gen_ids[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
                    if code in ans:
                        hits += 1
                    total += 1
    finally:
        F.scaled_dot_product_attention = orig
    return hits / max(1, total)


def main():
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("=" * 98)
    print("  STEP 2 KILL-OR-CONFIRM GATE: 3 MODELS x 3 SEEDS x WIKITEXT-2 + NEEDLE-IN-A-HAYSTACK")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    print(f"Seeds : {SEEDS}")

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    print(f"Loaded REAL WikiText-2 test split ({len(wiki_text):,} chars)\n")

    model_list = [
        "Qwen/Qwen2.5-1.5B-Instruct",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]

    all_summary = {}

    for mname in model_list:
        print("\n" + "=" * 98)
        print(f"  MODEL: {mname}")
        print("=" * 98)
        tok = AutoTokenizer.from_pretrained(mname)
        model = AutoModelForCausalLM.from_pretrained(
            mname, dtype=torch.float16 if DEVICE == "cuda" else torch.float32, attn_implementation="sdpa"
        ).to(DEVICE).eval()
        dim = model.config.hidden_size // model.config.num_attention_heads
        nL = model.config.num_hidden_layers
        print(f"  Layers={nL}, Q_heads={model.config.num_attention_heads}, KV_heads={model.config.num_key_value_heads}, head_dim={dim}")

        ids = tok(wiki_text, return_tensors="pt", truncation=True, max_length=2560)["input_ids"].to(DEVICE)
        snr_ids, ppl_ids = ids[:, :512], ids[:, 512:2560]
        probe = [nL // 4, nL // 2, (3 * nL) // 4, nL - 1]

        ppl_fp16 = eval_ppl_skip0(model, ppl_ids, None, None)
        print(f"  FP16 Baseline (16.000 bpd): PPL = {ppl_fp16:.3f}\n")

        print(f"  {'Method':<22} | {'Q bpd':>6} | {'K SNR (dB)':>13} | {'Attn KL':>13} | {'WikiText-2 PPL (mean+-std)':>26}")
        print("  " + "-" * 92)

        m_res = {"fp16_ppl": round(ppl_fp16, 4), "head_dim": dim, "layers": nL, "methods": {}}

        for mode, kb, vb in [("k2v2", 2, 2), ("k3v2", 3, 2)]:
            # 1. KIVI baseline (deterministic, 1 run)
            kk = KIVIGroupQuantizer(kb, "channel", 64)
            kv = KIVIGroupQuantizer(vb, "token", 64)
            k_snr, _, kl = eval_kv_snr_mid(model, snr_ids, kk, kv, probe)
            ppl = eval_ppl_skip0(model, ppl_ids, kk, kv)
            qb = 0.5 * (kk.bpd(dim) + kv.bpd(dim))
            print(f"  {'KIVI ' + mode:<22} | {qb:>6.3f} | {k_snr:>13.2f} | {kl:>13.4f} | {ppl:>16.3f} (1 run)")
            m_res["methods"][f"KIVI {mode}"] = {"q_bpd": qb, "k_snr_mean": k_snr, "kl_mean": kl, "ppl_mean": ppl, "ppl_std": 0.0}

            # 2. Rotated methods across 3 seeds
            for family in ["TurboQuant", "E8", "BW16"]:
                ppls, ksnrs, kls = [], [], []
                qb_val = 0.0
                for sd in SEEDS:
                    if family == "TurboQuant":
                        kq, vq = TurboQuantMSE(dim, kb, sd), TurboQuantMSE(dim, vb, sd + 1)
                    else:
                        kq, vq = VoronoiLatticeQ(family, dim, kb, sd), VoronoiLatticeQ(family, dim, vb, sd + 1)
                    qb_val = 0.5 * (kq.bpd() + vq.bpd())
                    ks, _, kl = eval_kv_snr_mid(model, snr_ids, kq, vq, probe)
                    p = eval_ppl_skip0(model, ppl_ids, kq, vq)
                    ksnrs.append(ks); kls.append(kl); ppls.append(p)
                pm, ps = float(np.mean(ppls)), float(np.std(ppls))
                km, ks_std = float(np.mean(ksnrs)), float(np.std(ksnrs))
                klm = float(np.mean(kls))
                label = f"{family} {mode}"
                print(f"  {label:<22} | {qb_val:>6.3f} | {km:>6.2f}+-{ks_std:<5.2f} | {klm:>13.4f} | {pm:>12.3f} +- {ps:<8.3f}")
                m_res["methods"][label] = {
                    "q_bpd": qb_val, "k_snr_mean": round(km, 3), "k_snr_std": round(ks_std, 3),
                    "kl_mean": round(klm, 5), "ppl_mean": round(pm, 4), "ppl_std": round(ps, 4),
                    "ppls": [round(x, 4) for x in ppls],
                }
            print("  " + "-" * 92)

        # Run NIAH only on Qwen2.5-1.5B (longest strong instruction follower!)
        if "Qwen2.5-1.5B" in mname:
            print("\n  NEEDLE-IN-A-HAYSTACK (~2K tokens, 5 depths x 2 passcodes = 10 trials per method):")
            niah_res = {}
            fp16_acc = eval_niah(model, tok, None, None)
            print(f"    FP16 Baseline        : {fp16_acc*100:5.1f}%")
            niah_res["FP16"] = fp16_acc
            for mode, kb, vb in [("k2v2", 2, 2), ("k3v2", 3, 2)]:
                for label, kq, vq in [
                    (f"KIVI {mode}", KIVIGroupQuantizer(kb, "channel", 64), KIVIGroupQuantizer(vb, "token", 64)),
                    (f"TurboQuant {mode}", TurboQuantMSE(dim, kb, 42), TurboQuantMSE(dim, vb, 43)),
                    (f"E8 {mode}", VoronoiLatticeQ("E8", dim, kb, 42), VoronoiLatticeQ("E8", dim, vb, 43)),
                    (f"BW16 {mode}", VoronoiLatticeQ("BW16", dim, kb, 42), VoronoiLatticeQ("BW16", dim, vb, 43)),
                ]:
                    acc = eval_niah(model, tok, kq, vq)
                    print(f"    {label:<20} : {acc*100:5.1f}%")
                    niah_res[label] = acc
            m_res["niah"] = niah_res

        all_summary[mname] = m_res
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    with open("step2_multimodel_results.json", "w") as f:
        json.dump(all_summary, f, indent=2)
    print("\nSaved full results to step2_multimodel_results.json")
    print("DONE!")


if __name__ == "__main__":
    main()
