"""
Step 6 (#7 + #8): Real Incremental Cached Generation (use_cache=True, up to 32K tokens)
                  + 108-Trial Needle-in-a-Haystack (L0+L1 FP16, Qwen2.5-1.5B)

Fixes ALL previous evaluation-realism criticisms:
  - #7: Real DynamicCache subclass (`QuantizedCache`) with `use_cache=True`, streaming each token's
        K/V into the quantized cache ONCE upon arrival (never re-quantizing past tokens, strictly causal).
        Evaluates continuous WikiText-2 test text up to 32,768 tokens (prefilled in 512-tok chunks via
        `past_key_values=cache`), reporting NLL/PPL by distance bucket: [0-4K], [4K-8K], [8K-16K], [16K-32K].
        Also measures exact token-by-token greedy decode agreement (128 generated tokens after 4K prompt)
        against FP16.
  - #8: 108-trial exact passkey Needle-in-a-Haystack (`3 lengths [2K, 4K, 8K] x 9 depths [10%..90%] x 4 passkeys`)
        using real `use_cache=True` prefill + greedy autoregressive token generation (8 tokens),
        comparing FP16, KIVI g=64 (k3v2, streaming R=64 buffer), TQ k3v2, E8/8E8 k3v2, and BW16/8BW16 k3v2
        (all L0+L1 FP16, fixed hyperparameters from Step 5).
"""

import json
import math
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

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


def make_dither(dim: int, n_blocks: int, offset: int, device: str) -> torch.Tensor:
    primes = (2, 3, 5, 7, 11, 13, 17, 19) if dim == 8 else (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
    base = torch.tensor([math.sqrt(p) * 1e-3 for p in primes], dtype=torch.float32, device=device).unsqueeze(0)
    idx = torch.arange(offset, offset + n_blocks, device=device)
    s = torch.where((idx & 1) == 0, 1.0, -1.0).unsqueeze(1)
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


class TQFP16:
    def __init__(self, dim: int, bits: int, seed: int):
        self.dim, self.bits = dim, bits
        self.Pi = random_orthogonal(dim, seed, DEVICE)
        self.PiT = self.Pi.T.contiguous()
        c, b = compute_lloyd_max_beta(dim, bits)
        self.c, self.b = c.to(DEVICE), b.to(DEVICE)

    def round_trip(self, X: torch.Tensor, offset: int = 0) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        return (self.c[torch.bucketize(rot.contiguous(), self.b)] @ self.Pi) * nrm16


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
        z = self._quant(sub, self.alpha, offset=0)
        zh = z / self.alpha
        self.wiener = float((sub * zh).sum() / (zh.pow(2).sum() + 1e-12))

    def _ql(self, b: torch.Tensor) -> torch.Tensor:
        return q_e8(b) if self.lattice == "E8" else q_bw16(b, self.rm)

    def _quant(self, blk: torch.Tensor, a: float, offset: int = 0) -> torch.Tensor:
        eps = make_dither(self.bd, blk.shape[0], offset, blk.device)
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

    def round_trip(self, X: torch.Tensor, offset: int = 0) -> torch.Tensor:
        Xf = X.float()
        nrm = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        nrm16 = nrm.to(torch.float16).float()
        rot = (Xf / nrm.clamp_min(1e-12)) @ self.PiT
        z = self._quant(rot.reshape(-1, self.bd), self.alpha, offset=offset)
        return ((z * (self.wiener / self.alpha)).reshape(-1, self.dim) @ self.Pi) * nrm16


def _kivi_asym_rt(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = float((1 << bits) - 1)
    mn = x.amin(dim=-1, keepdim=True).to(torch.float16)
    mx = x.amax(dim=-1, keepdim=True).to(torch.float16)
    scale = ((mx.float() - mn.float()) / qmax).clamp_min(1e-8).to(torch.float16)
    q = torch.round((x - mn.float()) / scale.float()).clamp(0.0, qmax)
    return q * scale.float() + mn.float()


class StreamingQuantizedCache(DynamicCache):
    """
    Strictly causal, single-pass streaming quantized KV cache (`use_cache=True`).
    Every incoming K/V vector is quantized ONCE on entry and stored in reconstructed FP16 form
    inside DynamicCache so subsequent attention steps see ONLY the quantized history.
      - Lattice/TQ: immediate per-token quantization, 0 residual buffer.
      - KIVI (g=64): classic streaming residual buffer (quantizes every full 64-token group per-channel K;
                     tail <64 tokens stays FP16; values quantized immediately per-token in groups of 64).
    """

    def __init__(self, kq=None, vq=None, kivi_cfg=None, skip_layers=(0, 1)):
        super().__init__()
        self.kq = kq
        self.vq = vq
        self.kivi_cfg = kivi_cfg  # (k_bits, v_bits, group_size)
        self.skip_layers = set(skip_layers)
        self.blk_off_k: Dict[int, int] = {}
        self.blk_off_v: Dict[int, int] = {}
        # For streaming KIVI per-channel K: keep (quantized_prefix, fp16_tail)
        self.kivi_k_q: Dict[int, torch.Tensor] = {}
        self.kivi_k_tail: Dict[int, torch.Tensor] = {}
        self.kivi_v_q: Dict[int, torch.Tensor] = {}

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **extra_kwargs):
        def _sup(k, v):
            if cache_kwargs is not None:
                return super(StreamingQuantizedCache, self).update(k, v, layer_idx, cache_kwargs, **extra_kwargs)
            return super(StreamingQuantizedCache, self).update(k, v, layer_idx, **extra_kwargs)

        if layer_idx in self.skip_layers or (self.kq is None and self.kivi_cfg is None):
            return _sup(key_states, value_states)

        B, H, T_new, D = key_states.shape
        if self.kivi_cfg is not None:
            kb, vb, g = self.kivi_cfg
            # Values: immediate per-token quantization along D
            vc = value_states.float().reshape(B, H, T_new, D // g, g)
            vd = _kivi_asym_rt(vc, vb).reshape(B, H, T_new, D).to(value_states.dtype)
            if layer_idx in self.kivi_v_q:
                v_all = torch.cat([self.kivi_v_q[layer_idx], vd], dim=2)
            else:
                v_all = vd
            self.kivi_v_q[layer_idx] = v_all

            # Keys: streaming per-channel quantization in completed groups of g; tail < g in FP16
            if layer_idx in self.kivi_k_tail:
                tail = torch.cat([self.kivi_k_tail[layer_idx], key_states], dim=2)
            else:
                tail = key_states
            t_full = (tail.shape[2] // g) * g
            if t_full > 0:
                kc = tail[:, :, :t_full, :].float().permute(0, 1, 3, 2).reshape(B, H, D, t_full // g, g)
                kq_new = _kivi_asym_rt(kc, kb).reshape(B, H, D, t_full).permute(0, 1, 3, 2).to(key_states.dtype)
                if layer_idx in self.kivi_k_q:
                    self.kivi_k_q[layer_idx] = torch.cat([self.kivi_k_q[layer_idx], kq_new], dim=2)
                else:
                    self.kivi_k_q[layer_idx] = kq_new
                tail = tail[:, :, t_full:, :]
            self.kivi_k_tail[layer_idx] = tail
            k_all = torch.cat([self.kivi_k_q[layer_idx], tail], dim=2) if layer_idx in self.kivi_k_q else tail

            # Keep base DynamicCache synchronized by updating with a placeholder? No — return (k_all, v_all) directly
            # after advancing cache length via super().update only on first/new tokens would duplicate K; instead
            # track the layer tensor via DynamicCache.layers or key_cache cleanly.
            # Initialize layer metadata cleanly via super().update on first touch, then replace backing tensors
            if hasattr(self, "layers"):
                if len(self.layers) <= layer_idx or not getattr(self.layers[layer_idx], "is_initialized", True):
                    _sup(k_all, v_all)
                else:
                    self.layers[layer_idx].keys = k_all
                    self.layers[layer_idx].values = v_all
            else:
                if len(self.key_cache) <= layer_idx:
                    _sup(k_all, v_all)
                else:
                    self.key_cache[layer_idx] = k_all
                    self.value_cache[layer_idx] = v_all
                if layer_idx == 0 and hasattr(self, "_seen_tokens"):
                    self._seen_tokens = int(k_all.shape[2])
            return k_all, v_all

        # Lattice / TQ: immediate per-token quantization, 0 residual buffer
        ok = self.blk_off_k.get(layer_idx, 0)
        ov = self.blk_off_v.get(layer_idx, 0)
        kd = self.kq.round_trip(key_states.reshape(-1, D), offset=ok).reshape(B, H, T_new, D).to(key_states.dtype)
        vd = self.vq.round_trip(value_states.reshape(-1, D), offset=ov).reshape(B, H, T_new, D).to(value_states.dtype)
        bk = getattr(self.kq, "bd", D)
        bv = getattr(self.vq, "bd", D)
        self.blk_off_k[layer_idx] = ok + (B * H * T_new * D) // bk
        self.blk_off_v[layer_idx] = ov + (B * H * T_new * D) // bv
        return _sup(kd, vd)


def make_cache(method: str, ctx: dict) -> StreamingQuantizedCache:
    if method == "FP16":
        return StreamingQuantizedCache(skip_layers=tuple(range(28)))
    if method == "KIVI g=64 k3v2":
        return StreamingQuantizedCache(kivi_cfg=(3, 2, 64), skip_layers=(0, 1))
    kq, vq = ctx[method]
    return StreamingQuantizedCache(kq=kq, vq=vq, skip_layers=(0, 1))


# ==============================================================================
# PART A (#7): REAL INCREMENTAL CACHED LONG-CONTEXT PPL (UP TO 32,768 TOKENS)
# ==============================================================================
def run_longctx_ppl(model, seq_ids: torch.Tensor, methods: List[str], ctx: dict, chunk_sz: int = 512) -> Tuple[dict, dict]:
    T = int(seq_ids.shape[1])
    print(f"\n[PART A: #7] REAL INCREMENTAL CACHED PPL (use_cache=True, L0+L1 FP16, T={T:,} continuous tokens, chunk={chunk_sz})")
    buckets = [(0, 4096), (4096, 8192), (8192, 16384), (16384, T)]
    results = {}
    fp16_gen_toks = None
    gen_stats = {}

    for m in methods:
        ts = time.time()
        cache = make_cache(m, ctx)
        nlls = []
        with torch.no_grad():
            for st in range(0, T - 1, chunk_sz):
                en = min(st + chunk_sz, T)
                inp = seq_ids[:, st:en]
                out = model(input_ids=inp, past_key_values=cache, use_cache=True)
                lg = out.logits.float()
                if en < T:
                    # Predict tokens [st+1 .. en-1] within chunk AND token [en] at boundary!
                    tgt = seq_ids[:, st + 1 : en + 1]
                    loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")
                else:
                    tgt = seq_ids[:, st + 1 : en]
                    loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")
                nlls.append(loss.detach().cpu().numpy())
        all_nll = np.concatenate(nlls)
        overall_ppl = float(math.exp(all_nll.mean()))
        b_ppls = {}
        for lo, hi in buckets:
            hi_e = min(hi, len(all_nll))
            if hi_e > lo:
                b_ppls[f"{lo//1024}K-{hi_e//1024}K"] = float(math.exp(all_nll[lo:hi_e].mean()))
        results[m] = {"overall_ppl": overall_ppl, "buckets": b_ppls, "n_tok": int(len(all_nll)), "time_s": time.time() - ts}
        b_str = " | ".join(f"{k}: {v:5.2f}" for k, v in b_ppls.items())
        print(f"  {m:<18} | overall={overall_ppl:6.3f} | {b_str} | {results[m]['time_s']:5.1f}s", flush=True)
        del cache
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        # Real token-by-token autoregressive greedy decode (128 tokens after 4K prompt)
        prompt = seq_ids[:, :4096]
        g_cache = make_cache(m, ctx)
        gen = []
        with torch.no_grad():
            for st in range(0, prompt.shape[1], 512):
                out = model(input_ids=prompt[:, st : st + 512], past_key_values=g_cache, use_cache=True)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            gen.append(int(nxt.item()))
            for _ in range(127):
                out = model(input_ids=nxt, past_key_values=g_cache, use_cache=True)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                gen.append(int(nxt.item()))
        if m == "FP16":
            fp16_gen_toks = gen
            gen_stats[m] = {"exact_prefix": 128, "tok_match_pct": 100.0}
        else:
            pref = 0
            for a, b in zip(gen, fp16_gen_toks):
                if a == b:
                    pref += 1
                else:
                    break
            match_pct = 100.0 * sum(int(a == b) for a, b in zip(gen, fp16_gen_toks)) / len(gen)
            gen_stats[m] = {"exact_prefix": pref, "tok_match_pct": match_pct}
        del g_cache
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    print("\n  Autoregressive greedy decode agreement vs FP16 (4K prompt -> 128 single-token decode steps, use_cache=True):")
    for m in methods:
        gs = gen_stats[m]
        print(f"    {m:<18} | exact_prefix={gs['exact_prefix']:3d}/128 | token_match={gs['tok_match_pct']:5.1f}%")
    return results, gen_stats


# ==============================================================================
# PART B (#8): 108-TRIAL EXACT PASSKEY NEEDLE-IN-A-HAYSTACK (use_cache=True)
# ==============================================================================
def build_niah_prompt(tok, haystack_ids: List[int], target_len: int, depth: float, passkey: str) -> torch.Tensor:
    needle = f"\nThe secret passkey for this document is {passkey}. Remember the exact 6-digit passkey {passkey}.\n"
    suffix = "\nQuestion: What is the exact 6-digit secret passkey mentioned in the document? Answer with only the 6 digits:"
    n_ids = tok(needle, add_special_tokens=False)["input_ids"]
    s_ids = tok(suffix, add_special_tokens=False)["input_ids"]
    body_len = target_len - len(n_ids) - len(s_ids)
    body = haystack_ids[:body_len]
    ins = int(round(depth * body_len))
    full = body[:ins] + n_ids + body[ins:] + s_ids
    return torch.tensor([full], dtype=torch.long, device=DEVICE)


def run_niah_108(model, tok, all_ids: torch.Tensor, methods: List[str], ctx: dict) -> dict:
    lengths = [2048, 4096, 8192]
    depths = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    n_reps = 4  # 3 * 9 * 4 = 108 trials per method!
    # Use a distinct slice of WikiText-2 (from offset 50,000) as distractor haystack
    hay = all_ids[0, 50000 : 50000 + 16384].tolist()
    rng = random.Random(2027)
    trials = []
    for L in lengths:
        for d in depths:
            for r in range(n_reps):
                pk = f"{rng.randint(100000, 999999)}"
                trials.append((L, d, pk))
    print(f"\n[PART B: #8] {len(trials)}-TRIAL REAL CACHED NEEDLE-IN-A-HAYSTACK (use_cache=True, L0+L1 FP16)")
    niah_res = {}
    for m in methods:
        ts = time.time()
        hits = 0
        by_len = {L: [0, 0] for L in lengths}
        for L, d, pk in trials:
            inp = build_niah_prompt(tok, hay, L, d, pk)
            cache = make_cache(m, ctx)
            gen_ids = []
            with torch.no_grad():
                # Stream prefill in 512-tok chunks so KV is populated realistically with low peak VRAM
                t_p = inp.shape[1]
                for st in range(0, t_p, 512):
                    out = model(input_ids=inp[:, st : min(st + 512, t_p)], past_key_values=cache, use_cache=True)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(int(nxt.item()))
                for _ in range(9):
                    out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                    gen_ids.append(int(nxt.item()))
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            ok = pk in re.sub(r"\s+", "", txt)
            hits += int(ok)
            by_len[L][0] += int(ok)
            by_len[L][1] += 1
            del cache
        pct = 100.0 * hits / len(trials)
        len_str = " | ".join(f"{L//1024}K: {by_len[L][0]:2d}/{by_len[L][1]} ({100*by_len[L][0]/by_len[L][1]:5.1f}%)" for L in lengths)
        niah_res[m] = {"hits": hits, "total": len(trials), "acc_pct": pct, "by_len": by_len, "time_s": time.time() - ts}
        print(f"  {m:<18} | {hits:3d}/{len(trials)} ({pct:5.1f}%) | {len_str} | {niah_res[m]['time_s']:5.1f}s", flush=True)
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return niah_res


def main():
    t0 = time.time()
    print("=" * 98)
    print("  STEP 6 (#7 + #8): REAL CACHED 32K GENERATION (use_cache=True) + 108-TRIAL NIAH (L0+L1 FP16)")
    print("=" * 98)
    print(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    rm = build_rm14(DEVICE)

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

    # Verify StreamingQuantizedCache API compatibility with a tiny 8-token smoke test first
    ctx = {
        "TQ k3v2": (TQFP16(128, 3, 2027), TQFP16(128, 2, 2028)),
        "E8/8E8 k3v2": (LatticeVoronoiAlt("E8", 128, 3, 20.0, rm, 2027), LatticeVoronoiAlt("E8", 128, 2, 11.0, rm, 2028)),
        "BW16/8BW16 k3v2": (LatticeVoronoiAlt("BW16", 128, 3, 34.0, rm, 2027), LatticeVoronoiAlt("BW16", 128, 2, 18.0, rm, 2028)),
    }
    methods = ["FP16", "KIVI g=64 k3v2", "TQ k3v2", "E8/8E8 k3v2", "BW16/8BW16 k3v2"]
    for m in methods:
        sc = make_cache(m, ctx)
        with torch.no_grad():
            o = model(input_ids=all_ids[:, :68], past_key_values=sc, use_cache=True)
            _ = model(input_ids=o.logits[:, -1:, :].argmax(dim=-1), past_key_values=sc, use_cache=True)
        del sc
    print("  StreamingQuantizedCache smoke test PASSED for all 5 methods (prefill + 1-tok decode)!")

    # Continuous 32,768-token sequence from WikiText-2 test split (offset 512)
    seq32k = all_ids[:, 512 : 512 + 32768]
    ppl_res, gen_res = run_longctx_ppl(model, seq32k, methods, ctx, chunk_sz=512)
    niah_res = run_niah_108(model, tok, all_ids, methods, ctx)

    out = {"longctx_ppl_32k": ppl_res, "greedy_decode_128": gen_res, "niah_108": niah_res, "elapsed_s": time.time() - t0}
    with open("step6_cached_longctx_and_niah_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved step6_cached_longctx_and_niah_results.json in {out['elapsed_s']:.1f}s")
    print("DONE!")


if __name__ == "__main__":
    main()
