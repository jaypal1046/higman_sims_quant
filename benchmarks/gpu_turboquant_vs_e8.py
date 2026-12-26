"""
Apples-to-Apples GPU Benchmark:
Google TurboQuant (ICLR 2026) vs Higman-Sims / E8 Quantizer V11

Runs on CUDA (e.g., Google Colab T4) with real LLM KV caches from
Qwen/Qwen2.5-1.5B-Instruct (no HuggingFace token required).

Compares:
  1. FP16 baseline (16.0 bpd)
  2. Uniform Scalar Quantization (per-vector min/max, 3b & 4b + exact FP16 metadata)
  3. Google TurboQuant-MSE (random orthogonal rotation + optimal Lloyd-Max codebook)
  4. Google TurboQuant-Prod (b-1 bit MSE + 1-bit QJL unbiased inner-product correction)
  5. Higman-Sims / E8 V11 (faithful PyTorch GPU port of src/higman_sims_quant_v11.py)
  6. E8-Unlocked & E8-LloydMax ablations (relaxing V11's min_norm_bits=3.0 restriction)

Metrics:
  - Exact total bits per dimension (bpd), including per-vector norms/scales
  - Reconstruction SNR (dB) and Cosine Similarity (Keys & Values)
  - Attention logit (Q @ K^T / sqrt(d)) MSE, bias, and softmax KL divergence
  - Attention output MSE
  - End-to-end WikiText-2 Perplexity (all layers quantized live inside SDPA)
  - Real GPU encode/decode latency via CUDA events + compression vs FP16
"""

import json
import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# Metrics & Utilities
# =============================================================================

def snr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    x_f = x.float()
    err = x_f - x_hat.float()
    return float(10.0 * torch.log10((x_f.pow(2).mean() + 1e-12) / (err.pow(2).mean() + 1e-12)).item())


def cosine_sim(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    return float(F.cosine_similarity(x.float(), x_hat.float(), dim=-1, eps=1e-12).mean().item())


def random_orthogonal(dim: int, seed: int, device: str) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(dim, dim, generator=g, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    # Ensure Haar-uniform sign symmetry
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    q = q * d.unsqueeze(0)
    return q.to(device=device, dtype=torch.float32)


def time_gpu(fn: Callable[[], None], warmup: int = 5, iters: int = 20) -> float:
    """Return median elapsed time in milliseconds."""
    for _ in range(warmup):
        fn()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        return float(np.median(times))
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


# =============================================================================
# 1. Exact 1D Lloyd-Max Codebook (for Beta / Gaussian rotated coordinates)
# =============================================================================

def compute_lloyd_max_beta(dim: int, bits: int, n_samples: int = 500_000, n_iters: int = 100, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute optimal 2^bits Lloyd-Max centroids & mid-point boundaries for one
    coordinate of a random unit vector in R^dim: X ~ Beta((dim-1)/2, (dim-1)/2) on [-1, 1],
    which has variance 1/dim and approaches N(0, 1/dim) for large dim.
    Uses exact numerical integration on a dense symmetric grid (deterministic, zero MC noise).
    """
    n_levels = 1 << bits
    # Dense grid covering [-1, 1] scaled by sqrt(dim) so std ~= 1
    std = 1.0 / math.sqrt(dim)
    # Cover [-6*std, 6*std] clamped to [-1, 1]
    hi = min(1.0, 6.5 * std)
    n_grid = 20001
    grid = np.linspace(-hi, hi, n_grid, dtype=np.float64)
    if dim >= 3:
        alpha = (dim - 1.0) / 2.0
        # log pdf up to constant: (alpha - 1) * log(1 - x^2)
        log_pdf = (alpha - 1.0) * np.log(np.maximum(1.0 - grid * grid, 1e-300))
        log_pdf -= np.max(log_pdf)
        pdf = np.exp(log_pdf)
    else:
        pdf = np.ones_like(grid)
    pdf /= np.sum(pdf)

    # Initialize uniformly across quantiles
    cdf = np.cumsum(pdf)
    qs = (np.arange(n_levels) + 0.5) / n_levels
    centroids = np.interp(qs, cdf, grid)

    for _ in range(n_iters):
        bounds = 0.5 * (centroids[:-1] + centroids[1:])
        edges = np.concatenate(([-hi - 1.0], bounds, [hi + 1.0]))
        idx = np.searchsorted(edges, grid, side="right") - 1
        idx = np.clip(idx, 0, n_levels - 1)
        new_c = centroids.copy()
        for k in range(n_levels):
            mask = idx == k
            w = pdf[mask].sum()
            if w > 0:
                new_c[k] = np.sum(grid[mask] * pdf[mask]) / w
        # Enforce symmetry
        new_c = 0.5 * (new_c - new_c[::-1])
        if np.max(np.abs(new_c - centroids)) < 1e-12:
            centroids = new_c
            break
        centroids = new_c

    bounds = 0.5 * (centroids[:-1] + centroids[1:])
    return (
        torch.tensor(centroids, dtype=torch.float32),
        torch.tensor(bounds, dtype=torch.float32),
    )


# =============================================================================
# 2. Uniform Scalar Quantizer Baseline (per-vector min/max)
# =============================================================================

class ScalarQuantizerGPU:
    def __init__(self, dim: int, bits: int):
        self.name = f"Scalar-{bits}b"
        self.dim = dim
        self.bits = bits
        self.levels = (1 << bits) - 1

    def bpd_effective(self) -> float:
        # bits/coord + FP16 min + FP16 scale per vector
        return float(self.bits) + 32.0 / self.dim

    def bpd_raw(self) -> float:
        return self.bpd_effective()

    def fit(self, X: torch.Tensor) -> "ScalarQuantizerGPU":
        return self

    def encode(self, X: torch.Tensor):
        Xf = X.float()
        lo = Xf.min(dim=-1, keepdim=True).values
        hi = Xf.max(dim=-1, keepdim=True).values
        scale = (hi - lo).clamp_min(1e-8)
        codes = torch.round((Xf - lo) / scale * self.levels).clamp(0, self.levels).to(torch.uint8)
        return codes, lo.to(torch.float16), scale.to(torch.float16)

    def decode(self, enc) -> torch.Tensor:
        codes, lo, scale = enc
        return lo.float() + (codes.float() / self.levels) * scale.float()

    def quant_dequant(self, X: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(X))


# =============================================================================
# 3. Google TurboQuant Reproduction (MSE & Prod = MSE + 1-bit QJL)
# =============================================================================

class TurboQuantMSEGPU:
    """
    Google TurboQuant_mse (Zandieh et al., ICLR 2026):
      1. Normalize vector -> store ||x||_2 in FP16 (16/d bpd)
      2. Rotate by random Haar orthogonal matrix Pi
      3. Quantize each coordinate with exact Lloyd-Max codebook for Beta((d-1)/2, (d-1)/2)
      4. Reconstruct by Pi^T * codebook[idx] * ||x||_2
    """
    def __init__(self, dim: int, bits: int, seed: int = 42, device: str = DEVICE):
        self.name = f"TurboQuant-MSE-{bits}b"
        self.dim = dim
        self.bits = bits
        self.device = device
        self.Pi = random_orthogonal(dim, seed, device)
        self.PiT = self.Pi.T.contiguous()
        c, b = compute_lloyd_max_beta(dim, bits)
        self.centroids = c.to(device)
        self.bounds = b.to(device)

    def bpd_effective(self) -> float:
        # b bits/coord + FP16 vector norm
        return float(self.bits) + 16.0 / self.dim

    def bpd_raw(self) -> float:
        return self.bpd_effective()

    def fit(self, X: torch.Tensor) -> "TurboQuantMSEGPU":
        # Data-oblivious! No calibration needed.
        return self

    def encode(self, X: torch.Tensor):
        Xf = X.float()
        norms = torch.linalg.norm(Xf, dim=-1, keepdim=True)
        unit = Xf / norms.clamp_min(1e-12)
        rot = unit @ self.PiT
        idx = torch.bucketize(rot, self.bounds).to(torch.uint8)
        return idx, norms.to(torch.float16)

    def decode(self, enc) -> torch.Tensor:
        idx, norms = enc
        rot_hat = self.centroids[idx.long()]
        return (rot_hat @ self.Pi) * norms.float()

    def quant_dequant(self, X: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(X))


class TurboQuantProdGPU:
    """
    Google TurboQuant_prod (Zandieh et al., ICLR 2026) — unbiased inner product:
      1. Stage 1: (bits - 1)-bit TurboQuant_mse -> x_mse
      2. Stage 2: Residual r = x - x_mse; store ||r||_2 (FP16) & sign(S @ r) (1 bit/dim)
         where S ~ N(0, 1)^{d x d}
      3. Reconstruct for inner product q @ x_hat^T:
         x_hat = x_mse + sqrt(pi/2) / d * ||r||_2 * (sign(S r) @ S)
         (Note: E[<q, x_hat>] == <q, x> strictly unbiased!)
    """
    def __init__(self, dim: int, bits: int, seed: int = 42, device: str = DEVICE):
        assert bits >= 2, "TurboQuant-Prod requires bits >= 2"
        self.name = f"TurboQuant-Prod-{bits}b"
        self.dim = dim
        self.bits = bits
        self.device = device
        self.mse = TurboQuantMSEGPU(dim, bits - 1, seed=seed, device=device)
        g = torch.Generator(device="cpu").manual_seed(seed + 1000)
        self.S = torch.randn(dim, dim, generator=g, dtype=torch.float32).to(device)
        self.qjl_scale = math.sqrt(math.pi / 2.0) / float(dim)

    def bpd_effective(self) -> float:
        # (b-1) MSE + 1 QJL + FP16 norm_x + FP16 norm_r
        return float(self.bits) + 32.0 / self.dim

    def bpd_raw(self) -> float:
        return self.bpd_effective()

    def fit(self, X: torch.Tensor) -> "TurboQuantProdGPU":
        return self

    def encode(self, X: torch.Tensor):
        Xf = X.float()
        mse_enc = self.mse.encode(Xf)
        x_mse = self.mse.decode(mse_enc)
        r = Xf - x_mse
        r_norm = torch.linalg.norm(r, dim=-1, keepdim=True)
        signs = (r @ self.S.T) >= 0.0  # packed as 1 bit/dim in real storage
        return mse_enc, signs, r_norm.to(torch.float16)

    def decode(self, enc) -> torch.Tensor:
        mse_enc, signs, r_norm = enc
        x_mse = self.mse.decode(mse_enc)
        signed = torch.where(signs, 1.0, -1.0).to(torch.float32)
        qjl_corr = (signed @ self.S) * (self.qjl_scale * r_norm.float())
        return x_mse + qjl_corr

    def quant_dequant(self, X: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(X))


# =============================================================================
# 4. Higman-Sims / E8 Recursive Quantizer V11 (PyTorch GPU Port)
# =============================================================================

def build_e8_codebook_torch(device: str = DEVICE) -> torch.Tensor:
    vecs = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (1.0, -1.0):
                for sj in (1.0, -1.0):
                    v = np.zeros(8, dtype=np.float32)
                    v[i] = si
                    v[j] = sj
                    vecs.append(v)
    for mask in range(256):
        signs = np.array([1.0 if ((mask >> k) & 1) == 0 else -1.0 for k in range(8)], dtype=np.float32)
        if int(np.sum(signs < 0.0)) % 2 == 0:
            vecs.append(signs * 0.5)
    cb = np.asarray(vecs, dtype=np.float32)
    assert cb.shape == (240, 8)
    cb /= np.linalg.norm(cb[0])
    return torch.tensor(cb, dtype=torch.float32, device=device)


class PreRotOutlierWrapper:
    """
    Applies MAD-based per-chunk (8D) outlier scaling in RAW space before ANY quantizer.
    suppress=False (correct): encode divides by scale, decode multiplies by scale.
    suppress=True  (ablation): reproduces V11's double-divide bug (1/scale^2) to measure its exact effect.
    """
    def __init__(self, inner, dim: int, outlier_threshold: float = 4.0, suppress: bool = False):
        self.inner = inner
        self.dim = dim
        self.outlier_threshold = outlier_threshold
        self.suppress = suppress
        self.n_chunks = (dim + 7) // 8
        self.padded_dim = self.n_chunks * 8
        self.scales: Optional[torch.Tensor] = None
        self.name = inner.name + ("+OutlierSuppress" if suppress else "+PreRotScale")

    def bpd_effective(self) -> float:
        return self.inner.bpd_effective()

    def bpd_raw(self) -> float:
        return self.inner.bpd_raw()

    def _apply(self, X: torch.Tensor, inverse: bool) -> torch.Tensor:
        if self.scales is None:
            return X.float()
        Xf = X.float()
        if self.padded_dim != self.dim:
            Xf = F.pad(Xf, (0, self.padded_dim - self.dim))
        chunks = Xf.view(-1, self.n_chunks, 8)
        if inverse:
            chunks = chunks / self.scales.view(1, -1, 1) if self.suppress else chunks * self.scales.view(1, -1, 1)
        else:
            chunks = chunks / self.scales.view(1, -1, 1)
        return chunks.reshape(-1, self.padded_dim)[:, : self.dim]

    def fit(self, X: torch.Tensor):
        Xf = X.float()
        if self.padded_dim != self.dim:
            Xf = F.pad(Xf, (0, self.padded_dim - self.dim))
        chunks = Xf.view(-1, self.n_chunks, 8)
        max_norms = torch.linalg.norm(chunks, dim=2).max(dim=0).values
        med = max_norms.median()
        mad = (max_norms - med).abs().median().clamp_min(1e-12)
        z = (max_norms - med).abs() / (1.4826 * mad)
        is_out = z > self.outlier_threshold
        scales = torch.ones_like(max_norms)
        if is_out.any():
            ref = (med + self.outlier_threshold * 1.4826 * mad).clamp_min(1e-12)
            scales[is_out] = (max_norms[is_out] / ref).clamp_min(1.0)
        self.scales = scales
        self.inner.fit(self._apply(X, inverse=False))
        return self

    def encode(self, X: torch.Tensor):
        return self.inner.encode(self._apply(X, inverse=False))

    def decode(self, enc) -> torch.Tensor:
        return self._apply(self.inner.decode(enc), inverse=True)

    def quant_dequant(self, X: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(X))


class HigmanE8GPU:
    """
    Faithful PyTorch GPU port of V9Engine + V11Engine from src/higman_sims_quant_v11.py.
    Supports:
      - Fixed 240-vector E8 root lattice (8D chunks)
      - Random Householder reflections
      - Multi-stage recursive residual refinement with uniform log-norm OR Lloyd-Max norm quantization
      - Optional QJL sign residual correction
      - Optional MAD chunk outlier scaling (Keys)
    """
    SKIP_ID = 255

    def __init__(
        self,
        name: str,
        dim: int,
        num_stages: int,
        norm_bits: float,
        use_rotation: bool = True,
        rotation_reflections: int = 8,
        qjl_rank: int = 0,
        handle_outliers: bool = False,
        outlier_threshold: float = 4.0,
        norm_mode: str = "log_uniform",  # "log_uniform" (V11) or "lloyd_max" (V12)
        v12_fixed: bool = False,  # Fix 1-4: pre-rot outlier scaling, unbiased per-vec QJL, honest bpd
        fit_passes: int = 3,
        seed: int = 42,
        device: str = DEVICE,
    ):
        self.name = name
        self.dim = dim
        self.num_stages = num_stages
        self.norm_bits = float(norm_bits)
        self.use_rotation = use_rotation
        self.rotation_reflections = rotation_reflections
        self.qjl_rank = int(max(0, min(qjl_rank, ((dim + 7) // 8) * 8)))
        self.handle_outliers = handle_outliers
        self.outlier_threshold = outlier_threshold
        self.norm_mode = norm_mode
        self.v12_fixed = v12_fixed
        self.fit_passes = fit_passes
        self.device = device
        self.D = 8
        self.n_chunks = (dim + 7) // 8
        self.padded_dim = self.n_chunks * 8
        self.ID_BITS_EFF = math.log2(240.0)
        self.ID_BITS_RAW = 8

        self.CB = build_e8_codebook_torch(device)
        self.CBT = self.CB.T.contiguous()

        rng = np.random.default_rng(seed)
        self.R_mat: Optional[torch.Tensor] = None
        if use_rotation and rotation_reflections > 0:
            R = np.eye(self.padded_dim, dtype=np.float64)
            for _ in range(rotation_reflections):
                v = rng.standard_normal(self.padded_dim)
                v /= np.linalg.norm(v) + 1e-12
                R = (np.eye(self.padded_dim) - 2.0 * np.outer(v, v)) @ R
            self.R_mat = torch.tensor(R, dtype=torch.float32, device=device)

        self.qjl_proj: Optional[torch.Tensor] = None
        self.qjl_gain: float = 0.0
        if self.qjl_rank > 0:
            if self.v12_fixed:
                # Gaussian projection for strictly unbiased per-vector QJL estimator
                g_qjl = torch.Generator(device="cpu").manual_seed(seed + 1000)
                self.qjl_proj = torch.randn(self.qjl_rank, self.padded_dim, generator=g_qjl, dtype=torch.float32).to(device)
                self.qjl_gain = math.sqrt(math.pi / 2.0) / float(self.qjl_rank)
            else:
                P = rng.choice([-1.0, 1.0], size=(self.qjl_rank, self.padded_dim)).astype(np.float32)
                P /= math.sqrt(self.padded_dim)
                self.qjl_proj = torch.tensor(P, dtype=torch.float32, device=device)

        # Bit schedule per chunk (supports fractional norm_bits just like V9Engine)
        lo = int(math.floor(self.norm_bits + 1e-12))
        hi = int(math.ceil(self.norm_bits - 1e-12))
        frac = max(0.0, min(1.0, self.norm_bits - lo))
        self.schedules: List[torch.Tensor] = []
        for s in range(self.num_stages):
            sched = np.full(self.n_chunks, lo, dtype=np.int32)
            if hi > lo and frac > 0.0:
                steps = np.floor((np.arange(self.n_chunks) + 1) * frac) - np.floor(np.arange(self.n_chunks) * frac)
                sched += steps.astype(np.int32)
            if self.n_chunks > 1:
                sched = np.roll(sched, s % self.n_chunks)
            self.schedules.append(torch.tensor(sched, dtype=torch.int32, device=device))

        self.norm_ranges: List[Tuple[float, float]] = [(-4.0, 4.0)] * num_stages
        self.norm_means: List[float] = [0.0] * num_stages
        self.norm_codebooks: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(num_stages)]
        self.chunk_scales: Optional[torch.Tensor] = None
        self.chunk_scales_inv: Optional[torch.Tensor] = None

    def bpd_effective(self) -> float:
        stage_bits = self.n_chunks * (self.num_stages * self.ID_BITS_EFF + self.num_stages * self.norm_bits)
        qjl_bits = float(self.qjl_rank) + (16.0 if (self.v12_fixed and self.qjl_rank > 0) else 0.0)
        return (stage_bits + qjl_bits) / self.dim

    def bpd_raw(self) -> float:
        stage_bits = self.n_chunks * (self.num_stages * self.ID_BITS_RAW + self.num_stages * int(math.ceil(self.norm_bits - 1e-12)))
        qjl_bits = float(self.qjl_rank) + (16.0 if (self.v12_fixed and self.qjl_rank > 0) else 0.0)
        return (stage_bits + qjl_bits) / self.dim

    def _pad_and_rot(self, X: torch.Tensor) -> torch.Tensor:
        Xf = X.float()
        if self.padded_dim != self.dim:
            Xf = F.pad(Xf, (0, self.padded_dim - self.dim))
        if self.R_mat is not None:
            Xf = Xf @ self.R_mat.T
        return Xf

    def _inv_rot_and_unpad(self, X: torch.Tensor) -> torch.Tensor:
        if self.R_mat is not None:
            X = X @ self.R_mat
        return X[:, : self.dim]

    def _apply_scales(self, X: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        if self.chunk_scales is None:
            return X
        if self.v12_fixed:
            # FIX: scale in RAW space (before rotation) and MULTIPLY by chunk_scales on inverse!
            Xf = X.float()
            if self.padded_dim != self.dim:
                Xf = F.pad(Xf, (0, self.padded_dim - self.dim))
            chunks = Xf.view(-1, self.n_chunks, self.D)
            chunks = chunks * self.chunk_scales.view(1, -1, 1) if inverse else chunks / self.chunk_scales.view(1, -1, 1)
            return chunks.reshape(-1, self.padded_dim)[:, : self.dim]
        # Faithful original V11 behavior (both bugs: rotates before scaling + double-divide on decode)
        Xp = self._pad_and_rot(X)
        chunks = Xp.view(-1, self.n_chunks, self.D)
        if inverse:
            chunks = chunks * self.chunk_scales_inv.view(1, -1, 1)
        else:
            chunks = chunks / self.chunk_scales.view(1, -1, 1)
        return self._inv_rot_and_unpad(chunks.reshape(-1, self.padded_dim))

    def _find_vertices(self, residual: torch.Tensor):
        norms = torch.linalg.norm(residual, dim=2)
        active = norms > 1e-12
        unit = residual / norms.clamp_min(1e-12).unsqueeze(-1)
        dots = unit.reshape(-1, 8) @ self.CBT
        ids = torch.argmax(dots, dim=1).view(residual.shape[0], self.n_chunks)
        return ids, norms, active

    def _fit_1d_lloyd_max(self, vals: torch.Tensor, bits: int, iters: int = 20) -> Tuple[torch.Tensor, torch.Tensor]:
        K = 1 << bits
        v = vals.float().contiguous()
        qs = torch.linspace(0.5 / K, 1.0 - 0.5 / K, K, device=v.device)
        c = torch.quantile(v, qs).contiguous()
        for _ in range(iters):
            b = (0.5 * (c[:-1] + c[1:])).contiguous()
            idx = torch.bucketize(v, b)
            # Vectorized mean update (no Python loop over K!)
            counts = torch.bincount(idx, minlength=K).float()
            sums = torch.zeros(K, device=v.device, dtype=torch.float32)
            sums.scatter_add_(0, idx, v)
            c = torch.where(counts > 0, sums / counts.clamp_min(1.0), c)
        b = (0.5 * (c[:-1] + c[1:])).contiguous()
        return c, b

    def _quant_norms(self, norms: torch.Tensor, active: torch.Tensor, stage_idx: int):
        sched = self.schedules[stage_idx]
        codes = torch.zeros_like(norms, dtype=torch.int32)
        norms_hat = torch.zeros_like(norms)
        lo, hi = self.norm_ranges[stage_idx]
        mean_log = self.norm_means[stage_idx]
        span = max(hi - lo, 1e-3)

        for bits_val in torch.unique(sched).tolist():
            bits = int(bits_val)
            mask = sched == bits
            loc_active = active[:, mask]
            loc_norms = norms[:, mask]
            if bits <= 0:
                hat = torch.zeros_like(loc_norms)
                hat[loc_active] = math.exp(mean_log)
                norms_hat[:, mask] = hat
                continue
            if self.norm_mode == "lloyd_max":
                c, b = self.norm_codebooks[stage_idx][bits]
                idx = torch.bucketize(loc_norms.contiguous(), b.contiguous())
                hat = c[idx]
                hat = torch.where(loc_active, hat, torch.zeros_like(hat))
                codes[:, mask] = idx.to(torch.int32)
                norms_hat[:, mask] = hat
            else:
                levels = (1 << bits) - 1
                ln = torch.log(loc_norms.clamp_min(1e-12))
                scaled = ((ln - lo) / span).clamp(0.0, 1.0 - 1e-6)
                q = torch.floor(scaled * levels).to(torch.int32) + 1
                q = torch.where(loc_active, q, torch.zeros_like(q))
                centers = (q.float() - 0.5) / levels
                hat = torch.exp(lo + centers * span)
                hat = torch.where(q > 0, hat, torch.zeros_like(hat))
                codes[:, mask] = q
                norms_hat[:, mask] = hat
        return codes, norms_hat

    def fit(self, X: torch.Tensor) -> "HigmanE8GPU":
        Xf = X.float().to(self.device)
        if Xf.shape[0] > 4096:
            g = torch.Generator(device=self.device).manual_seed(42)
            idx = torch.randperm(Xf.shape[0], generator=g, device=self.device)[:4096]
            Xf = Xf[idx]

        if self.handle_outliers:
            if self.v12_fixed:
                # FIX: detect outlier channels in RAW unrotated space!
                Xp = F.pad(Xf, (0, self.padded_dim - self.dim)) if self.padded_dim != self.dim else Xf
            else:
                Xp = self._pad_and_rot(Xf)
            chunks = Xp.view(-1, self.n_chunks, 8)
            cnorms = torch.linalg.norm(chunks, dim=2)
            max_norms = cnorms.max(dim=0).values
            med = max_norms.median()
            mad = (max_norms - med).abs().median().clamp_min(1e-12)
            z = (max_norms - med).abs() / (1.4826 * mad)
            is_out = z > self.outlier_threshold
            scales = torch.ones_like(max_norms)
            if is_out.any():
                ref = (med + self.outlier_threshold * 1.4826 * mad).clamp_min(1e-12)
                scales[is_out] = (max_norms[is_out] / ref).clamp_min(1.0)
            self.chunk_scales = scales
            self.chunk_scales_inv = 1.0 / scales.clamp_min(1e-12)
            Xf = self._apply_scales(Xf, inverse=False)

        chunks_orig = self._pad_and_rot(Xf).view(-1, self.n_chunks, 8)
        residual = chunks_orig.clone()

        for _ in range(self.fit_passes):
            residual = chunks_orig.clone()
            for s in range(self.num_stages):
                ids, norms, active = self._find_vertices(residual)
                if active.any():
                    anorms = norms[active]
                    ln = torch.log(anorms.clamp_min(1e-12))
                    lo = float(torch.quantile(ln, 0.002).item())
                    hi = float(torch.quantile(ln, 0.998).item())
                    hi = max(hi, lo + 1e-3)
                    span = hi - lo
                    avg_b = max(self.norm_bits, 0.0)
                    margin = span / (2.0 * max(1.0, (2.0 ** avg_b) - 1.0)) if avg_b > 0 else (0.1 * span + 0.05)
                    self.norm_ranges[s] = (lo - margin, hi + margin)
                    self.norm_means[s] = float(ln.mean().item())
                    if self.norm_mode == "lloyd_max":
                        self.norm_codebooks[s] = {}
                        for bv in torch.unique(self.schedules[s]).tolist():
                            b = int(bv)
                            if b > 0:
                                sub = norms[:, self.schedules[s] == b].reshape(-1)
                                if sub.numel() > 20000:
                                    sub = sub[:: max(1, sub.numel() // 20000)]
                                self.norm_codebooks[s][b] = self._fit_1d_lloyd_max(sub, b)
                _, norms_hat = self._quant_norms(norms, active, s)
                stage_vec = self.CB[ids] * norms_hat.unsqueeze(-1)
                residual = residual - stage_vec

        if self.qjl_rank > 0 and self.qjl_proj is not None and not self.v12_fixed:
            rf = residual.reshape(Xf.shape[0], self.padded_dim)
            signs = (rf @ self.qjl_proj.T) >= 0.0
            signed = torch.where(signs, 1.0, -1.0)
            basis = (signed @ self.qjl_proj) / math.sqrt(self.qjl_rank)
            denom = float((basis * basis).sum().item()) + 1e-12
            self.qjl_gain = float((rf * basis).sum().item() / denom)
        return self

    def encode(self, X: torch.Tensor):
        Xf = self._apply_scales(X.float(), inverse=False) if self.handle_outliers else X.float()
        chunks = self._pad_and_rot(Xf).view(-1, self.n_chunks, 8)
        residual = chunks
        all_ids = []
        all_nc = []
        for s in range(self.num_stages):
            ids, norms, active = self._find_vertices(residual)
            nc, norms_hat = self._quant_norms(norms, active, s)
            stage_vec = self.CB[ids] * norms_hat.unsqueeze(-1)
            residual = residual - stage_vec
            all_ids.append(ids.to(torch.uint8))
            all_nc.append(nc.to(torch.uint8 if self.norm_bits <= 7.0 else torch.int16))
        qjl_signs = None
        qjl_rnorm = None
        if self.qjl_rank > 0 and self.qjl_proj is not None:
            rf = residual.reshape(Xf.shape[0], self.padded_dim)
            qjl_signs = (rf @ self.qjl_proj.T) >= 0.0
            if self.v12_fixed:
                qjl_rnorm = torch.linalg.norm(rf, dim=-1, keepdim=True).to(torch.float16)
        return all_ids, all_nc, qjl_signs, qjl_rnorm

    def decode(self, enc) -> torch.Tensor:
        all_ids, all_nc, qjl_signs, qjl_rnorm = enc
        n = all_ids[0].shape[0]
        recon = torch.zeros(n, self.n_chunks, 8, dtype=torch.float32, device=self.device)
        for s in range(self.num_stages):
            ids = all_ids[s].long()
            nc = all_nc[s]
            sched = self.schedules[s]
            lo, hi = self.norm_ranges[s]
            mean_log = self.norm_means[s]
            span = max(hi - lo, 1e-3)
            norms_hat = torch.zeros(n, self.n_chunks, dtype=torch.float32, device=self.device)
            for bv in torch.unique(sched).tolist():
                b = int(bv)
                mask = sched == b
                if b <= 0:
                    norms_hat[:, mask] = math.exp(mean_log)
                elif self.norm_mode == "lloyd_max":
                    c, _ = self.norm_codebooks[s][b]
                    norms_hat[:, mask] = c[nc[:, mask].long()]
                else:
                    levels = (1 << b) - 1
                    q = nc[:, mask].float()
                    centers = (q - 0.5) / levels
                    hat = torch.exp(lo + centers * span)
                    norms_hat[:, mask] = torch.where(q > 0, hat, torch.zeros_like(hat))
            recon = recon + self.CB[ids] * norms_hat.unsqueeze(-1)
        rot = recon.reshape(n, self.padded_dim)
        if self.qjl_rank > 0 and self.qjl_proj is not None and qjl_signs is not None:
            signed = torch.where(qjl_signs, 1.0, -1.0)
            if self.v12_fixed and qjl_rnorm is not None:
                rot = rot + (signed @ self.qjl_proj) * (self.qjl_gain * qjl_rnorm.float())
            else:
                rot = rot + self.qjl_gain * ((signed @ self.qjl_proj) / math.sqrt(self.qjl_rank))
        out = self._inv_rot_and_unpad(rot)
        if self.handle_outliers:
            out = self._apply_scales(out, inverse=True)
        return out

    def quant_dequant(self, X: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(X))


def search_v11_e8(
    dim: int,
    X_tr: torch.Tensor,
    X_cal: torch.Tensor,
    target_bpd: float,
    role: str = "key",
    min_norm_bits: float = 3.0,
    max_stages: int = 4,
    norm_mode: str = "log_uniform",
    handle_outliers: bool = True,
    v12_fixed: bool = False,
    label_prefix: str = "E8-V11",
    seed: int = 42,
) -> Optional[HigmanE8GPU]:
    """Search best E8 configuration at target_bpd matching V11 (or fixed V12) search logic."""
    n_chunks = (dim + 7) // 8
    total_budget = target_bpd * dim
    id_bit_per_stage = n_chunks * math.log2(240.0)
    if role == "key":
        stage_range = range(1 if min_norm_bits < 3.0 else 2, max_stages + 1)
        qjl_fracs = (0.0, 0.25, 0.5, 1.0) if v12_fixed else (0.0, 0.0625, 0.125, 0.1875, 0.25)
    else:
        stage_range = range(1 if min_norm_bits < 3.0 else 2, min(max_stages, 3) + 1)
        qjl_fracs = (0.0, 0.03125, 0.0625)

    best_score = -1e9
    best_eng = None
    for stages in stage_range:
        req = stages * (id_bit_per_stage + min_norm_bits * n_chunks)
        if total_budget < req:
            continue
        for frac in qjl_fracs:
            qjl_rank = int(round(frac * dim))
            qjl_overhead = 16.0 if (v12_fixed and qjl_rank > 0) else 0.0
            if qjl_rank + qjl_overhead > total_budget - req:
                if v12_fixed:
                    continue
                qjl_rank = min(qjl_rank, int(total_budget - req))
            rem = total_budget - qjl_rank - qjl_overhead - stages * id_bit_per_stage
            norm_bits = rem / (n_chunks * stages)
            max_nb = 8.0 if norm_mode == "lloyd_max" else 12.0
            if norm_bits < min_norm_bits or norm_bits > max_nb:
                continue
            if norm_mode == "lloyd_max" and norm_bits < 1.0:
                continue
            eng = HigmanE8GPU(
                name=f"{label_prefix}@{target_bpd:.2f}b(s={stages},nb={norm_bits:.2f},q={qjl_rank})",
                dim=dim,
                num_stages=stages,
                norm_bits=norm_bits,
                use_rotation=True,
                qjl_rank=qjl_rank,
                handle_outliers=(handle_outliers and role == "key"),
                norm_mode=norm_mode,
                v12_fixed=v12_fixed,
                seed=seed,
            )
            eng.fit(X_tr)
            R = eng.quant_dequant(X_cal)
            score = snr_db(X_cal, R)
            if score > best_score:
                best_score = score
                best_eng = eng
    return best_eng


# =============================================================================
# 5. Benchmark Suite
# =============================================================================

def load_wikitext_tokens(tokenizer, total_tokens: int = 4096) -> torch.Tensor:
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
        print(f"  Loaded REAL WikiText-2 test split ({len(text):,} chars)")
    except Exception as e:
        print(f"  [warn] datasets load failed ({e}), using built-in technical corpus")
        text = (
            "Large language models rely on scaled dot-product attention with a key-value cache "
            "to avoid recomputing representations of previous tokens during autoregressive decoding. "
            "As context lengths grow from thousands to hundreds of thousands of tokens, the KV cache "
            "dominates GPU memory footprint and memory bandwidth. Vector quantization methods such as "
            "TurboQuant apply a random orthogonal rotation followed by optimal scalar Lloyd-Max "
            "quantization and a 1-bit Quantized Johnson-Lindenstrauss residual projection to preserve "
            "inner products without calibration or retraining. Lattice quantizers such as E8 pack "
            "spheres densely in eight dimensions and can be applied recursively to residual vectors. "
        ) * 200
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=total_tokens)["input_ids"]
    return ids.to(DEVICE)


def extract_real_qkv(model, token_ids: torch.Tensor, target_layers: List[int], keep_q: bool = True) -> Dict[int, Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]]:
    """Capture exact post-RoPE Q, K, V tensors by wrapping F.scaled_dot_product_attention."""
    captured: Dict[int, Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]] = {}
    layer_counter = {"idx": 0}
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, *args, **kwargs):
        idx = layer_counter["idx"]
        layer_counter["idx"] += 1
        if idx in target_layers:
            captured[idx] = (
                q.detach().float().cpu() if keep_q else None,
                k.detach().float().cpu(),
                v.detach().float().cpu(),
            )
        return orig_sdpa(q, k, v, *args, **kwargs)

    F.scaled_dot_product_attention = spy_sdpa
    try:
        with torch.no_grad():
            model(input_ids=token_ids, use_cache=False)
    finally:
        F.scaled_dot_product_attention = orig_sdpa
    return captured


def eval_perplexity_with_kv_quant(
    model,
    token_ids: torch.Tensor,
    k_quant_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor]],
    v_quant_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor]],
    chunk_size: int = 512,
) -> float:
    """Evaluate real WikiText-2 perplexity with live KV quantization inside SDPA."""
    orig_sdpa = F.scaled_dot_product_attention
    layer_counter = {"idx": 0}

    def quant_sdpa(q, k, v, *args, **kwargs):
        idx = layer_counter["idx"]
        layer_counter["idx"] += 1
        if k_quant_fn is not None:
            B, H, T, D = k.shape
            k_q = k_quant_fn(idx, k.reshape(-1, D)).reshape(B, H, T, D).to(k.dtype)
        else:
            k_q = k
        if v_quant_fn is not None:
            B, H, T, D = v.shape
            v_q = v_quant_fn(idx, v.reshape(-1, D)).reshape(B, H, T, D).to(v.dtype)
        else:
            v_q = v
        return orig_sdpa(q, k_q, v_q, *args, **kwargs)

    total_nll = 0.0
    total_tok = 0
    seq_len = token_ids.shape[1]
    F.scaled_dot_product_attention = quant_sdpa
    try:
        with torch.no_grad():
            for start in range(0, seq_len - 1, chunk_size):
                end = min(start + chunk_size, seq_len)
                if end - start < 2:
                    continue
                layer_counter["idx"] = 0
                inp = token_ids[:, start:end]
                logits = model(input_ids=inp, use_cache=False).logits
                shift_logits = logits[:, :-1, :].float()
                shift_labels = inp[:, 1:]
                nll = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    reduction="sum",
                )
                total_nll += float(nll.item())
                total_tok += int(shift_labels.numel())
    finally:
        F.scaled_dot_product_attention = orig_sdpa
    return float(math.exp(total_nll / max(1, total_tok)))


def eval_attention_metrics(
    q_bh: torch.Tensor,
    k_bh: torch.Tensor,
    v_bh: torch.Tensor,
    k_hat_bh: torch.Tensor,
    v_hat_bh: torch.Tensor,
) -> Dict[str, float]:
    """Compute causal attention logit MSE, bias, softmax KL divergence, and attn output MSE."""
    # shapes: (B, H, T, D)
    B, H_q, T, D = q_bh.shape
    H_kv = k_bh.shape[1]
    if H_kv != H_q:
        rep = H_q // H_kv
        k_bh = k_bh.repeat_interleave(rep, dim=1)
        v_bh = v_bh.repeat_interleave(rep, dim=1)
        k_hat_bh = k_hat_bh.repeat_interleave(rep, dim=1)
        v_hat_bh = v_hat_bh.repeat_interleave(rep, dim=1)

    scale = 1.0 / math.sqrt(D)
    logits_ref = torch.matmul(q_bh, k_bh.transpose(-2, -1)) * scale
    logits_hat = torch.matmul(q_bh, k_hat_bh.transpose(-2, -1)) * scale

    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q_bh.device), diagonal=1)
    valid = ~mask
    diff = (logits_hat - logits_ref)[:, :, valid]
    logit_mse = float(diff.pow(2).mean().item())
    logit_bias = float(diff.mean().item())

    p_ref = F.softmax(logits_ref.masked_fill(mask, float("-inf")), dim=-1)
    log_p_hat = F.log_softmax(logits_hat.masked_fill(mask, float("-inf")), dim=-1)
    # KL(p_ref || p_hat)
    kl_terms = torch.where(p_ref > 1e-12, p_ref * (torch.log(p_ref.clamp_min(1e-12)) - log_p_hat), torch.zeros_like(p_ref))
    kl_div = float(kl_terms.sum(dim=-1).mean().item())

    out_ref = torch.matmul(p_ref, v_bh)
    p_hat = torch.exp(log_p_hat)
    out_hat = torch.matmul(p_hat, v_hat_bh)
    out_mse = float((out_hat - out_ref).pow(2).mean().item())
    out_snr = snr_db(out_ref, out_hat)

    return {
        "logit_mse": logit_mse,
        "logit_bias": logit_bias,
        "kl_div": kl_div,
        "out_mse": out_mse,
        "out_snr_db": out_snr,
    }


def main():
    print("=" * 90)
    print("  GPU BENCHMARK: GOOGLE TURBOQUANT vs HIGMAN-SIMS / E8 V11")
    print("=" * 90)
    print(f"Device       : {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM         : {props.total_memory / 1e9:.2f} GB")
    print(f"PyTorch      : {torch.__version__}")

    results: Dict = {"device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "synthetic": [], "real_kv": [], "perplexity": []}

    # -------------------------------------------------------------------------
    # PART 1: Synthetic Unit-Gaussian Sanity Check (d=128)
    # Theoretical 1D Gaussian Lloyd-Max SNR: 2b=9.30 dB, 3b=14.62 dB, 4b=20.22 dB, 5b=26.02 dB
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("  PART 1: SYNTHETIC GAUSSIAN CHECK (d=128, N_train=4096, N_test=8192)")
    print("  Theory (1D Gaussian Lloyd-Max): 3b=14.62 dB | 4b=20.22 dB | 5b=26.02 dB")
    print("=" * 90)

    dim_syn = 128
    g = torch.Generator(device=DEVICE).manual_seed(123)
    X_syn_tr = torch.randn(4096, dim_syn, generator=g, device=DEVICE)
    X_syn_cal = torch.randn(1024, dim_syn, generator=g, device=DEVICE)
    X_syn_te = torch.randn(8192, dim_syn, generator=g, device=DEVICE)

    syn_methods = [
        ScalarQuantizerGPU(dim_syn, 3),
        ScalarQuantizerGPU(dim_syn, 4),
        TurboQuantMSEGPU(dim_syn, 3, seed=42),
        TurboQuantProdGPU(dim_syn, 3, seed=42),
        TurboQuantMSEGPU(dim_syn, 4, seed=42),
        TurboQuantProdGPU(dim_syn, 4, seed=42),
        TurboQuantMSEGPU(dim_syn, 5, seed=42),
    ]
    for tb in [3.0, 3.5, 4.0, 5.0, 6.0]:
        eng = search_v11_e8(dim_syn, X_syn_tr, X_syn_cal, tb, role="key", min_norm_bits=3.0, norm_mode="log_uniform", handle_outliers=False, label_prefix="E8-V11-strict")
        if eng is not None:
            syn_methods.append(eng)
        else:
            print(f"  [V11-strict @ {tb:.1f} bpd] INFEASIBLE (min_norm_bits=3.0 blocks it!)")
    for tb in [3.25, 4.25, 5.125]:
        print(f"  Searching E8 variants @ {tb:.3f} bpd...", flush=True)
        eng = search_v11_e8(dim_syn, X_syn_tr, X_syn_cal, tb, role="key", min_norm_bits=1.0, norm_mode="log_uniform", handle_outliers=False, label_prefix="E8-unlocked")
        if eng is not None:
            syn_methods.append(eng)
        eng_v12 = search_v11_e8(dim_syn, X_syn_tr, X_syn_cal, tb, role="key", min_norm_bits=1.0, norm_mode="lloyd_max", handle_outliers=False, v12_fixed=True, label_prefix="E8-V12-Fixed")
        if eng_v12 is not None:
            syn_methods.append(eng_v12)

    print(f"\n  {'Method':<42} | {'eff bpd':>7} | {'raw bpd':>7} | {'SNR dB':>7} | {'Cosine':>8} | {'enc us':>7} | {'dec us':>7}")
    print("  " + "-" * 100)
    for m in syn_methods:
        m.fit(X_syn_tr)
        enc = m.encode(X_syn_te)
        R = m.decode(enc)
        s = snr_db(X_syn_te, R)
        c = cosine_sim(X_syn_te, R)
        enc_ms = time_gpu(lambda: m.encode(X_syn_te), warmup=3, iters=12)
        dec_ms = time_gpu(lambda: m.decode(enc), warmup=3, iters=12)
        enc_us = enc_ms * 1000.0 / X_syn_te.shape[0]
        dec_us = dec_ms * 1000.0 / X_syn_te.shape[0]
        print(f"  {m.name:<42} | {m.bpd_effective():>7.3f} | {m.bpd_raw():>7.3f} | {s:>7.2f} | {c:>8.5f} | {enc_us:>7.2f} | {dec_us:>7.2f}")
        results["synthetic"].append({
            "name": m.name, "bpd_eff": round(m.bpd_effective(), 4), "bpd_raw": round(m.bpd_raw(), 4),
            "snr_db": round(s, 3), "cosine": round(c, 6), "enc_us": round(enc_us, 3), "dec_us": round(dec_us, 3),
        })

    # -------------------------------------------------------------------------
    # PART 2: Real LLM KV Cache Benchmark (Qwen/Qwen2.5-1.5B-Instruct)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("  PART 2: REAL LLM KV CACHE (Qwen/Qwen2.5-1.5B-Instruct, WikiText-2 held-out)")
    print("=" * 90)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"Loading {model_name} in FP16 on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(DEVICE)
    model.eval()
    n_layers = model.config.num_hidden_layers
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    print(f"Loaded! Layers={n_layers}, Q_heads={model.config.num_attention_heads}, KV_heads={model.config.num_key_value_heads}, head_dim={head_dim}")

    tokens = load_wikitext_tokens(tokenizer, total_tokens=4096)
    tr_tokens = tokens[:, :1024]
    te_tokens = tokens[:, 1024:2048]
    ppl_tokens = tokens[:, 2048:4096]

    probe_layers = [0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]
    print(f"Extracting real post-RoPE Q, K, V from layers {probe_layers} (1024 train + 1024 held-out test tokens)...")
    qkv_tr = extract_real_qkv(model, tr_tokens, probe_layers)
    qkv_te = extract_real_qkv(model, te_tokens, probe_layers)

    print("\n  Per-Layer Real Key/Value Outlier Diagnostics (Qwen2.5-1.5B):")
    print(f"  {'Layer':>5} | {'max|K|':>8} | {'p99|K|':>8} | {'med|K|':>8} | {'max/med':>8} | {'max|V|':>8} | {'p99|V|':>8}")
    for li in probe_layers:
        _, K_l, V_l = qkv_te[li]
        ka = K_l.abs().reshape(-1)
        va = V_l.abs().reshape(-1)
        kmax, kp99, kmed = float(ka.max()), float(torch.quantile(ka[::4], 0.99)), float(ka[::4].median())
        vmax, vp99 = float(va.max()), float(torch.quantile(va[::4], 0.99))
        print(f"  {li:>5} | {kmax:>8.2f} | {kp99:>8.2f} | {kmed:>8.2f} | {kmax / max(kmed, 1e-6):>8.1f} | {vmax:>8.2f} | {vp99:>8.2f}")

    # Concatenate across probe layers for global fit/eval (realistic multi-layer calibration check)
    # Wait: per-layer fit is fairer and matches real KV cache quantization; let's evaluate per-layer & average!
    layer0 = probe_layers[2]  # middle layer for searching E8 hyperparams cleanly
    _, K_tr0, V_tr0 = qkv_tr[layer0]
    K_flat0 = K_tr0.reshape(-1, head_dim).to(DEVICE)
    V_flat0 = V_tr0.reshape(-1, head_dim).to(DEVICE)
    n_half = K_flat0.shape[0] // 2
    K_fit0, K_cal0 = K_flat0[:n_half], K_flat0[n_half:]
    V_fit0, V_cal0 = V_flat0[:n_half], V_flat0[n_half:]

    # Determine best E8 architectures on middle layer
    e8_configs = []
    for tb in [3.0, 3.5, 4.0, 5.0]:
        ek = search_v11_e8(head_dim, K_fit0, K_cal0, tb, role="key", min_norm_bits=3.0, norm_mode="log_uniform", handle_outliers=True, v12_fixed=False, label_prefix="E8-V11-strict")
        if ek is not None:
            e8_configs.append(("strict", tb, ek.num_stages, ek.norm_bits, ek.qjl_rank, ek.handle_outliers, "log_uniform", False, ek.name))
    for tb in [3.25, 4.25]:
        eu = search_v11_e8(head_dim, K_fit0, K_cal0, tb, role="key", min_norm_bits=1.0, norm_mode="log_uniform", handle_outliers=True, v12_fixed=False, label_prefix="E8-unlocked")
        if eu is not None:
            e8_configs.append(("unlocked", tb, eu.num_stages, eu.norm_bits, eu.qjl_rank, eu.handle_outliers, "log_uniform", False, eu.name))
        el = search_v11_e8(head_dim, K_fit0, K_cal0, tb, role="key", min_norm_bits=1.0, norm_mode="lloyd_max", handle_outliers=True, v12_fixed=True, label_prefix="E8-V12-Fixed")
        if el is not None:
            e8_configs.append(("v12_fixed", tb, el.num_stages, el.norm_bits, el.qjl_rank, el.handle_outliers, "lloyd_max", True, el.name))

    def build_methods(dim: int) -> List[Tuple[str, Callable[[], object], Callable[[], object]]]:
        """Return list of (display_name, key_factory, val_factory)."""
        ms = [
            ("Scalar-3b", lambda: ScalarQuantizerGPU(dim, 3), lambda: ScalarQuantizerGPU(dim, 3)),
            ("Scalar-4b", lambda: ScalarQuantizerGPU(dim, 4), lambda: ScalarQuantizerGPU(dim, 4)),
            ("TurboQuant-MSE-3b", lambda: TurboQuantMSEGPU(dim, 3, 42), lambda: TurboQuantMSEGPU(dim, 3, 43)),
            ("TurboQuant-MSE-3b+PreRotScale (K)", lambda: PreRotOutlierWrapper(TurboQuantMSEGPU(dim, 3, 42), dim, 4.0, False), lambda: TurboQuantMSEGPU(dim, 3, 43)),
            ("TurboQuant-MSE-3b+Suppress (K)", lambda: PreRotOutlierWrapper(TurboQuantMSEGPU(dim, 3, 42), dim, 4.0, True), lambda: TurboQuantMSEGPU(dim, 3, 43)),
            ("TurboQuant-Prod-3b (K) + MSE-3b (V)", lambda: TurboQuantProdGPU(dim, 3, 42), lambda: TurboQuantMSEGPU(dim, 3, 43)),
            ("TurboQuant-Prod-3b+PreRotScale (K)", lambda: PreRotOutlierWrapper(TurboQuantProdGPU(dim, 3, 42), dim, 4.0, False), lambda: TurboQuantMSEGPU(dim, 3, 43)),
            ("TurboQuant-MSE-4b", lambda: TurboQuantMSEGPU(dim, 4, 42), lambda: TurboQuantMSEGPU(dim, 4, 43)),
            ("TurboQuant-MSE-4b+PreRotScale (K)", lambda: PreRotOutlierWrapper(TurboQuantMSEGPU(dim, 4, 42), dim, 4.0, False), lambda: TurboQuantMSEGPU(dim, 4, 43)),
            ("TurboQuant-MSE-4b+Suppress (K)", lambda: PreRotOutlierWrapper(TurboQuantMSEGPU(dim, 4, 42), dim, 4.0, True), lambda: TurboQuantMSEGPU(dim, 4, 43)),
            ("TurboQuant-Prod-4b (K) + MSE-4b (V)", lambda: TurboQuantProdGPU(dim, 4, 42), lambda: TurboQuantMSEGPU(dim, 4, 43)),
        ]
        for _, _, ns, nb, qr, ho, nm, v12f, ename in e8_configs:
            ms.append((
                ename,
                lambda ns=ns, nb=nb, qr=qr, ho=ho, nm=nm, v12f=v12f, ename=ename: HigmanE8GPU(ename, dim, ns, nb, True, 8, qr, ho, 4.0, nm, v12f, 3, 42),
                lambda ns=ns, nb=nb, qr=qr, nm=nm, v12f=v12f, ename=ename: HigmanE8GPU(ename, dim, ns, nb, True, 8, qr, False, 4.0, nm, v12f, 3, 43),
            ))
            if v12f:
                ms.append((
                    ename.replace("E8-V12-Fixed", "E8-V12+Suppress"),
                    lambda ns=ns, nb=nb, qr=qr, nm=nm, ename=ename: PreRotOutlierWrapper(
                        HigmanE8GPU(ename, dim, ns, nb, True, 8, qr, False, 4.0, nm, True, 3, 42), dim, 4.0, True
                    ),
                    lambda ns=ns, nb=nb, qr=qr, nm=nm, ename=ename: HigmanE8GPU(ename, dim, ns, nb, True, 8, qr, False, 4.0, nm, True, 3, 43),
                ))
        return ms

    methods_spec = build_methods(head_dim)

    print(f"\n  {'Method':<44} | {'K bpd':>6} | {'K SNR':>6} | {'V SNR':>6} | {'LogitMSE':>8} | {'Bias':>8} | {'Attn KL':>8} | {'OutSNR':>6} | {'CR/FP16':>7}")
    print("  " + "-" * 124)

    for mname, k_fac, v_fac in methods_spec:
        agg = {k: [] for k in ["k_bpd", "k_raw", "k_snr", "k_cos", "v_snr", "v_cos", "logit_mse", "logit_bias", "kl_div", "out_snr_db"]}
        for li in probe_layers:
            _, K_tr, V_tr = qkv_tr[li]
            Q_te, K_te, V_te = qkv_te[li]
            B, H, T, D = K_te.shape
            k_eng = k_fac().fit(K_tr.reshape(-1, D).to(DEVICE))
            v_eng = v_fac().fit(V_tr.reshape(-1, D).to(DEVICE))

            K_te_flat = K_te.reshape(-1, D).to(DEVICE)
            V_te_flat = V_te.reshape(-1, D).to(DEVICE)
            K_hat_flat = k_eng.quant_dequant(K_te_flat)
            V_hat_flat = v_eng.quant_dequant(V_te_flat)

            agg["k_bpd"].append(k_eng.bpd_effective())
            agg["k_raw"].append(k_eng.bpd_raw())
            agg["k_snr"].append(snr_db(K_te_flat, K_hat_flat))
            agg["k_cos"].append(cosine_sim(K_te_flat, K_hat_flat))
            agg["v_snr"].append(snr_db(V_te_flat, V_hat_flat))
            agg["v_cos"].append(cosine_sim(V_te_flat, V_hat_flat))

            am = eval_attention_metrics(
                Q_te.to(DEVICE),
                K_te.to(DEVICE),
                V_te.to(DEVICE),
                K_hat_flat.reshape(B, H, T, D),
                V_hat_flat.reshape(B, H, T, D),
            )
            agg["logit_mse"].append(am["logit_mse"])
            agg["logit_bias"].append(am["logit_bias"])
            agg["kl_div"].append(am["kl_div"])
            agg["out_snr_db"].append(am["out_snr_db"])

        row = {k: float(np.mean(v)) for k, v in agg.items()}
        cr_fp16 = 16.0 / row["k_bpd"]
        print(
            f"  {mname:<44} | {row['k_bpd']:>6.3f} | {row['k_snr']:>6.2f} | {row['v_snr']:>6.2f} | "
            f"{row['logit_mse']:>8.4f} | {row['logit_bias']:>+8.5f} | {row['kl_div']:>8.5f} | {row['out_snr_db']:>6.2f} | {cr_fp16:>6.2f}x"
        )
        results["real_kv"].append({"name": mname, **row, "cr_vs_fp16": round(cr_fp16, 3)})

    # Also measure real-KV GPU encode/decode latency (using middle layer K)
    print("\n  GPU Latency on Real Keys (N=" + str(qkv_te[layer0][1].reshape(-1, head_dim).shape[0]) + ", dim=" + str(head_dim) + "):")
    K_bench = qkv_te[layer0][1].reshape(-1, head_dim).to(DEVICE)
    K_fit_b = qkv_tr[layer0][1].reshape(-1, head_dim).to(DEVICE)
    print(f"  {'Method':<44} | {'enc us/vec':>10} | {'dec us/vec':>10} | {'raw bpd':>7}")
    print("  " + "-" * 80)
    for mname, k_fac, _ in methods_spec:
        k_eng = k_fac().fit(K_fit_b)
        enc_b = k_eng.encode(K_bench)
        enc_ms = time_gpu(lambda: k_eng.encode(K_bench), warmup=3, iters=12)
        dec_ms = time_gpu(lambda: k_eng.decode(enc_b), warmup=3, iters=12)
        eu = enc_ms * 1000.0 / K_bench.shape[0]
        du = dec_ms * 1000.0 / K_bench.shape[0]
        print(f"  {mname:<44} | {eu:>10.2f} | {du:>10.2f} | {k_eng.bpd_raw():>7.3f}")

    # -------------------------------------------------------------------------
    # PART 3: End-to-End WikiText-2 Perplexity (ALL 28 layers quantized live!)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("  PART 3: END-TO-END WIKITEXT-2 PERPLEXITY (2048 held-out tokens, ALL layers quantized)")
    print("=" * 90)

    ppl_fp16 = eval_perplexity_with_kv_quant(model, ppl_tokens, None, None, chunk_size=512)
    print(f"  {'FP16 Baseline':<44} | 16.000 bpd | PPL = {ppl_fp16:7.3f} | delta = +0.000")
    results["perplexity"].append({"name": "FP16 Baseline", "k_bpd": 16.0, "ppl": round(ppl_fp16, 4), "delta": 0.0})

    # Pre-extract per-layer train KV once for fitting stateful E8 engines cleanly
    all_layers = list(range(n_layers))
    qkv_all_tr = extract_real_qkv(model, tr_tokens, all_layers, keep_q=False)

    for mname, k_fac, v_fac in methods_spec:
        k_engines = [k_fac().fit(qkv_all_tr[li][1].reshape(-1, head_dim).to(DEVICE)) for li in all_layers]
        v_engines = [v_fac().fit(qkv_all_tr[li][2].reshape(-1, head_dim).to(DEVICE)) for li in all_layers]
        k_bpd = k_engines[0].bpd_effective()
        ppl = eval_perplexity_with_kv_quant(
            model,
            ppl_tokens,
            lambda li, x, es=k_engines: es[li].quant_dequant(x),
            lambda li, x, es=v_engines: es[li].quant_dequant(x),
            chunk_size=512,
        )
        delta = ppl - ppl_fp16
        print(f"  {mname:<44} | {k_bpd:>6.3f} bpd | PPL = {ppl:7.3f} | delta = {delta:+7.3f}")
        results["perplexity"].append({"name": mname, "k_bpd": round(k_bpd, 4), "ppl": round(ppl, 4), "delta": round(delta, 4)})

    with open("benchmark_results_t4.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved full results to benchmark_results_t4.json")

    # -------------------------------------------------------------------------
    # PART 4: Comparison Plot
    # -------------------------------------------------------------------------
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for item in results["real_kv"]:
            label = "TurboQuant" if "TurboQuant" in item["name"] else ("Scalar" if "Scalar" in item["name"] else "Higman/E8")
            color = {"TurboQuant": "#1a73e8", "Scalar": "#80868b", "Higman/E8": "#ea4335"}[label]
            axes[0].scatter(item["k_bpd"], item["k_snr"], c=color, s=75)
            axes[0].annotate(item["name"].split("@")[0].replace(" (K) + MSE-3b (V)", "").replace(" (K) + MSE-4b (V)", ""), (item["k_bpd"], item["k_snr"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        axes[0].set_title("Real Qwen2.5-1.5B Key SNR vs Total bpd")
        axes[0].set_xlabel("Effective Total Bits/Dim (incl. metadata)")
        axes[0].set_ylabel("Key SNR (dB) — higher is better")
        axes[0].grid(True, alpha=0.3)

        for item in results["perplexity"]:
            if item["k_bpd"] > 10:
                continue
            label = "TurboQuant" if "TurboQuant" in item["name"] else ("Scalar" if "Scalar" in item["name"] else "Higman/E8")
            color = {"TurboQuant": "#1a73e8", "Scalar": "#80868b", "Higman/E8": "#ea4335"}[label]
            axes[1].scatter(item["k_bpd"], item["ppl"], c=color, s=75)
            axes[1].annotate(item["name"].split("@")[0].replace(" (K) + MSE-3b (V)", "").replace(" (K) + MSE-4b (V)", ""), (item["k_bpd"], item["ppl"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        axes[1].axhline(ppl_fp16, color="#34a853", linestyle="--", label=f"FP16 ({ppl_fp16:.2f})")
        axes[1].set_yscale("log")
        axes[1].set_title("WikiText-2 Perplexity vs Total bpd (log scale)")
        axes[1].set_xlabel("Effective Total Bits/Dim (incl. metadata)")
        axes[1].set_ylabel("Perplexity — lower is better")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("gpu_benchmark_results.png", dpi=150)
        print("Saved plot to gpu_benchmark_results.png")
    except Exception as e:
        print(f"Plot skipped: {e}")

    print("\nDONE!")


if __name__ == "__main__":
    main()
