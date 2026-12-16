"""
Step 1: Custom Randomized SVD (Halko, Martinsson, Tropp 2011) in PyTorch.

Implements:
- Device-agnostic PyTorch execution (MPS / CUDA / CPU) with clean synchronization
- QR-stabilized randomized subspace iteration (HMT Algorithm 4.4 + Algorithm 5.1)
- Unstabilized power iteration variant (for numerical-stability ablation only)
- Exact truncated SVD baseline (torch.linalg.svd(..., full_matrices=False))
- Realistic LLM-scale synthetic matrix generator with exact power-law singular values
- Device-aware timing and peak memory profiling utilities
"""

from __future__ import annotations

import gc
import os
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import psutil
import torch
from scipy.fft import dct


# ---------------------------------------------------------------------------
# 1. Reproducibility & Device Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fix all RNG seeds for strict reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: Optional[str] = None) -> torch.device:
    """Select CUDA if available, else Apple Silicon MPS, else CPU."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous GPU/MPS streams before reading wall-clock timers."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_device_cache(device: torch.device) -> None:
    """Release unused cached device memory between benchmark runs."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def warmup_backend(device: torch.device) -> None:
    """
    One-time warmup of GPU/MPS shaders and CPU LAPACK libraries on a tiny
    64x64 matrix so first-call shader compilation does not distort timing
    or peak-memory measurements during benchmarks.
    """
    tiny = torch.randn(64, 64, device=device, dtype=torch.float32)
    _ = randomized_svd(tiny, rank=8, oversampling=4, n_iter=1, seed=0)
    _ = exact_truncated_svd(tiny, rank=8)
    del tiny
    sync_device(device)
    empty_device_cache(device)


# ---------------------------------------------------------------------------
# 2. Core NLA Implementations (Step 1)
# ---------------------------------------------------------------------------

def _reduced_qr(X: torch.Tensor, offload_mps_to_cpu: bool = True) -> torch.Tensor:
    """
    Compute orthonormal basis Q from reduced QR factorization X = Q R.

    Engineering note (Apple Silicon MPS):
    PyTorch's Metal kernel for tall-skinny torch.linalg.qr (e.g., 11008 x 74)
    is currently orders of magnitude slower than Apple Accelerate LAPACK on CPU,
    whereas Apple Silicon shares unified memory. Offloading only the small
    O((m + n) * l) QR factorizations to CPU LAPACK while keeping all O(m * n * l)
    GEMMs on MPS preserves exact mathematical equivalence and unlocks full
    GPU speedup. On CUDA, cuSOLVER runs natively on GPU with zero offload.
    """
    if offload_mps_to_cpu and X.device.type == "mps":
        Q_cpu, _ = torch.linalg.qr(X.cpu(), mode="reduced")
        return Q_cpu.to(device=X.device, dtype=X.dtype)
    Q, _ = torch.linalg.qr(X, mode="reduced")
    return Q


def _thin_svd(
    X: torch.Tensor, offload_mps_to_cpu: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute thin SVD X = U diag(S) Vh.

    Note: PyTorch MPS does not natively implement aten::linalg_svd and silently
    falls back to CPU with a UserWarning. Explicitly moving to CPU on MPS avoids
    repeated warning spam while performing identical LAPACK computation.
    """
    if offload_mps_to_cpu and X.device.type == "mps":
        U_cpu, S_cpu, Vh_cpu = torch.linalg.svd(X.cpu(), full_matrices=False)
        return (
            U_cpu.to(device=X.device, dtype=X.dtype),
            S_cpu.to(device=X.device, dtype=X.dtype),
            Vh_cpu.to(device=X.device, dtype=X.dtype),
        )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*aten::linalg_svd.*MPS.*")
        return torch.linalg.svd(X, full_matrices=False)


@torch.no_grad()
def randomized_svd(
    A: torch.Tensor,
    rank: int,
    oversampling: int = 10,
    n_iter: int = 2,
    seed: int = 42,
    compute_dtype: torch.dtype = torch.float32,
    mps_cpu_factorize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Randomized SVD with QR-stabilized subspace iteration
    (Halko, Martinsson, Tropp 2011, Algorithms 4.4 & 5.1).

    Given A in R^{m x n}, computes rank-r approximation A ≈ U_r diag(S_r) Vh_r.

    Args:
        A: 2D weight matrix of shape (m, n).
        rank: Target truncation rank r <= min(m, n).
        oversampling: Oversampling parameter p >= 0 (sketch size l = min(r + p, m, n)).
        n_iter: Number of power/subspace iterations q >= 0.
        seed: Fixed seed for deterministic Gaussian test matrix Omega.
        compute_dtype: Floating-point precision for factorization (default float32).
        mps_cpu_factorize: On MPS, execute thin QR / tiny SVD on CPU LAPACK while
            keeping all O(m * n * l) GEMMs on MPS GPU. Ignored on CUDA/CPU.

    Returns:
        U_r:  (m, r) left singular vectors with orthonormal columns.
        S_r:  (r,)   top-r singular values in descending order.
        Vh_r: (r, n) right singular vectors (rows orthonormal).
    """
    if A.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(A.shape)}")
    m, n = A.shape
    min_dim = min(m, n)
    if not (1 <= rank <= min_dim):
        raise ValueError(f"rank must be in [1, {min_dim}], got {rank}")
    if oversampling < 0 or n_iter < 0:
        raise ValueError("oversampling and n_iter must be non-negative")

    orig_device = A.device
    # Always compute in float32 (or float64 if passed) to avoid fp16/bf16 instability
    work_dtype = A.dtype if A.dtype in (torch.float32, torch.float64) else compute_dtype
    A_work = A.to(dtype=work_dtype)
    l = min(rank + oversampling, min_dim)

    # Generate Omega on CPU with fixed Generator so the Gaussian sketch is
    # bit-identical across CPU, MPS, and CUDA backends.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Omega = torch.randn((n, l), generator=gen, dtype=work_dtype).to(orig_device)

    # --- Stage A: Randomized Subspace Iteration (HMT Algorithm 4.4) ---
    # Initial range sketch + QR orthonormalization
    Y = A_work @ Omega                              # (m, l)
    Q = _reduced_qr(Y, offload_mps_to_cpu=mps_cpu_factorize)

    # q stabilized subspace iterations:
    # Q <- orth(A @ orth(A^T @ Q))
    # Explicit QR after EACH matmul prevents singular-value underflow and
    # loss of column orthogonality in finite precision.
    for _ in range(n_iter):
        Z = A_work.T @ Q                            # (n, l)
        Q_tilde = _reduced_qr(Z, offload_mps_to_cpu=mps_cpu_factorize)
        Y = A_work @ Q_tilde                        # (m, l)
        Q = _reduced_qr(Y, offload_mps_to_cpu=mps_cpu_factorize)

    # --- Stage B: Direct Thin SVD in Low-Dimensional Subspace (HMT Algorithm 5.1) ---
    B = Q.T @ A_work                                # (l, n)
    U_hat, S, Vh = _thin_svd(B, offload_mps_to_cpu=mps_cpu_factorize)
    U = Q @ U_hat                                   # (m, l)

    # Truncate oversampled basis to target rank r
    return U[:, :rank].contiguous(), S[:rank].contiguous(), Vh[:rank, :].contiguous()


@torch.no_grad()
def randomized_svd_unstabilized(
    A: torch.Tensor,
    rank: int,
    oversampling: int = 10,
    n_iter: int = 2,
    seed: int = 42,
    compute_dtype: torch.dtype = torch.float32,
    mps_cpu_factorize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    NAIVE (UNSTABILIZED) power iteration Y = (A A^T)^q A Omega without intermediate QR.
    Included ONLY as a pedagogical ablation to demonstrate floating-point roundoff /
    loss of orthogonality when intermediate QR stabilization is omitted.
    """
    m, n = A.shape
    min_dim = min(m, n)
    work_dtype = A.dtype if A.dtype in (torch.float32, torch.float64) else compute_dtype
    A_work = A.to(dtype=work_dtype)
    l = min(rank + oversampling, min_dim)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Omega = torch.randn((n, l), generator=gen, dtype=work_dtype).to(A.device)

    Y = A_work @ Omega
    for _ in range(n_iter):
        Y = A_work @ (A_work.T @ Y)                 # NO intermediate QR!

    Q = _reduced_qr(Y, offload_mps_to_cpu=mps_cpu_factorize)
    B = Q.T @ A_work
    U_hat, S, Vh = _thin_svd(B, offload_mps_to_cpu=mps_cpu_factorize)
    U = Q @ U_hat
    return U[:, :rank].contiguous(), S[:rank].contiguous(), Vh[:rank, :].contiguous()


@torch.no_grad()
def exact_truncated_svd(
    A: torch.Tensor,
    rank: Optional[int] = None,
    compute_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact SVD baseline via torch.linalg.svd(..., full_matrices=False).
    If rank is provided, truncates to top-r singular components.
    """
    work_dtype = A.dtype if A.dtype in (torch.float32, torch.float64) else compute_dtype
    A_work = A.to(dtype=work_dtype)
    U, S, Vh = _thin_svd(A_work, offload_mps_to_cpu=True)
    if rank is not None:
        return U[:, :rank].contiguous(), S[:rank].contiguous(), Vh[:rank, :].contiguous()
    return U, S, Vh


# ---------------------------------------------------------------------------
# 3. Realistic LLM-Scale Synthetic Matrix Generator
# ---------------------------------------------------------------------------

def make_power_law_matrix(
    m: int,
    n: int,
    alpha: float = 1.0,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Construct a dense (m, n) matrix with EXACT power-law singular values
    sigma_i = i^{-alpha} (i = 1, ..., min(m, n)) in O(m * n * log(max(m, n))) time.

    Uses randomized orthonormal Discrete Cosine Transforms (DCT-II with random
    sign flips and permutations) for U and V:
        W = P_L D_L DCT_L ( Sigma ) DCT_R^T D_R P_R^T
    Because every factor is strictly orthogonal, W has exact singular values
    sigma_i (up to machine precision) while being completely dense and incoherent,
    avoiding O(m * n^2) QR generation time for 4096 x 11008 matrices.
    """
    rng = np.random.default_rng(seed)
    k = min(m, n)
    sigma = np.arange(1, k + 1, dtype=np.float64) ** (-alpha)

    # Start with diagonal matrix embedded in (m, n)
    W = np.zeros((m, n), dtype=np.float64)
    idx = np.arange(k)
    W[idx, idx] = sigma

    # Two rounds of signed-permutation + orthonormal DCT on both rows and columns
    # produce thoroughly mixed, dense orthogonal left/right singular bases.
    for _ in range(2):
        # Left orthogonal transform (acts on rows, dim 0)
        W *= rng.choice([-1.0, 1.0], size=(m, 1))
        W = dct(W, type=2, axis=0, norm="ortho")
        W = W[rng.permutation(m), :]

        # Right orthogonal transform (acts on cols, dim 1)
        W *= rng.choice([-1.0, 1.0], size=(1, n))
        W = dct(W, type=2, axis=1, norm="ortho")
        W = W[:, rng.permutation(n)]

    W_t = torch.from_numpy(W.astype(np.float32)).to(device=device, dtype=dtype)
    return W_t, sigma.astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Accuracy, Timing, and Peak Memory Profiling Utilities
# ---------------------------------------------------------------------------

@dataclass
class ProfileResult:
    median_time_s: float
    std_time_s: float
    peak_mem_mb: float
    mem_metric_name: str
    analytical_workspace_mb: float


def analytical_svd_workspace_mb(
    m: int, n: int, rank: int, oversampling: int, method: str, itemsize: int = 4
) -> float:
    """
    Analytical lower-bound working memory (MB) for outputs + primary buffers
    (excluding the input matrix A itself).
    - Exact thin SVD: U (m x k) + S (k) + Vh (k x n) + LAPACK gesdd working copy (m x n)
    - Randomized SVD: Omega (n x l) + Y (m x l) + Q (m x l) + Z (n x l) + B (l x n)
                      + U_hat (l x l) + U (m x l)
    """
    k = min(m, n)
    if method == "exact":
        elems = m * k + k + k * n + m * n
    else:
        l = min(rank + oversampling, k)
        # Concurrent peak during Stage A/B: A is external; buffers are Q, Z/Q_tilde, B, U_hat, Vh
        elems = (m * l) + (n * l) + (l * n) + (l * l) + (m * l)
    return (elems * itemsize) / (1024.0 ** 2)


def profile_svd_call(
    fn: Callable[[], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    m: int,
    n: int,
    rank: int,
    oversampling: int,
    method: str,
    n_warmup: int = 1,
    n_repeats: int = 3,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ProfileResult]:
    """
    Profile wall-clock time (with warmup & device sync) and peak memory usage.

    Timing and memory profiling are decoupled so background memory sampling
    never perturbs wall-clock timing:
    - Peak memory is captured cleanly:
        * CUDA: hardware-exact peak delta via torch.cuda.max_memory_allocated().
        * MPS / CPU: 1 ms background sampler over a clean pre-warmup execution
          tracking max(process RSS delta, MPS allocated delta), capturing both
          GPU buffers and CPU LAPACK workspaces without macOS free-list bias.
    - Wall-clock time is measured over n_repeats synchronized runs AFTER warmup.
    """
    proc = psutil.Process(os.getpid())
    empty_device_cache(device)
    sync_device(device)

    # --- Phase 1: Dedicated peak memory measurement (also serves as first warmup) ---
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base_bytes = torch.cuda.memory_allocated(device)
        out = fn()
        sync_device(device)
        peak_bytes = max(0, torch.cuda.max_memory_allocated(device) - base_bytes)
        peak_mem_mb = peak_bytes / (1024.0 ** 2)
        metric_name = "CUDA peak delta (MB)"
        del out
    else:
        base_rss = proc.memory_info().rss
        base_mps = torch.mps.current_allocated_memory() if device.type == "mps" else 0
        peak_rss_delta = [0]
        peak_mps_delta = [0]
        stop_evt = threading.Event()

        def _sampler() -> None:
            while not stop_evt.is_set():
                rss_d = proc.memory_info().rss - base_rss
                if rss_d > peak_rss_delta[0]:
                    peak_rss_delta[0] = rss_d
                if device.type == "mps":
                    mps_d = torch.mps.current_allocated_memory() - base_mps
                    if mps_d > peak_mps_delta[0]:
                        peak_mps_delta[0] = mps_d
                time.sleep(0.001)

        thr = threading.Thread(target=_sampler, daemon=True)
        thr.start()
        out = fn()
        sync_device(device)
        rss_d = proc.memory_info().rss - base_rss
        peak_rss_delta[0] = max(peak_rss_delta[0], rss_d)
        if device.type == "mps":
            mps_d = torch.mps.current_allocated_memory() - base_mps
            peak_mps_delta[0] = max(peak_mps_delta[0], mps_d)
        stop_evt.set()
        thr.join()

        peak_bytes = max(peak_rss_delta[0], peak_mps_delta[0])
        peak_mem_mb = peak_bytes / (1024.0 ** 2)
        metric_name = (
            "Peak RSS/MPS delta (MB)" if device.type == "mps" else "Peak RSS delta (MB)"
        )
        del out

    # Additional warmup iterations if requested (n_warmup >= 2)
    for _ in range(max(0, n_warmup - 1)):
        out = fn()
        sync_device(device)
        del out
    empty_device_cache(device)

    # --- Phase 2: Clean wall-clock timing (no sampler thread overhead) ---
    times = []
    result_tensors = None
    for rep in range(n_repeats):
        sync_device(device)
        t0 = time.perf_counter()
        out = fn()
        sync_device(device)
        t1 = time.perf_counter()
        times.append(t1 - t0)
        if rep == n_repeats - 1:
            result_tensors = out
        else:
            del out

    prof = ProfileResult(
        median_time_s=float(np.median(times)),
        std_time_s=float(np.std(times)),
        peak_mem_mb=float(peak_mem_mb),
        mem_metric_name=metric_name,
        analytical_workspace_mb=analytical_svd_workspace_mb(m, n, rank, oversampling, method),
    )
    assert result_tensors is not None
    return result_tensors, prof


@torch.no_grad()
def compute_approximation_metrics(
    A: torch.Tensor,
    U_hat: torch.Tensor,
    S_hat: torch.Tensor,
    Vh_hat: torch.Tensor,
    S_exact: torch.Tensor,
    A_fro_norm: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute rigorous NLA approximation error metrics vs Exact SVD:
      - rel_frob_err:       ||A - U_hat diag(S_hat) Vh_hat||_F / ||A||_F
      - ey_opt_frob_err:    ||A - A_r^{exact}||_F / ||A||_F  (Eckart-Young floor)
      - excess_frob_err:    rel_frob_err - ey_opt_frob_err
      - sv_rel_l2_err:      ||S_exact[:r] - S_hat||_2 / ||S_exact[:r]||_2
      - sv_max_rel_err:     max_{1<=i<=r} |S_exact[i] - S_hat[i]| / S_exact[i]
      - u_ortho_err:        ||U_hat^T U_hat - I_r||_F
      - v_ortho_err:        ||Vh_hat Vh_hat^T - I_r||_F
    """
    r = S_hat.numel()
    A_f32 = A.to(torch.float32)
    U_f32 = U_hat.to(torch.float32)
    S_f32 = S_hat.to(torch.float32)
    Vh_f32 = Vh_hat.to(torch.float32)
    S_ex = S_exact.to(device=A.device, dtype=torch.float32)

    if A_fro_norm is None:
        A_fro_norm = float(torch.linalg.norm(A_f32, ord="fro").item())

    # Direct residual norm (avoids catastrophic cancellation)
    A_hat = (U_f32 * S_f32.unsqueeze(0)) @ Vh_f32
    frob_resid = float(torch.linalg.norm(A_f32 - A_hat, ord="fro").item())
    rel_frob_err = frob_resid / A_fro_norm

    # Eckart-Young exact rank-r lower bound from full singular value spectrum:
    # ||A - A_r||_F = sqrt(sum_{i > r} sigma_i^2)
    # Move tiny 1D singular value vectors to CPU float64 (MPS does not support float64)
    S_ex_f64 = S_ex.detach().cpu().to(torch.float64)
    S_hat_f64 = S_f32.detach().cpu().to(torch.float64)

    tail_sq = torch.sum(S_ex_f64[r:] ** 2).item()
    total_sq = torch.sum(S_ex_f64 ** 2).item()
    ey_opt_frob_err = float(np.sqrt(tail_sq / total_sq))

    # Top-r singular value recovery error
    s_top_exact = S_ex_f64[:r]
    s_top_hat = S_hat_f64
    sv_rel_l2_err = float(
        (torch.linalg.norm(s_top_exact - s_top_hat) / torch.linalg.norm(s_top_exact)).item()
    )
    sv_max_rel_err = float(
        torch.max(torch.abs(s_top_exact - s_top_hat) / s_top_exact.clamp_min(1e-12)).item()
    )

    # Orthonormality diagnostics
    eye_r = torch.eye(r, device=A.device, dtype=torch.float32)
    u_ortho_err = float(torch.linalg.norm(U_f32.T @ U_f32 - eye_r, ord="fro").item())
    v_ortho_err = float(torch.linalg.norm(Vh_f32 @ Vh_f32.T - eye_r, ord="fro").item())

    return {
        "rel_frob_err": rel_frob_err,
        "ey_opt_frob_err": ey_opt_frob_err,
        "excess_frob_err": max(0.0, rel_frob_err - ey_opt_frob_err),
        "sv_rel_l2_err": sv_rel_l2_err,
        "sv_max_rel_err": sv_max_rel_err,
        "u_ortho_err": u_ortho_err,
        "v_ortho_err": v_ortho_err,
    }
