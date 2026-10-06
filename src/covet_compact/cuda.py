"""CUDA factor helpers; importing this module requires PyTorch."""

import torch


def configure():
    """Require CUDA, disable TF32, and use four Torch host threads."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)


def compact_factors(A, alpha):
    """Return (N, G, min(k, G)) factors from batched (N, k, G) A.

    A is centered expression divided by sqrt(k - 1), with one shared
    nonnegative ridge. Rank-deficient Gram rows use thin SVD."""
    n, k, g = A.shape
    if k > g:
        _, s, vh = torch.linalg.svd(A, full_matrices=False)
        a = torch.as_tensor(alpha, dtype=A.dtype, device=A.device)
        den = torch.sqrt(torch.sqrt(s * s + a) + torch.sqrt(a))
        w = torch.where(den > 0, s / den, torch.zeros_like(s))
        return vh.transpose(-1, -2) * w[:, None, :]
    gram = A @ A.transpose(-1, -2)
    lam, u = torch.linalg.eigh(gram)
    cutoff = (
        64
        * torch.finfo(A.dtype).eps
        * max(k, g)
        * lam[:, -1].clamp_min(torch.finfo(A.dtype).tiny)
    )
    bad = lam[:, 0] <= cutoff
    lam = lam.clamp_min(0)
    a = torch.as_tensor(alpha, dtype=A.dtype, device=A.device)
    denom = torch.sqrt(torch.sqrt(lam + a) + torch.sqrt(a))
    inv = torch.where(denom > 0, denom.reciprocal(), torch.zeros_like(denom))
    B = (A.transpose(-1, -2) @ u) * inv[:, None, :]
    if bool(bad.any()):
        _, s, vh = torch.linalg.svd(A[bad], full_matrices=False)
        den = torch.sqrt(torch.sqrt(s * s + a) + torch.sqrt(a))
        w = torch.where(den > 0, s / den, torch.zeros_like(s))
        B[bad] = vh.transpose(-1, -2) * w[:, None, :]
    return B


def dense_roots(B, alpha):
    out = B @ B.transpose(-1, -2)
    out.diagonal(dim1=-2, dim2=-1).add_(float(alpha) ** 0.5)
    return out


def norms(B):
    return (B.transpose(-1, -2) @ B).double().square().sum((-1, -2))


def pair_distances(B, pairs, chunk_size=1024):
    """Return squared distances for reference-local pairs on B.device.

    Factor arithmetic follows B.dtype. Cancellation-prone pairs use
    float64 QR; self distances are exact zero."""
    device = B.device
    pairs = torch.as_tensor(pairs, device=device, dtype=torch.long)
    nrm = norms(B)
    out = torch.empty(len(pairs), dtype=torch.float64, device=device)
    for a in range(0, len(pairs), chunk_size):
        p = pairs[a : a + chunk_size]
        L = B[p[:, 0]]
        R = B[p[:, 1]]
        d = (
            nrm[p[:, 0]]
            + nrm[p[:, 1]]
            - 2 * (L.transpose(-1, -2) @ R).double().square().sum((-1, -2))
        )
        flag = d <= 64 * torch.finfo(B.dtype).eps * (
            nrm[p[:, 0]] + nrm[p[:, 1]]
        ).clamp_min(1.0)
        if bool(flag.any()):
            _, rr = torch.linalg.qr(
                torch.cat([L[flag].double(), R[flag].double()], dim=-1), mode="reduced"
            )
            k = B.shape[-1]
            r1 = rr[..., :k]
            r2 = rr[..., k:]
            d[flag] = (
                (r1 @ r1.transpose(-1, -2) - r2 @ r2.transpose(-1, -2))
                .square()
                .sum((-1, -2))
            )
        d[p[:, 0] == p[:, 1]] = 0
        out[a : a + len(p)] = d.clamp_min(0)
    return out
