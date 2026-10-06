"""Degree-two TensorSketch of B @ B.T followed by squared root distance.

The sketch is invariant to right-orthogonal changes of B. This retained
experimental helper scans sketches exhaustively; it does not build an ANN
index and is separate from the tested exhaustive PRISM adapter."""

import numpy as np
import torch


def sketch_hashes(g, width, seed=27361):
    rng = np.random.default_rng(seed)
    return (
        rng.integers(width, size=g),
        rng.integers(width, size=g),
        rng.choice([-1, 1], g),
        rng.choice([-1, 1], g),
    )


def matrix_sketch(B, width, hashes=None):
    n, g, k = B.shape
    hashes = sketch_hashes(g, width) if hashes is None else hashes
    h1, h2, s1, s2 = [torch.as_tensor(x, device=B.device) for x in hashes]
    V = B.transpose(1, 2)
    c1 = torch.zeros((n, k, width), device=B.device, dtype=B.dtype)
    c2 = torch.zeros_like(c1)
    c1.scatter_add_(2, h1[None, None, :].expand(n, k, g), V * s1)
    c2.scatter_add_(2, h2[None, None, :].expand(n, k, g), V * s2)
    return torch.fft.irfft((torch.fft.rfft(c1) * torch.fft.rfft(c2)).sum(1), n=width)


def exact_query_distances(B, query_ids, db_chunk=4096):
    """Return a (Q, N) distance array for float64 retrieval checks.

    Database cross-products are chunked; the returned array still uses
    Q-by-N memory. Self is excluded; rounding to 1e-10 defines ties."""
    Q = B[query_ids]
    q, g, k = Q.shape
    nq = (Q.transpose(-1, -2) @ Q).square().sum((-1, -2))
    out = torch.empty((q, len(B)), dtype=B.dtype, device=B.device)
    flat = Q.transpose(1, 2).reshape(q * k, g)
    for a in range(0, len(B), db_chunk):
        D = B[a : a + db_chunk]
        n = len(D)
        nd = (D.transpose(-1, -2) @ D).square().sum((-1, -2))
        cross = (flat @ D.permute(1, 0, 2).reshape(g, n * k)).reshape(q, k, n, k)
        out[:, a : a + n] = (
            nq[:, None] + nd[None, :] - 2 * cross.square().sum((1, 3))
        ).clamp_min(0)
    # Round to 1e-10 before resolving ties by row index.
    out = torch.round(out * 1e10) / 1e10
    out[torch.arange(q, device=B.device), query_ids] = torch.inf
    return out


def stable_nearest(distances, k):
    return torch.argsort(distances, dim=1, stable=True)[:, :k]


def rerank(B, query_ids, candidates, k=10):
    """Rerank candidates, ordering equal rounded distances by original row ID."""
    if len(query_ids) > 16:
        return torch.cat(
            [
                rerank(B, query_ids[a : a + 16], candidates[a : a + 16], k)
                for a in range(0, len(query_ids), 16)
            ]
        )
    Q = B[query_ids]
    D = B[candidates]
    nq = (Q.transpose(-1, -2) @ Q).square().sum((-1, -2))
    nd = (D.transpose(-1, -2) @ D).square().sum((-1, -2))
    cross = Q[:, None].transpose(-1, -2) @ D
    d = (nq[:, None] + nd - 2 * cross.square().sum((-1, -2))).clamp_min(0)
    d = torch.round(d * 1e10) / 1e10
    # Sort original IDs first so ties follow row order.
    ids, order = torch.sort(candidates, dim=1)
    d = torch.gather(d, 1, order)
    rank = stable_nearest(d, k)
    return torch.gather(ids, 1, rank)


def recall_rows(found, truth):
    a = np.asarray(found)
    b = np.asarray(truth)
    return np.asarray([len(set(x).intersection(y)) / len(y) for x, y in zip(a, b)])
