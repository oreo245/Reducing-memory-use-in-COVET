"""Compact COVET factors for a shared ridge, without rank truncation."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np
from sklearn.neighbors import kneighbors_graph


def neighborhoods(coords, batches, k=8, n_jobs=4):
    """Return (N, k) reference-local spatial neighbors within each batch.

    Self is excluded. Each batch must contain more than k cells."""
    coords = np.asarray(coords)
    batches = np.asarray(batches)
    if k < 2:
        raise ValueError("COVET k-1 divisor requires k>=2")
    if len(coords) != len(batches) or not np.isfinite(coords).all():
        raise ValueError("Invalid coordinates/batches")
    out = np.empty((len(coords), k), dtype=np.int64)
    for batch in np.unique(batches):
        ids = np.flatnonzero(batches == batch)
        if len(ids) <= k:
            raise ValueError(f"Batch {batch!r} has too few cells for k={k}")
        graph = kneighbors_graph(
            coords[ids],
            n_neighbors=k,
            mode="connectivity",
            n_jobs=n_jobs,
            include_self=False,
        ).tocoo()
        out[ids] = ids[graph.col.reshape(len(ids), k)]
    if np.any(out == np.arange(len(coords))[:, None]):
        raise AssertionError("Self neighbor")
    return out


def global_statistics(X, neighbors, chunk_size=2048):
    """Return the float64 mean and shared ridge over all reference cells.

    X has shape (N, G); neighbors has shape (N, k) in reference-local IDs.
    The ridge is 1e-5 times the mean of every unregularized covariance
    entry, including off-diagonal entries. Centering uses the global
    reference mean; chunking does not change the selected reference."""
    X = np.asarray(X)
    neighbors = np.asarray(neighbors)
    if X.ndim != 2 or len(X) != len(neighbors):
        raise ValueError("Full-input neighborhoods required")
    n, g = X.shape
    k = neighbors.shape[1]
    if k < 2:
        raise ValueError("k must be >=2")
    mean = X.mean(axis=0, dtype=np.float64)
    # Row sums give the ridge without building G-by-G covariances.
    sums = []
    for a in range(0, n, chunk_size):
        centered = np.asarray(X[neighbors[a : a + chunk_size]], dtype=np.float64) - mean
        rows = centered.sum(axis=2)
        sums.append(float(np.sum(rows * rows, dtype=np.float64) / (k - 1)))
    import math

    alpha = 1e-5 * math.fsum(sums) / (n * g * g)
    return mean, float(alpha)


def compact_factors(A, alpha, solver="gram"):
    """Return B with sqrt(A.T @ A + alpha I) = sqrt(alpha) I + B @ B.T.

    A has shape (k, G) or (N, k, G); B has shape (G, min(k, G))
    or (N, G, min(k, G)). A contains centered expression divided by
    sqrt(k - 1). The ridge must be shared, finite, and nonnegative.

    The Gram formula avoids subtracting square roots or dividing by an
    eigenvalue. Numerically rank-deficient rows use thin SVD. Positive
    modes are not deliberately truncated; exact zeros map to zero."""
    A = np.asarray(A)
    if A.dtype not in (np.float32, np.float64):
        A = A.astype(np.float64)
    if A.ndim not in (2, 3) or not np.isfinite(A).all():
        raise ValueError("A must be finite k x G or N x k x G")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("A shared nonnegative finite ridge is required")
    alpha = np.asarray(alpha, dtype=A.dtype)
    single = A.ndim == 2
    if single:
        A = A[None]
    n, k, g = A.shape
    if solver == "svd" or k > g:
        _, s, vh = np.linalg.svd(A, full_matrices=False)
        denom = np.sqrt(np.sqrt(s * s + alpha) + np.sqrt(alpha))
        weights = np.divide(s, denom, out=np.zeros_like(s), where=denom > 0)
        B = vh.swapaxes(-1, -2) * weights[:, None, :]
    elif solver == "gram":
        lam, u = np.linalg.eigh(A @ A.swapaxes(-1, -2))
        cutoff = (
            64
            * np.finfo(A.dtype).eps
            * max(k, g)
            * np.maximum(lam[:, -1], np.finfo(A.dtype).tiny)
        )
        bad = lam[:, 0] <= cutoff
        lam = np.maximum(lam, 0)
        denom = np.sqrt(np.sqrt(lam + alpha) + np.sqrt(alpha))
        inv = np.divide(1, denom, out=np.zeros_like(denom), where=denom > 0)
        B = (A.swapaxes(-1, -2) @ u) * inv[:, None, :]
        if bad.any():
            B[bad] = compact_factors(A[bad], alpha, solver="svd")
    else:
        raise ValueError("solver must be gram or svd")
    return B[0] if single else B


def dense_roots(B, alpha):
    """Reconstruct requested (G, G) roots from factors and their shared ridge."""
    B = np.asarray(B)
    out = B @ B.swapaxes(-1, -2)
    out[..., np.arange(B.shape[-2]), np.arange(B.shape[-2])] += np.sqrt(alpha)
    return out


def factor_norms(B):
    """Return float64 squared Frobenius norms of B @ B.T for each row."""
    inner = np.asarray(B).swapaxes(-1, -2) @ B
    return np.sum(inner.astype(np.float64) ** 2, axis=(-2, -1))


def _stable_difference(B, D):
    """Use QR in the combined column space when norm subtraction cancels."""
    B = np.asarray(B, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    k = B.shape[-1]
    _, r = np.linalg.qr(np.concatenate([B, D], axis=-1), mode="reduced")
    r1, r2 = r[..., :k], r[..., k:]
    diff = r1 @ r1.swapaxes(-1, -2) - r2 @ r2.swapaxes(-1, -2)
    return np.sum(diff * diff, axis=(-2, -1))


def pair_distances(B, pairs, norms=None, chunk_size=512, accumulation="native"):
    """Return squared root distances for (P, 2) reference-local index pairs.

    The shared sqrt(alpha) I term cancels. Use accumulation='float64'
    to cast only the requested pairs. Near-cancellation pairs use float64
    QR; self distances are exact zero."""
    B = np.asarray(B)
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must have shape (P,2)")
    if pairs.size and (pairs.min() < 0 or pairs.max() >= len(B)):
        raise ValueError("Pair index out of bounds")
    if accumulation == "float64" and B.dtype != np.float64:
        # Cast only the requested pairs to float64.
        norms = None
    if norms is None and accumulation != "float64":
        norms = factor_norms(B)
    result = np.empty(len(pairs), dtype=np.float64)
    for a in range(0, len(pairs), chunk_size):
        ids = pairs[a : a + chunk_size]
        left = B[ids[:, 0]]
        right = B[ids[:, 1]]
        if accumulation == "float64":
            left = left.astype(np.float64)
            right = right.astype(np.float64)
        nl = factor_norms(left) if norms is None else norms[ids[:, 0]]
        nr = factor_norms(right) if norms is None else norms[ids[:, 1]]
        cross = left.swapaxes(-1, -2) @ right
        d = nl + nr - 2 * np.sum(cross.astype(np.float64) ** 2, axis=(-2, -1))
        # The cancellation check uses the current arithmetic precision.
        flag = d <= 64 * np.finfo(left.dtype).eps * np.maximum(nl + nr, 1.0)
        if flag.any():
            d[flag] = _stable_difference(left[flag], right[flag])
        d[ids[:, 0] == ids[:, 1]] = 0.0
        result[a : a + len(ids)] = np.maximum(d, 0.0)
    return result


@dataclass
class CompactCovet:
    """Factors, shared ridge, mean, and metadata for one fixed reference."""

    factors: np.ndarray
    alpha: float
    mean: np.ndarray
    metadata: dict = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        X,
        coords,
        batches,
        k=8,
        chunk_size=1024,
        dtype="float64",
        n_jobs=4,
        output=None,
        device="cpu",
    ):
        """Fit factors from prepared (N, G) expression and spatial coordinates.

        All reference cells determine the mean and ridge before chunked
        factor construction. Factors have shape (N, G, min(k, G)).
        output optionally stores factors in a writable .npy memory map."""
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("Factor storage dtype must be float32 or float64")
        X = np.asarray(X)
        nn = neighborhoods(coords, batches, k, n_jobs)
        mean, alpha = global_statistics(X, nn)
        shape = (len(X), X.shape[1], min(k, X.shape[1]))
        B = (
            np.empty(shape, dtype=dtype)
            if output is None
            else np.lib.format.open_memmap(output, mode="w+", dtype=dtype, shape=shape)
        )
        if device == "cuda":
            import torch
            from . import cuda

            cuda.configure()
        elif device != "cpu":
            raise ValueError("device must be cpu or cuda")
        for a in range(0, len(X), chunk_size):
            A = ((X[nn[a : a + chunk_size]] - mean) / np.sqrt(k - 1)).astype(dtype)
            if device == "cuda":
                B[a : a + len(A)] = (
                    cuda.compact_factors(torch.as_tensor(A, device="cuda"), alpha)
                    .cpu()
                    .numpy()
                )
            else:
                B[a : a + len(A)] = compact_factors(A, alpha)
        if hasattr(B, "flush"):
            B.flush()
        return cls(
            B,
            alpha,
            mean,
            {
                "n_cells": len(X),
                "n_genes": X.shape[1],
                "k": k,
                "dtype": str(B.dtype),
                "centering": "global",
                "divisor": k - 1,
                "construction_device": device,
            },
        )

    def distances(self, pairs, **kwargs):
        return pair_distances(self.factors, pairs, **kwargs)

    def roots(self, indices):
        """Reconstruct roots for reference-local row IDs."""
        return dense_roots(self.factors[indices], self.alpha)

    def covariances(self, indices):
        """Reconstruct regularized covariances for reference-local row IDs."""
        S = self.roots(indices)
        return S @ S.swapaxes(-1, -2)

    def save(self, directory):
        """Save factors, mean, and format metadata in directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "factors.npy"
        if (
            isinstance(self.factors, np.memmap)
            and Path(self.factors.filename).resolve() == target.resolve()
        ):
            self.factors.flush()
        else:
            np.save(target, self.factors)
        np.save(directory / "mean.npy", self.mean)
        meta = {
            **self.metadata,
            "format_version": 1,
            "alpha": float(self.alpha),
            "shape": list(self.factors.shape),
            "dtype": str(self.factors.dtype),
        }
        (directory / "metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )

    @classmethod
    def load(cls, directory, mmap=True):
        """Load the stored representation; reject inconsistent shape or dtype."""
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf8"))
        if meta.get("format_version") != 1:
            raise ValueError("Unsupported format")
        B = np.load(
            directory / "factors.npy",
            mmap_mode="r" if mmap else None,
            allow_pickle=False,
        )
        mean = np.load(directory / "mean.npy", allow_pickle=False)
        if (
            list(B.shape) != meta["shape"]
            or str(B.dtype) != meta["dtype"]
            or len(mean) != B.shape[1]
        ):
            raise ValueError("Inconsistent stored representation")
        return cls(B, float(meta["alpha"]), mean, meta)
