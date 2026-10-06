"""AnnData preparation using the pinned ENVI 0.4.6 selection conventions."""

import warnings, numpy as np
from scipy.sparse import issparse
from .core import CompactCovet


def compute_covet_compact(
    spatial_data,
    k=8,
    g=64,
    genes=None,
    spatial_key="spatial",
    batch_key="batch",
    batch_size=1024,
    use_obsm=None,
    use_layer=None,
    log_transform=None,
    dtype="float64",
    device="cpu",
):
    """Return compact factors with on-demand roots and covariances.

    Expression need not be raw counts. Set log_transform explicitly in
    new workflows. When g selects a subset, an existing highly_variable
    mask takes precedence and can contain a different number of genes.
    Selecting genes before this call avoids that ambiguity."""
    genes = [] if genes is None else genes
    if batch_key != -1 and batch_key not in spatial_data.obs:
        if batch_key == "batch":
            batch_key = -1
        else:
            raise ValueError(f"Missing batch key: {batch_key}")
    if use_obsm is not None:
        X = spatial_data.obsm[use_obsm]
        names = [f"{use_obsm}_{i}" for i in range(X.shape[1])]
    else:
        if g == -1 or g >= spatial_data.shape[1]:
            names = np.asarray(spatial_data.var_names)
        else:
            if "highly_variable" in spatial_data.var:
                names = np.asarray(
                    spatial_data.var_names[spatial_data.var.highly_variable]
                )
            else:
                import scanpy as sc

                copied = spatial_data.copy()
                if use_layer is not None:
                    layer = use_layer
                elif "log" in copied.layers:
                    layer = "log"
                elif "log1p" in copied.layers:
                    layer = "log1p"
                elif copied.X.min() < 0:
                    layer = None
                else:
                    copied.layers["log"] = np.log(copied.X + 1)
                    layer = "log"
                sc.pp.highly_variable_genes(copied, n_top_genes=g, layer=layer)
                names = np.asarray(copied.var_names[copied.var.highly_variable])
            if len(genes):
                names = np.union1d(names, genes)
        subset = spatial_data[:, names]
        X = subset.X if use_layer is None else subset.layers[use_layer]
    if issparse(X):
        X = X.toarray()
    if log_transform is None:
        log_transform = (
            False
            if use_obsm is not None or use_layer is not None
            else spatial_data.X.min() >= 0
        )
        if log_transform:
            warnings.warn(
                "ENVI legacy heuristic applies log(X+1); pass an explicit transform choice.",
                stacklevel=2,
            )
    if log_transform:
        X = np.log(X + 1)
    batches = (
        np.zeros(len(X), dtype=int)
        if batch_key == -1
        else spatial_data.obs[batch_key].to_numpy()
    )
    model = CompactCovet.fit(
        X,
        spatial_data.obsm[spatial_key],
        batches,
        k=k,
        chunk_size=batch_size,
        dtype=dtype,
        device=device,
    )
    model.metadata.update(
        genes=np.asarray(names, dtype=str).tolist(),
        batch_key=batch_key,
        log_transform=bool(log_transform),
        source_contract="ENVI 138464fa177f3a8483c8a2ddf0423de8128d0c4d",
    )
    return model
