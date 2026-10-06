"""Factor sidecars with original cell IDs and on-demand dense access."""

from pathlib import Path
import json
import numpy as np
from covet_compact.core import CompactCovet
from prism_zero_contract import certified_pair_distances


def save_reference(directory, model, ref, covet_info, zero_groups=None):
    """Save factors, selected IDs and genes, neighbors, and optional zero groups.

    Reference IDs index the original AnnData input; spatial neighbors
    index the selected reference. Source rows, when present, are separate
    metadata and are not used for access."""
    p = Path(directory)
    p.mkdir(exist_ok=True, parents=True)
    model.save(p / "model")
    np.savez(
        p / "contract.npz",
        reference_original_ids=np.asarray(covet_info["ref_indices"]),
        reference_cell_names=np.asarray(ref.obs_names, dtype=str),
        source_rows=(
            np.asarray(ref.obs["source_row"], dtype=np.int64)
            if "source_row" in ref.obs
            else np.array([], dtype=np.int64)
        ),
        gene_names=np.asarray(covet_info["CovGenes"], dtype=str),
        spatial_neighbors=np.asarray(covet_info["spatial_neighbors"]),
        zero_groups=(
            np.asarray(zero_groups, dtype=np.int64)
            if zero_groups is not None
            else np.array([], dtype=np.int64)
        ),
    )
    (p / "contract.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "n_obs_original": int(covet_info["n_obs_original"]),
                "n_obs_ref": ref.n_obs,
                "spatial_neighbor_index_space": "reference-local",
                "dense_outputs": "on demand only",
                "zero_policy": (
                    "certified_identical_centered_outer_terms_v1"
                    if zero_groups is not None
                    else None
                ),
            },
            indent=2,
        )
    )


class StoredReference:
    """Load saved factors and map original input IDs to reference-local rows."""

    def __init__(self, directory):
        p = Path(directory)
        self.model = CompactCovet.load(p / "model", mmap=True)
        self.contract = np.load(p / "contract.npz")
        self.metadata = json.loads((p / "contract.json").read_text())
        ids = self.contract["reference_original_ids"]
        if (
            self.metadata["format_version"] != 1
            or ids.ndim != 1
            or len(ids) != len(self.model.factors)
            or len(np.unique(ids)) != len(ids)
            or len(self.contract["gene_names"]) != self.model.factors.shape[1]
        ):
            raise ValueError("Invalid compact reference contract")
        if ids.size and (ids.min() < 0 or ids.max() >= self.metadata["n_obs_original"]):
            raise ValueError("Invalid original cell IDs")
        if len(self.contract["zero_groups"]) not in [0, len(ids)]:
            raise ValueError("Invalid zero-equivalence labels")
        self.global_to_local = np.full(
            self.metadata["n_obs_original"], -1, dtype=np.int64
        )
        self.global_to_local[self.contract["reference_original_ids"]] = np.arange(
            len(self.model.factors)
        )

    def local_ids(self, original_ids):
        """Map original input IDs; reject out-of-range or unobserved cells."""
        ids = np.asarray(original_ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= len(self.global_to_local)):
            raise IndexError("Original cell ID out of range")
        local = self.global_to_local[ids]
        if np.any(local < 0):
            raise ValueError("Requested cell was not in the observed reference")
        return local

    def roots(self, original_ids):
        """Reconstruct roots for original input cell IDs."""
        return self.model.roots(self.local_ids(original_ids))

    def covariances(self, original_ids):
        """Reconstruct regularized covariances for original input cell IDs."""
        return self.model.covariances(self.local_ids(original_ids))

    def distances(self, original_pairs, **kwargs):
        """Return squared distances for original-ID pairs, using saved zero groups."""
        pairs = self.local_ids(original_pairs)
        groups = self.contract["zero_groups"]
        return (
            certified_pair_distances(self.model, pairs, groups, **kwargs)
            if len(groups)
            else self.model.distances(pairs, **kwargs)
        )
