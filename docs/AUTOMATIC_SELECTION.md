# Automatic compact or dense selection

`covet_compact.selection.compute_selected_graph` implements three executable
modes: `compact`, `dense` and `auto`. It builds the PRISM COVET/AOT prior and
returns the original AnnData, selected reference, representation model and
construction/selection/search metadata. PRISM training consumes the resulting
`adata.obsp["aot_distances"]` graph through its existing consumer.

```python
from covet_compact.prism import load_prior
from covet_compact.selection import compute_selected_graph

adata, reference, model, info = compute_selected_graph(
    adata,
    load_prior(),
    mode="auto",                 # or "compact" / "dense"
    device="cuda",               # fails explicitly if CUDA is unavailable
    dtype="float32",             # representation and search precision
    k_spatial=6,
    covet_gene_num=64,
    k_env=30,                    # None retains all N-1 candidates
    chunk_size=64,
    query_chunk=8,
    database_chunk=4096,
    pilot_cells=128,
    pilot_repeats=2,
    memory_budget_bytes=10 * 2**30,
    host_memory_budget_bytes=20 * 2**30,
)
print(info["selection"]["selected_backend"])
print(info["selection"]["reason"])
print(info["timings"])
```

At least three source-observed reference cells are required. Spatial k is
capped at reference count minus one; each batch needs more than k cells to
exclude self. An undersized batch uses the configured global fallback or
raises when fallback is disabled. Storage/search dtype must be float32 or
float64.

Prepare the expression layer in float64 before calling this API. Gene selection
follows the pinned PRISM rules: an existing `highly_variable` mask can override
`covet_gene_num`. For an exact panel, slice those genes first and pass
`covet_gene_num=adata.n_vars`. Both modes
construct in float64, then explicitly cast their stored representation to the
requested dtype. Their search uses that dtype; output CSR edge weights use
float32. Float32 factors and float32 packed roots have different rounding paths,
so equal storage precision does not imply identical arithmetic or neighbors.
TF32 is disabled when CUDA is requested. Neither construction nor search silently
falls back to CPU. Small cancellation-prone distances receive float64 correction.

## What the two backends store

| Backend | Stored representation | Independent construction |
| --- | --- | --- |
| `compact` | `N × G × min(k, G)` factors | Gram eigensolve with thin-SVD fallback |
| `dense` | `N × G(G+1)/2` weighted-upper root features | Chunked `A.T @ A + alpha I`, symmetric dense eigensolve, root, then packing |

The dense backend computes its covariance and square root independently of the
compact factors. Only a construction chunk of dense matrices exists at a time;
it never retains the full `N × G × G` covariance or root arrays. Off-diagonal
packed entries carry `sqrt(2)` weighting to preserve the root Frobenius metric.
This is a bounded dense implementation of the same mathematical task. It is
not the unmodified native PRISM allocation path; native PRISM also retains
different arrays and casts its roots before feature packing.

The selector chooses between these two implementations. It does not profile
every released PRISM backend, change construction devices, or guarantee the
fastest implementation among methods outside this candidate set. The separate
[released-path replay](CUDA_XENIUM_20261111.md) retains those costs.

Both model types provide `roots(indices)`, `covariances(indices)`,
`distances(pairs)`, `mean`, `alpha` and `metadata`. Compact factors are in
`model.factors`; packed features are in `model.features`. Row IDs passed to the
model are reference-local. `info["ref_indices"]` maps them to original input
rows. `info["spatial_neighbors"]` uses reference-local IDs.

## How `auto` decides

1. Select the reference and genes using the pinned PRISM selection functions.
2. Estimate additional host and device memory for each backend, including
   expression extraction, spatial neighbors, certificate signatures, stored
   representation, graph/metadata copies and bounded workspaces.
3. Reject a run if neither backend fits. A fixed requested backend also obeys
   these guards. If only one backend fits, select it without profiling the other.
4. Compute spatial neighbors, mean and shared ridge from **all** reference
   cells. Every pilot and final backend uses these same full-reference statistics.
5. If both backends fit, construct bounded, evenly spaced reference samples,
   warm the numerical kernels and measure repeated construction/search pilots.
   For search timing only, repeat/crop sampled representations to a rectangular
   query/database shape, with the database buffer bounded at 128 MiB. This
   exercises the configured database chunk where it fits. Discard every timing
   output. Time construction, representation transfer/norms, ranked distance
   blocks and candidate merges. Project construction and transfer/norm cost
   linearly in cell count and exhaustive search cost quadratically in cell
   count. Select the smaller projected total.
6. Discard both pilots and construct/search the selected full representation.

The memory estimates describe additional algorithm allocations. They exclude
AnnData already loaded, unrelated process allocations and unspecified library
state. Allocator-workspace allowances are estimates, not a measured upper bound.
Explicit budgets should leave room for the operating system and other work.
Without explicit budgets the default is 70% of available host memory and, for
CUDA, 80% of currently free device memory.

Pilot predictions are local estimates, not validated universal speed rules.
Bounded pilot matrix shapes, device transfer, ranking overhead, cancellation
fallback frequency, GPU scheduling and allocator behavior can change at full
scale. Inspect fixed-mode timings alongside automatic-mode timings. Pilot
warm-up, timing-buffer expansion and every repeated measurement count toward the automatic run's
reported overhead; they are never subtracted from its total wall time.

`info["selection"]` contains the requested/selected backend, feasibility of each
candidate, byte estimates and budgets, pilot reference IDs, raw repeated
measurements, projected costs, rationale and overhead. `info["timings"]` records
reference selection, neighbors, statistics, pilot overhead, full construction,
full search, graph remapping, zero amendment/neighbor metadata and total time.

## Comparison and tie contract

Every mode searches exhaustively and excludes self. It uses released Torch
`topk` selection/merge behavior. Equal-distance ordering can differ across
backends, devices and chunk sizes. The existing sufficient equality certificate
sets certified retained edge weights to zero **after** candidate retention.
It does not refill candidates. The released PRISM consumer still drops stored
zero edges and can fail when too few positive neighbors remain.

Automatic selection does not change this rule or modify graphs to force backend
agreement. Compare candidate membership, weights and the actual released
consumer separately. An all-neighbor graph (`k_env=None`) is useful when testing
ties or when PRISM's modality-missingness consumer requires a larger candidate
pool. It has quadratic graph/metadata storage, which the memory estimate includes.

For a fair timing comparison, keep reference cells, genes, spatial neighbors,
dtype, device, chunk sizes, retained candidate count and zero policy identical.
Report automatic overhead separately and include it in total automatic runtime.
Compare saved actual outputs; backend selection alone does not establish equal
model outputs or biological accuracy.

## Verification

`tests/test_selection.py` checks memory feasibility and refusal, measured pilot
decisions, missing-reference remapping, both fixed representations against an
independent covariance/root oracle in float32 and float64, chunked independent
dense construction, exact all-neighbor constant ties and the released consumer's
zero-edge failure. CUDA tests execute all three modes and compare them with CPU
oracles when CUDA is available.
