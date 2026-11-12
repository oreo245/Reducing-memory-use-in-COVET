# Neighbor agreement and float precision

The remaining disagreements have two causes: genuine ranking error from
float32 arithmetic and artificial ordering among provably equal covariances.
We added an optional independent float64 refinement for affected graph rows.
It leaves the original fast graph builders and historical measurements intact.

## What caused the differences

The [selected-query diagnosis](../results/agreement_precision_20261112/diagnosis.json)
checks the six complete-input selector graphs against independent SciPy SVD
roots. It distinguishes 17 disputed query rows, using 462 independent roots:

- At G64, query **36216** should select donor **23495** before **23836**.
  Independent float64 squared distances are **13.834951787589429** and
  **13.834952809377757**. Their genuine gap is about **1.02e-6**. Compact
  float32 search reverses their order; the dense path selects correctly.
- At G243, the four consumer differences involve donors **7788** and **8067**.
  Their spatial-neighbor sets and certified centered-expression terms match
  exactly, proving equal covariance. Numerical roots can still differ around
  `1e-14` even in float64. A declared deterministic tie rule is necessary.
- The 12 graph-support disagreement rows across the two panels involve
  genuinely different covariances. Independent positive cutoff gaps range
  from **1.84e-7 to 2.38e-5**. They cannot all be dismissed as exact ties.

Rebuilding the disputed factors independently and using float32 storage with
float64 distance accumulation recovers the correct ordering in all 13 unequal
pair decisions. This is selected-query evidence for mixed precision; it is
not a new full-dataset mixed-precision timing experiment.

## Optional refinement

[`refine_neighbor_rows`](../src/covet_compact/refinement.py) takes the original
prepared float64 expression, frozen spatial neighborhoods, shared mean/ridge
and a float32 or float64 CSR graph. For specified reference-local query IDs, it:

1. Reconstructs principal roots independently with SciPy thin SVD.
2. Scans **every reference candidate**, including candidates absent from the
   original graph. Roots are streamed in bounded chunks.
3. Uses the lowest-ID representative of each exactly certified covariance
   class, so those equal covariances have equal distances to every query.
4. Retains each row's original degree by raw float64 distance, then cell ID.
5. Stores corrected CSR weights in float64 and preserves untouched entries.

No epsilon buckets, distance rounding or artificial perturbations are used.
The released sparse consumer still excludes self and drops explicit zero
edges; no replacement neighbors are added after that filtering. A memory guard
limits planned score/root arrays, with existing inputs, output graphs and
library workspaces documented separately.

```python
from covet_compact.refinement import refine_neighbor_rows

# X and spatial_neighbors must match the graph's selected reference exactly.
refined, details = refine_neighbor_rows(
    X, spatial_neighbors, model.mean, model.alpha,
    reference_graph, query_ids=[36216],
)
```

This function returns a reference-sized graph. When the reference excludes
source-missing cells, remap it through the original reference IDs before
assigning it to the full AnnData. The returned metadata explains the policy,
work, memory estimate and added CPU time. Candidate IDs are reference-local;
source cell names are a separate mapping.

The [full-input refinement runner](../scripts/run_agreement_refinement.py)
finds disagreement rows across the six saved selector graphs and five released
G64 replays. One all-candidate oracle scan per panel supplies shared row
corrections to those graphs. It then replays the actual unchanged PRISM
consumer on CPU and CUDA and checks persistence and untouched entries.
This is an explicit common postprocess, so agreement afterward is not an
independent validation of each backend's original floating-point arithmetic.

## Measured correction results

The [completed refinement report](../results/agreement_precision_20261112/refinement_report.json)
scans all 74,132 reference candidates for **37 query rows**, totaling
**2,742,847 non-self candidate pairs**. G64 includes the five released replays
as well as compact/dense/automatic selector graphs.

| Panel | Graph paths | Rows rescanned | Remaining support/ordered-consumer differences | Added CPU refinement |
|:--|--:|--:|:--|--:|
| G64 | 8 | 27 | 0 / 0 | 18.224 s |
| G243 | 3 | 10 | 0 / 0 | 86.129 s |

Every corrected path agrees on retained support and actual ordered PRISM
consumers across all 74,132 queries. Corrected rows share the oracle's float64
weights; uncorrected weight values keep their original precision. Exact CSR
round trips and CPU/CUDA consumer replay pass. All untouched entries are
checked, and both refinement timings pass the system-awake suspension check.
The original fast graphs still have their recorded differences. The shared
refinement statistics use 64-cell reduction chunks; tiny legacy mean/ridge
differences remain within the existing contract and are recorded separately.

These are single CPU postprocess observations with four host threads. They
exclude input loading, comparison/diagnosis, serialization and consumer replay,
and do not replace or add a qualified speedup to the earlier CUDA tables.
All reference roots are streamed for these scans; an independent cutoff scan
for every query row remains unrun. **Agreement is resolved for the observed
cases under this declared postprocess**, rather than guaranteed for arbitrary
new inputs or original legacy tie order.

The [new wheel receipt](../results/agreement_precision_20261112/runtime_audit.json)
records **73 passing installed-package tests**, including 22 refinement cases,
actual CUDA tests and the external archived-graph fixture. The corrected full
graphs and consumer arrays stay outside GitHub; the report records their hashes.

## What float64 buys

The [precision summary](../results/agreement_precision_20261112/precision_summary.json)
aggregates 60 matched factor32/factor64 worker pairs from the original study.
Both paths construct factors in CPU float64; the experiment varies factor
storage and search precision. All graph files originally store float32 weights.

| Historical measurement | Float32 | Float64 |
|:--|--:|--:|
| Median of each worker's worst sampled-root relative error | 5.91e-8 | 6.07e-15 |
| Median of each worker's worst sampled-pair absolute error | 4.73e-5 | 4.90e-13 |
| Exact ordered-consumer matches under the shared policy | 51/60 | 54/60 |
| Bytes for the same factor array | 1× | 2× |

These are sampled numerical errors and computational repeats, not biological
replication. Six matched pairs fail exact consumer agreement in both precisions.
Total process memory does not double simply because factor storage doubles.

For the single complete G64 released CUDA replay, adjusted time is **137.682 s**
with factor32 versus **214.321 s** with factor64: float64 is about **56% slower**
in this observation. Torch peak allocation is **137.1 MiB versus 266.8 MiB**.
Factor32 has four differing consumer rows, including one membership change;
factor64 has three order-only differences. These are historical task boundaries,
separate from the new selector and CPU refinement costs.

Float64 is useful for numerical validation, close cutoff decisions and
cancellation-sensitive arithmetic. Float32 preserves the storage advantage
and can be faster. A practical approach is float32 for the main graph and
original-expression float64 refinement where diagnostics identify ambiguity.
Promoting already-rounded factors does not recover lost information; the new
refiner starts from the original prepared expression.

No biological prediction benefit from choosing float64 over float32 has been
established here. The paired PRISM experiment compares backends with identical
donor inputs, and CUDA training varies between runs. Public
`CompactCovet.fit` also casts construction input to its requested dtype, so its
precision semantics differ from the historical adapter's experiment.

## Reproduction

Use new output paths. Molecular arrays and full corrected graphs stay in the
external experiment workspace.

```sh
python scripts/diagnose_agreement.py --archive /path/to/cuda_extension_2026-11-11 --output /new/path/diagnosis.json
python scripts/run_agreement_refinement.py --archive /path/to/cuda_extension_2026-11-11 --output /new/path/refinement --consumer-device cuda
python scripts/summarize_precision.py --output /new/path/precision_summary.json
```

The diagnosis checks selected pairs. The refinement scans all candidates for
selected query rows. Neither establishes an exhaustive oracle for all query
rows, universal legacy ordering or cross-hardware bitwise reproducibility.
