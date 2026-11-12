# Verification records

The [current review](../docs/REPOSITORY_REVIEW.md) explains what was checked,
what was corrected and what remains limited. Current runtime and independent
artifact receipts are in [integrity_review_20261111/](integrity_review_20261111/).
The latest package with optional row refinement passes **73 installed-package tests**, including actual
CUDA cases and the optional archived MERFISH regression. CPU/CUDA synthetic
graphs and consumer arrays also match exactly.

| Record | Scope |
|:--|:--|
| [Latest runtime](../results/agreement_precision_20261112/runtime_audit.json) | Regular wheel with independent row refinement, 73 tests, 11 installed/source hashes and CPU/CUDA examples. |
| [Agreement refinement](../results/agreement_precision_20261112/refinement_report.json) | Full-candidate scans for 37 disputed rows; all corrected paths agree on support and actual consumers. |
| [Boundary-fix runtime](integrity_review_20261111/runtime_audit.json) | Earlier regular wheel, installed/source hashes, dependency check, 51 tests and CPU/CUDA examples. |
| [Historical results audit](integrity_review_20261111/historical_audit.json) | All 201 workers and 54 comparison summaries joined to raw receipts. |
| [Independent PRISM replay](integrity_review_20261111/prism_independent_audit.json) | All 13 actual checkpoints, source data, donors, metrics and clustering checked independently on CPU. |
| [Independent selector audit](integrity_review_20261111/selection_independent_audit.json) | All 33 selector workers, five released replays, saved consumers, exports and automatic decisions. |
| [Source references](integrity_review_20261111/source_reference_audit.json) | Primary papers, source pin dates, official dataset metadata and paired-input hashes. |
| [Fresh CUDA installation](fresh_cuda_20261111.json) | Original isolated environment, device/runtime checks, PyG operations and initial selector wheel. |
| [Complete MERFISH check](real_data_results.json) | Fresh-source 2,378-cell/G254 CPU comparison under both policies. |
| [MERFISH acquisition](source_acquisition.json) | Complete source download and SHA256 identity. |

Use the current structural checker for a Git checkout:

```sh
python -B scripts/check_repository.py
```

Runtime tests and the independent audits serve different purposes. The
structural checker reads local links, syntax, frozen selections and table
counts. Artifact audits require the external data/checkpoint workspace; see
their command examples in the [current review](../docs/REPOSITORY_REVIEW.md).
Raw molecular arrays, checkpoints, wheels and long execution logs are kept
outside the repository.

## Earlier records

The remaining JSON files preserve the original CPU packaging and review
checks. They describe their own source snapshots and test counts. In
particular, the original portable suite passed 21 tests with one optional
fixture skipped; supplying that fixture gave 22 passes. Later selector tests
raised the fresh CUDA suite to 35; the current boundary regressions bring it
to 51. Another 22 independent row-refinement cases bring the current suite to 73.
Historical receipts are retained without rewriting them as current runs.

The `*_packaging_changes.json` files and `package_manifest.json` describe
that earlier packaging snapshot. `scripts/verify_package.py` verifies its old
byte inventory and excludes Git metadata; it is an archival tool, unsuitable
as a pass/fail check of the current checkout. The [reproduction guide](../docs/reproduction.md)
contains the current experiment commands.
