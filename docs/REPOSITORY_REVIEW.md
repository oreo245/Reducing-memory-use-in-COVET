# Independent project review

Reviewed 11 November 2026 against the supplied proposal, current source,
published results and external raw experiment artifacts.

The subsequent [agreement and precision follow-up](AGREEMENT_AND_PRECISION.md)
resolves the observed Xenium support and consumer differences with an optional
independent float64 row postprocess. It checks all candidates for 37 disputed
rows and passes 73 installed-package tests. The original fast-path outcomes
and earlier 51-test wheel below retain their own scope and receipts.

**The proposal-sized investigation is mainly finished.** Its three aims,
fresh CUDA setup, complete Xenium runs, automatic selection and paired-data
PRISM training have evidence. This review found three API bugs and several
stale descriptions, which are corrected. No fabricated benchmark or training
measurements were found in the records checked below. Finite checks cannot
establish that every input and every future execution is correct.

## Corrections

| Issue | Current behavior |
|:--|:--|
| Legacy adapter requested k neighbors from only k references while excluding self. | Requires at least three observed references and caps spatial k at reference count minus one. |
| A batch containing exactly k cells passed upstream's small-batch check. | Both adapters apply the configured global fallback, or raise clearly when fallback is disabled. Valid k+1 batches retain within-batch neighbors. |
| Core/legacy fitting accepted integer factor storage and silently truncated values. | Rejects storage dtypes other than float32/float64 before construction. |
| Some guides still said PRISM training or full-panel Xenium had not run. | Historical scope is explicit and the later completed experiments are linked. |
| Proposal bibliography labels COVET as “Nature News” and dates PRISM to 1 January. | [Sources](sources.md) records Nature Biotechnology and PRISM's actual 5 February 2026 posting date. The supplied PDF itself is preserved. |

The new [reference-boundary tests](../tests/test_reference_boundaries.py) cover
these API cases with independent covariance checks, observed-reference ID
mapping and valid/invalid batch sizes. No vendored source was changed.
The measured experiment references and batches exceed the repaired boundaries,
so these fixes do not change their calculations. Historical measured-code
hashes remain historical; the current wheel has a separate receipt.

## Evidence checked

- **Original study:** all 201 raw worker/process records, 402 compatibility rows
  and 54 three-repeat summaries reconcile. All headline counts and qualified
  timing ratios reproduce: 44 qualifying comparisons, 39 faster and five slower.
  The [independent auditor](../scripts/audit_historical_integrity.py) checks
  39,846 recorded identities and arithmetic assertions. Its receipt uses the
  published CSV bytes, preserving unrelated local line-ending changes.
- **New selector and Xenium study:** raw worker/guard identities, graph CSR
  arrays, actual consumer selections, five released-worker hashes, timing
  medians and all 11 automatic choices were independently checked. Remaining
  whole-input neighbor differences reproduce; they were not removed or
  reclassified as exact agreement. The [selector auditor](../scripts/audit_selection_integrity.py)
  imports neither the selector nor its benchmark/export code.
- **PRISM:** all 13 saved checkpoints reproduce saved CUDA predictions through
  independent CPU inference. Maximum absolute prediction difference is
  1.765e-5. Held-out scalar/per-protein metrics, observed-only baselines,
  paired differences, domain clustering and 64 summary cells recompute.
  Original RNA/ADT checksums, masks, observed-only donors, gene selection and
  preprocessing were checked independently. The
  [CPU replay script](../scripts/audit_prism_integrity.py) records numerical
  tolerances; PCA can differ slightly across BLAS thread settings.
- **Boundary-fix installation:** a regular wheel built from the corrected source
  passes **51 tests** in **6.86 seconds**, with no skips, including three CUDA
  selector tests and the external archived-graph fixture. All ten checked
  module imports resolve to the installed package and match source hashes.
  `pip check` passes. CPU/CUDA synthetic CSR arrays and consumer arrays match
  exactly. There are 28 upstream AnnData/Pandas deprecation warnings.
- **References:** official publisher/preprint metadata, the pinned Git object,
  both Zenodo records and downloaded S1 member hashes agree with the corrected
  [source-reference receipt](../verification/integrity_review_20261111/source_reference_audit.json).

Small receipts are in [verification/integrity_review_20261111/](../verification/integrity_review_20261111/).
They distinguish checks of recorded evidence from new computation. This review
replays inference and arithmetic; it does not retrain models or rerun the timed
scaling grid.

## Remaining scientific limits

1. **Unrefined neighbors differ on complete Xenium inputs.** The new compact
   and automatic runs differ from bounded dense on one consumer query at G64
   and four at G243. Released CUDA replays also retain differences. A universal
   drop-in equivalence claim would be incorrect. The subsequent optional
   refinement closes these observed disagreements under its declared policy.
2. **G243 lacks an all-query numerical oracle.** Default validation samples
   numerical outputs; the follow-up additionally scans all candidates for ten
   disputed G243 rows. The original native allocator remains excluded by the
   20 GiB host guard. Bounded dense execution does not establish that it fits.
3. **Biological scope is one paired section.** Three training seeds and one
   same-seed control establish the reported S1 result. Identical model inputs
   and CUDA variation prevent ranking backend prediction accuracy. Other
   datasets, missingness patterns and the dual-missingness workflow would
   extend this investigation.
4. **Automatic selection has two candidates.** Its pilot includes overhead
   and is an estimate. It does not guarantee the fastest released method or
   exact consumer agreement on every dataset.

These boundaries are reported results or possible follow-up investigations,
not concealed successful tests. A final course report/presentation should use
these conclusions; compliance with any separate submission rubric was not
established from the proposal alone.

## Reproduce the checks

Install the package and use a new output path for each receipt:

```sh
python -m pytest tests -q -p no:cacheprovider
python -B scripts/check_repository.py
python scripts/audit_historical_integrity.py --archive /path/to/validation_scaling_2026-10-05 --output /new/path/historical.json
python scripts/audit_selection_integrity.py --archive /path/to/cuda_extension_2026-11-11 --output /new/path/selection.json
python scripts/audit_prism_integrity.py --archive /path/to/prism_workflow_20261111 --upstream /path/to/PRISM_Tutorial --output /new/path/prism.json
```

The independent artifact scripts require the external raw workspaces; they
cannot reconstruct unpublished arrays from the compact JSON receipts alone.

The README now follows a shorter research-code layout with an overview,
installation, example, results and code map. The documentation index groups
usage and experiment reports. The upload checklist and root notices page were
removed; ordinary source credits and the original bundled MIT license remain.
