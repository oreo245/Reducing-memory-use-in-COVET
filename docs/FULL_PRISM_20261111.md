# Released PRISM training comparison — 11 November 2026

This experiment runs the complete released PRISM neural workflow: paired-modality preprocessing, niche-prior construction, spatial graph construction, model training, best-checkpoint reload and inference in evaluation mode, target-protein imputation, and integrated-embedding evaluation. It uses genuine paired spatial RNA/ADT, because the repository's MERFISH and Xenium RNA-only inputs do not include the second registered modality required for PRISM multi-omics training.

## Data and released implementation

The official [PRISM Tutorial 2.1](https://github.com/musg-create/PRISM_Tutorial/tree/bb68591a58f455d0b8be49be6feb94a5633fa24b) uses human lymph-node section S1. The [SpaMosaic public data record](https://zenodo.org/records/12654113) contains its paired RNA and ADT AnnData objects: **3,484 registered locations**, **18,085 input RNA genes**, **31 proteins**, and reference tissue-domain annotations. Only the two S1 ZIP members were downloaded, using 14,799,637 HTTP bytes. Each member's ZIP CRC was verified, and SHA256 digests are recorded. The complete archive's checksum is not asserted after a partial download.

The upstream MIT-licensed PRISM package is checked out outside this repository at commit `bb68591a58f455d0b8be49be6feb94a5633fa24b`, matching the historical packaged prior. Every upstream Python source file is hash-verified before model training; source files are unmodified. This evaluates that pinned release, rather than claiming reproduction of a newer upstream revision or all paper experiments.

## Controlled comparison

The released horizontal-window mask with `missing_width=0.5` withholds ADT at **1,742** locations: the first 50% of locations after sorting the helper's x coordinate (`spatial[:,1]`). This is a fraction of locations rather than half the geometric tissue extent. RNA remains available at all locations. The exact mask and preprocessing are shared across every graph backend and training seed.

- Released preprocessing selects 3,000 RNA HVGs (`seurat_v3`, `min_cells=10`), normalizes each RNA/ADT row to 10,000, and applies `log1p`.
- The prior uses the same explicit 64 RNA HVGs in every backend, selected from the upstream full-feature HVG ranking. Neural training retains all 3,000 RNA HVGs and 31 proteins.
- Native uses released `compute_covet` and `compute_aot`. Dense uses the selector's independently reconstructed covariance/eigendecomposition and weighted upper features. Compact uses low-rank factors. Automatic mode measures feasible backend pilot costs and selects a representation.
- The primary comparison uses float32 representation storage and AOT search for native, dense, compact, and auto, while common expression/statistics use float64. Native roots are constructed with the released CPU code; selected representations are constructed on CUDA, with cancellation-prone compact pairs evaluated in float64. These arithmetic differences remain part of the measured implementation effect. Float64 graph controls can be requested separately with `--dtype float64`.
- All variants retain the complete `n-1` environment graph before the same explicit certified-zero policy and released sparse consumer. Keeping every environment neighbor follows the tutorial and ensures every query can select five observed ADT donors. The shared zero amendment is external to the unchanged upstream source and is reported separately; no stored S1 edge was changed by it.
- The spatial graph uses the released radius 1.5 rule. Every model uses the released `[512,32]` hidden dimensions, five observed target donors, Adam at `1e-3`, center dropout 0.1, no spatial noise, and interaction PCA with 16 components. Checkpoints are selected by the released weighted training objective: RNA terms use all RNA-observed locations, while ADT terms use observed target rows.
- Matched training seeds control initialization and dropout. Sparse CUDA kernels can still be nondeterministic, so matched seeds are not presented as a guarantee of bitwise equality.

A same-backend, same-seed native repeat uses a separate artifact suffix and result directory. Its held-out prediction difference provides one empirical reference for CUDA run-to-run variation, rather than estimating a complete noise distribution or a significance threshold. Differences between graph variants are reported alongside this repeat; matched seeds alone do not isolate a causal graph effect.

In this S1 run, all four implementations selected exactly the same **17,420 ordered observed-target donor IDs** (3,484 locations × five donors). The released model uses these IDs after prior selection, rather than the distance weights. Its source features, masked target features, spatial graphs, and context inputs therefore agree across variants. Any remaining training-output differences here are run-to-run numerical variation; they cannot establish a factorization-induced biological effect. This result does not imply equivalent donor choices on Xenium or every dataset.

Recent AnnData versions coerce row masks in `obsm` to `(N,1)`, while this release expects `(N,)`. The runner normalizes that shape at the existing mask API boundary. It does not change mask values, model equations, loss, or optimizer.

## Held-out evaluation and leakage prevention

Before training, every held-out ADT row is set to zero. The target passed to training has no raw object, truth layer, protein PCA, or other stored target measurements. The held-out truth is kept in a separate artifact, never supplied to the model. Every context donor is checked against the observed target set. Held-out protein values are not used for early stopping, hyperparameter selection, or checkpoint selection.

Primary imputation metrics are RMSE, MAE, mean per-protein Pearson correlation, and mean per-protein Spearman correlation across the 1,742 held-out locations. Evaluation is in **log1p library-size-normalized ADT space**. Raw count prediction is not claimed: converting predictions to raw counts using known held-out totals would require information absent from an actually missing modality. Constant-feature correlations are reported as undefined rather than zero.

Two observed-only baselines give these metrics context: the global observed ADT mean, and the mean ADT profile of the five observed donors selected by the model's prior. Integrated embeddings are reduced to 30 principal components in float64 and clustered by a tied-covariance Gaussian mixture (`n_init=5`, `reg_covar=1e-6`) with the known number of reference domains; ARI/NMI measure tissue-domain recovery across all and held-out locations. Float64 PCA avoids ill-conditioned covariance estimates from correlated float32 interaction features. This is an explicitly documented sklearn clustering evaluation, not the R `mclust` plotting helper.

Outputs include graph/consumer agreement, completed epoch counts, best training loss, training-plus-inference time, CUDA peak allocated memory, per-protein metrics, paired differences against native, predictions, embeddings, spatial-domain assignments, and checkpoint hashes. RNA-only Xenium graph benchmarks remain a separate scale and numerical-compatibility test; they do not establish multi-omics imputation accuracy.

Measured graph construction-plus-search times for this single complete S1 graph were native **5.57 s**, independent dense **9.82 s**, compact **1.74 s**, and automatic **2.45 s**. Automatic mode chose compact; its reported time includes pilot overhead. These are one-run observations, with float32 search/storage, 64 prior features, six spatial neighbors, and all `n-1` candidates retained. Timings passed the Windows unbiased-clock suspension check; the process requested idle-sleep prevention only while running.

## Full-model results

**All 12 primary workflows and one native same-seed repeat completed successfully on the fresh CUDA environment.** Each used the released 1,000-epoch maximum and observed-loss early stopping (`min_epochs=50`, `patience=20`). Primary runs stopped after 209–421 epochs; these are complete early-stopped training runs. Every prediction was finite, every Gaussian-mixture evaluation converged, and every recorded timing passed the suspension check.

The table summarizes seeds 2024, 2025, and 2026. RMSE uncertainty is the sample standard deviation over the three runs; PCC/SPCC and ARI are means. Values describe this dataset and evaluation protocol, rather than paper-wide accuracy.

| Prior backend | Held-out ADT RMSE ↓ | Mean protein PCC ↑ | Mean protein SPCC ↑ | Domain ARI ↑ | Mean training + inference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native release | 0.5204 ± 0.0134 | 0.5062 | 0.4762 | 0.2093 | 47.50 s |
| Independent dense | 0.5110 ± 0.0053 | 0.5021 | 0.4714 | 0.2136 | 41.57 s |
| Compact | 0.5080 ± 0.0062 | 0.5123 | 0.4691 | 0.2169 | 39.86 s |
| Automatic → compact | 0.5222 ± 0.0080 | 0.5020 | 0.4707 | 0.2092 | 41.79 s |

![Full PRISM held-out ADT accuracy and training time across all three seeds](../results/prism_workflow_20261111/comparison.png)

Points show the three training seeds; dark horizontal lines mark means and vertical spans show the observed range. These are descriptive run summaries. The dashed line and amber marks are observed-only baselines.

The observed global-mean baseline has held-out RMSE **0.5961**. The five-observed-donor mean has RMSE **0.5810**, PCC **0.3787**, and SPCC **0.3281**. Every primary trained model improves on both baselines in held-out RMSE. Peak PyTorch-allocated CUDA memory during training was approximately **648 MiB**; this excludes driver/context/other-application memory.

**These rows do not establish a biological-accuracy ranking among backends.** All four methods feed the model the same ordered donors and the same RNA, masked ADT, and spatial graphs. The native 2024 repeat changed held-out RMSE from **0.5088** to **0.5207**, PCC from **0.5156** to **0.4782**, and its stopping epoch from **349** to **222** despite unchanged mathematical inputs and seed. The repeat's predictions differed from the original predictions by RMSE **0.1736** in normalized ADT space; this is a prediction-to-prediction comparison, distinct from error against biological truth. The [repeat validation record](../results/prism_workflow_20261111/cuda_repeat_validation.json) provides the unrounded values. This independently demonstrates run-to-run CUDA variability and early-stop sensitivity. Training-time differences above reflect different stopping epochs, so no neural-training speedup is attributed to the prior representation.

![Held-out spatial CD3E measurements and full-model predictions on a shared color scale](../results/prism_workflow_20261111/heldout_CD3E.png)

CD3E is the representative feature used in the original tutorial. This fixed seed-2024 illustration shows all 1,742 held-out locations with one shared color scale; quantitative evaluation covers all 31 proteins.

Detailed seed, feature, and graph evidence is stored in [`results/prism_workflow_20261111`](../results/prism_workflow_20261111/). The final reproducible [input audit](../results/prism_workflow_20261111/input_audit.json) passes **18 checks**, expanding the initial 16-check preparation review with exact context shape and mask-window identity. The [workflow audit](../results/prism_workflow_20261111/workflow_audit.json) passes **25 artifact checks for each of 13 runs**, plus unchanged upstream source/license and recorded runtime-protocol checks. It independently recomputes held-out RMSE from saved predictions and verifies actual 3,000-RNA/31-ADT checkpoint weight shapes, rather than relying on graph-only outputs. Predictions, embeddings, spatial-domain assignments, and model checkpoints remain in the external work directory. Prediction/embedding archives and checkpoints have SHA256 digests in each published run record.

Both figures are also available as [comparison PDF](../results/prism_workflow_20261111/comparison.pdf) and [spatial CD3E PDF](../results/prism_workflow_20261111/heldout_CD3E.pdf), with TrueType fonts, alongside PNG and SVG versions.

The later [independent CPU replay](../verification/integrity_review_20261111/prism_independent_audit.json)
loads all 13 actual checkpoints and reproduces their saved CUDA predictions
at `rtol=1e-4, atol=1e-5` (maximum absolute difference `1.7643e-5`). It also
recomputes every reported held-out/per-protein metric, observed-only baseline,
domain assignment and summary statistic, and checks original data, masks and
donor selection. The [portable auditor](../scripts/audit_prism_integrity.py)
requires the external data/checkpoint archive. This is inference replay, with
explicit CPU/CUDA and PCA tolerances; no models were retrained for the review.

## Reproduction

Download the official data and unchanged pinned model outside the source checkout:

```bash
python scripts/prepare_prism_workflow.py --destination ../Project/prism_workflow_20261111
```

Run using the [fresh CUDA environment](FRESH_CUDA_20261111.md), including PyG, its matching CUDA extensions, and `scikit-misc` for released Seurat-v3 preprocessing. The `--phase` option supports `prepare`, `graphs`, `train`, and `compare` for coordinated resource scheduling:

```bash
python scripts/run_prism_workflow.py \
  --data ../Project/prism_workflow_20261111 \
  --work ../Project/prism_workflow_20261111/run \
  --output results/prism_workflow_20261111 \
  --device cuda:0 --dtype float32 --variants native dense compact auto \
  --seeds 2024 2025 2026 --epochs 1000 --min-epochs 50 --patience 20
```

Run the same-seed control into its own directory, then refresh the comparison to include it:

```bash
python scripts/run_prism_workflow.py \
  --data ../Project/prism_workflow_20261111 \
  --work ../Project/prism_workflow_20261111/run \
  --output results/prism_workflow_20261111/repeat_validation \
  --phase train --device cuda:0 --dtype float32 \
  --variants native --seeds 2024 --run-tag repeat \
  --epochs 1000 --min-epochs 50 --patience 20

python scripts/run_prism_workflow.py \
  --data ../Project/prism_workflow_20261111 \
  --work ../Project/prism_workflow_20261111/run \
  --output results/prism_workflow_20261111 --phase compare

python scripts/prism_training_audit.py \
  --work ../Project/prism_workflow_20261111/run \
  --results results/prism_workflow_20261111
```

On Windows, invoke the fresh environment's `Scripts/python.exe` and use Windows paths. Data, model source, checkpoints, embeddings, and predicted arrays stay outside the repository. Compact CSV/JSON evidence and figures are retained under `results/prism_workflow_20261111/`.
