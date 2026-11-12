# Inputs and provenance

Expression matrices, dense roots and covariances stay outside this folder. The [input guide](../data/README.md) gives acquisition and preparation commands; the [manifests](../data/provenance/) record input identities. The synthetic example is small, while [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md) covers the complete original MERFISH section and its new CPU verification.

## Xenium

The source is [Zenodo record 10712720](https://zenodo.org/records/10712720), titled *Processed snRNA-seq and XENIUM of melanoma metastasis to the brain.*, published 26 February 2024 by **Doron Haviv, Jan Remsik, Adrienne Boire and Dana Pe'er**, DOI [10.5281/zenodo.10712720](https://doi.org/10.5281/zenodo.10712720). The [archived official record](../data/provenance/zenodo_10712720.json) reports [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and a 4,029,209,236-byte `XENIUM_data.h5ad`. Its published MD5 is `44c8044103ca626c05801ba3426b2429`.

Bundled selection files retain source cell/gene identifiers and source-row positions. They record deterministic subset and gene-prefix selections described below; no expression matrix or coordinates are distributed. Dataset credit and licensing refer to that upstream material, not to an invented author list or license for this project's implementation.

The completed phase did **not** locally verify that whole-file MD5. Earlier acquisition read checked HTTP ranges and retained extracted arrays. The phase freshly verified their SHA256 identities. These claims remain separate from any future complete download check.

| Original extracted file | SHA256 |
|---|---|
| X.npy | `5c7bb78621341e296a74d495277c48f581bb1879bca75fc9ca8e79731a181093` |
| metadata.npz | `26a59806a801cbd38a58a99448940ef87f87d37ca583d4f463d50eafbc44c605` |
| coords.npy | `6efdde2abc6255f96c1b5b5856a15b4ab8605c41e0c1640d0b50e0d110eeb6de` |
| type_codes.npy | `ac916c1653ad39d514b559e6b755743b1db0fa0d4f26ff6d95bd3524bc10094d` |

These original extraction hashes are not interchangeable with the later common-metadata prepared-boundary hashes. Use the exact manifest corresponding to the preparation route.

The extracted expression has shape `(74132,243)`, dtype float32, and finite nonnegative integer-valued entries. The source has `cell_type` and `cluster`, but no identified section/specimen field or coordinate-unit annotation. Its one-scope batch label is a computational placeholder. Do not label the complete object a verified tissue section or infer spatial units.

Scaling uses nested deterministic source-row subsets and source-order gene prefixes. The original complete-object comparison retains all cells with G64. The [November CUDA experiment](CUDA_XENIUM_20261111.md) additionally completes the G243 panel using a bounded dense comparator, with sampled numerical validation and remaining consumer differences. It does not execute the resource-excluded original G243 allocator. The source HVG mask remains provenance metadata, not the gene-selection rule for these experiments.

## MERFISH

The source is ENVI's public [st_data.h5ad](https://dp-lab-data-public.s3.amazonaws.com/ENVI/st_data.h5ad), distributed with the [ENVI workflow](https://github.com/dpeerlab/ENVI). The complete local file is 599,645,568 bytes and its freshly verified SHA256 is `5fb27f31971f1cb2b975276187bcd63e6db5ee1eb4d0c67bc8dce680bf893f9a`.

The original complete example retains all 2,378 source rows of `mouse1_slice1` and all 254 genes in source order. The [original-section manifest](../data/provenance/merfish_mouse1_slice1_manifest.json) records the integration input; [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md) describes its separate new CPU review configuration.

The historical second complete section is all source rows with `batch == 'mouse2_slice99'`, preserving source order, matching slice annotation, sample `dataset2_sample5`, 113 FOVs and all 254 genes. Expression is processed fractional nonnegative float64; calling it raw counts would go beyond the inspected provenance. Coordinate units are unspecified.

The linked ENVI software is MIT-licensed, but that alone is not evidence of a dataset redistribution grant. No expression fixture is distributed. Frozen settings retain the required source cell/gene identifiers and source-row selections used to verify the reported inputs. Dataset redistribution terms were not established, and no dataset redistribution license has been assigned by this packaging task.

## Selection and preprocessing

Xenium scaling rows follow `sort(default_rng(20261005).permutation(74132)[:N])`. Gene panels use the first 64, 128 or 243 source genes. Root, pair and target-observed selections each independently reset seed 270927. The recorded selections are included in the reproduction settings.

Workers apply `log1p(float64(X))` once after selection. They do not normalize counts, fit new HVGs or reuse atlas-wide neighborhood/mean/ridge statistics. Source rows and cell names remain separate from selected-input positions. All source cells are observed in these runs; target-observed selection is a separate mask. See the [numerical contract](numerical_contract.md) for the index spaces and the [reproduction guide](reproduction.md) for current commands.
