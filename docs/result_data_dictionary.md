# Result data dictionary

This dictionary describes the completed validation/scaling tables. [Frozen settings](../reproduction/settings/) determine selections and job identities; [archived protocols and amendments](evidence/README.md) record the original rules. [Supporting evidence](../results/evidence/) traces the final CSVs. Historical raw records can contain origin paths as data; current [reproduction commands](reproduction.md) use explicit workspace arguments.

## Files and row units

| File | One row means |
|---|---|
| [scaling_runs.csv](../results/scaling_runs.csv) | One planned configuration/method/device/repetition. All 201 workers are retained. |
| [scaling_summary.csv](../results/scaling_summary.csv) | One baseline/factor comparison for one configuration/device, summarized over three matching repetition IDs. There are 54 comparisons, with shared workers across some rows. |
| [second_input_runs.csv](../results/second_input_runs.csv) | One preferred or fallback worker, including the interrupted attempt. Each completed method has one repetition. |
| [scaling_compatibility.csv](../results/scaling_compatibility.csv) | One scaling worker/policy audit. There are 402 rows: original and certified findings for every worker. |
| [second_input_compatibility.csv](../results/second_input_compatibility.csv) | One available method/policy audit, or an explicit incomplete/not-run/resource-exclusion row. Original and certified policies are separate. |
| [discrepancies.csv](../results/discrepancies.csv) | One graph or consumer observation with classification and evidence. Several observations can describe one query or edge; row count is not unique-cell count. |
| Frozen `configurations.json` / `job_plan.json` | One selected `(N,G,k)` input / one planned worker. Selection hashes identify cell/gene/check arrays. |
| Frozen `resource_estimates.csv` | A pre-outcome projected cost, not an observed runtime or peak. |
| [consumer_discrepancy_details.csv](../results/consumer_discrepancy_details.csv) | One affected consumer-output row, keyed by configuration, method, baseline, policy and query. All 162 rows retain their selected IDs and order/set comparison. |
| [consumer_record_refinements.csv](../results/consumer_record_refinements.csv) | One refined consumer observation. All 432 records retain their original classification and use the same seven-field key as the discrepancy join. |
| [worker_attempts.csv](../results/worker_attempts.csv) | One preserved worker attempt. Planned repetitions and retries remain separate; 215 attempts cover scaling and second-input execution. |
| [scaling_attempts.csv](../results/scaling_attempts.csv) | The 201 scaling-only attempt rows from the complete attempt inventory. |
| Audit/scope records | Per-configuration numerical checks and planned-method availability. These do not replace recorded results. |

Reproduced workspace `runs/<tag>/result.json` records worker stages, precision, errors and inventories. `runs/<tag>.process.json` records guard elapsed time, exit/cap status, peaks and suspension. Graph NPZs store directed CSR weights before/after the certificate. Index NPZs preserve mappings, graph metadata, target-observed IDs and actual global consumer selections. Contract/root-check files and optional repetition-0 factor sidecars are diagnostics, outside the required primary output cost.

## Settings, IDs and precision

| Field | Meaning |
|---|---|
| `config_id`, `suite` | Stable selected-input key and `scaling`, `second_xenium`, or `second_merfish` scope. Complete objects/sections and scaling subsets remain separate. |
| `family` | `packed`: native weighted upper-triangle roots with Torch search; `packed_sklearn`: native packed roots/sklearn CPU; `native_full`: native full-root Torch; `factor64`/`factor32`: compact storage/search precision. |
| `device` | Graph/consumer device, `cpu` or `cuda` (device 0 in historical runs). Covariance/factor construction remains CPU in this harness. |
| `repeat`, `tag`, `attempt` | Zero-based planned repetition, artifact identity, and preserved retry identity. Retries are not new planned repetitions. |
| `n`, `g`, `k_spatial`, `k_env`, `k_top` | Selected cell/gene counts, spatial neighbors, stored graph candidates and downstream neighbors. Dimensionless counts; graph/consumer defaults are 30/5. |
| `policy` | Worker primary policy name `certified_identical_centered_outer_terms_v1`; audit rows use `original` or `certified`. Shared-policy agreement is not unchanged-default agreement. |
| `query_id`, `neighbor_id`, `reference_ids` | Positions in the prepared selected AnnData. Consumer global IDs refer to that input, not necessarily full source rows. |
| `query_cell_id`, `neighbor_cell_id`, `cell_ids` | Preserved source string identifiers. Numeric-looking strings do not define row order. |
| `query_source_row`, `source_rows` | Full source-H5AD positions for MERFISH; full extracted-object positions for Xenium. |
| `gene_ids`, `gene_names` | Exact ordered selected genes. Xenium panels are source prefixes, not fitted HVGs. |
| `root_ids`, `pairs`, `observed_ids` | Frozen selected-input positions for at most 34 roots, 2,048 pairs and target-observed selection. Each draw independently resets seed 270927. |
| `precision_input_dtype`, `precision_construction_dtype` | Prepared float64 log layer and float64 construction. This does not claim that the original source file was float64. |
| `precision_representation_dtype`, `precision_search_dtype` | Factor64 uses float64; native Torch and factor32 use float32 nominally. Sklearn internal accumulation is library-dependent. |
| `precision_graph_storage_dtype` | Float32 for all saved graphs. It does not establish matched search arithmetic. |
| `precision_comparison_class` | Declared interpretation for a paired comparison. Native/factor64 differs in search precision; native Torch/factor32 matches nominal float32 representation/search with compact float64 QR fallback. |

`planned_order`, `evidence_block` and `conditional_fallback` describe the frozen plan. `command`, `result_path`, `process_path` and `source_file` are provenance labels; historical paths do not identify installed dependencies. Estimate columns describe pre-run projections, not measurements.

Scaling rows are nested permutation-prefix subsets restored to source order, with statistics recomputed within each reference. They are not biological replicates or complete sections. Coordinate units are unknown. Distances are squared Frobenius differences of log-expression covariance roots, with no asserted physical spatial-distance units. Different panels/references are not interchangeable distance scales.

## Time: seconds

| Field | Boundary |
|---|---|
| `process_wall_seconds` | Guard elapsed from before launch through observed exit: startup, imports, primary work, all diagnostics, reporting/exit and monitor residual. |
| `complete_worker_seconds_before_report` | Worker start through cleanup, before report writing; includes imports/CUDA init and diagnostics, excludes earlier interpreter startup and final exit. |
| `diagnostic_extras_seconds` | Separately timed original-policy consumer/serialization, contract/root/pair/reload checks and optional sidecar persistence. Separate post-worker audit time is not included. |
| `complete_primary_seconds` | Worker elapsed minus measured diagnostic extras. Retains imports/init, primary work, cleanup and unassigned worker overhead. |
| `complete_primary_process_seconds` | **Process wall minus diagnostic extras.** Main paired cost; retains startup/report/exit and polling residual. |
| `compute_primary_seconds` | Worker-primary minus imports/module loading and CUDA initialization. |
| `remaining_worker_overhead_seconds` | Worker elapsed minus additive stages and diagnostics. |
| `startup_report_exit_residual_seconds` | Process wall minus worker-before-report; these components cannot be isolated from this residual. |
| `system_awake_elapsed_seconds` | Guard system-awake interval, not worker CPU time or completed runtime. |
| `estimated_system_suspend_seconds` | Nonnegative wall-minus-awake estimate where the clock is available. |
| `timing_valid_no_detected_suspend` | Original guard flag; unknown is not affirmative validity. |
| `suspension_detected` | Guard invalidity or recorded suspension of at least two seconds. A contradictory true flag does not override recorded suspension. |
| `timing_eligible_for_comparison` | Complete run, affirmative guard validity, no suspension/nonzero exit, and finite positive full/adjusted/worker/compute timings. |
| `timing_exclusion_reason`, `guard_abort_interpretation` | Explicit exclusion and guard-stop interpretation, retaining the original cap reason. |

Adjusted primary timing comes from subtraction in a worker that performed diagnostics. It is **not a directly measured diagnostics-free run**. Cache, retained memory and cleanup context can affect it. Retain full process elapsed alongside it; negative/inconsistent values are reporting failures.

Run fields prefixed `stage_` are additive worker blocks:

| Stage suffix | Included work |
|---|---|
| `imports_and_module_load_seconds` | Imports, bundled prior loading and initial setup; not interpreter launch. |
| `cuda_initialization_seconds` | CUDA init/limit/peak setup/synchronization, or the measured CPU no-CUDA block. |
| `input_selection_and_log_layer_seconds` | Load arrays, select rows/genes, construct AnnData and one float64 log layer. |
| `representation_construction_seconds` | Reference selection, spatial neighbors, statistics and native covariance/root or factors. |
| `graph_search_remap_metadata_seconds` | Search, graph remapping/initial metadata; native packing is included. |
| `equality_rule_seconds` | Certificate construction/application and regenerated metadata. Every primary comparison pays it. |
| `released_consumer_and_target_indexing_seconds` | Released selection, original-ID recovery and expression indexing/averaging as a non-training payload check. |
| `primary_graph_metadata_serialization_seconds` | Shared-policy graph and explicit graph/consumer/index metadata output. |
| `cleanup_seconds` | Release objects, collect garbage and clear/synchronize CUDA cache after diagnostics. |

`diagnostic_` fields identify excluded blocks. `nested_` fields and compact substages are inclusive delegating timers; do not add them to their enclosing stage. Native statistics cannot be cleanly isolated from covariance work by these timers. Medians of stages need not sum to a median total.

## Memory: bytes

Use `MiB=bytes/2^20`, `GiB=bytes/2^30`. Logical storage and disk bytes are not measured process peaks.

| Field | Meaning and limit |
|---|---|
| `peak_rss_bytes` | Guarded process-tree resident working-set observation. Windows samples use the greater of current RSS and peak-working-set counters, sum visible processes, and retain the maximum; child peaks need not coincide. |
| `peak_private_bytes` | Maximum sampled process-tree private commitment, about 20 ms sampling. Short events may be missed. |
| `peak_windows_pagefile_commit_bytes` | Windows commitment high-water accounting, not bytes physically paged to disk. |
| All guarded host peaks | Include imports, original-policy diagnostics, bounded validation and optional sidecars. **Not primary-only peaks.** |
| `torch_primary_peak_allocated_bytes` | Torch live-allocation high water through primary serialization after reset. Excludes external/driver allocations. |
| `torch_primary_peak_reserved_bytes` | Torch reservation including cached blocks. Do not add allocated and reserved. |
| `torch_full_worker_peak_allocated_bytes`, `torch_full_worker_peak_reserved_bytes` | Later boundary after diagnostics, before final cleanup. |
| `gpu_device_used_before_bytes`, `gpu_device_peak_used_bytes` | NVML device-wide values including graphics, driver/context and other processes. WDDM exact per-worker allocation was unavailable; peak-minus-baseline is not exact attribution. |
| `array_<name>_bytes` | Diagnostic array inventory; overlapping/shared arrays must not be summed as independent allocations. |
| `array_unique_live_ref_and_representation_numpy_bytes_after_graph` | Limited deduplicated NumPy snapshot, excluding many process objects/temporaries. |
| `representation_bytes` | Logical factors or native search-feature bytes; full roots/features can share storage. |
| `primary_saved_graph_bytes`, `primary_saved_artifact_bytes` | Compressed graph disk size / graph plus required index metadata. |
| Sidecar bytes | Optional representative factor/model/contract files, separately recorded. |

The 20 GiB host working-set, 24 GiB private and 10 GiB Torch allocator budgets have different scopes. Device allocations outside Torch need not obey its allocator accounting. Threads, TF32, uncontrolled laptop clocks/cache and WDDM limits are recorded in [environment](environment.md).

## Compatibility and discrepancies

| Field family | Meaning |
|---|---|
| Exact-ID fields, `reference_contract_passed` | Reference/source/cell/gene/neighborhood identities and mean/ridge at fixed limits. |
| `mean_max_absolute_difference`, `ridge_absolute_difference` | Differences for common selected-reference statistics; ridge includes off-diagonal entries. |
| `root_max_relative_error`, `root_sample_count`, `float64_root_gate_applied` | Sampled-root comparison to independent float64 SciPy `gesvd`; a float32 root is not a float64-gate pass. |
| `pair_max_absolute_error`, `pair_max_tolerance_ratio`, `pair_precision_bound` | Frozen-pair error, ratio to its fixed precision bound and bound class. Above 1 fails that bound. |
| `nnz_including_zeros`, `stored_zero_edges` | Stored CSR counts, not positive usable-neighbor counts. |
| `support_symmetric_difference`, `exact_support_equal_baseline`, `edge_recall_vs_baseline` | Directed stored-key comparison. Support/recall alone does not prove weight or consumer equality. |
| `matched_weight_max_absolute_difference`, `matched_weight_max_combined_bound_ratio` | Shared-edge differences against combined fixed bounds. |
| `graph_max_absolute_error_vs_svd`, `graph_max_tolerance_ratio` | Saved-edge errors against independent distances. |
| `meaningful_boundary_substitutions` | Disputed memberships not explained by the fixed cutoff-distance bounds. |
| `weak_components` | Weak components of the stored graph, distinct from the zero-dropping usable graph. |
| `consumer_rows_differ`, `consumer_rows_exactly_equal` | Actual ordered output-row differences against the selected same-device baseline. |
| `saved_consumer_replay_passed`, `neighbor_metadata_passed`, `worker_graph_roundtrip_passed` | Released-consumer replay, explicit graph metadata and CSR persistence checks. |
| `sidecar_exact_access_passed` | Available saved-factor mapping/access checks; absence is not a pass. |
| `shared_rule_changes_only_certified_weights` | Support and uncertified weights unchanged; original-policy rows leave it blank. |
| `numerical_graph_compatibility` | Shape/support, finite nonnegative weights, self-exclusion and numerical/cutoff checks. |
| `qualified_compatibility` | Successful worker, identities/statistics/check selections, roots/pairs/graph, persistence, valid released reference and exact ordered consumer agreement. |

Run tables flatten these fields with `original_` and `certified_` prefixes. Check analysis availability as well as results. Same-device CPU anchors prefer packed sklearn where present; CUDA anchors use packed Torch. Qualification does not assert cross-device identity. Distance-equivalent support substitutions can pass numerical checks while differing ordered selections fail exact qualification.

Discrepancy fields retain method/policy, query/neighbor/source/cell identities, stored/selected flags, baseline/method weights, independent distance, exact cutoff, fixed bound, certificate equality and evidence. Blank means unavailable/not applicable, not zero. Classifications distinguish mapping, beyond-bound error, zero behavior, distance-equivalent membership/rank ties and insufficient usable neighbors.

`original_classification` and `original_evidence` preserve frozen audit text. Matched reporting refinements add `refined_classification`, rationale and source; unmatched rows remain unchanged. `is_membership_disagreement`, `is_order_change`, `is_unchanged_context`, `consumer_discrepancy_type`, and 1-based `baseline_rank`/`method_rank` distinguish changed observations from unchanged context logged with an affected row. Refinements do not alter the frozen strict gate. Record counts are not unique-cell counts.

In `consumer_discrepancy_details.csv`, `baseline_neighbor_ids_json` and `method_neighbor_ids_json` contain ordered original-input IDs. `ordered_array_equal` compares their order; `unordered_set_equal` compares membership. JSON fields for changed positions (1-based ranks), removed/added IDs, reordered common IDs and unchanged common IDs explain each row. `existing_independent_swap_bounds_passed` and `membership_replacement_bounds_passed` summarize the recorded independent-distance bounds; blank means not applicable or unavailable. The included IDs and evidence permit checking this reporting arithmetic. Recomputing independent distances needs the acquired input and excluded numerical arrays, so the table alone is not fresh numerical validation.

The exact pair bounds are given in the [numerical contract](numerical_contract.md). Saved float32 graph checks use the float32 bound even for float64 search. Matched-edge/cutoff ratios combine the applicable bounds and are not raw distances.

## Status and paired summaries

| Status | Interpretation |
|---|---|
| `complete` | Completed guarded worker without detected suspension; timing eligibility remains a separate gate. |
| `timing_invalid_suspend` | Completed numerical artifacts, invalid elapsed timing. |
| `interrupted_with_system_suspend` | Guard stopped a suspended worker. Does not prove active-compute timeout; primary timing can be absent. |
| `resource_or_time_limited` | Guard cap without detected suspension; inspect cap reason. |
| `runtime_error`, `consumer_error` | Runtime failure / preserved graph with failed released consumer. Neither is a successful equivalent-output task. |
| `resource_limited_not_run` | Predeclared budget prevented execution. No measured runtime. |
| `not_run`, `conditional_not_run` | Planned/conditional worker not executed. |
| Incomplete-record statuses | `awaiting_process_record`, `artifacts_unavailable_or_worker_running`, `incomplete_result`: no successful timing inferred. |

Preserve status/error text. A completed worker can fail compatibility. A partial guard interval is not completed runtime. Never replace blanks with zero, estimates with measurements, or missing analysis with success.

Summary medians/min/max require all three matching repetitions with valid timing. Raw ratios additionally need those three pairs; qualified ratios also need both methods in every pair to pass against their common same-device shared-policy anchor.

| Summary fields | Meaning |
|---|---|
| `baseline_<metric>_median/min/max`, `compact_<metric>_median/min/max` | Three-complete-pair statistics. Availability fields retain missing/invalid repetition IDs. |
| `raw_complete_speedup`, `qualified_complete_speedup` | Baseline/compact adjusted-complete-process median ratio. Above 1 favors compact. Qualified is blank if the exact compatibility gate fails. |
| `raw_worker_primary_speedup`, `raw_compute_speedup`, `raw_full_process_speedup` and qualified counterparts | Corresponding ratios at their distinct timing boundaries. |
| `paired_complete_ratio_median/min/max` and other `paired_*_ratio_*` | Summaries of matching per-repeat ratios. A median of ratios can differ from a ratio of medians. |
| `raw_<memory>_ratio_baseline_over_compact`, qualified counterpart | Ratios of median RSS/private/Torch allocated/reserved/representation bytes. Above 1 favors compact. Zero denominator yields unavailable, not infinity. |
| `<memory>_bytes_saved_by_compact` | Baseline minus compact median; negative means compact uses more. |
| `compact_complete_runtime_reduction_percent` | `100*(1-compact_median/baseline_median)`; can be negative. |
| `all_three_pairs_certified_compatible` | Both methods satisfy shared-policy exact qualification in all three pairs. |
| `original_policy_all_pairs_exact_consumer_equal`, `original_policy_all_pairs_qualified` | Separate original-policy flags; shared success does not imply them. |
| `best_qualified_baseline_descriptive`, marker | Fastest measured qualified baseline for that row's input/device/factor. All alternatives remain visible. |
| `runtime_direction_descriptive` | Raw faster/slower/equal/unavailable direction, not a compatibility verdict. |

Summary status is `qualified`, `unqualified_compatibility` or `incomplete_or_invalid_paired_repetitions`. Ratios across unlike references/devices/precision classes must not be pooled into a universal speedup.

For figures, separate N/G/k sweeps and CPU/CUDA/precision classes. Keep full-object validation separate from subsets. Use adjusted complete runtime with three-run ranges and retain full wall time. Plot diagnostics-inclusive host peaks, Torch allocated/reserved and device-wide NVML separately. Show slower and nonqualifying rows. Use qualified ratios for equivalent-output claims; ties do not make unequal consumer outputs identical. Historical September measurements have different boundaries and remain separate. The later [CUDA plotting script](../scripts/plot_cuda_validation.py) and [PRISM runner](../scripts/run_prism_workflow.py) generate figures for their separately defined November experiments.
