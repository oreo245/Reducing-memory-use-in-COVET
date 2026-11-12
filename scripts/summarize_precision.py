"""Summarize saved float32/float64 experiments without running benchmarks.

Only Python's standard library is required. The historical experiment constructs
factors in CPU float64, then varies factor storage and search precision. Its
measurements are distinct from the newer automatic-selector CUDA construction.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("factor32", "factor64")
INPUTS = {
    "scaling_runs": "results/scaling_runs.csv",
    "scaling_compatibility": "results/scaling_compatibility.csv",
    "released_runs": "results/cuda_replay_20261111/released_replay.csv",
    "released_compatibility": "results/cuda_replay_20261111/released_compatibility.csv",
}


def canonical_csv(root, relative):
    """Use a Git blob when working-copy changes affect line endings only.

    Hashing an equivalent CRLF working copy would otherwise identify bytes that
    are absent from the published repository. Actual content changes remain
    visible and are read and hashed as working-copy data instead.
    """
    raw = (root / relative).read_bytes()
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "show", f"HEAD:{relative}"],
            capture_output=True, check=False,
        )
        committed = result.stdout if result.returncode == 0 else None
    except OSError:
        committed = None

    def normalize(value):
        return value.replace(b"\r\n", b"\n").replace(b"\r", b"\n")

    equivalent = committed is not None and normalize(raw) == normalize(committed)
    data = committed if equivalent else raw
    identity = {
        "path": relative,
        "content_origin": "HEAD blob" if equivalent else "working copy",
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha1": hashlib.sha1(
            b"blob " + str(len(data)).encode("ascii") + b"\0" + data
        ).hexdigest(),
        "working_copy_byte_identical_to_head": raw == committed,
        "working_copy_equivalent_to_head_ignoring_line_endings": equivalent,
    }
    records = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    return records, identity


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(row, key):
    value = float(row[key])
    require(math.isfinite(value), f"Nonfinite {key} in {row.get('tag', row)}")
    return value


def yes(row, key):
    require(row[key] in ("True", "False"), f"Missing boolean {key}")
    return row[key] == "True"


def stats(values):
    values = list(values)
    require(bool(values), "Cannot summarize an empty sample")
    return {"min": min(values), "median": median(values), "max": max(values)}


def indexed(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        require(key not in result, f"Duplicate identity {key}")
        result[key] = row
    return result


def scaling_summary(runs, compatibility):
    runs = [row for row in runs if row["family"] in FAMILIES]
    audits = indexed(compatibility, ("tag", "policy"))
    paired = defaultdict(dict)
    for row in runs:
        family = row["family"]
        expected_dtype = "float32" if family == "factor32" else "float64"
        require(row["status"] == "complete", f"Incomplete worker {row['tag']}")
        require(yes(row, "timing_eligible_for_comparison"), f"Invalid timing {row['tag']}")
        require(row["precision_input_dtype"] == "float64", "Unexpected input dtype")
        require(row["precision_construction_dtype"] == "float64", "Unexpected construction dtype")
        require(row["precision_representation_dtype"] == expected_dtype, "Unexpected factor dtype")
        require(row["precision_search_dtype"] == expected_dtype, "Unexpected search dtype")
        require(row["precision_graph_storage_dtype"] == "float32", "Unexpected graph dtype")
        key = (row["config_id"], row["device"], row["repeat"])
        require(family not in paired[key], f"Duplicate paired worker {key}/{family}")
        paired[key][family] = row
        audit = audits[(row["tag"], "certified")]
        for metric in ("root_max_relative_error", "pair_max_tolerance_ratio", "graph_max_tolerance_ratio"):
            require(number(row, "certified_" + metric) == number(audit, metric),
                    f"Run/audit disagreement in {row['tag']}/{metric}")
        require(yes(row, "certified_consumer_rows_exactly_equal") == yes(audit, "consumer_rows_exactly_equal"),
                f"Consumer audit disagrees in {row['tag']}")

    require(len(runs) == 120 and len(paired) == 60, "Frozen study must contain 120 workers and 60 matched pairs")
    joint = {"both_exact": 0, "float32_only_exact": 0, "float64_only_exact": 0, "neither_exact": 0}
    groups = defaultdict(lambda: defaultdict(list))
    for (config, device, _repeat), pair in sorted(paired.items()):
        require(set(pair) == set(FAMILIES), f"Missing precision partner for {config}/{device}")
        f32, f64 = (pair[family] for family in FAMILIES)
        for field in ("n", "g", "k_spatial", "k_env", "k_top", "certified_baseline_tag"):
            require(f32[field] == f64[field], f"Unmatched {field} for {config}/{device}")
        exact = tuple(yes(pair[family], "certified_consumer_rows_exactly_equal") for family in FAMILIES)
        label = {(True, True): "both_exact", (True, False): "float32_only_exact",
                 (False, True): "float64_only_exact", (False, False): "neither_exact"}[exact]
        joint[label] += 1
        for family, row in pair.items():
            groups[(config, device)][family].append(row)

    by_family = {}
    for family in FAMILIES:
        selected = [row for row in runs if row["family"] == family]
        selected_audits = [audits[(row["tag"], "certified")] for row in selected]
        by_family[family] = {
            "workers": len(selected),
            "numerical_graph_checks_passed": sum(yes(row, "numerical_graph_compatibility") for row in selected_audits),
            "original_ordered_consumer_exact_workers": sum(yes(row, "original_consumer_rows_exactly_equal") for row in selected),
            "certified_ordered_consumer_exact_workers": sum(yes(row, "certified_consumer_rows_exactly_equal") for row in selected),
            "certified_exact_workers_by_device": {
                device: sum(yes(row, "certified_consumer_rows_exactly_equal") for row in selected if row["device"] == device)
                for device in ("cpu", "cuda")
            },
            "per_worker_maximum_errors": {
                metric: stats(number(row, metric) for row in selected_audits)
                for metric in ("root_max_relative_error", "pair_max_absolute_error", "graph_max_absolute_error_vs_svd")
            },
        }

    def paired_ratios(selected, metric):
        values = []
        for pair in selected:
            denominator = number(pair["factor32"], metric)
            if denominator:
                values.append(number(pair["factor64"], metric) / denominator)
        return stats(values) if values else None

    configurations = []
    for (config, device), families in sorted(groups.items()):
        require(all(len(families[family]) == 3 for family in FAMILIES), "Expected three repeats per precision")
        f32 = families["factor32"][0]
        record = {
            "config_id": config, "device": device,
            "n": int(f32["n"]), "g": int(f32["g"]), "k_spatial": int(f32["k_spatial"]),
            "repeats_per_family": 3,
        }
        metrics = ("complete_primary_process_seconds", "representation_bytes", "peak_rss_bytes",
                   "peak_private_bytes", "torch_primary_peak_allocated_bytes")
        for family in FAMILIES:
            selected = families[family]
            record[family] = {
                metric: stats(number(row, metric) for row in selected)
                for metric in metrics
            }
            record[family]["certified_ordered_consumer_exact_workers"] = sum(
                yes(row, "certified_consumer_rows_exactly_equal") for row in selected
            )
        selected_pairs = [pair for (cfg, dev, _), pair in sorted(paired.items())
                          if cfg == config and dev == device]
        record["paired_float64_over_float32_ratios"] = {
            metric: paired_ratios(selected_pairs, metric) for metric in metrics
        }
        configurations.append(record)

    return {
        "workers": len(runs), "matched_precision_pairs": len(paired),
        "config_device_groups": len(configurations),
        "repetitions_per_config_device_precision": 3,
        "ratio_direction": "float64 / float32; a runtime ratio above 1 means float64 is slower",
        "timing_definition": "complete_primary_process_seconds: guarded process wall time minus recorded diagnostic extras",
        "families": by_family,
        "matched_certified_ordered_consumer_outcomes": joint,
        "paired_ratios_by_device": {
            device: {
                metric: paired_ratios([pair for (_cfg, dev, _rep), pair in sorted(paired.items()) if dev == device], metric)
                for metric in ("complete_primary_process_seconds", "representation_bytes", "peak_rss_bytes",
                               "peak_private_bytes", "torch_primary_peak_allocated_bytes")
            }
            for device in ("cpu", "cuda")
        },
        "configurations": configurations,
    }


def released_summary(runs, compatibility):
    selected = [row for row in runs if row["device"] == "cuda" and row["family"] in FAMILIES]
    require(len(selected) == 2, "Expected two single-run CUDA precision replays")
    audits = indexed(compatibility, ("tag", "policy"))
    by_family = {}
    for row in selected:
        require(yes(row, "timing_eligible") and yes(row, "audit_worker_receipt_matches"), "Invalid released replay")
        require((int(row["n"]), int(row["g"]), int(row["k"])) == (74132, 64, 6), "Unexpected released replay scope")
        audit = audits[(row["tag"], "certified")]
        require(int(row["shared_consumer_differing_rows"]) == int(audit["consumer_rows_differ"]), "Replay consumer audit differs")
        by_family[row["family"]] = {
            "tag": row["tag"],
            "adjusted_primary_process_seconds": number(row, "adjusted_primary_process_seconds"),
            "peak_host_working_set_bytes": int(row["peak_host_working_set_bytes"]),
            "peak_host_private_commit_bytes": int(row["peak_host_private_commit_bytes"]),
            "torch_primary_peak_allocated_bytes": int(row["torch_primary_peak_allocated_bytes"]),
            "shared_consumer_differing_rows": int(row["shared_consumer_differing_rows"]),
            "shared_full_qualification_passed": yes(row, "shared_full_qualification_passed"),
            "shared_numerical_graph_passed": yes(row, "shared_numerical_graph_passed"),
            "sampled_root_max_relative_error": number(audit, "root_max_relative_error"),
            "sampled_pair_max_absolute_error": number(audit, "pair_max_absolute_error"),
            "graph_max_absolute_error_vs_svd": number(audit, "graph_max_absolute_error_vs_svd"),
        }
    return {
        "n": 74132, "g": 64, "k_spatial": 6,
        "repetitions_per_family": 1,
        "timing_interpretation": "Descriptive single observations, not repeated-study speed estimates",
        "families": by_family,
        "float64_over_float32_runtime_ratio": by_family["factor64"]["adjusted_primary_process_seconds"] / by_family["factor32"]["adjusted_primary_process_seconds"],
        "float64_over_float32_torch_peak_ratio": by_family["factor64"]["torch_primary_peak_allocated_bytes"] / by_family["factor32"]["torch_primary_peak_allocated_bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, sources = {}, {}
    for name, relative in INPUTS.items():
        records[name], sources[name] = canonical_csv(args.repository.resolve(), relative)
    report = {
        "schema_version": 1,
        "description": "Aggregation of saved precision experiments; no numerical kernels or new benchmark timings were run",
        "sources": sources,
        "arithmetic": {
            "summarized_experiments": "Original scaling study and released-path replay",
            "input_and_factor_construction": "float64 prepared expression and CPU float64 factor construction",
            "varied_precision": "factor storage and search arithmetic: float32 versus float64",
            "saved_graph_weights": "float32 for both methods",
            "cancellation_handling": "Compact search retains a float64 fallback for cancellation-prone pairs",
            "new_selector_scope": "Not summarized here: its matched dense/compact experiments construct on CUDA in float64 and store/search in float32",
            "public_fit_scope": "CompactCovet.fit casts centered input to its requested dtype before decomposition; its dtype semantics are not the historical adapter's storage-only choice",
        },
        "historical_scaling": scaling_summary(records["scaling_runs"], records["scaling_compatibility"]),
        "released_whole_xenium_single_observations": released_summary(records["released_runs"], records["released_compatibility"]),
        "interpretation_limits": [
            "Numerical root/distance accuracy is distinct from biological prediction accuracy; these precision runs do not establish better biological predictions.",
            "Float64 arithmetic cannot restore precision absent from the prepared source data.",
            "Twice the factor-storage bytes does not imply twice the process memory; host peaks include imports and diagnostic work.",
            "Error summaries aggregate each worker's maximum checked error, not every cell or every possible pair.",
            "Exact consumer counts are observations across repeated fixed configurations, not independent biological samples or a universal success probability.",
            "Float64 reduces arithmetic error but does not guarantee exact neighbor order against a float32 legacy baseline, particularly at ties.",
            "No timings or numerical results in the frozen source tables are rewritten by this summary.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}: 60 matched precision pairs and 2 complete-panel CUDA observations")


if __name__ == "__main__":
    main()
