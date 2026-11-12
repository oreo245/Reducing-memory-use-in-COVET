"""Explain archived whole-Xenium rank disagreements using independent CPU SVD.

Checks the union of rows whose retained graph support or ordered PRISM donors
differs between the archived bounded-dense and compact CUDA runs. It is a
targeted diagnostic, not a new timing run or an exhaustive cutoff oracle.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def diagnose(archive, *, threads):
    import numpy as np
    import psutil
    import scipy
    from scipy import linalg, sparse
    from sklearn.neighbors import kneighbors_graph
    from threadpoolctl import threadpool_limits

    import covet_compact.core as core
    import prism_zero_contract as zero_contract

    process = psutil.Process()
    try:
        process.cpu_affinity(process.cpu_affinity()[:threads])
    except (AttributeError, OSError, NotImplementedError):
        pass
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Only archived graph-support disagreement rows and ordered-consumer "
            "disagreement rows. Independent float64 SciPy thin-SVD roots for "
            "their queries and the union of their retained candidates. This "
            "does not scan omitted candidates or certify every full-input cutoff."
        ),
        "runtime": {
            "python": platform.python_version(), "platform": platform.system(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "compact_covet": importlib.metadata.version("compact-covet"),
            "device": "CPU; no CUDA calls or timed workers", "threads": threads,
        },
        "source_sha256": {
            "scripts/diagnose_agreement.py": sha256(Path(__file__)),
            "covet_compact/core.py": sha256(Path(core.__file__)),
            "prism_zero_contract.py": sha256(Path(zero_contract.__file__)),
        },
        "artifacts": {}, "checks": {}, "panels": {},
    }

    def record(relative):
        path = archive / relative
        report["artifacts"][relative] = {
            "sha256": sha256(path), "bytes": path.stat().st_size,
        }
        return path

    with threadpool_limits(threads):
        raw = np.load(record("data/xenium_scaling/X.npy"), mmap_mode="r")
        rows = np.load(record("settings/selections/xenium_rows_n74132.npy"))
        with np.load(record("data/xenium_scaling/metadata.npz")) as metadata:
            coordinates = metadata["coords"][rows]
            batches = metadata["batches"][rows]
        # Use the archived batch-aware self-excluding spatial-neighbor rule.
        # The published configuration has k=6 and every batch exceeds k.
        neighbors = np.empty((len(rows), 6), dtype=np.int64)
        for batch in np.unique(batches):
            ids = np.flatnonzero(batches == batch)
            if len(ids) <= 6:
                raise ValueError("Archived batch must contain more than six cells")
            local = kneighbors_graph(
                coordinates[ids], n_neighbors=6, mode="connectivity", n_jobs=threads,
            ).tocoo().col.reshape(len(ids), 6)
            neighbors[ids] = ids[local]
        report["spatial_neighbors"] = {
            "shape": list(neighbors.shape),
            "sha256_contiguous_bytes": hashlib.sha256(neighbors.tobytes()).hexdigest(),
        }

        for g in (64, 243):
            genes = np.load(record(f"settings/selections/xenium_genes_g{g:03d}.npy"))
            expression = np.log1p(np.asarray(raw[np.ix_(rows, genes)], dtype=np.float64))
            expression_sha = hashlib.sha256(expression.tobytes()).hexdigest()
            # Independently derive the shared ridge from row sums. Compact
            # probes below also obtain the package's chunked statistic.
            mean = expression.mean(axis=0, dtype=np.float64)
            sums = expression.sum(axis=1, dtype=np.float64)
            alpha = 1e-5 * np.sum(
                (sums[neighbors] - mean.sum()) ** 2, dtype=np.float64,
            ) / (len(expression) * g * g * 5)
            groups = zero_contract.certified_groups(expression, neighbors, mean)
            values, counts = np.unique(groups, return_counts=True)
            nontrivial_groups = [
                np.flatnonzero(groups == group).tolist()
                for group in values[counts > 1]
            ]
            graphs, consumers = {}, {}
            for mode in ("dense", "compact", "auto"):
                directory = f"selection_runs/second_xenium_g064__g{g}__{mode}__float32__cuda__r0"
                result = json.loads(record(directory + "/result.json").read_text())
                if expression_sha != result["input_identity"]["expression_sha256_contiguous_bytes"]:
                    raise ValueError(f"Original expression identity mismatch: G{g} {mode}")
                graphs[mode] = sparse.load_npz(record(directory + "/graph.npz"))
                consumers[mode] = np.load(record(directory + "/consumer.npy"))
            report["checks"][f"g{g}_original_expression_identity_matches_all_three_modes"] = True
            dense, compact = graphs["dense"], graphs["compact"]
            consumer_queries = np.flatnonzero(np.any(
                consumers["dense"] != consumers["compact"], axis=1,
            )).tolist()
            support_queries = []
            for i in range(len(expression)):
                a = dense.indices[dense.indptr[i]:dense.indptr[i + 1]]
                b = compact.indices[compact.indptr[i]:compact.indptr[i + 1]]
                if not np.array_equal(a, b):
                    support_queries.append(i)
            query_ids = sorted(set(consumer_queries + support_queries))
            root_ids = set(query_ids)
            for q in query_ids:
                for matrix in graphs.values():
                    root_ids.update(matrix.indices[matrix.indptr[q]:matrix.indptr[q + 1]].tolist())

            roots, covariances, direct_terms = {}, {}, {}
            base = np.sqrt(alpha) * np.eye(g)
            for i in sorted(root_ids):
                centered = expression[neighbors[i]] - mean
                local = centered / np.sqrt(5)
                _, singular, vh = linalg.svd(local, full_matrices=False, lapack_driver="gesvd")
                roots[i] = base + (
                    vh.T * (np.sqrt(singular**2 + alpha) - np.sqrt(alpha))
                ) @ vh
                covariances[i] = local.T @ local
                direct_terms[i] = b"".join(sorted(row.tobytes() for row in centered))

            package_mean, package_alpha = core.global_statistics(expression, neighbors)
            if not np.array_equal(mean, package_mean):
                raise ValueError("Independent and package reference means disagree")
            panel = {
                "expression_sha256": expression_sha, "alpha": float(alpha),
                "package_alpha": float(package_alpha),
                "ridge_absolute_difference": float(abs(alpha - package_alpha)),
                "consumer_queries": consumer_queries, "support_queries": support_queries,
                "independent_root_count": len(roots),
                "nontrivial_certified_groups": nontrivial_groups, "queries": [],
            }
            genuine_winners, probe64_winners, probe32_winners = [], [], []
            unequal_count = 0
            for q in query_ids:
                weights = {
                    mode: {
                        int(i): float(d)
                        for i, d in zip(
                            matrix.indices[matrix.indptr[q]:matrix.indptr[q + 1]],
                            matrix.data[matrix.indptr[q]:matrix.indptr[q + 1]],
                        )
                    }
                    for mode, matrix in graphs.items()
                }
                candidates = sorted(set().union(*(set(w) for w in weights.values())))
                independent = {
                    i: float(np.sum((roots[q] - roots[i]) ** 2)) for i in candidates
                }
                disputed = set(weights["dense"]) ^ set(weights["compact"])
                if q in consumer_queries:
                    for a, b in zip(consumers["dense"][q], consumers["compact"][q]):
                        if a != b:
                            disputed.update((int(a), int(b)))
                disputed = sorted(disputed)
                comparisons = []
                for offset, a in enumerate(disputed):
                    for b in disputed[offset + 1:]:
                        equal = bool(groups[a] == groups[b])
                        pair = {
                            "donor_a": a, "donor_b": b,
                            "same_neighbor_ids_set": bool(np.array_equal(
                                np.sort(neighbors[a]), np.sort(neighbors[b]),
                            )),
                            "same_centered_expression_terms_exact": direct_terms[a] == direct_terms[b],
                            "same_certified_group": equal,
                            "donor_a_group_members": np.flatnonzero(groups == groups[a]).tolist(),
                            "donor_b_group_members": np.flatnonzero(groups == groups[b]).tolist(),
                            "max_covariance_absolute_difference": float(np.max(np.abs(
                                covariances[a] - covariances[b],
                            ))),
                            "root_relative_difference": float(linalg.norm(
                                roots[a] - roots[b],
                            ) / linalg.norm(roots[a])),
                            "oracle_distance_a": independent[a],
                            "oracle_distance_b": independent[b],
                            "oracle_gap_b_minus_a": independent[b] - independent[a],
                            "dense_weights": [weights["dense"].get(a), weights["dense"].get(b)],
                            "compact_weights": [weights["compact"].get(a), weights["compact"].get(b)],
                        }
                        comparisons.append(pair)
                        if not equal:
                            unequal_count += 1
                            oracle_winner = a if independent[a] < independent[b] else b
                            wa, wb = pair["dense_weights"]
                            dense_winner = (a if wb is None else b if wa is None
                                            else a if wa < wb else b)
                            genuine_winners.append(oracle_winner == dense_winner)
                local = (expression[neighbors[[q] + disputed]] - mean) / np.sqrt(5)
                factors = core.compact_factors(local, package_alpha)
                pairs = np.asarray([[0, i + 1] for i in range(len(disputed))], dtype=np.int64)
                probe64 = core.pair_distances(factors, pairs, accumulation="float64")
                probe32 = core.pair_distances(factors.astype(np.float32), pairs, accumulation="float64")
                positions = {donor: i for i, donor in enumerate(disputed)}
                for pair in comparisons:
                    if not pair["same_certified_group"]:
                        a, b = positions[pair["donor_a"]], positions[pair["donor_b"]]
                        expected = np.sign(pair["oracle_distance_a"] - pair["oracle_distance_b"])
                        probe64_winners.append(bool(np.sign(probe64[a] - probe64[b]) == expected))
                        probe32_winners.append(bool(np.sign(probe32[a] - probe32[b]) == expected))
                panel["queries"].append({
                    "query": q,
                    "query_group_members": np.flatnonzero(groups == groups[q]).tolist(),
                    "consumer_dense": consumers["dense"][q].tolist(),
                    "consumer_compact": consumers["compact"][q].tolist(),
                    "support_dense_only": sorted(set(weights["dense"]) - set(weights["compact"])),
                    "support_compact_only": sorted(set(weights["compact"]) - set(weights["dense"])),
                    "disputed_donors": disputed, "comparisons": comparisons,
                    "independent_compact_cpu_probes": {
                        "construction": "NumPy float64 Gram factors from original expression; not archived CUDA factor matrices",
                        "distance_accumulation": "float64; stable fallback as needed",
                        "donors": disputed,
                        "factor64_distances": probe64.tolist(),
                        "factor32_distances": probe32.tolist(),
                    },
                    "all_retained_candidate_weights": [
                        {"id": i, "oracle": independent[i],
                         "dense": weights["dense"].get(i), "compact": weights["compact"].get(i)}
                        for i in sorted(candidates, key=independent.get)
                    ],
                })
            report["checks"][f"g{g}_dense_winner_matches_oracle_on_all_genuinely_unequal_disputed_pairs"] = all(genuine_winners)
            report["checks"][f"g{g}_rebuilt_factor64_f64_accumulation_matches_oracle_disputed_pair_ordering"] = all(probe64_winners)
            report["checks"][f"g{g}_rebuilt_factor32_f64_accumulation_matches_oracle_disputed_pair_ordering"] = all(probe32_winners)
            report["checks"][f"g{g}_genuinely_unequal_disputed_pairs"] = unequal_count
            report["panels"][str(g)] = panel
            print(json.dumps({"genes": g, "queries": len(query_ids),
                              "independent_roots": len(roots),
                              "genuinely_unequal_disputed_pairs": unequal_count}), flush=True)
    panels = list(report["panels"].values())
    report["summary"] = {
        "consumer_disagreement_rows": sum(len(p["consumer_queries"]) for p in panels),
        "support_disagreement_rows": sum(len(p["support_queries"]) for p in panels),
        "independent_root_count": sum(p["independent_root_count"] for p in panels),
        "diagnosed_query_rows": sum(len(p["queries"]) for p in panels),
        "certified_equal_disputed_pairs": sum(
            pair["same_certified_group"] for p in panels
            for q in p["queries"] for pair in q["comparisons"]
        ),
        "genuinely_unequal_disputed_pairs": sum(
            not pair["same_certified_group"] for p in panels
            for q in p["queries"] for pair in q["comparisons"]
        ),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="Prepared 2026-11-11 CUDA extension archive with raw arrays and six whole-input runs")
    parser.add_argument("--output", type=Path, required=True, help="New diagnostic JSON file; existing files are refused")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists():
        parser.error("--output already exists; choose a new file")
    report = diagnose(args.archive.resolve(), threads=args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
