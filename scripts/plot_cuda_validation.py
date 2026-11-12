"""Render CUDA selector evidence with strict record/repetition validation.

Run after numerical work has finished. Uses only supplied comparisons.json and
runs.json; does not execute benchmarks or import Torch. Main panels require
three eligible repeats of dense, compact and auto for each declared regime.

Example:
    python scripts/plot_cuda_validation.py --output-dir docs/assets
    python scripts/plot_cuda_validation.py --output-dir docs/assets --include-whole-input
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics


PACKAGE = Path(__file__).resolve().parents[1]
REGIMES = ((2048, 243, 6), (2048, 128, 48), (2048, 64, 96))
MODES = ("dense", "compact", "auto")
LABELS = {"dense": "Bounded dense", "compact": "Compact", "auto": "Auto"}
COLORS = {"dense": "#8fa1ad", "compact": "#24877f", "auto": "#183447"}
NAVY, MUTED, GRID = "#183447", "#526777", "#dce6e6"


def load_records(directory):
    files = {name: directory / f"{name}.json" for name in ("comparisons", "runs")}
    records, hashes = {}, {}
    for name, path in files.items():
        payload = path.read_bytes()
        rows = json.loads(payload)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"{path}: expected a list of record objects")
        records[name] = rows
        label = path.resolve()
        if label.is_relative_to(PACKAGE):
            label = label.relative_to(PACKAGE)
        hashes[name] = {"path": label.as_posix(), "sha256": hashlib.sha256(payload).hexdigest(),
                        "records": len(rows)}
    run_index = {}
    for row in records["runs"]:
        tag = row.get("tag")
        if not isinstance(tag, str) or tag in run_index:
            raise ValueError(f"Missing or duplicate run tag: {tag!r}")
        run_index[tag] = row
    comparison_tags = [row.get("tag") for row in records["comparisons"]]
    if len(set(comparison_tags)) != len(comparison_tags):
        raise ValueError("comparisons.json contains duplicate tags")
    return records["comparisons"], run_index, hashes


def positive(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{description}: expected a positive finite number, got {value!r}")
    return float(value)


def collect_regime(comparisons, run_index, regime, expected_repeats):
    n, g, k = regime
    groups = {mode: {} for mode in MODES}
    ignored = []
    for comparison in comparisons:
        if ((comparison.get("n"), comparison.get("g"), comparison.get("k")) != regime
                or comparison.get("device") != "cuda" or comparison.get("dtype") != "float32"):
            continue
        tag, mode = comparison.get("tag"), comparison.get("mode")
        if mode not in MODES:
            raise ValueError(f"{tag}: unsupported mode {mode!r}")
        if comparison.get("timing_eligible") is not True:
            ignored.append(tag)
            continue
        if tag not in run_index:
            raise ValueError(f"{tag}: comparison has no corresponding run")
        run = run_index[tag]
        if run.get("status") != "complete" or run.get("timing_eligible") is not True:
            raise ValueError(f"{tag}: comparison eligible but run incomplete/ineligible")
        config = run.get("configuration", {})
        if tuple(config.get(key) for key in ("n", "g", "k")) != regime:
            raise ValueError(f"{tag}: run/comparison dimensions disagree")
        if (run.get("requested_mode"), run.get("device"), run.get("dtype")) != (mode, "cuda", "float32"):
            raise ValueError(f"{tag}: run/comparison mode or precision disagrees")
        repeat = comparison.get("repeat")
        if type(repeat) is not int or repeat not in expected_repeats or run.get("repeat") != repeat:
            raise ValueError(f"{tag}: unexpected/inconsistent repeat {repeat!r}")
        if repeat in groups[mode]:
            raise ValueError(f"N={n}, G={g}, k={k}: duplicate eligible {mode} repeat {repeat}")
        seconds = positive(comparison.get("pipeline_seconds"), f"{tag} pipeline time")
        if not math.isclose(seconds, positive(run.get("pipeline_seconds"), f"{tag} run time"), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{tag}: run/comparison pipeline times disagree")
        if comparison.get("sampled_numerical_passed") is not True or run.get("sampled_validation", {}).get("passed") is not True:
            raise ValueError(f"{tag}: sampled numerical checks did not pass")
        selected = comparison.get("selected_backend")
        if selected not in ("dense", "compact") or run.get("selection", {}).get("selected_backend") != selected:
            raise ValueError(f"{tag}: missing/inconsistent selected backend")
        if mode != "auto" and selected != mode:
            raise ValueError(f"{tag}: fixed mode differs from its selected backend")
        pilot = run.get("selection", {}).get("pilot_overhead_seconds")
        if isinstance(pilot, bool) or not isinstance(pilot, (int, float)) or not math.isfinite(pilot) or pilot < 0:
            raise ValueError(f"{tag}: invalid pilot overhead")
        if pilot > seconds:
            raise ValueError(f"{tag}: pilot overhead exceeds total pipeline time")
        order = comparison.get("consumer_order_differing_rows")
        membership = comparison.get("consumer_membership_differing_rows")
        if (type(order) is not int or type(membership) is not int
                or not 0 <= membership <= order <= n):
            raise ValueError(f"{tag}: invalid consumer-difference counts")
        groups[mode][repeat] = {
            "tag": tag, "repeat": repeat, "pipeline_seconds": seconds,
            "selected_backend": selected, "pilot_overhead_seconds": float(pilot),
            "consumer_order_differing_rows": order,
            "consumer_membership_differing_rows": membership,
            "cuda_peak_allocated_bytes": run.get("cuda_primary_peak_allocated_bytes"),
            "baseline_tag": comparison.get("baseline_tag"),
            "input_identity": run.get("input_identity"),
            "execution_context": run.get("execution_context"),
        }
    reference = None
    for mode in MODES:
        present = set(groups[mode])
        if present != set(expected_repeats):
            raise ValueError(f"N={n}, G={g}, k={k}: {mode} needs eligible repeats {sorted(expected_repeats)}; got {sorted(present)}. Ineligible tags: {ignored}")
        for repeat, entry in groups[mode].items():
            identity = (entry["input_identity"], entry["execution_context"])
            if not all(isinstance(item, dict) and item for item in identity):
                raise ValueError(f"{entry['tag']}: missing input or execution context")
            if reference is None:
                reference = identity
            elif identity != reference:
                raise ValueError(f"N={n}, G={g}, k={k}: mixed input hashes/execution contexts")
            if entry["baseline_tag"] != groups["dense"][repeat]["tag"]:
                raise ValueError(f"{entry['tag']}: baseline is not matched dense repeat {repeat}")
    summaries = {}
    for mode in MODES:
        entries = [groups[mode][repeat] for repeat in sorted(expected_repeats)]
        for entry in entries:
            entry.pop("input_identity")
            entry.pop("execution_context")
        values = [entry["pipeline_seconds"] for entry in entries]
        summaries[mode] = {
            "records": entries, "median_seconds": statistics.median(values),
            "min_seconds": min(values), "max_seconds": max(values),
            "median_pilot_seconds": statistics.median(entry["pilot_overhead_seconds"] for entry in entries),
            "selected_backend_counts": dict(Counter(entry["selected_backend"] for entry in entries)),
            "max_consumer_order_differing_rows": max(entry["consumer_order_differing_rows"] for entry in entries),
            "max_consumer_membership_differing_rows": max(entry["consumer_membership_differing_rows"] for entry in entries),
        }
    return {"n": n, "g": g, "k": k, "modes": summaries,
            "input_identity": reference[0], "execution_context": reference[1],
            "ineligible_tags_excluded": ignored}


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.75)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=9, pad=8)


def seconds_label(value):
    return f"{value:.2f}" if value < 1 else f"{value:.1f}"


def selector_figure(panels, plt):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 6.7))
    fig.subplots_adjust(left=.065, right=.985, top=.73, bottom=.34, wspace=.31)
    fig.text(.065, .94, "CUDA backend selection", color=NAVY, fontsize=22, weight="bold")
    fig.text(.065, .885, "Fresh-process pipeline time  ·  N = 2,048 cells  ·  float32  ·  lower is faster",
             color=MUTED, fontsize=10.5)
    for number, (ax, panel) in enumerate(zip(axes, panels)):
        style_axes(ax)
        ax.set_title(f"{'ABC'[number]}   G = {panel['g']},  k = {panel['k']}",
                     loc="left", color=NAVY, fontsize=12, weight="bold", pad=36)
        auto = panel["modes"]["auto"]
        counts = auto["selected_backend_counts"]
        chosen = ", ".join(f"{name} {counts[name]}/3" for name in ("dense", "compact") if name in counts)
        ax.text(0, 1.055, f"Auto chose {chosen}\nPilot median: {seconds_label(auto['median_pilot_seconds'])} s (included)",
                transform=ax.transAxes, color=MUTED, fontsize=8.5, va="bottom", linespacing=1.35)
        maximum = max(panel["modes"][mode]["max_seconds"] for mode in MODES)
        for x, mode in enumerate(MODES):
            summary = panel["modes"][mode]
            median = summary["median_seconds"]
            ax.bar(x, median, width=.62, color=COLORS[mode], zorder=2)
            ax.errorbar(x, median, yerr=[[median - summary["min_seconds"]], [summary["max_seconds"] - median]],
                        fmt="none", ecolor=NAVY, capsize=4, elinewidth=1.15, zorder=4)
            for offset, entry in zip((-.085, 0, .085), summary["records"]):
                ax.scatter(x + offset, entry["pipeline_seconds"], s=23, color="white",
                           edgecolor=NAVY, linewidth=.9, zorder=5)
            ax.text(x, summary["max_seconds"] + maximum * .045, seconds_label(median),
                    ha="center", va="bottom", color=NAVY, fontsize=10, weight="bold")
        ax.set_xticks(range(3), [LABELS[mode] for mode in MODES])
        ax.set_xlim(-.6, 2.6)
        ax.set_ylim(0, maximum * 1.23)
        ax.set_ylabel("Pipeline time (s)", color=MUTED, fontsize=9)
        compact = panel["modes"]["compact"]
        ax.text(0, -.29,
                "Max. consumer row differences vs dense\n"
                f"Order: compact {compact['max_consumer_order_differing_rows']:,}; auto {auto['max_consumer_order_differing_rows']:,}\n"
                f"Membership: compact {compact['max_consumer_membership_differing_rows']:,}; auto {auto['max_consumer_membership_differing_rows']:,}",
                transform=ax.transAxes, color=MUTED, fontsize=8, va="top", linespacing=1.45)
    fig.text(.065, .13, "Bars: median of 3 eligible fresh runs. Whiskers: min–max. Dots: individual runs.",
             color=MUTED, fontsize=9)
    fig.text(.065, .095, "Auto totals include all pilot work. Input loading, serialization and sampled validation are timed separately.",
             color=MUTED, fontsize=8.5)
    fig.text(.065, .06, "Numerical checks and consumer agreement are separate outcomes; timing differences alone do not establish equivalent outputs.",
             color=MUTED, fontsize=8.5)
    fig.text(.065, .025, "Bounded dense independently constructs CUDA roots in chunks; it differs from the released CPU-construction path.",
             color=MUTED, fontsize=8.5)
    return fig


def whole_figure(panels, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.5))
    fig.subplots_adjust(left=.075, right=.985, top=.72, bottom=.25, wspace=.26)
    n_values = {panel["n"] for panel in panels}
    if len(n_values) != 1:
        raise ValueError("Whole-input panels must describe the same cell count")
    n = next(iter(n_values))
    fig.text(.075, .94, "Complete Xenium input", color=NAVY, fontsize=22, weight="bold")
    fig.text(.075, .885, f"N = {n:,} cells  ·  float32 CUDA  ·  one eligible fresh run per method and panel",
             color=MUTED, fontsize=10.5)
    for number, (ax, metric, ylabel) in enumerate(zip(
            axes, ("pipeline_seconds", "cuda_peak_allocated_bytes"),
            ("Pipeline time (s)", "Peak Torch allocation (GiB)"))):
        style_axes(ax)
        ax.set_title(f"{'AB'[number]}   {'Pipeline wall time' if number == 0 else 'GPU allocation'}",
                     loc="left", color=NAVY, fontsize=12, weight="bold", pad=20)
        maximum = 0
        for gene_index, panel in enumerate(panels):
            for mode_index, mode in enumerate(MODES):
                entry = panel["modes"][mode]["records"][0]
                value = positive(entry[metric], f"{entry['tag']} {metric}")
                if metric == "cuda_peak_allocated_bytes":
                    value /= 2**30
                maximum = max(maximum, value)
                x = gene_index + (mode_index - 1) * .24
                ax.bar(x, value, width=.205, color=COLORS[mode], label=LABELS[mode] if gene_index == 0 else None)
                ax.annotate(seconds_label(value), (x, value), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", color=NAVY, fontsize=8)
        ax.set_xticks(range(len(panels)), [f"G = {panel['g']}" for panel in panels])
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
        ax.set_ylim(0, maximum * 1.23)
        ax.legend(frameon=False, loc="upper left", fontsize=8, ncol=3)
    fig.text(.075, .13, "Descriptive single runs; no variability estimates. Auto timings and allocation include pilot work.", color=MUTED, fontsize=9)
    fig.text(.075, .085, "Torch allocated peak excludes some driver/library/device activity. Consumer differences remain separate from timing.", color=MUTED, fontsize=8.5)
    fig.text(.075, .04, "The dense implementation constructs and packs independent roots in chunks; it is not the unmodified native PRISM allocator.", color=MUTED, fontsize=8.5)
    return fig


def save_figure(fig, base):
    for extension in ("svg", "png", "pdf"):
        path = base.with_suffix(f".{extension}")
        metadata = ({"Date": None, "Creator": "MLSCSG CUDA validation"} if extension == "svg"
                    else {"CreationDate": None, "ModDate": None, "Creator": "MLSCSG CUDA validation"}
                    if extension == "pdf" else {"Software": "MLSCSG CUDA validation"})
        fig.savefig(path, dpi=300, facecolor="white", metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PACKAGE / "results/selection_20261111")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-whole-input", action="store_true",
                        help="Also require/plot G64 and G243 complete-input single runs.")
    parser.add_argument("--force", action="store_true", help="Replace existing figure files explicitly.")
    args = parser.parse_args()
    comparisons, run_index, sources = load_records(args.results_dir)
    selector = [collect_regime(comparisons, run_index, regime, {0, 1, 2}) for regime in REGIMES]
    whole = []
    if args.include_whole_input:
        sizes = {int(row["n"]) for row in comparisons if row.get("n", 0) > 2048
                 and row.get("g") in (64, 243) and row.get("k") == 6
                 and row.get("device") == "cuda" and row.get("dtype") == "float32"}
        if len(sizes) != 1:
            raise ValueError(f"Expected one complete-input cell count; got {sorted(sizes)}")
        whole = [collect_regime(comparisons, run_index, (next(iter(sizes)), g, 6), {0}) for g in (64, 243)]
    names = ["cuda-selector-validation"] + (["cuda-whole-xenium-validation"] if whole else [])
    outputs = [args.output_dir / f"{name}.{extension}" for name in names for extension in ("svg", "png", "pdf")]
    metadata_path = args.output_dir / "cuda-validation-figure-data.json"
    if not args.force:
        existing = [str(path) for path in [*outputs, metadata_path] if path.exists()]
        if existing:
            raise FileExistsError(f"Existing artifacts preserved; use --force explicitly: {existing}")
    # Import plotting libraries only after all evidence is checked. Agg never
    # starts an interactive GUI or touches the GPU.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                               "pdf.fonttype": 42, "ps.fonttype": 42,
                               "svg.fonttype": "none", "svg.hashsalt": "mlscsg-cuda-validation",
                               "figure.facecolor": "white", "axes.facecolor": "white"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = selector_figure(selector, plt)
    save_figure(fig, args.output_dir / names[0])
    plt.close(fig)
    if whole:
        fig = whole_figure(whole, plt)
        save_figure(fig, args.output_dir / names[1])
        plt.close(fig)
    metadata = {"schema_version": 1, "sources": sources, "selector_regimes": selector,
                "whole_input_regimes": whole, "outputs": [path.name for path in outputs],
                "selector_summary": "3 eligible fresh CUDA float32 repetitions per mode/regime; medians with min-max and individual points",
                "timing_metric": "pipeline_seconds, including auto pilots and released consumer",
                "qualification": "Sampled numerical checks and measured consumer agreement are reported separately. No equivalence-qualified speedup is inferred from timing ratios.",
                "style": {"dense": COLORS["dense"], "compact": COLORS["compact"], "auto": COLORS["auto"]}}
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"artifacts": [str(path) for path in outputs], "figure_data": str(metadata_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
