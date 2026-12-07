#!/usr/bin/env python3
"""Render report figures from archived COVET and PRISM CSV/JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FixedLocator, FuncFormatter, LogFormatterSciNotation, LogLocator, MaxNLocator, NullFormatter,
    PercentFormatter,
)
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MIB = 2**20
GIB = 2**30
RUN_TIME = "complete_primary_process_seconds"
HOST = "peak_rss_bytes"
GPU = "torch_primary_peak_allocated_bytes"
PRISM = "prism_workflow_20261111"
PRECISION = "agreement_precision_20261112"
SELECTION = "selection_20261111"
FAMILIES = ("native_full", "packed", "packed_sklearn", "factor32", "factor64")
VARIANTS = ("native", "dense", "compact", "auto")
STYLE = {
    "native_full": ("Native full", "#424c5a", "s"),
    "native": ("Native release", "#424c5a", "s"),
    "dense": ("Bounded dense", "#32669a", "D"),
    "packed": ("Packed Torch", "#32669a", "D"),
    "packed_sklearn": ("Packed sklearn", "#9c4c19", "^"),
    "compact": ("Compact", "#147d70", "o"),
    "factor32": ("Factor32", "#147d70", "o"),
    "factor64": ("Factor64", "#804790", "P"),
    "auto": ("Auto", "#a56810", "v"),
}


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)


def load(root, filename):
    path = root / filename
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return json.loads(path.read_text(encoding="utf-8"))


def flag(series):
    return series.astype(str).str.lower().eq("true")


def eligible(frame, field, source, description="timing-ineligible"):
    valid = flag(frame[field])
    for index, row in frame.loc[~valid].iterrows():
        warn(f"{source}: {description} for {row.get('tag', index)} ({row.get('status', field)})")
    return frame.loc[valid].copy()


def measurements(series, label, *, positive=False):
    values = pd.to_numeric(series, errors="coerce")
    valid = np.isfinite(values)
    if positive:
        valid &= values > 0
    if not valid.all():
        warn(f"{label}: {(~valid).sum()} unavailable or invalid measurement(s)")
    return values.where(valid)


def canvas(title, subtitle, rows, cols, size):
    fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained", squeeze=False)
    fig.suptitle(f"{title}\n{subtitle}", fontsize=12, fontweight="bold")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.25, lw=.6)
        ax.set_axisbelow(True)
    return fig, axes


def point(ax, x, y, key, **kwargs):
    _, color, marker = STYLE[key]
    ax.scatter(x, y, color=color, marker=marker, s=30, zorder=4, **kwargs)


def legend(fig, keys, extra=()):
    handles = [
        Line2D([], [], marker=STYLE[key][2], color=STYLE[key][1], linestyle="none",
               label=STYLE[key][0]) for key in keys
    ]
    handles.extend(extra)
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6))


def readable_log_y(ax):
    """Log y-axis with a few plain-number labels instead of crowded minor labels."""
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    span = high / low
    subs = (1, 2, 5) if span >= 10 else (1, 2, 3, 5) if span >= 3 else tuple(range(1, 10))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def anchor_bottom_tick(ax):
    """End the y-axis on a labeled tick: the nearest major tick at or below the data."""
    floor = ax.dataLim.y0
    high = ax.get_ylim()[1]
    ticks = ax.yaxis.get_major_locator().tick_values(floor, high)
    below = [t for t in ticks if t <= floor and (t > 0 or ax.get_yscale() == "linear")]
    if not below:
        return
    bottom = max(below)
    ax.set_ylim(bottom, high)
    # Freeze ticks so the new limits cannot shift them off the bottom edge.
    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if bottom <= t <= high]))


def empty(ax):
    ax.text(.5, .5, "No eligible measurements", transform=ax.transAxes,
            ha="center", va="center", color="#555555")


def theoretical(_root):
    fig, axes = canvas("Theoretical COVET representation storage",
                       "One representation per cell · excludes workspaces, graphs and process overhead",
                       1, 3, (12, 4))
    sweeps = [
        ("Cells, N", np.geomspace(512, 74132, 200), "G = 128, k = 6", "n"),
        ("Genes, G", np.arange(16, 513), "N = 2,048, k = 6", "g"),
        ("Spatial neighbors, k", np.arange(2, 257), "N = 2,048, G = 128", "k"),
    ]
    for ax, (label, x, fixed, variable) in zip(axes.flat, sweeps):
        dims = {"n": 2048, "g": 128, "k": 6}
        dims[variable] = x
        n, g, k = (dims[key] for key in ("n", "g", "k"))
        for name, elements, key in [
            ("Dense", n * g**2, "native_full"),
            ("Packed symmetric", n * g * (g + 1) / 2, "packed"),
            ("Compact factors", n * g * np.minimum(k, g), "compact"),
        ]:
            for width, line in [(4, "-"), (8, "--")]:
                ax.plot(x, width * np.broadcast_to(elements, x.shape) / MIB,
                        color=STYLE[key][1], ls=line, lw=1.8,
                        label=f"{name}, float{width * 8}")
        ax.set(xscale="log", yscale="log", xlabel=label, title=fixed)
    for ax, ticks in zip(axes.flat, [[512, 2048, 8192, 32768, 74132],
                                   [16, 32, 64, 128, 256, 512],
                                   [2, 4, 8, 16, 32, 64, 128, 256]]):
        ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].set_ylabel("Representation storage (MiB)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="outside lower center")
    return fig


# Fixed scaling axes per device: (bottom, top, tick step) per column (N, G, k).
FIXED_LINEAR_AXES = {
    "cuda": {
        RUN_TIME: [(0, 20, 4)] * 3,
        HOST: [(1000, 4000, 500), (1000, 4000, 500), (1000, 1500, 100)],
    },
    "cpu": {
        RUN_TIME: [(0, 24, 4), (0, 24, 4), (0, 48, 8)],
        HOST: [(500, 4000, 500), (500, 4000, 500), (500, 1750, 250)],
    },
}
CUDA_LOG_TICKS = [10, 20, 50, 100, 200, 500, 1000]


def fixed_axis(ax, device, metric, column, label):
    """Apply the fixed y-axis for this device/row/column; warn if data falls outside it."""
    linear = FIXED_LINEAR_AXES[device]
    if metric in linear:
        bottom, top, step = linear[metric][column]
        ax.set_yscale("linear")
        ticks = np.arange(bottom, top + step / 2, step)
    elif metric == GPU and device == "cuda":
        ax.set_yscale("log")
        bottom, top, ticks = CUDA_LOG_TICKS[0], CUDA_LOG_TICKS[-1], CUDA_LOG_TICKS
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        return
    if ax.dataLim.y0 < bottom or ax.dataLim.y1 > top:
        warn(f"{label}: data {ax.dataLim.y0:.4g}-{ax.dataLim.y1:.4g} outside fixed axis {bottom}-{top}")
    ax.set_ylim(bottom, top)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def prepare_scaling(root):
    runs = load(root, "scaling_runs.csv")
    keys = ["n", "g", "k_spatial", "device", "family"]
    planned = runs[keys].drop_duplicates()
    valid = eligible(runs, "timing_eligible_for_comparison", "scaling_runs.csv")
    return planned, valid


def scaling(root, device):
    planned, runs = prepare_scaling(root)
    planned = planned.loc[planned.device.eq(device)]
    runs = runs.loc[runs.device.eq(device)]
    metrics = [(RUN_TIME, "Adjusted process time (s)", 1),
               (HOST, "Host peak working set (MiB)", MIB)]
    if device == "cuda":
        metrics.append((GPU, "Primary Torch peak allocated (MiB)", MIB))
    fig, axes = canvas(f"Xenium scaling on {device.upper()}",
                       "Mean ± sample SD of eligible fresh processes (3 planned per point)",
                       len(metrics), 3, (12, 2.65 * len(metrics) + 1.1))
    sweeps = [
        ("n", {"g": 128, "k_spatial": 6}, "Cells, N", "G = 128, k = 6"),
        ("g", {"n": 2048, "k_spatial": 6}, "Genes, G", "N = 2,048, k = 6"),
        ("k_spatial", {"n": 2048, "g": 128}, "Spatial neighbors, k", "N = 2,048, G = 128"),
    ]
    configurations = planned
    shown = set()
    drawn = set()
    for j, (vary, fixed, label, title) in enumerate(sweeps):
        planned_sweep = configurations
        observed = runs
        for column, value in fixed.items():
            planned_sweep = planned_sweep.loc[planned_sweep[column].eq(value)]
            observed = observed.loc[observed[column].eq(value)]
        shown.update(map(tuple, planned_sweep[["n", "g", "k_spatial"]].to_numpy()))
        ticks = sorted(planned_sweep[vary].unique())
        for i, (metric, ylabel, divisor) in enumerate(metrics):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title)
            if i == len(metrics) - 1:
                ax.set_xlabel(label)
            if j == 0:
                ax.set_ylabel(ylabel)
            if vary in ("n", "k_spatial"):
                ax.set_xscale("log", base=2)
                # Pin limits to the sweep so autoscaling cannot add empty space.
                ax.set_xlim(ticks[0] / 2**0.25, ticks[-1] * 2**0.25)
            ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
            if i < len(metrics) - 1:
                ax.tick_params(labelbottom=False)
            plotted = False
            for family in FAMILIES:
                group = observed.loc[observed.family.eq(family), [vary, metric]].copy()
                group[metric] = measurements(group[metric], f"{device}/{family}/{vary}/{metric}",
                                             positive=True) / divisor
                summary = group.groupby(vary)[metric].agg(["mean", "std", "count"]).reindex(ticks)
                if summary["mean"].notna().any():
                    color, marker = STYLE[family][1:]
                    ax.plot(ticks, summary["mean"], marker=marker, color=color, lw=1.4)
                    repeated = summary.loc[summary["count"].gt(1)]
                    ax.errorbar(repeated.index, repeated["mean"], yerr=repeated["std"],
                                fmt="none", color=color, capsize=2, lw=.9)
                    plotted = True
                    drawn.add(family)
            if not plotted:
                empty(ax)
            else:
                low, high = ax.get_ylim()
                if metric == RUN_TIME:
                    # One linear style across the row, labeled to the top of the data.
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], integer=True))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
                elif metric == HOST and low > 0 and high / low >= 2.5:
                    # Host memory: linear from the nearest 500 MiB below, so low lines stay labeled.
                    ax.set_ylim(np.floor(ax.dataLim.y0 / 500) * 500, high)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
                elif metric == GPU or (low > 0 and high / low >= 2.5):
                    readable_log_y(ax)
                else:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                if device in FIXED_LINEAR_AXES:
                    fixed_axis(ax, device, metric, j, f"{device}/{vary}/{metric}")
                else:
                    anchor_bottom_tick(ax)
    all_configs = set(map(tuple, configurations[["n", "g", "k_spatial"]].to_numpy()))
    for configuration in sorted(all_configs - shown):
        warn(f"{device}: additional N/G/k configuration outside the documented sweeps: {configuration}")
    # List only methods with eligible measurements on this device.
    legend(fig, [family for family in FAMILIES if family in drawn])
    return fig


# Linear speedup axis shared by CPU and CUDA; fits observed 0.21-2.39x.
SPEEDUP_TICKS = [0, 0.5, 1, 1.5, 2, 2.5]


def relative_scaling(root):
    frame = load(root, "scaling_summary.csv").copy()
    configurations = frame[["n", "g", "k_spatial"]].drop_duplicates().sort_values(
        ["n", "g", "k_spatial"])
    coords = {key: i for i, key in enumerate(configurations.itertuples(index=False, name=None))}
    frame = frame.assign(x=[coords[key] for key in frame[["n", "g", "k_spatial"]]
                            .itertuples(index=False, name=None)])
    baselines = {"native_full": ("Native full", -0.28, "s"),
                 "packed": ("Packed Torch", 0, "o"),
                 "packed_sklearn": ("Packed sklearn", 0.28, "^")}
    # CPU and CUDA columns for runtime and host memory; the CUDA-only Torch panel sits
    # centered below them, with the two legends filling the space on either side.
    fig, panels = plt.subplot_mosaic(
        [["cpu0", "cpu0", "cuda0", "cuda0"],
         ["cpu1", "cpu1", "cuda1", "cuda1"],
         ["colors", "cuda2", "cuda2", "markers"]],
        figsize=(13, 9.4), layout="constrained")
    fig.suptitle("Compact performance relative to matched scaling baselines\n"
                 "Same configuration and device · filled = qualified across all repeats · open = descriptive",
                 fontsize=12, fontweight="bold")
    metrics = [("raw_complete_speedup", "Runtime speedup (×)"),
               ("raw_rss_ratio_baseline_over_compact", "Host working-set reduction"),
               ("raw_torch_allocated_ratio_baseline_over_compact", "Torch allocation reduction")]
    ticks = [f"{n:,}\n{g}/{k}" for n, g, k in coords]
    for j, device in enumerate(("cpu", "cuda")):
        for i, (metric, label) in enumerate(metrics):
            if i == 2 and device == "cpu":
                continue  # Torch allocator is only measured on CUDA.
            ax = panels[f"{device}{i}"]
            ax.grid(axis="y", alpha=.25, lw=.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(device.upper())
            if i == 2:
                ax.set_title("CUDA only · Torch allocator (not measured on CPU)")
            ax.set_ylabel(label)
            ax.axhline(1 if i == 0 else 0, color="#747b83", ls="--", lw=1)
            if i == 0:
                ax.set_ylim(SPEEDUP_TICKS[0], SPEEDUP_TICKS[-1])
                ax.yaxis.set_major_locator(FixedLocator(SPEEDUP_TICKS))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
            else:
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            selected = frame.loc[frame.device.eq(device)]
            for (baseline, family), group in selected.groupby(["baseline_family", "compact_family"]):
                _, shift, marker = baselines[baseline]
                color = STYLE[family][1]
                values = measurements(group[metric], f"{device}/{baseline}/{family}/{metric}", positive=True)
                qualified = flag(group.all_three_pairs_certified_compatible) & flag(group.all_three_paired_repetitions_complete)
                x = group.x + shift + (-.065 if family == "factor32" else .065)
                for mask, fill in [(qualified, color), (~qualified, "none")]:
                    y = values if i == 0 else 1 - 1 / values
                    ax.scatter(x[mask], y[mask], marker=marker, facecolors=fill, edgecolors=color,
                               linewidths=1, s=32, zorder=3)
            # Runtime shares its x-axis with the memory panel directly below it.
            ax.set_xticks(range(len(coords)), ticks if i > 0 else [""] * len(coords))
            if i > 0:
                ax.set_xlabel("Cells N\nGenes G / spatial k")
            ax.set_xlim(-.55, len(coords) - .45)
    colors = [Line2D([], [], color=STYLE[key][1], lw=3, label=STYLE[key][0])
              for key in ("factor32", "factor64")]
    markers = [Line2D([], [], color="#424c5a", marker=marker, ls="none", label=label)
               for label, _, marker in baselines.values()]
    fills = [Line2D([], [], color="#424c5a", marker="o", ls="none", label="Qualified (filled)"),
             Line2D([], [], color="#424c5a", marker="o", mfc="none", ls="none",
                    label="Descriptive (open)")]
    panels["markers"].set_axis_off()
    panels["markers"].legend(handles=markers, title="Baseline", loc="center", frameon=False,
                             title_fontproperties={"weight": "bold"})
    # Two stacked legends on the left: compact method colors, then the fill convention.
    ax = panels["colors"]
    ax.set_axis_off()
    for handles, title, y in [(colors, "Compact method", .62), (fills, "Repeat status", .32)]:
        ax.add_artist(ax.legend(handles=handles, title=title, loc="center", bbox_to_anchor=(.5, y),
                                frameon=False, title_fontproperties={"weight": "bold"}))
    return fig


def accuracy(root):
    summary = load(root, f"{PRECISION}/precision_summary.json")["historical_scaling"]["families"]
    checks = load(root, "scaling_compatibility.csv")
    diagnosis = load(root, f"{PRECISION}/diagnosis.json")["panels"]
    differences = load(root, "discrepancies.csv")
    factors = ("factor32", "factor64")
    fig, axes = canvas("Numerical precision and retained-neighbor agreement",
                       "Historical Xenium scaling and targeted whole-Xenium diagnostics",
                       2, 3, (12.7, 7.3))
    ax = axes[0, 0]
    metrics = ["pair_max_absolute_error", "graph_max_absolute_error_vs_svd"]
    for j, family in enumerate(factors):
        for i, metric in enumerate(metrics):
            record = summary[family]["per_worker_maximum_errors"][metric]
            x = i + (j - .5) * .24
            ax.vlines(x, record["min"], record["max"], color=STYLE[family][1])
            point(ax, x, record["median"], family)
    ax.set(yscale="log", ylabel="Absolute squared AOT error",
           title="Per-worker maxima vs SVD\nMedian and range · 60 workers per precision")
    ax.set_xticks(range(2), ["Sampled pairs", "Retained edges"])

    ax = axes[0, 1]
    for i, family in enumerate(factors):
        for j, policy in enumerate(("original", "certified")):
            values = checks.loc[checks.family.eq(family) & checks.policy.eq(policy),
                                "edge_recall_vs_baseline"]
            missing = measurements(values, f"{family}/{policy}/edge recall")
            ax.scatter(np.full(len(values), j + (i - .5) * .24), 100 * (1 - missing),
                       color=STYLE[family][1], marker=STYLE[family][2], alpha=.52, s=22)
    ax.set(ylabel="Baseline edges absent (%)", title="Retained AOT support vs legacy baseline")
    ax.set_xticks([0, 1], ["Original", "Certified zero"])
    ax.set_xlim(-.45, 1.45)

    ax = axes[0, 2]
    for j, family in enumerate(factors):
        for i, field in enumerate(("original_ordered_consumer_exact_workers",
                                   "certified_ordered_consumer_exact_workers")):
            record = summary[family]
            x = i + (j - .5) * .27
            ax.bar(x, record[field], width=.24, color=STYLE[family][1])
            ax.text(x, record[field] + 1, str(record[field]), ha="center", fontsize=9)
    ax.set(ylabel="Workers with exact ordered donors", title="Released PRISM consumer agreement",
           ylim=(0, 64), yticks=[0, 15, 30, 45, 60])
    ax.set_xticks([0, 1], ["Original", "Certified zero"])
    ax.axhline(60, color="#747b83", lw=.8, ls=":")

    ax = axes[1, 0]
    for i, (genes, panel) in enumerate(sorted(diagnosis.items(), key=lambda item: int(item[0]))):
        errors = {family: [] for family in factors}
        for query in panel["queries"]:
            probes = query["independent_compact_cpu_probes"]
            by_id = {row["id"]: row["oracle"] for row in query["all_retained_candidate_weights"]}
            reference = np.array([by_id[donor] for donor in probes["donors"]])
            for family in factors:
                distances = np.array(probes[f"{family}_distances"])
                mask = reference > 0
                errors[family].extend((np.abs(distances[mask] - reference[mask]) / reference[mask]).tolist())
        for j, family in enumerate(factors):
            values = np.asarray(errors[family])
            positive = values > 0
            point(ax, np.full(positive.sum(), i + (j - .5) * .24), values[positive], family, alpha=.55)
            zeros = (~positive).sum()
            if zeros:
                ax.text(i + (j - .5) * .24, .04, f"{zeros} exact", ha="center",
                        transform=ax.get_xaxis_transform(), fontsize=7, color=STYLE[family][1])
    ax.set(yscale="log", ylabel="Relative squared AOT error", title="Disputed-donor CPU probes vs SVD\nFloat64 accumulation for both factor types",
           xlim=(-.45, len(diagnosis) - .55))
    ax.set_xticks(range(len(diagnosis)), [f"G = {g}" for g in sorted(diagnosis, key=int)])

    ax = axes[1, 1]
    zero = differences.loc[
        differences.classification.eq("Zero-edge behavior")
        & differences.baseline_weight.notna() & differences.method_weight.notna()
        & (differences.baseline_weight.eq(0) ^ differences.method_weight.eq(0))
    ].drop_duplicates(["tag", "policy", "query_id", "neighbor_id"]).copy()
    zero["family"] = zero.tag.str.split("__").str[1]
    plotted = False
    for family in ("packed", *factors):
        group = zero.loc[zero.family.eq(family)]
        if group.empty:
            continue
        x = measurements(group.independent_distance, f"{family}/zero-edge SVD", positive=True)
        y = group[["baseline_weight", "method_weight"]].max(axis=1)
        point(ax, x, y, family, alpha=.58)
        plotted = True
    if not plotted:
        empty(ax)
    ax.set(xscale="log", yscale="log", xlabel="Independent squared AOT distance",
           ylabel="Nonzero stored weight", title="Stored zero vs nonzero on disputed edges")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(3, 2)))
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax = axes[1, 2]
    panels = load(root, f"{PRECISION}/refinement_report.json")["panels"]
    for i, (genes, panel) in enumerate(sorted(panels.items(), key=lambda item: int(item[0]))):
        for j, stage in enumerate(("before", "after")):
            for m, (metric, marker, color) in enumerate([
                ("support_differing_query_ids", "s", "#32669a"),
                ("consumer_order_differing_query_ids", "o", "#424c5a"),
                ("consumer_membership_differing_query_ids", "^", "#a56810"),
            ]):
                count = max(len(record[metric]) for record in panel[stage].values())
                ax.scatter(3 * i + j + (m - 1) * .21, count, marker=marker, color=color,
                           label=metric if i == j == 0 else None, zorder=3)
        elapsed = (f"{panel['refinement_seconds']:.1f} s CPU"
                   if panel["timing_valid_no_detected_suspend"] else "CPU time unavailable")
        ax.text(3 * i + .5, .96, f"G{genes} · {elapsed}", ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=8)
    ax.set(ylabel="Max. differing rows across paths", title="Targeted float64 refinement vs dense")
    ax.set_xticks([0, 1, 3, 4], ["Before", "After"] * 2)
    ax.margins(y=.4)
    ax.set_ylim(bottom=-.65)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Support", "Ordered donors", "Donor membership"],
              loc="upper center", bbox_to_anchor=(.5, .86), fontsize=7)
    legend(fig, ("packed", *factors))
    return fig


def grouped_points(ax, frame, category, groups, series, metric, *, positive=False,
                   spread=None, divisor=1):
    """Plot observations and their median/range when a category has repeats."""
    plotted = False
    for i, group in enumerate(groups):
        for j, key in enumerate(series):
            subset = frame.loc[frame[category].eq(group) & frame["series"].eq(key)]
            values = measurements(subset[metric], f"{group}/{key}/{metric}", positive=positive) / divisor
            mask = values.notna()
            values = values.loc[mask]
            if not len(values):
                continue
            x = i + (j - (len(series) - 1) / 2) * .20
            offsets = np.linspace(-.048, .048, len(values)) if len(values) > 1 else [0]
            color = STYLE[key][1]
            if len(values) > 1:
                low, center, high = values.min(), values.median(), values.max()
                if spread is not None:
                    row = spread.loc[key]
                    center, sd = row[f"{metric}_mean"] / divisor, row[f"{metric}_std"] / divisor
                    low, high = center - sd, center + sd
                ax.vlines(x, low, high, color=color, lw=1.3)
                ax.hlines(center, x - .074, x + .074, color=color, lw=1.7)
            point(ax, x + np.asarray(offsets), values, key, alpha=.8)
            plotted = True
    if not plotted:
        empty(ax)
    ax.set_xlim(-.5, len(groups) - .5)
    ax.set_xticks(range(len(groups)), groups)


def selection(root):
    frame = load(root, f"{SELECTION}/comparisons.csv").rename(columns={"mode": "series"})
    runs = pd.DataFrame([
        {"tag": run["tag"], "pilot": run["timings"].get("pilot_overhead_seconds"),
         "host": run["process"].get("peak_rss_bytes")}
        for run in load(root, f"{SELECTION}/runs.json")
    ])
    frame = frame.merge(runs, on="tag", how="left", validate="one_to_one")
    frame = eligible(frame, "timing_eligible", "selector comparisons")
    scope = frame.device.eq("cuda") & frame.dtype.eq("float32")
    if (~scope).any():
        warn(f"selector: {(~scope).sum()} run(s) outside the CUDA float32 scope")
    frame = frame.loc[scope].sort_values(["n", "k", "g"]).copy()
    frame["regime"] = [f"N {n:,}\nG {g}, k {k}" for n, g, k in
                       frame[["n", "g", "k"]].itertuples(index=False, name=None)]
    regimes = frame.regime.unique()
    modes = ("dense", "compact", "auto")
    fig, axes = canvas("Automatic backend selection in Xenium",
                       "CUDA float32 · three runs per N = 2,048 regime · one run per complete-input mode",
                       2, 3, (13.8, 7.1))
    for ax, (metric, label, divisor) in zip(axes.flat, [
        ("pipeline_seconds", "Graph + consumer pipeline (s)", 1),
        ("cuda_peak_allocated_bytes", "Primary Torch peak allocated (MiB)", MIB),
        ("host", "Guarded host peak working set (GiB)", GIB),
        ("pilot", "Auto pilot time within pipeline (s)", 1),
        ("auto_minus_selected_fixed_seconds", "Auto − selected fixed pipeline (s)", 1),
    ]):
        subset = frame if ax in axes[0] else frame.loc[frame.series.eq("auto")]
        grouped_points(ax, subset, "regime", regimes, modes if ax in axes[0] else ("auto",),
                       metric, positive=ax in axes[0], divisor=divisor)
        ax.set_ylabel(label)
        if ax in axes[0]:
            ax.set_yscale("log")
        if metric == "host":
            # Doubling ticks are evenly spaced on a log axis; plain numbers, no scientific notation.
            host_ticks = [1, 2, 4, 8, 16]
            ax.set_ylim(host_ticks[0], host_ticks[-1])
            ax.yaxis.set_major_locator(FixedLocator(host_ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
    axes[1, 1].axhline(0, color="#747b83", lw=1, ls="--")
    ax = axes[1, 2]
    auto = frame.loc[frame.series.eq("auto")]
    for x, regime in enumerate(regimes):
        group = auto.loc[auto.regime.eq(regime)]
        if group.empty:
            ax.text(x, .5, "n/a", ha="center")
            continue
        bottom = 0
        for key in ("dense", "compact"):
            count = group.selected_backend.eq(key).sum()
            fraction = count / len(group)
            if count:
                ax.bar(x, fraction, bottom=bottom, color=STYLE[key][1], width=.55)
                ax.text(x, bottom + fraction / 2, f"{count}/{len(group)}", color="white",
                        ha="center", va="center", fontsize=9)
            bottom += fraction
        if bottom < .999999:
            warn(f"{regime}: at least one automatic choice is not recorded as dense or compact")
    ax.set_xticks(range(len(regimes)), regimes)
    ax.set(ylabel="Share of automatic selections", ylim=(0, 1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    legend(fig, modes, [Line2D([], [], color="#424c5a", marker="_", ls="none",
                               label="Median and observed range for repeats")])
    return fig


def cross_dataset(root):
    runs = load(root, "second_input_runs.csv")
    runs = eligible(runs, "timing_eligible_for_comparison", "second_input_runs.csv")
    checks = load(root, "second_input_compatibility.csv")
    for row in checks.loc[checks.status.eq("resource_limited_not_run")].itertuples():
        warn(f"second_input_compatibility.csv: {row.config_id} was resource-limited")
    checks = checks.loc[checks.policy.eq("certified"), ["tag", "consumer_rows_differ"]]
    runs = runs.merge(checks, on="tag", how="left", validate="one_to_one")
    labels = {"second_merfish_g254": "MERFISH mouse2_slice99",
              "second_xenium_g064": "Whole Xenium"}
    fig, axes = canvas("Complete-input validation across datasets",
                       "One eligible run per point · different input dimensions · certified-zero donor check",
                       2, 4, (13, 5.9))
    for i, (config, data) in enumerate(runs.groupby(["config_id", "n", "g", "k_spatial"], sort=True)):
        if i >= axes.shape[0]:
            raise ValueError("Unexpected additional complete-input dataset")
        name, n, g, k = config
        axes[i, 0].set_title(f"{labels.get(name, name)}\nN {n:,} · G {g} · k {k}", loc="left")
        for j, (metric, title, divisor) in enumerate([
            (RUN_TIME, "Adjusted process time (s)", 1),
            (HOST, "Host peak working set (GiB)", GIB),
            (GPU, "Primary Torch peak (MiB)", MIB),
            ("consumer_rows_differ", "Ordered donor rows differing", 1),
        ]):
            subset = data if metric != GPU else data.loc[data.device.eq("cuda")]
            grouped_points(axes[i, j], subset.rename(columns={"family": "series"}),
                           "device", ["cpu", "cuda"], FAMILIES, metric,
                           positive=metric != "consumer_rows_differ", divisor=divisor)
            axes[i, j].set_xticks([0, 1], ["CPU", "CUDA"])
            axes[i, j].set_ylabel(title)
            if metric == "consumer_rows_differ":
                axes[i, j].set_ylim(-.4, 6)
                axes[i, j].yaxis.set_major_locator(MaxNLocator(integer=True))
            else:
                axes[i, j].set_yscale("log")
            if metric == GPU:
                axes[i, j].text(0, .07, "n/a", ha="center",
                                transform=axes[i, j].get_xaxis_transform(), fontsize=8)
            if name == "second_xenium_g064":
                if j == 0:
                    axes[i, j].text(0, .08, "Factor64 interrupted", ha="center",
                                    transform=axes[i, j].get_xaxis_transform(), fontsize=8)
                if j == 2:
                    axes[i, j].text(1, .08, "G243 native not run", ha="center",
                                    transform=axes[i, j].get_xaxis_transform(), fontsize=8)
    for j in range(3):
        limits = [ax.get_ylim() for ax in axes[:, j]]
        shared = (min(left for left, _ in limits), max(right for _, right in limits))
        for ax in axes[:, j]:
            ax.set_ylim(*shared)
    legend(fig, FAMILIES)
    return fig


def variant_axis(ax):
    ax.set_xticks(range(len(VARIANTS)), ["Native", "Dense", "Compact", "Auto"])
    ax.set_xlim(-.5, len(VARIANTS) - .5)


def prism_seeds(ax, frame, metric, summary=None):
    seeds = sorted(frame.seed.unique())
    offsets = dict(zip(seeds, np.linspace(-.12, .12, len(seeds)) if len(seeds) > 1 else [0]))
    plotted = False
    for i, key in enumerate(VARIANTS):
        group = frame.loc[frame.variant.eq(key)].sort_values("seed")
        y = measurements(group[metric], f"S1/{key}/{metric}")
        x = i + group.seed.map(offsets)
        if y.notna().any():
            plotted = True
            point(ax, x, y, key)
        if summary is not None and y.notna().sum() > 1:
            center = summary.loc[key, f"{metric}_mean"]
            sd = summary.loc[key, f"{metric}_std"]
            if not np.allclose([center, sd], [y.mean(), y.std()], rtol=1e-8, atol=1e-10):
                raise ValueError(f"S1 {key}/{metric}: summary disagrees with plotted seeds")
            color = STYLE[key][1]
            ax.vlines(i, center - sd, center + sd, lw=1.1, color=color, alpha=.65)
            ax.hlines(center, i - .17, i + .17, lw=1.7, color=color)
    if not plotted:
        empty(ax)
    variant_axis(ax)


def prism_cost(root):
    graphs = load(root, f"{PRISM}/graphs.json")
    frame = load(root, f"{PRISM}/comparison.csv")
    valid = eligible(frame, "timing_valid_no_detected_suspend", "PRISM comparison")
    guard = load(root, f"{PRISM}/process_graphs.json")
    summary = load(root, f"{PRISM}/summary.csv").set_index("variant")
    graph_time = {key: graphs.get(key, {}).get("seconds", np.nan) for key in VARIANTS}
    graph_peak = {key: graphs.get(key, {}).get("cuda_peak_allocated_bytes", np.nan) for key in VARIANTS}
    if not guard["timing_valid_no_detected_suspend"]:
        warn("S1 graph phase timing is suspend-invalid")
        graph_time = dict.fromkeys(VARIANTS, np.nan)
    valid["staged_seconds"] = valid.training_seconds + valid.variant.map(graph_time)
    frame["staged_torch_MiB"] = np.maximum(
        frame.cuda_peak_allocated_MiB, frame.variant.map(graph_peak) / MIB)
    fig, axes = canvas("PRISM S1 graph and workflow cost",
                       "CUDA float32 prior · N = 3,484 · G = 64 prior genes · spatial k = 6 · all N − 1 graph candidates",
                       2, 4, (15.2, 6.7))
    for ax, (values, label, divisor) in zip(axes[:, 0], [
        (graph_time, "Graph construction + search (s)", 1),
        (graph_peak, "Graph Torch peak (MiB)", MIB),
    ]):
        for i, key in enumerate(VARIANTS):
            value = measurements(pd.Series([values[key]]), f"S1 graph/{key}/{label}", positive=True).iloc[0]
            point(ax, i, value / divisor, key)
        ax.set_ylabel(label)
        variant_axis(ax)
    for ax, data, metric, label, stats in [
        (axes[0, 1], valid, "training_seconds", "Training + inference (s)", summary if len(valid) == len(frame) else None),
        (axes[1, 1], frame, "cuda_peak_allocated_MiB", "Training Torch peak (MiB)", summary),
        (axes[0, 2], valid, "staged_seconds", "Graph + training + inference (s)", None),
        (axes[1, 2], frame, "staged_torch_MiB", "Max. measured stage Torch peak (MiB)", None),
    ]:
        prism_seeds(ax, data, metric, stats)
        ax.set_ylabel(label)
    for ax, title in zip(axes[0], ["Graph run", "Model run by seed", "Combined measured stages"]):
        ax.set_title(title)
    phase_ax = axes[0, 3]
    elapsed = []
    for phase in ("prepare", "graphs", "train", "compare"):
        receipt = load(root, f"{PRISM}/process_{phase}.json")
        if not receipt["timing_valid_no_detected_suspend"]:
            warn(f"S1 {phase}: batch phase timing is suspend-invalid")
        elapsed.append(receipt["wall_seconds"] if receipt["timing_valid_no_detected_suspend"] else np.nan)
    phase_ax.bar(range(4), elapsed, width=.58, color="#526777")
    phase_ax.set_xticks(range(4), ["Prepare", "Graphs", "Train", "Compare"])
    phase_ax.set_ylabel("Guarded phase wall time (s)")
    phase_ax.set_title("Batch workflow (all variants)")
    phase_ax.set_yscale("log")
    prism_seeds(axes[1, 3], frame, "epochs")
    axes[1, 3].set_ylabel("Epochs completed")
    axes[1, 3].set_title("Early stopping by seed")
    fig.supxlabel("One graph run per variant. Model points left to right: seeds 2024, 2025, 2026.\n"
                  "Model-run lines show mean ± SD. Combined stages exclude shared preprocessing and evaluation overhead.",
                  fontsize=9)
    return fig


def prism_outcomes(root):
    frame = load(root, f"{PRISM}/comparison.csv")
    summary = load(root, f"{PRISM}/summary.csv").set_index("variant")
    paired = load(root, f"{PRISM}/paired_differences.csv")
    control = load(root, f"{PRISM}/cuda_repeat_validation.json")[0]
    reference = load(root, f"{PRISM}/native_seed{control['seed']}.json")
    fig, axes = canvas("Held-out PRISM protein imputation and paired variation",
                       "S1 · 1,742 held-out locations · 31 proteins · identical model inputs across graph variants",
                       2, 4, (14, 6.5))
    for ax, (metric, label, baseline_key) in zip(axes[0], [
        ("RMSE", "Held-out RMSE", "RMSE"),
        ("MAE", "Held-out MAE", "MAE"),
        ("mean_feature_PCC", "Mean protein Pearson r", "mean_feature_PCC"),
        ("mean_feature_SPCC", "Mean protein Spearman ρ", "mean_feature_SPCC"),
    ]):
        prism_seeds(ax, frame, metric, summary)
        ax.set_title(label)
        for key, ls in [("observed_mean_baseline", ":"), ("observed_donor_mean_baseline", "--")]:
            value = reference[key].get(baseline_key)
            if value is not None:
                ax.axhline(value, color="#747b83", ls=ls, lw=1)
    for ax, (metric, label, repeat_metric) in zip(axes[1], [
        ("heldout_RMSE_change_vs_native", "Held-out RMSE change", "heldout_RMSE_change"),
        ("mean_PCC_change_vs_native", "Mean Pearson r change", None),
        ("heldout_prediction_RMSE_vs_native", "Prediction-to-native RMSE", "same_backend_same_seed_heldout_prediction_RMSE"),
        ("heldout_prediction_max_absolute_difference", "Max. prediction difference", "same_backend_same_seed_max_absolute_difference"),
    ]):
        prism_seeds(ax, paired, metric)
        ax.set_title(label)
        ax.axhline(0, color="#747b83", lw=.8)
        if repeat_metric is not None:
            ax.axhline(control[repeat_metric], color="#a56810", lw=1.2, ls="-.")
    handles = [Line2D([], [], color="#747b83", ls=":", label="Observed global mean"),
               Line2D([], [], color="#747b83", ls="--", label="Observed donor mean"),
               Line2D([], [], color="#a56810", ls="-.", label="Same-seed native repeat")]
    fig.legend(handles=handles, ncols=3, loc="outside lower center", title_fontsize=8,
               title="Top: held-out metrics, mean ± SD. Bottom: paired against native at the same seed.\n"
                     "Seed points left to right: 2024, 2025, 2026. The native repeat uses seed 2024.")
    return fig


def save(fig, output, name):
    try:
        for extension in ("png", "pdf"):
            path = output / f"{name}.{extension}"
            fig.savefig(path, dpi=300, facecolor="white")
            print(path, flush=True)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", "--results-dir", type=Path, default=ROOT / "results",
                        help="Directory containing archived result tables and experiment subdirectories")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#263440", "axes.titleweight": "bold",
        "pdf.fonttype": 42, "figure.facecolor": "white",
    })
    figures = {
        "theoretical-storage": theoretical,
        "xenium-scaling-cpu": lambda root: scaling(root, "cpu"),
        "xenium-scaling-cuda": lambda root: scaling(root, "cuda"),
        "xenium-relative-scaling": relative_scaling,
        "precision-and-agreement": accuracy,
        "xenium-backend-selection": selection,
        "complete-input-validation": cross_dataset,
        "prism-workflow-cost": prism_cost,
        "prism-imputation-and-pairs": prism_outcomes,
    }
    failed = False
    for name, render in figures.items():
        try:
            save(render(args.input_dir), args.output_dir, name)
        except (OSError, ValueError, KeyError, TypeError) as error:
            warn(f"{name}: figure failed: {error}")
            plt.close("all")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
