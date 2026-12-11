import base64
import io
import json
import math
import os
import sys
import tarfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = [part.strip() for part in line.strip().split(",")]
            if len(parts) < 3 or parts[0] != "CSV":
                continue
            rows.append(parts)
    return rows


def contraction(path):
    points = []
    for parts in read_rows(path):
        if parts[1] != "contraction" or not parts[4].isdigit():
            continue
        points.append(
            {
                "precision": parts[3],
                "m": int(parts[4]),
                "n": int(parts[5]),
                "k": int(parts[6]),
                "tier": parts[8],
                "uniform_ms": float(parts[9]),
                "tiered_ms": float(parts[10]),
                "speedup": float(parts[11]),
                "error": float(parts[12]),
            }
        )
    return points


def transpose(path):
    cases = []
    for parts in read_rows(path):
        if parts[1] != "transpose" or not parts[3].isdigit():
            continue
        cases.append(
            {
                "mode": parts[2],
                "blocks": int(parts[3]),
                "elements": int(parts[4]),
                "grouped_ms": float(parts[5]),
                "per_block_ms": float(parts[6]),
                "speedup": float(parts[7]),
                "grouped_gbps": float(parts[8]),
                "per_block_gbps": float(parts[9]),
            }
        )
    return cases


def geomean(values):
    return math.exp(sum(math.log(value) for value in values) / len(values))


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


COLORS = {"fp64": "#1f4e79", "fp32": "#c0504d"}
STYLE = {"fp64": "-", "fp32": "--"}
MARKERS = {"fp64": "o", "fp32": "s"}


def figure_contraction(points, path):
    figure, axes = plt.subplots(2, 3, figsize=(13.5, 7.4), dpi=200)
    tiers = ["large", "medium", "small"]
    titles = {
        "large": "(a) Large tier: 94 pairs, M=64-1024",
        "medium": "(b) Medium tier: k=16, 18 aspect shapes",
        "small": "(c) Small tier: m=2, N=4-512",
    }
    ticks = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    labels = ["0.25x", "0.5x", "1x", "2x", "4x", "8x", "16x"]
    for column, tier in enumerate(tiers):
        for row, precision in enumerate(["fp64", "fp32"]):
            axis = axes[row][column]
            subset = [p for p in points if p["tier"] == tier and p["precision"] == precision]
            if tier == "small":
                subset = [p for p in subset if p["m"] == 2]
                for k in sorted({p["k"] for p in subset}):
                    series = sorted([p for p in subset if p["k"] == k], key=lambda p: p["n"])
                    axis.plot(
                        [p["n"] for p in series],
                        [p["speedup"] for p in series],
                        marker="o" if k == 4 else ("s" if k == 16 else "^"),
                        markersize=3.4,
                        linewidth=1.4,
                        color=COLORS[precision],
                        alpha=1.0 if k == 4 else 0.62,
                        linestyle=STYLE[precision] if k == 4 else ":",
                        label="k=%d" % k,
                    )
            elif tier == "medium":
                groups = {}
                for point in subset:
                    groups.setdefault(point["m"] * point["n"], []).append(point["speedup"])
                keys = sorted(groups)
                axis.plot(
                    keys,
                    [median(groups[key]) for key in keys],
                    marker=MARKERS[precision],
                    markersize=3.4,
                    linewidth=1.5,
                    color=COLORS[precision],
                    linestyle=STYLE[precision],
                )
                axis.fill_between(
                    keys,
                    [min(groups[key]) for key in keys],
                    [max(groups[key]) for key in keys],
                    color=COLORS[precision],
                    alpha=0.16,
                )
            else:
                series = sorted(subset, key=lambda p: p["m"])
                axis.plot(
                    [p["m"] for p in series],
                    [p["speedup"] for p in series],
                    marker=MARKERS[precision],
                    markersize=3.4,
                    linewidth=1.5,
                    color=COLORS[precision],
                    linestyle=STYLE[precision],
                )
                if precision == "fp32":
                    axis.text(
                        0.5,
                        0.12,
                        "null control: both paths call cuBLAS",
                        transform=axis.transAxes,
                        ha="center",
                        fontsize=6.8,
                        color="#444444",
                    )
            axis.axhline(1.0, color="#555555", linewidth=0.9)
            axis.set_xscale("log", base=2)
            axis.set_yscale("log", base=2)
            axis.set_ylim(0.2, 24.0)
            axis.set_yticks(ticks)
            axis.set_yticklabels(labels)
            axis.grid(True, which="both", color="#dddddd", linewidth=0.5)
            axis.set_title(titles[tier], fontsize=9)
            axis.set_xlabel(
                "M" if tier == "large" else ("M*N" if tier == "medium" else "N"),
                fontsize=8.5,
            )
            axis.set_ylabel("%s speedup" % precision.upper(), fontsize=8.5)
            axis.tick_params(labelsize=7.5)
            if tier != "large":
                axis.legend(fontsize=7, frameon=False, loc="upper left")
    figure.suptitle(
        "Kernel-time speedup of the TIDES path against grouped cuBLAS batched GEMM "
        "(1x = parity, sample sizes 5-27 shapes per panel)",
        fontsize=9.5,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path)
    plt.close(figure)


def figure_transpose(cases_by_node, path):
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=200)
    order = ["grouped-transpose", "grouped-flat-grid", "tile-sized-blocks"]
    labels = {
        "grouped-transpose": "one CTA per block",
        "grouped-flat-grid": "CTA budget, 250-200k element blocks",
        "tile-sized-blocks": "CTA budget, 250-8000 element blocks",
    }
    markers = {"grouped-transpose": "s", "grouped-flat-grid": "^", "tile-sized-blocks": "o"}
    for name in order:
        cases = [case for case in cases_by_node[name] if case["mode"] == "heterogeneous"]
        cases.sort(key=lambda case: case["blocks"])
        axes[0].plot(
            [case["blocks"] for case in cases],
            [case["speedup"] for case in cases],
            marker=markers[name],
            markersize=4,
            linewidth=1.5,
            label=labels[name],
        )
    axes[0].axhline(1.0, color="#555555", linewidth=0.9)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("blocks per input tensor", fontsize=8.5)
    axes[0].set_ylabel("per-block / grouped time", fontsize=8.5)
    axes[0].set_title("(a) Grouped launch against one launch per block", fontsize=9)
    axes[0].grid(True, which="both", color="#dddddd", linewidth=0.5)
    axes[0].tick_params(labelsize=7.5)
    axes[0].legend(fontsize=7, frameon=False)

    tile = sorted(
        [case for case in cases_by_node["tile-sized-blocks"] if case["mode"] == "heterogeneous"],
        key=lambda case: case["blocks"],
    )
    axes[1].plot(
        [case["blocks"] for case in tile],
        [case["grouped_gbps"] for case in tile],
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="grouped",
    )
    axes[1].plot(
        [case["blocks"] for case in tile],
        [case["per_block_gbps"] for case in tile],
        marker="s",
        markersize=4,
        linewidth=1.5,
        label="one launch per block",
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("blocks per input tensor", fontsize=8.5)
    axes[1].set_ylabel("effective bandwidth (GB/s)", fontsize=8.5)
    axes[1].set_title("(b) Delivered bandwidth, 250-8000 element blocks", fontsize=9)
    axes[1].grid(True, which="both", color="#dddddd", linewidth=0.5)
    axes[1].tick_params(labelsize=7.5)
    axes[1].legend(fontsize=7, frameon=False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def figure_summary(points, path):
    figure, axis = plt.subplots(figsize=(6.8, 3.9), dpi=200)
    tiers = ["small", "medium", "large", "all"]
    positions = list(range(len(tiers)))
    width = 0.36
    for index, precision in enumerate(["fp64", "fp32"]):
        values = []
        for tier in tiers:
            subset = [p for p in points if p["precision"] == precision and (tier == "all" or p["tier"] == tier)]
            values.append(geomean([p["speedup"] for p in subset]))
        offset = -width / 2 if index == 0 else width / 2
        bars = axis.bar([p + offset for p in positions], values, width,
                        label="observed, %s" % precision.upper(), color=COLORS[precision])
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value * 1.06, "%.2fx" % value,
                      ha="center", fontsize=7.2, color=COLORS[precision])
    axis.axhline(2.14, color=COLORS["fp64"], linewidth=1.0, linestyle="--",
                 label="paper FP64 2.14x")
    axis.axhline(1.69, color=COLORS["fp32"], linewidth=1.0, linestyle=":",
                 label="paper FP32 1.69x")
    axis.axhline(1.0, color="#555555", linewidth=0.8)
    axis.set_ylim(0.0, 6.6)
    axis.set_xticks(positions)
    axis.set_xticklabels(["Small", "Medium", "Large", "All 50 shapes"], fontsize=8.5)
    axis.set_ylabel("geometric-mean speedup", fontsize=8.5)
    axis.set_title("Observed geometric means by tier, against the paper's workload geomeans", fontsize=9, pad=12)
    axis.tick_params(labelsize=7.5)
    axis.legend(fontsize=6.8, frameon=False, loc="upper center", ncol=3)
    axis.grid(True, axis="y", color="#dddddd", linewidth=0.5)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results = os.path.join(root, "results")
    figures = os.path.join(results, "figures")
    os.makedirs(figures, exist_ok=True)

    tiered = contraction(os.path.join(results, "tiered-dispatch.csv"))
    figure_contraction(tiered, os.path.join(figures, "tier-speedups.png"))

    cases = {
        name: transpose(os.path.join(results, "%s.csv" % name))
        for name in ["grouped-transpose", "grouped-flat-grid", "tile-sized-blocks"]
    }
    figure_transpose(cases, os.path.join(figures, "transpose-grouping.png"))
    figure_summary(tiered, os.path.join(figures, "geomean.png"))

    summary = {
        "geomean": {
            precision: geomean([p["speedup"] for p in tiered if p["precision"] == precision])
            for precision in ["fp64", "fp32"]
        },
        "tier_geomean": {},
        "count": {},
        "transpose": {},
    }
    for precision in ["fp64", "fp32"]:
        for tier in ["small", "medium", "large"]:
            subset = [
                p["speedup"]
                for p in tiered
                if p["precision"] == precision and p["tier"] == tier
            ]
            summary["tier_geomean"]["%s_%s" % (precision, tier)] = geomean(subset)
            summary["count"]["%s_%s" % (precision, tier)] = len(subset)
    for name, node_cases in cases.items():
        summary["transpose"][name] = [
            {
                "blocks": case["blocks"],
                "speedup": case["speedup"],
                "grouped_gbps": case["grouped_gbps"],
                "per_block_gbps": case["per_block_gbps"],
            }
            for case in sorted(node_cases, key=lambda case: (case["mode"], case["blocks"]))
        ]
    print(json.dumps(summary, indent=2))

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in sorted(os.listdir(figures)):
            archive.add(os.path.join(figures, name), arcname=name)
    if "--bundle" in sys.argv:
        target = sys.argv[sys.argv.index("--bundle") + 1]
        with open(target, "wb") as handle:
            handle.write(buffer.getvalue())
        print("BUNDLE_BEGIN")
        return
    print("FIGURES_BASE64")
    print(base64.b64encode(buffer.getvalue()).decode("ascii"))


if __name__ == "__main__":
    main()

