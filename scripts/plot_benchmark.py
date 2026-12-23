"""Plot one eval_cs_pibt.sh or eval_argmax.sh output directory."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

MODELS = {
    "base": ("Base", "#2166ac"),
    "gru": ("GRU", "#cc5500"),
    "stacking2": ("Stacking 2", "#007e69"),
    "stacking3": ("Stacking 3", "#8944a2"),
}
MODES = {
    "sampling_naive": ("Sampling without CS-PIBT", "--", "o"),
    "argmax_naive": ("Argmax", "--", "o"),
    "argmax_cs_pibt": ("Argmax + CS-PIBT", "-", "^"),
    "sampling_cs_pibt": ("Sampling + CS-PIBT", ":", "s"),
    "heuristic_random_cs_pibt": ("Heuristic + Random", "--", "o"),
    "heuristic_gnn_cs_pibt": ("Heuristic + GNN", "-.", "D"),
}
PREFERENCE_COLORS = {
    "argmax_cs_pibt": "#2166ac",
    "sampling_cs_pibt": "#cc5500",
    "heuristic_random_cs_pibt": "#007e69",
    "heuristic_gnn_cs_pibt": "#8944a2",
}
MAPS = {"dense_maze": "Dense maze", "random-32-32-20": "Random 32×32 (20%)"}
RATIOS = {"lacam3": ("_over_lacam3", " / LaCAM3"),
          "lb": ("_over_lb", " / lower bound"), "raw": ("", "")}


def read_summaries(root, metrics):
    groups = defaultdict(lambda: defaultdict(dict))
    for path in sorted(root.glob("*_*/*/summary.csv")):
        model, stage = path.parent.parent.name.rsplit("_", 1)
        mode = path.parent.name
        if model not in MODELS or mode not in MODES:
            raise ValueError(f"Unknown model or mode in {path}")
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                name = Path(row["map_name"]).stem
                points = groups[stage][model, mode]
                key = (name, int(row["num_agents"]))
                if key in points:
                    raise ValueError(f"Duplicate point {key} in {path}")
                # Empty means no eligible solved instances. Keep a gap in the curve.
                points[key] = [float(row[col] or "nan") for col in metrics]
    if not groups:
        raise ValueError(f"No <model>_<training>/<mode>/summary.csv under {root}")
    return groups


def draw(stage, series, ratio, output, show_all):
    compare_preferences = all(mode in PREFERENCE_COLORS for _, _, mode in series)
    _, suffix = RATIOS[ratio]
    labels = ["Success rate", "SOC" + suffix]
    if show_all:
        labels.append("Makespan" + suffix)
    maps = sorted({name for points in series.values() for name, _ in points})
    rows = math.ceil(len(series) / 2)
    height = 3 * len(labels) + 0.25 * rows + 0.8
    fig, axes = plt.subplots(len(labels), len(maps), squeeze=False, sharex="col",
                             figsize=(max(8, 5.4 * len(maps) + 1), height))
    handles = {}
    for col, name in enumerate(maps):
        counts = sorted({n for points in series.values() for m, n in points if m == name})
        axes[0, col].set_title(MAPS.get(name, name), weight="bold", pad=12)
        axes[-1, col].set_xlabel("Number of agents")
        axes[-1, col].set_xticks(counts)
        for i, label in enumerate(labels):
            ax = axes[i, col]
            if col == 0:
                ax.set_ylabel(label)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="#dfe5ec", linewidth=0.7)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_ylim(-0.03, 1.03)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            elif ratio != "raw":
                ax.axhline(1, color="#657383", linewidth=1, linestyle="--")
            for (model, training, mode), points in series.items():
                title, color = MODELS[model]
                action, style, marker = MODES[mode]
                if compare_preferences:
                    color = PREFERENCE_COLORS[mode]
                    action = action.removesuffix(" + CS-PIBT")
                else:
                    style = "-" if mode.endswith("_cs_pibt") else "--"
                filled = marker == "s" or training == "finetuned"
                if stage == "all":
                    title += f" ({training})"
                values = [points.get((name, n), [math.nan] * len(labels))[i] for n in counts]
                line, = ax.plot(counts, values, color=color, linestyle=style,
                                marker=marker, markerfacecolor=color if filled else "white",
                                markeredgewidth=1.4, linewidth=1.9)
                handles[f"{title} · {action}"] = line

    heading = "CS-PIBT preferences" if compare_preferences else "Policy benchmark"
    fig.suptitle(f"{heading} · {stage.capitalize()}", fontsize=16, weight="bold")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2,
               frameon=False, fontsize=9, handlelength=3)
    fig.tight_layout(rect=(0, (0.25 * rows + 0.15) / height, 1, 0.95), h_pad=1.4)
    path = output / f"{stage}_{ratio}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    print(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory for one experiment run")
    parser.add_argument("--ratio", choices=RATIOS, default="lacam3",
                        help="Denominator for SOC and makespan (raw for absolute values)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--all", action="store_true",
                        help="Include all models and makespan in the same figure")
    args = parser.parse_args()
    suffix, _ = RATIOS[args.ratio]
    metrics = ["success_rate", "soc" + suffix]
    if args.all:
        metrics.append("makespan" + suffix)
    groups = read_summaries(args.run_dir, metrics)
    output = args.output_dir or args.run_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    compare_preferences = all(
        mode in PREFERENCE_COLORS
        for group in groups.values() for _, mode in group
    )
    figures = defaultdict(dict)
    for training, group in groups.items():
        for (model, mode), points in group.items():
            if not args.all:
                models = ("base",) if compare_preferences else ("base", "gru", "stacking2")
                if training != "pretrained" or model not in models:
                    continue
                if compare_preferences and mode not in PREFERENCE_COLORS:
                    continue
            stage = "all" if args.all else training
            figures[stage][model, training, mode] = points
    if not figures:
        parser.error("No matching pretrained results. Try --all.")
    for stage, series in figures.items():
        draw(stage, series, args.ratio, output, args.all)


if __name__ == "__main__":
    main()
