"""
Draw the result figures of the article from the evaluation files.

    python plot_evaluation_results.py
    python plot_evaluation_results.py --results evaluation/eval_results --output ../VisualInteligenceTemplate/Imgs
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GRAY = "#257de0", "#b3b3b3"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WIDTH = 3.31  # One column of the journal, in inches

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
})


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def horizontal_bars(ax, positions, labels, values, colors):
    """Bars with their value at the tip, so no value axis is needed"""
    ax.barh(positions, values, height=0.62, color=colors)
    for y, value in zip(positions, values):
        ax.text(value + 1.2, y, f"{value:.1f}", va="center_baseline", color=INK)
    ax.set_yticks(positions, labels, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.invert_yaxis()


def plot_retrieval(results):
    ks = [1, 5, 10, 20, 50]
    values = [results["retrieval"][f"recall@{k}"] * 100 for k in ks]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    ax.bar(range(len(ks)), values, width=0.55, color=BLUE)
    for x, value in enumerate(values):
        ax.text(x, value + 1.5, f"{value:.1f}", ha="center", color=INK)
    ax.set_xticks(range(len(ks)), [str(k) for k in ks], color=INK)
    ax.set_xlabel("Number of results kept (K)")
    ax.set_ylabel("Recall@K (%)")
    ax.set_yticks([])
    ax.set_ylim(0, 108)
    ax.spines["left"].set_visible(False)
    return fig


def plot_temporal(records):
    """Where the first result lands: the metrics at each IoU threshold are all equal"""
    right_clip = np.mean([r["predictions"][0] in r["ground_truth"] for r in records]) * 100
    right_video = np.mean([r["temporal_distance"] is not None for r in records]) * 100
    fig, ax = plt.subplots(figsize=(WIDTH, 1.15))
    horizontal_bars(
        ax, [0, 1, 2],
        ["Right clip", "Right video,\nother clip", "Other video"],
        [right_clip, right_video - right_clip, 100 - right_video],
        [BLUE, GRAY, GRAY],
    )
    ax.set_xlabel("Share of queries (%)")
    return fig


def plot_performance(results, records):
    latencies = np.array([r["latency_ms"] for r in records])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    ax.hist(latencies, bins=np.arange(26, 72.1, 2), color=BLUE, rwidth=0.88)
    top = ax.get_ylim()[1]
    for p in (50, 90, 95, 99):
        value = results["performance"][f"p{p}_latency_ms"]
        ax.plot([value, value], [0, top * 1.02], color=INK_2, linewidth=0.8)
        ax.text(value, top * 1.04, f"P{p}\n{value:.1f}", ha="center", va="bottom", color=INK)
    ax.set_xlim(25, 72)
    ax.set_ylim(0, top * 1.25)
    ax.set_yticks([t for t in ax.get_yticks() if t <= top])
    ax.set_xlabel("Time per query (ms)")
    ax.set_ylabel("Number of queries")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.spines["left"].set_visible(False)
    print(f"  Queries slower than 72 ms, outside the figure: {(latencies > 72).sum()}")
    return fig


def plot_components(ablation):
    groups = [
        (None, [("Full system", "Full")]),
        ("One signal alone", [
            ("Keywords (BM25)", "BM25 only"),
            ("Meaning (SBERT)", "SBERT only"),
            ("Images (CLIP)", "CLIP only"),
        ]),
        ("Full system without", [
            ("Images", "Full without CLIP"),
            ("Scene and video context", "Full without context"),
            ("Reranking", "Full without re-ranking"),
            ("Keywords", "Full without BM25"),
        ]),
    ]
    positions, labels, values, titles, y = [], [], [], [], 0.0
    for title, rows in groups:
        if title:
            titles.append((y, title))
            y += 0.9
        for label, name in rows:
            positions.append(y)
            labels.append(label)
            values.append(ablation[name]["retrieval"]["recall@1"] * 100)
            y += 1
        y += 0.25

    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    horizontal_bars(ax, positions, labels, values, [BLUE] + [GRAY] * (len(values) - 1))
    for position, title in titles:
        ax.annotate(title, (0, position), xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="center", color=INK, fontweight="bold")
    ax.set_xlabel("Recall@1 (%)")
    return fig


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=here / "evaluation" / "eval_results")
    parser.add_argument("--output", type=Path, default=here.parent / "VisualInteligenceTemplate" / "Imgs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    results = load(args.results / "evaluation_results_test.json")
    records = load(args.results / "per_query_results_test.json")
    ablation = load(args.results / "ablation_results_dev.json")

    figures = {
        "results_retrieval": plot_retrieval(results),
        "results_temporal": plot_temporal(records),
        "results_performance": plot_performance(results, records),
        "results_components": plot_components(ablation),
    }
    for name, fig in figures.items():
        path = args.output / f"{name}.png"
        fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02)
        print(f"✓ {path}")


if __name__ == "__main__":
    main()
