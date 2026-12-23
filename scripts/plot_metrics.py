"""Draw annotated retrieval metrics over memory/query language pairs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LANGUAGES = ("en", "hi", "roman")
LABELS = ("English", "Hindi", "Romanized\nHindi")


def matrix(pairs, value):
    return np.array([[value(pairs[f"{memory}→{query}"]) for query in LANGUAGES] for memory in LANGUAGES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    pairs = json.loads(args.metrics.read_text(encoding="utf-8"))["by_language_pair"]
    dense = matrix(pairs, lambda row: row["dense"]["hit_at_1"])
    hybrid = matrix(pairs, lambda row: row["hybrid"]["hit_at_1"])
    lexical = matrix(pairs, lambda row: row["gold_keyword_hit_rate"])
    delta = hybrid - dense

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.3), layout="constrained")
    delta_range = max(0.1, float(np.max(np.abs(delta))))
    panels = [
        (dense, "Dense only · Hit@1", "Blues", 0, 1, False),
        (hybrid, "Mem0 hybrid · Hit@1", "Blues", 0, 1, False),
        (delta, "Hybrid minus dense · Hit@1", "RdBu", -delta_range, delta_range, True),
        (lexical, "Gold memory found by keyword search", "Greens", 0, 1, False),
    ]
    for axis, (values, title, cmap, low, high, difference) in zip(axes.flat, panels):
        axis.imshow(values, vmin=low, vmax=high, cmap=cmap)
        axis.set(title=title, xticks=range(3), xticklabels=LABELS, yticks=range(3), yticklabels=LABELS,
                 xlabel="Query language", ylabel="Stored memory language")
        for row in range(3):
            for col in range(3):
                value = values[row, col]
                label = f"{100 * value:+.1f} pp" if difference else f"{100 * value:.1f}%"
                dark_cell = abs(value) > .7 * delta_range if difference else value > .6
                axis.text(col, row, label, ha="center", va="center", fontsize=12,
                          fontweight="bold", color="white" if dark_cell else "#18242d")
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)

    fig.suptitle("IndicMemoryBench | First controlled retrieval benchmark\n60 matched questions in each language pair", fontsize=16, fontweight="bold")
    fig.savefig(args.metrics.with_name("language_matrix.png"), dpi=170)


if __name__ == "__main__":
    main()
