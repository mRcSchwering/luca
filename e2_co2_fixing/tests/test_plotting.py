import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.util.plotting import (
    clustering_cutoff_sweep,
    clustering_stability,
    medoid_representativeness,
)


def test_clustering_cutoff_sweep_renders() -> None:
    plot = clustering_cutoff_sweep(
        cutoffs=[0.1, 0.2],
        silhouettes=[
            {"a": [0.8, 0.7], "b": [0.6, 0.5]},
            {"a": [0.8, 0.7, 0.6, 0.5]},
        ],
        cluster_sizes=[{"a": 2, "b": 2}, {"a": 4}],
    )

    fig = plot.draw()
    plt.close(fig)


def test_clustering_stability_renders_aligned_heatmap_and_dendrogram() -> None:
    coclustering = np.array(
        [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
        ],
        dtype=float,
    )
    linkage = np.array(
        [[0, 1, 0.1, 2], [2, 3, 0.2, 2], [4, 5, 0.5, 4]],
        dtype=float,
    )

    fig = clustering_stability(
        coclustering,
        linkage,
        cutoff=0.25,
        cell_labels=["a", "b", "c", "d"],
    )
    fig.canvas.draw()

    assert len(fig.axes) == 3
    assert len(fig.axes[1].lines) == 1
    plt.close(fig)


def test_medoid_representativeness_renders() -> None:
    plot = medoid_representativeness(
        distances={
            "a": {"a1": 0.0, "a2": 0.1},
            "b": {"b1": 0.0, "b2": 0.2},
        },
        medoids={"a": "a1", "b": "b1"},
    )

    fig = plot.draw()
    plt.close(fig)
