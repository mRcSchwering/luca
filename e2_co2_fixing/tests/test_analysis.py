import numpy as np

from src.util.analysis import hclust


def test_hierarchical_cluster_returns_linkage_and_labels_at_cutoff() -> None:
    distances = np.array(
        [
            [0.0, 0.1, 0.8, 0.9],
            [0.1, 0.0, 0.85, 0.9],
            [0.8, 0.85, 0.0, 0.1],
            [0.9, 0.9, 0.1, 0.0],
        ]
    )

    tree, labels = hclust(distances, cutoff=0.2)

    assert tree.shape == (3, 4)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
