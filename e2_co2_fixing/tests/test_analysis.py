import numpy as np
import pytest

from src.util.analysis import hierarchical_cluster


def test_hierarchical_cluster_returns_linkage_and_labels_at_cutoff() -> None:
    distances = np.array(
        [
            [0.0, 0.1, 0.8, 0.9],
            [0.1, 0.0, 0.85, 0.9],
            [0.8, 0.85, 0.0, 0.1],
            [0.9, 0.9, 0.1, 0.0],
        ]
    )

    tree, labels = hierarchical_cluster(distances, cutoff=0.2)

    assert tree.shape == (3, 4)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_hierarchical_cluster_rejects_nonsymmetric_matrix() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        hierarchical_cluster(np.array([[0.0, 0.2], [0.3, 0.0]]), cutoff=0.2)
