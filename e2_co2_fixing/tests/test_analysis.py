import numpy as np
import pytest

from src.util.analysis import medoiddists, medoids, silhouettes


@pytest.fixture
def distance_matrix() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.1, 0.8, 0.9],
            [0.1, 0.0, 0.85, 0.9],
            [0.8, 0.85, 0.0, 0.1],
            [0.9, 0.9, 0.1, 0.0],
        ]
    )


@pytest.mark.parametrize(
    ("labels", "medoids", "expected"),
    [
        (
            np.array([4, 4, 9, 9]),
            None,
            np.array(
                [
                    (0.85 - 0.1) / 0.85,
                    (0.875 - 0.1) / 0.875,
                    (0.825 - 0.1) / 0.825,
                    (0.9 - 0.1) / 0.9,
                ]
            ),
        ),
        (
            np.array([4, 4, 9, 9]),
            np.array([0, 2]),
            np.array([1.0, (0.85 - 0.1) / 0.85, 1.0, (0.9 - 0.1) / 0.9]),
        ),
        (
            np.ones(4, dtype=int),
            np.array([0]),
            np.full(4, np.nan),
        ),
    ],
)
def test_silhouettes(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
    medoids: np.ndarray | None,
    expected: np.ndarray,
) -> None:
    scores = silhouettes(distance_matrix, labels, medoids=medoids)

    np.testing.assert_allclose(scores, expected)


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (np.array([4, 4, 9, 9]), np.array([0, 2])),
        (np.array([9, 9, 4, 4]), np.array([2, 0])),
    ],
)
def test_medoids(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
    expected: np.ndarray,
) -> None:
    np.testing.assert_array_equal(medoids(distance_matrix, labels), expected)


def test_medoiddists(distance_matrix: np.ndarray) -> None:
    labels = np.array([4, 4, 9, 9])
    medoid_indices = np.array([0, 2])

    distances = medoiddists(distance_matrix, labels, medoid_indices)

    np.testing.assert_allclose(distances, [0.0, 0.1, 0.0, 0.1])
