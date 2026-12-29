import math
import multiprocessing as mp
from collections.abc import Callable

import edlib  # type: ignore
import numpy as np
from magicsoup.biology import Cell
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_samples


def revcompl(seq: str) -> str:
    """Get reverse complement of DNA string"""
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def ses(x: float, s: float, a: float = 0.2) -> float:
    """Simple exponential smoothing s for new value x with smoothing factor a"""
    if math.isnan(x):
        return s
    if math.isnan(s):
        return x
    return a * x + (1 - a) * s


# TODO: test
def get_cdss(cell: Cell) -> list[str]:
    """Get coding regions as DNA sequence of all translated domains concatenated"""
    n = len(cell.genome)
    seqs = []

    for prot in cell.proteome:
        if prot.is_53:
            cds_start = prot.cds_start
            for dom in prot.domains:
                dom_start = cds_start + dom.start
                dom_end = cds_start + dom.end
                seqs.append(cell.genome[dom_start : min(dom_end, n)])
                if dom_end > n:
                    seqs.append(cell.genome[0 : dom_end % n])

    for prot in cell.proteome:
        if not prot.is_53:
            cds_start = n - prot.cds_start
            for dom in prot.domains:
                dom_start = cds_start - dom.start
                dom_end = cds_start - dom.end
                seqs.append(revcompl(cell.genome[max(dom_start, 0) : max(dom_end, 0)]))
                if dom_start < 0:
                    seqs.append(revcompl(cell.genome[n + dom_start : n + dom_end]))
                elif dom_end < 0:
                    seqs.append(revcompl(cell.genome[n : n + dom_end]))

    return seqs


def proteinset(cell: Cell) -> set[str]:
    """Gather related proteins in proteome as set of strings"""
    out = set()
    for protein in cell.proteome:
        doms = str(protein).split(" | ")
        doms = [d for d in doms if "inhibitor" not in d and "activator" not in d]
        out.add(" | ".join(doms))
    return out


def kmers(seq: str, k: int = 9) -> set[str]:
    """Get set of all k-mers in sequence (k=9 is good for 1000 bp)"""
    seq = seq.upper()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def jaccard[T](a: set[T], b: set[T]) -> float:
    """Get jaccard similarity from 2 sets of elements"""
    return len(a & b) / len(a | b)


def ani_from_jaccard(jacc: float, kmer: int = 21) -> float:
    """
    Get Average Nucleotide Identity (ANI)
    from Jaccard similarity using Mash equation.
    """
    if jacc <= 0:
        return 0.0  # no shared k-mers
    d = -math.log(2 * jacc / (1 + jacc)) / kmer  # Mash distance
    return 1 - d


def nwident(seq1: str, seq2: str) -> float:
    """Get Needleman-Wunsch identity"""
    n = max(len(seq1), len(seq2))
    if n == 0:
        return 1.0
    res = edlib.align(seq1, seq2, mode="NW")
    return 1 - res["editDistance"] / n


def simmatrix[T](eles: list[T], fun: Callable[[T, T], float]) -> np.ndarray:
    """similarity matrix for list of elements"""
    n = len(eles)
    idxpairs = [(i, j) for i in range(n) for j in range(i, n)]
    seqpairs = [(eles[i], eles[j]) for i, j in idxpairs]

    with mp.Pool() as pool:
        dists = pool.starmap(fun, seqpairs)

    out = np.zeros((n, n))
    for (i, j), d in zip(idxpairs, dists):
        out[i, j] = d
        out[j, i] = d

    return out


def avglinkage(D: np.ndarray) -> np.ndarray:
    """Compute average linkage matrix from distance matrix"""
    condensed = squareform(D)
    return linkage(condensed, method="average")


def fclust(tree: np.ndarray, cutoff: float) -> np.ndarray:
    """Flat clustering based on linkage matrix and cutoff. Returns labels"""
    return fcluster(tree, t=cutoff, criterion="distance")


def silhouettes(
    D: np.ndarray,
    labels: np.ndarray,
    medoids: np.ndarray | None = None,
) -> np.ndarray:
    """Compute cell silhouettes, optionally using supplied cluster medoid indices.

    With no medoids, use the standard silhouette definition based on within-cluster and nearest
    other-cluster average distances. With medoids, each cell's own-cluster distance is measured
    to its cluster's medoid, and its other-cluster distance is the nearest other cluster medoid.
    A single-cluster partition has undefined silhouette values.
    """
    l = np.unique(labels)
    n = len(l)
    if n < 2:
        return np.full(D.shape[0], np.nan)

    if medoids is None:
        if n == len(labels):
            return np.zeros(D.shape[0])
        return silhouette_samples(D, labels, metric="precomputed")

    i = np.searchsorted(l, labels)
    a = D[np.arange(len(labels)), medoids[i]]
    d = D[:, medoids].copy()
    d[np.arange(len(labels)), i] = np.inf
    b = d.min(axis=1)
    max_ab = np.maximum(a, b)
    s = np.zeros(len(labels), dtype=float)
    np.divide(
        b - a,
        max_ab,
        out=s,
        where=np.isfinite(max_ab) & (max_ab > 0),
    )
    return s


def medoids(D: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return each cluster's medoid row index, ordered by sorted cluster label."""
    indices = []
    for cluster in np.unique(labels):
        members = np.flatnonzero(labels == cluster)
        indices.append(members[np.argmin(D[np.ix_(members, members)].sum(axis=1))])
    return np.array(indices, dtype=int)


def medoiddists(D: np.ndarray, labels: np.ndarray, medoids: np.ndarray) -> np.ndarray:
    """Return each element's distance to its cluster medoid.

    Medoid indices must be ordered by sorted unique cluster label, as returned by ``medoids``.
    """
    cluster_indices = np.searchsorted(np.unique(labels), labels)
    return D[np.arange(len(labels)), medoids[cluster_indices]]
