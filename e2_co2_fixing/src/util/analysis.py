import math
import multiprocessing as mp
from collections.abc import Callable

import edlib  # type: ignore
import numpy as np
from magicsoup.biology import Cell
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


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


def hierarchical_cluster(
    distance_matrix: np.ndarray,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster a square distance matrix with average linkage and cut it at ``cutoff``.

    Returns the SciPy linkage matrix and a cluster label for each input row, in input order.
    """
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be finite and nonnegative")

    n_cells = distance_matrix.shape[0]
    if n_cells == 1:
        return np.empty((0, 4)), np.ones(1, dtype=int)

    condensed = squareform(distance_matrix)
    tree = linkage(condensed, method="average")
    labels = fcluster(tree, t=cutoff, criterion="distance")
    return tree, labels


def medioid(M: np.ndarray, minimize: bool = True) -> int:
    """Get medioid from a distance or similarity matrix"""
    M = M.sum(axis=1)
    return int(M.argmin() if minimize else M.argmax())
