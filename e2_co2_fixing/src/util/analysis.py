import multiprocessing as mp
import re
from collections import Counter
from itertools import product

import edlib  # type: ignore
import magicsoup as ms
import numpy as np
from sklearn.cluster import DBSCAN


def most_common_genome_cells(world: ms.World) -> list[int]:
    """Get most cells indices with most common genome"""
    idxs: np.ndarray = world.cells.get_cell_idxs().numpy()
    genomes = world.cells.genomes[idxs].tolist()

    genome_cntr = Counter(genomes)
    genome = genome_cntr.most_common(1)[0][0]
    return [i for i, d in enumerate(genomes) if d == genome]


def medioid(D: np.ndarray) -> int:
    """Get medioid from a distance matrix"""
    return int(D.sum(axis=1).argmin())


def seq_ident(seq1: str, seq2: str) -> float:
    """Calculate sequence identity"""
    if seq1 == seq2:
        return 1.0
    if not seq1 and not seq2:
        return 1.0
    if not seq1 or not seq2:
        return 0.0

    result = edlib.align(seq1, seq2, mode="NW", task="path")
    cigar = result["cigar"]

    matches = 0
    columns = 0
    for length, op in re.findall(r"(\d+)([=XID])", cigar):
        length = int(length)
        columns += length
        if op == "=":
            matches += length

    return matches / columns if columns else 1.0


def reledit_dist(seq1: str, seq2: str) -> float:
    """Get relative NW edit distance"""
    if seq1 == seq2:
        return 0.0
    if not seq1 and not seq2:
        return 0.0
    if not seq1 or not seq2:
        return 1.0

    d = edlib.align(seq1, seq2, mode="NW")["editDistance"]
    n = min(len(seq1), len(seq2))
    return float("nan") if n == 0 else d / n


def reledit_dist_matrix(seqs: list[str]) -> np.ndarray:
    """Get relative NW edit distance matrix"""
    n = len(seqs)
    idxpairs = [(i, j) for i in range(n) for j in range(i, n)]
    seqpairs = [(seqs[i], seqs[j]) for i, j in idxpairs]

    with mp.Pool() as pool:
        dists = pool.starmap(reledit_dist, seqpairs)

    out = np.zeros((n, n))
    for (i, j), d in zip(idxpairs, dists):
        out[i, j] = d
        out[j, i] = d

    return out


# TODO: this seems off
def dbscan_cells(D: np.ndarray, n_clsts=10, max_d=1.0) -> dict[str, list[int]]:
    """Cluster cells using DBSCAN to get best coverage from top n clusters"""
    D[np.isnan(D)] = max_d
    eps = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    min_samples = [10, 20, 30, 40, 50]
    results = []
    for e, m in product(eps, min_samples):
        model = DBSCAN(eps=e, min_samples=m, metric="precomputed")
        labels = model.fit(D).labels_
        top_clsts = Counter(labels[labels != -1]).most_common(n_clsts)
        if len(top_clsts) > 0:
            n = sum(d[1] for d in top_clsts)
            results.append((n, e, m))
    if len(results) == 1:
        raise ValueError("Not a single cluster found")
    _, e, m = sorted(results)[-1]
    model = DBSCAN(eps=e, min_samples=m, metric="euclidean")
    labels = model.fit(D).labels_
    labcnts = Counter([d for d in labels if d >= 0]).most_common(n_clsts)
    clsts = {k: [i for i, d in enumerate(labels) if d == k] for k, _ in labcnts}
    return {f"c{k}": d for k, d in clsts.items()}
