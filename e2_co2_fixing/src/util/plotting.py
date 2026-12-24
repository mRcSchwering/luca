import math
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from magicsoup.biology import CatalyticDomain, Cell, RegulatoryDomain, TransporterDomain
from matplotlib.figure import Figure
from mizani.formatters import percent_format
from plotnine import *  # pylint: disable=W0614,W0401
from scipy.cluster.hierarchy import dendrogram, fcluster, is_valid_linkage

_PE_WHITE_OUTLINE = [
    path_effects.Stroke(linewidth=3, foreground="white"),
    path_effects.Normal(),
]


def timeseries(
    data: dict[str, dict[str, list[tuple[float, float]]]],
    xlab: str,
    collab: str,
    figsize=(6, 3),
    trans="identity",
) -> ggplot:
    records = []
    cols = []
    for grid, value in data.items():
        for col, xy in value.items():
            cols.append(col)
            for x, y in xy:
                records.append({"g": grid, "c": col, "x": x, "y": y})

    df = pd.DataFrame.from_records(records)
    df["g"] = pd.Categorical(df["g"], categories=list(data))
    df["c"] = pd.Categorical(df["c"], categories=list(dict.fromkeys(cols)))

    return (
        ggplot(df)
        + geom_line(aes(x="x", y="y", color="c"))
        + scale_y_continuous(trans=trans)
        + scale_x_continuous(trans=trans)
        + labs(x=xlab, color=collab)
        + facet_grid("g ~ .", scales="free")
        + theme(figure_size=figsize, axis_title_y=element_blank())
    )


def wrapped_timeseries(
    data: Mapping[str, Sequence[tuple[float, float]]],
    xlab: str,
    events: Iterable[float] = (),
    ncol=3,
    trans="identity",
    figsize=(6, 3),
    alpha=0.3,
    sharex: bool = False,
) -> ggplot:
    records = []
    for wrap, values in data.items():
        for x, y in values:
            records.append({"w": wrap, "x": x, "y": y})

    df = pd.DataFrame.from_records(records)
    df["w"] = pd.Categorical(df["w"], categories=list(data))

    return (
        ggplot(df, aes(x="x", y="y"))
        + geom_line()
        + geom_vline(xintercept=events, color="red", alpha=alpha, linetype="dashed")
        + scale_y_continuous(trans=trans)
        + (
            facet_grid("w ~ .", scales="free")
            if sharex
            else facet_wrap("w", scales="free", ncol=ncol)
        )
        + labs(x=xlab)
        + theme(figure_size=figsize, axis_title_y=element_blank())
    )


def mathfuns(
    data: dict[str, dict[str, list[tuple[float, float]]]], collab: str, ncol=3, figsize=(8, 2)
) -> ggplot:
    cols = []
    records = []
    for wrap, value in data.items():
        for col, xys in value.items():
            cols.append(col)
            for x, y in xys:
                records.append({"x": x, "y": y, "c": col, "w": wrap})

    df = pd.DataFrame.from_records(records)
    df["w"] = pd.Categorical(df["w"], categories=list(data))
    df["c"] = pd.Categorical(df["c"], categories=cols)

    return (
        ggplot(df)
        + geom_line(aes(x="x", y="y", color="c"))
        + facet_wrap("w", scales="free", ncol=ncol)
        + labs(color=collab)
        + theme(figure_size=figsize, axis_title=element_blank())
    )


def distros(
    data: dict[str, list[float]], ncol=3, flip: bool = True, trans="identity", figsize=(8, 1.5)
) -> ggplot:
    records = []
    for wrap, ys in data.items():
        records.extend([{"w": wrap, "x": 1, "y": y} for y in ys])

    df = pd.DataFrame.from_records(records)
    df["w"] = pd.Categorical(df["w"], categories=list(data))

    return (
        ggplot(df, aes(x="x", y="y"))
        + geom_violin(fill="gray", color="gray")
        + geom_boxplot()
        + scale_y_continuous(trans=trans)
        + facet_wrap("w", ncol=ncol, scales="free")
        + (coord_flip() if flip else None)
        + theme(figure_size=figsize, axis_title=element_blank())
    )


def hists(data: dict[str, list[float]], bins=10, trans="identity", figsize=(8, 2)) -> ggplot:
    records = [{"n": d, "v": k} for k, v in data.items() for d in v]
    df = pd.DataFrame.from_records(records)
    df["v"] = pd.Categorical(df["v"], categories=list(data), ordered=True)

    avgs = df.groupby(["v"])["n"].median().reset_index()
    avgs["l"] = [f"{d:.1f}" for d in avgs["n"]]
    q01 = df.groupby(["v"])["n"].quantile(0.1).reset_index()
    q01["l"] = [f"{d:.1f}" for d in q01["n"]]
    q09 = df.groupby(["v"])["n"].quantile(0.9).reset_index()
    q09["l"] = [f"{d:.1f}" for d in q09["n"]]
    return (
        ggplot(df)
        + geom_histogram(aes(x="n", y=after_stat("width*density")), bins=bins)
        + geom_vline(aes(xintercept="n"), data=avgs, linetype="dashed", alpha=0.5)
        + geom_vline(aes(xintercept="n"), data=q09, linetype="dashed", alpha=0.2)
        + geom_vline(aes(xintercept="n"), data=q01, linetype="dashed", alpha=0.2)
        + geom_text(
            aes(x=np.inf, y=np.inf, label="l"),
            ha="right",
            va="top",
            data=avgs,
            size=8,
            path_effects=_PE_WHITE_OUTLINE,
        )
        + scale_y_continuous(labels=percent_format())
        + facet_wrap("v", nrow=1, scales="free_x")
        + scale_x_continuous(trans=trans)
        + theme(
            figure_size=figsize,
            axis_title_y=element_blank(),
            axis_title_x=element_blank(),
        )
    )


def rugscatter(
    x: list[float],
    y: list[float],
    xlab: str,
    ylab: str,
    figsize=(4, 4),
    trans="identity",
    square: bool = False,
) -> ggplot:
    df = pd.DataFrame({"x": x, "y": y})
    gg = (
        ggplot(df, aes(x="x", y="y"))
        + geom_jitter(alpha=0.2, size=0.01, width=0.01, height=0.01)
        + geom_rug(alpha=0.2, size=0.01, sides="bl")
        + scale_x_continuous(trans=trans)
        + scale_y_continuous(trans=trans)
        + labs(x=xlab, y=ylab)
        + theme(figure_size=figsize)
    )

    if not square:
        return gg

    return gg + coord_fixed(ratio=1, xlim=(0, 1), ylim=(0, 1)) + theme(aspect_ratio=1)


def wrapped_densities(
    bkg: dict[str, list[float]],
    hlt: dict[str, dict[str, float]] | None = None,
    xlab: str = "",
    w=2.5,
    h=1,
    trans="identity",
    ncol=4,
    adjust: float = 1,
) -> ggplot:
    records = []
    for mol, concs in bkg.items():
        records.extend({"m": mol, "x": c} for c in concs)

    df_bkg = pd.DataFrame.from_records(records)
    df_bkg["m"] = pd.Categorical(df_bkg["m"], categories=list(bkg))

    w = min(ncol, len(bkg)) * w
    h = math.ceil(len(bkg) / ncol) * h
    gg = (
        ggplot(df_bkg, aes(x="x"))
        + geom_density(color="gray", fill="gray", adjust=adjust, bounds=(0, float("inf")))
        + scale_x_continuous(trans=trans)
        + facet_wrap("m", ncol=ncol, scales="free")
        + labs(x=xlab, color="cell")
        + theme(axis_title_y=element_blank(), figure_size=(w, h))
    )

    if not xlab:
        gg = gg + theme(axis_title_x=element_blank())

    if not hlt:
        return gg

    records = []
    for label, value in hlt.items():
        for mol, conc in value.items():
            records.append({"m": mol, "x": conc, "l": label})

    df_hlt = pd.DataFrame.from_records(records)
    df_hlt["m"] = pd.Categorical(df_hlt["m"], categories=list(bkg))

    return (
        gg
        + geom_vline(aes(xintercept="x", color="l"), df_hlt)
        + theme(legend_position="bottom" if len(hlt) > 1 else "none")
    )


def cell_transcriptome(
    cell: Cell,
    gw=5,
    cdsw=4,
    w=14,
    h=0.2,
) -> ggplot:
    n = len(cell.genome)

    colors = {
        "genome": "dimgray",
        "CDS": "lightgray",
        "catalytic": "#fe218b",
        "transporter": "#21b0fe",
        "regulatory": "#fed700",
    }
    dom_type_map = {
        CatalyticDomain: "catalytic",
        TransporterDomain: "transporter",
        RegulatoryDomain: "regulatory",
    }
    records = [{"tag": "genome", "dir": "", "start": 0, "stop": n, "type": "genome"}]
    for pi, prot in enumerate(cell.proteome):
        tag = str(prot)
        rec = {"tag": tag}

        # 5'-3'
        if prot.is_53:
            rec["dir"] = "fwd"
            rec["type"] = "CDS"
            cds_start = prot.cds_start
            cds_end = prot.cds_end
            records.append({**rec, "start": cds_start, "stop": min(cds_end, n)})

            if cds_end > n:
                records.append({**rec, "start": 0, "stop": cds_end % n})

            for dom in prot.domains:
                rec["type"] = dom_type_map[type(dom)]  # type: ignore
                dom_start = cds_start + dom.start
                dom_end = cds_start + dom.end
                records.append({**rec, "start": min(dom_start, n), "stop": min(dom_end, n)})

                if dom_start > n:
                    records.append({**rec, "start": dom_start % n, "stop": dom_end % n})
                elif dom_end > n:
                    records.append({**rec, "start": 0, "stop": dom_end % n})

        # 3'-5'
        else:
            rec["dir"] = "bwd"
            rec["type"] = "CDS"
            cds_start = n - prot.cds_start
            cds_end = n - prot.cds_end
            records.append({**rec, "start": cds_start, "stop": max(cds_end, 0)})

            if cds_end < 0:
                records.append({**rec, "start": n, "stop": n + cds_end})

            for dom in prot.domains:
                rec["type"] = dom_type_map[type(dom)]  # type: ignore
                dom_start = cds_start - dom.start
                dom_end = cds_start - dom.end
                records.append({**rec, "start": max(dom_start, 0), "stop": max(dom_end, 0)})

                if dom_start < 0:
                    records.append({**rec, "start": n + dom_start, "stop": n + dom_end})
                elif dom_end < 0:
                    records.append({**rec, "start": n, "stop": n + dom_end})

    df = pd.DataFrame.from_records(records)
    tags = (
        df.loc[df["dir"] == "fwd", "tag"].unique().tolist()
        + ["genome"]
        + df.loc[df["dir"] == "bwd", "tag"].unique().tolist()
    )
    df["tag"] = pd.Categorical(df["tag"], categories=reversed(tags), ordered=True)
    df["type"] = pd.Categorical(df["type"], categories=list(colors), ordered=True)
    sizes = {d: gw if d == "genome" else cdsw for d in tags}
    return (
        ggplot(df)
        + geom_segment(aes(x="start", y="tag", xend="stop", yend="tag", color="type", size="tag"))
        + scale_color_manual(values=colors)  # pylint: disable=all
        + scale_size_manual(values=sizes)
        + scale_x_continuous(expand=(0, 0, 0, 0.02))
        + guides(size=False)
        + theme(figure_size=(w, h * len(sizes) + 0.3))
        + theme(axis_title_x=element_blank(), axis_title_y=element_blank())
        + theme(legend_position="bottom", legend_title=element_blank(), legend_margin=10.0)
    )


def clustering_cutoff_sweep(
    cutoffs: Sequence[float],
    silhouettes: Sequence[Mapping[str, Sequence[float]]],
    cluster_sizes: Sequence[Mapping[str, int]],
    figsize=(8, 6),
) -> ggplot:
    """Plot partition diagnostics across distance cutoffs.

    For each cutoff, provide per-cluster silhouette values and sizes, keyed by cluster ID.
    """
    if len(cutoffs) == 0 or len(cutoffs) != len(silhouettes) or len(cutoffs) != len(cluster_sizes):
        raise ValueError("cutoffs, silhouettes, and cluster_sizes must have equal nonzero lengths")
    if any(not math.isfinite(cutoff) or cutoff < 0 for cutoff in cutoffs):
        raise ValueError("cutoffs must be finite and nonnegative")
    if any(right <= left for left, right in pairwise(cutoffs)):
        raise ValueError("cutoffs must be in strictly increasing order")

    n_cells: int | None = None
    records: list[dict[str, object]] = []
    cutoff_labels = [str(cutoff) for cutoff in cutoffs]
    for cutoff_idx, (cutoff, silhouette_by_cluster, size_by_cluster) in enumerate(
        zip(cutoffs, silhouettes, cluster_sizes)
    ):
        if not silhouette_by_cluster or silhouette_by_cluster.keys() != size_by_cluster.keys():
            raise ValueError("each cutoff must have matching, nonempty cluster keys")

        total_size = sum(size_by_cluster.values())
        if any(size < 1 for size in size_by_cluster.values()):
            raise ValueError("cluster sizes must be positive")
        if n_cells is None:
            n_cells = total_size
        elif total_size != n_cells:
            raise ValueError("cluster sizes must account for the same cells at every cutoff")

        records.append(
            {
                "metric": "Number of clusters",
                "cutoff": cutoff_labels[cutoff_idx],
                "value": len(size_by_cluster),
                "group": "count",
            }
        )
        for cluster, scores in silhouette_by_cluster.items():
            if len(scores) != size_by_cluster[cluster]:
                raise ValueError("each cluster's silhouette count must match its size")
            if any(not math.isfinite(score) or not -1 <= score <= 1 for score in scores):
                raise ValueError("silhouette scores must be finite and between -1 and 1")
            group = f"{cutoff_idx}:{cluster}"
            records.extend(
                {
                    "metric": "Silhouette width",
                    "cutoff": cutoff_labels[cutoff_idx],
                    "value": score,
                    "group": group,
                }
                for score in scores
            )
            records.append(
                {
                    "metric": "Cluster size",
                    "cutoff": cutoff_labels[cutoff_idx],
                    "value": size_by_cluster[cluster],
                    "group": group,
                }
            )

    df = pd.DataFrame.from_records(records)
    df["cutoff"] = pd.Categorical(df["cutoff"], categories=cutoff_labels, ordered=True)
    counts = df.loc[df["metric"] == "Number of clusters"]
    silhouettes_df = df.loc[df["metric"] == "Silhouette width"]
    sizes = df.loc[df["metric"] == "Cluster size"]
    silhouette_means = (
        silhouettes_df.groupby("cutoff", observed=False)["value"].mean().reset_index()
    )

    return (
        ggplot(df)
        + geom_line(
            data=counts,
            mapping=aes(x="cutoff", y="value", group=1),
            inherit_aes=False,
        )
        + geom_point(
            data=counts,
            mapping=aes(x="cutoff", y="value"),
            inherit_aes=False,
        )
        + geom_boxplot(
            data=silhouettes_df,
            mapping=aes(x="cutoff", y="value", group="group"),
            position=position_dodge(width=0.8),
            width=0.7,
            outlier_alpha=0.2,
            inherit_aes=False,
        )
        + geom_line(
            data=silhouette_means,
            mapping=aes(x="cutoff", y="value", group=1),
            color="red",
            linetype="dashed",
            inherit_aes=False,
        )
        + geom_point(
            data=silhouette_means,
            mapping=aes(x="cutoff", y="value"),
            color="red",
            inherit_aes=False,
        )
        + geom_point(
            data=sizes,
            mapping=aes(x="cutoff", y="value", group="group"),
            position=position_dodge(width=0.8),
            alpha=0.6,
            inherit_aes=False,
        )
        + facet_grid("metric ~ .", scales="free_y", space="free_y")
        + labs(x="Distance cutoff", y=None)
        + theme(figure_size=figsize)
    )


def clustering_stability(
    coclustering: Sequence[Sequence[float]] | np.ndarray,
    linkage_matrix: Sequence[Sequence[float]] | np.ndarray,
    cutoff: float,
    cell_labels: Sequence[str] | None = None,
    figsize=(10, 6),
) -> Figure:
    """Plot a co-clustering heatmap beside its distance-cut dendrogram.

    The co-clustering matrix and linkage must refer to the same cell order. Matrix values are
    pairwise co-clustering frequencies between zero and one.
    """
    matrix = np.asarray(coclustering, dtype=float)
    linkage = np.asarray(linkage_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError("coclustering must be a square matrix for at least two cells")
    n_cells = matrix.shape[0]
    if not np.isfinite(matrix).all() or np.any(matrix < 0) or np.any(matrix > 1):
        raise ValueError("coclustering values must be finite and between 0 and 1")
    if not np.allclose(matrix, matrix.T):
        raise ValueError("coclustering must be symmetric")
    if linkage.shape != (n_cells - 1, 4) or not is_valid_linkage(linkage):
        raise ValueError("linkage_matrix must be a valid linkage for the coclustering cells")
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be finite and nonnegative")
    if cell_labels is not None and len(cell_labels) != n_cells:
        raise ValueError("cell_labels must have one label per cell")

    fig, (ax_heatmap, ax_dendrogram) = plt.subplots(
        1,
        2,
        figsize=figsize,
        gridspec_kw={"width_ratios": [1, 0.65]},
        sharey=True,
    )
    tree = dendrogram(
        linkage,
        orientation="right",
        no_labels=True,
        color_threshold=cutoff,
        above_threshold_color="dimgray",
        ax=ax_dendrogram,
    )
    leaves = tree["leaves"]
    ordered = matrix[np.ix_(leaves, leaves)]
    extent = (0, 10 * n_cells, 0, 10 * n_cells)
    image = ax_heatmap.imshow(
        ordered,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=extent,
        vmin=0,
        vmax=1,
        cmap="magma",
    )

    ordered_clusters = fcluster(linkage, cutoff, criterion="distance")[leaves]
    boundaries = [
        10 * i for i in range(1, n_cells) if ordered_clusters[i] != ordered_clusters[i - 1]
    ]
    for boundary in boundaries:
        ax_heatmap.axvline(boundary, color="white", linewidth=0.8)
        ax_heatmap.axhline(boundary, color="white", linewidth=0.8)

    labels = list(cell_labels) if cell_labels is not None else [str(i) for i in range(n_cells)]
    if n_cells <= 40:
        ordered_labels = [labels[i] for i in leaves]
        centers = np.arange(n_cells) * 10 + 5
        ax_heatmap.set_xticks(centers, ordered_labels, rotation=90)
        ax_heatmap.set_yticks(centers, ordered_labels)
    else:
        ax_heatmap.set_xticks([])
        ax_heatmap.set_yticks([])

    max_distance = max(float(linkage[:, 2].max()), cutoff, 1e-9)
    ax_dendrogram.axvline(cutoff, color="red", linestyle="--", linewidth=1)
    ax_dendrogram.set_xlim(0, max_distance * 1.08)
    ax_heatmap.set_ylim(0, 10 * n_cells)
    ax_dendrogram.set_ylim(0, 10 * n_cells)
    ax_heatmap.set_xlabel("Cell")
    ax_heatmap.set_ylabel("Cell")
    ax_dendrogram.set_xlabel("Average-linkage distance")
    ax_dendrogram.tick_params(axis="y", left=False, labelleft=False)
    fig.colorbar(image, ax=ax_heatmap, fraction=0.046, pad=0.04, label="Co-clustering frequency")
    fig.tight_layout()
    return fig


def medoid_representativeness(
    distances: Mapping[str, Mapping[str, float]],
    medoids: Mapping[str, str],
    figsize=(8, 3),
) -> ggplot:
    """Plot each member's distance to its cluster medoid.

    ``distances`` maps each cluster to cell IDs and their distance from that cluster's medoid;
    ``medoids`` maps each cluster to its medoid cell ID.
    """
    if not distances or distances.keys() != medoids.keys():
        raise ValueError("distances and medoids must have the same nonempty cluster keys")

    records = []
    for cluster, cell_distances in distances.items():
        if not cell_distances or medoids[cluster] not in cell_distances:
            raise ValueError("each cluster must contain its specified medoid")
        for cell, distance in cell_distances.items():
            if not math.isfinite(distance) or distance < 0:
                raise ValueError("medoid distances must be finite and nonnegative")
            if cell == medoids[cluster] and not math.isclose(distance, 0):
                raise ValueError("each medoid must have distance zero to itself")
            records.append(
                {
                    "cluster": cluster,
                    "distance": distance,
                    "is_medoid": cell == medoids[cluster],
                }
            )

    df = pd.DataFrame.from_records(records)
    df["cluster"] = pd.Categorical(df["cluster"], categories=list(distances), ordered=True)
    nonmedoids = df.loc[~df["is_medoid"]]
    medoid_rows = df.loc[df["is_medoid"]]

    return (
        ggplot(df, aes(x="cluster", y="distance"))
        + geom_violin(fill="gray", color="gray", trim=False)
        + geom_boxplot(width=0.15, outlier_alpha=0)
        + geom_jitter(data=nonmedoids, width=0.12, alpha=0.3, size=1, inherit_aes=True)
        + geom_point(
            data=medoid_rows,
            color="red",
            shape="D",
            size=2.5,
            inherit_aes=True,
        )
        + labs(x="Cluster", y="Jaccard distance to cluster medoid")
        + theme(figure_size=figsize)
    )


# def plot_cellmap(
#     df: pd.DataFrame,
#     l: str,
#     x: str,
#     y: str,
#     wrap: str,
#     mapsize: int,
#     w=2,
#     h=2,
#     ps=0.1,
#     trans="identity",
# ) -> ggplot:
#     n = len(set(df[wrap]))
#     w = min(n, 3) * w
#     h = math.ceil(n / 3) * h
#     return (
#         ggplot(df)
#         + geom_point(aes(x=x, y=y, color=l), size=ps)
#         + scale_y_reverse()
#         + coord_fixed(ratio=1, xlim=(0, mapsize), ylim=(0, mapsize))
#         + coord_cartesian(expand=False)
#         + scale_color_continuous(trans=trans)
#         + facet_wrap(wrap, ncol=3, scales="fixed")
#         + theme(aspect_ratio=1)
#         + theme(strip_background=element_blank())
#         + theme(
#             panel_background=element_blank(), panel_border=element_rect(colour="black", size=0.5)
#         )
#         + theme(panel_grid_major=element_blank(), panel_grid_minor=element_blank())
#         + theme(axis_title=element_blank(), axis_text=element_blank(), axis_ticks=element_blank())
#         + theme(figure_size=(w, h))
#     )
