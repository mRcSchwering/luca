import math
import multiprocessing as mp
from pathlib import Path

import edlib  # type: ignore
import magicsoup as ms
import matplotlib as mpl
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from magicsoup.biology import CatalyticDomain, Cell, RegulatoryDomain, TransporterDomain
from mizani.formatters import percent_format
from plotnine import *  # pylint: disable=W0614,W0401

from src.config import DEVICE
from src.experiment import CReplicator, EnergyKiller, EnergyTaxer, XReplicator
from src.util.misc import ani_from_jaccard, jaccard

_NA_COL = "#595959"
_PE_WHITE_OUTLINE = [
    path_effects.Stroke(linewidth=3, foreground="white"),
    path_effects.Normal(),
]


def tabcolors(vals: list[str], dark=True, NA="other") -> dict[str, str]:
    s = 0 if dark else 1
    colormap = mpl.colormaps["tab20"]
    vals = list(dict.fromkeys(vals))
    cols = {}
    for i, d in enumerate(vals):
        cols[d] = mpl.colors.rgb2hex(colormap(i * 2 + s))
    cols[NA] = _NA_COL
    return cols


def plot_genome_sizes(runsdir: Path) -> tuple[ggplot, str]:
    world = ms.World.from_file(rundir=runsdir, device=DEVICE)
    n_cells = world.culture.N2
    dom_size = world.cells.genomics.dom_size_nt

    records: list[dict] = []
    genomes = ms.StrArray.from_strings([ms.random_genome() for _ in range(n_cells)])
    proteomes = world.cells.genomics.translate_genomes(genomes=genomes)
    for proteome in proteomes:
        n_prots = len(proteome)
        records.append({"n": n_prots, "v": "proteins/genome"})
        if n_prots > 0:
            n_doms = sum(len(d[0]) for d in proteome)
            records.append({"n": n_doms / n_prots, "v": "domains/protein"})
            records.append({"n": n_doms * dom_size / 500, "v": "coding bps/bp"})

    df = pd.DataFrame.from_records(records)
    df["v"] = pd.Categorical(
        df["v"],
        categories=["proteins/genome", "domains/protein", "coding bps/bp"],
        ordered=True,
    )

    avgs = df.groupby(["v"])["n"].median().reset_index()
    avgs["l"] = [f"{d:.1f}" for d in avgs["n"]]
    q01 = df.groupby(["v"])["n"].quantile(0.1).reset_index()
    q01["l"] = [f"{d:.1f}" for d in q01["n"]]
    q09 = df.groupby(["v"])["n"].quantile(0.9).reset_index()
    q09["l"] = [f"{d:.1f}" for d in q09["n"]]
    return (
        ggplot(df)
        + geom_histogram(aes(x="n", y=after_stat("width*density")), bins=10)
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
        + facet_wrap("v", ncol=3, scales="free_x")
        + theme(
            figure_size=(8, 2),
            axis_title_y=element_blank(),
            axis_title_x=element_blank(),
        )
    ), "0-genomes.png"


def plot_mutations(
    runsdir: Path,
) -> tuple[ggplot, str]:
    world = ms.World.from_file(rundir=runsdir, device=DEVICE)
    n = min(world.culture.N2, 1000)
    n_gens = 100
    nth = n_gens // 100
    mutation_factors = [1, 10, 100]

    records = []
    for fact in mutation_factors:
        mutator = ms.Mutator(
            sub_rate=1e-7 * fact,
            indel_rate=1e-8 * fact,
            break_rate=1e-6 * fact,
        )
        orig_genomes = ms.StrArray.from_strings([ms.random_genome() for _ in range(n)])
        genomes = ms.StrArray.from_strings([d for d in orig_genomes])
        label = f"{fact} x" if fact > 1 else "default"
        for gen_i in range(n_gens + 1):
            idxs, mutated = mutator.mutate(genomes=genomes)
            genomes[idxs] = mutated
            if gen_i % nth == 0:
                seqs_a = genomes.tolist()
                seqs_b = orig_genomes.tolist()
                jaccs = [jaccard(a, b) for a, b in zip(seqs_a, seqs_b) if a != b]
                anis = [ani_from_jaccard(d) for d in jaccs]
                n_mut = len(anis)
                records.append(
                    {
                        "generation": gen_i + 1,
                        "mutated": n_mut / n,
                        "Jaccard": float("nan") if n_mut < 1 else sum(jaccs) / n_mut,
                        "ANI": float("nan") if n_mut < 1 else sum(anis) / n_mut,
                        "mutations": label,
                    }
                )

    df = pd.DataFrame.from_records(records)
    df = df.melt(id_vars=["generation", "mutations"])
    df["variable"] = pd.Categorical(
        df["variable"], categories=["mutated", "Jaccard", "ANI"], ordered=True
    )

    return (
        ggplot(df)
        + geom_line(aes(x="generation", y="value", color="mutations"))
        + scale_color_discrete()
        + facet_grid("variable ~ .", scales="free")
        + theme(figure_size=(10, 4), axis_title_y=element_blank())
    ), "0-mutations.png"


def plot_thermodynamics(runsdir: Path) -> tuple[ggplot, str]:
    world = ms.World.from_file(rundir=runsdir, device=DEVICE)
    N2 = world.culture.N2
    genomes = [ms.random_genome() for _ in range(N2)]
    idxs = world.spawn_cells(genomes=genomes)
    is_prot = (world.cells._N_e[idxs] != 0).any(dim=2)
    k_e = world.cells._k_b[idxs] / world.cells._k_f[idxs]
    kes = k_e[is_prot].flatten().tolist()
    N_e = world.cells._N_b[idxs][is_prot] - world.cells._N_f[idxs][is_prot]
    Nes = N_e[N_e != 0].flatten().abs().tolist()

    df = pd.DataFrame(
        {"v": ["Ke"] * len(kes) + ["Stoichiometric number"] * len(Nes), "n": kes + Nes}
    )

    avgs = df.groupby(["v"])["n"].median().reset_index()
    avgs["l"] = [f"{d:.1f}" for d in avgs["n"]]
    q01 = df.groupby(["v"])["n"].quantile(0.1).reset_index()
    q01["l"] = [f"{d:.1f}" for d in q01["n"]]
    q09 = df.groupby(["v"])["n"].quantile(0.9).reset_index()
    q09["l"] = [f"{d:.1f}" for d in q09["n"]]

    return (
        ggplot(df)
        + geom_histogram(aes(x="n", y=after_stat("width*density")), bins=10)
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
        + facet_wrap("v", ncol=3, scales="free_x")
        + scale_x_continuous(trans="log10")
        + theme(
            figure_size=(6, 2),
            axis_title_y=element_blank(),
            axis_title_x=element_blank(),
        )
    ), "0-thermodynamics.png"


def _ekill(x: float) -> float:
    return float(x <= EnergyKiller.e_min)


def _xrep(x: float) -> float:
    return float(x >= XReplicator.x_cost)


def _ptax(x: float) -> float:
    return x * EnergyTaxer.per_prot_cost


def _crep(x: float) -> float:
    return CReplicator.p_max * x / (x + CReplicator.k_m)


def plot_selection(runsdir: Path) -> tuple[ggplot, str]:
    prots = [
        {"t": "line", "p": "ATP tax [mM]", "v": "proteins", "x": x, "y": _ptax(x)}
        for x in range(1000)
    ]
    kills = [
        {"t": "step", "p": "p(death)", "v": "energy [mM]", "x": x / 100, "y": _ekill(x / 100)}
        for x in range(100)
    ]
    xreps = [
        {"t": "step", "p": "p(replication)", "v": "X [mM]", "x": x / 10, "y": _xrep(x / 10)}
        for x in range(1000)
    ]
    sreps = [
        {"t": "line", "p": "p(replication)", "v": "carbon [mM]", "x": x / 10, "y": _crep(x / 10)}
        for x in range(1000)
    ]

    df = pd.DataFrame.from_records(kills + xreps + sreps + prots)
    df["p"] = pd.Categorical(df["p"], categories=["ATP tax [mM]", "p(death)", "p(replication)"])
    df["v"] = pd.Categorical(
        df["v"], categories=["proteins", "energy [mM]", "X [mM]", "carbon [mM]"]
    )

    return (
        ggplot(df, aes(x="x", y="y", color="v"))
        + geom_line(data=df[df["t"] == "line"])
        + geom_step(data=df[df["t"] == "step"])
        + facet_wrap("p", scales="free", ncol=3)
        + labs(color="dependency")
        + theme(figure_size=(8, 2), axis_title=element_blank()),
        "0-selection.png",
    )


def _genome_dist(a: str, b: str) -> tuple[tuple[str, str], float]:
    d = edlib.align(a, b, mode="NW")["editDistance"]
    return ((a, b), d / min(len(a), len(b)))


def _genome_dists(seqs: list[str]) -> np.ndarray:
    n = len(seqs)
    idxpairs = [(i, j) for i in range(n) for j in range(i, n)]
    seqpairs = [(seqs[i], seqs[j]) for i, j in idxpairs]

    with mp.Pool() as pool:
        res = pool.starmap(_genome_dist, seqpairs)

    pair_2_dist = {}
    for pair, dist in res:
        pair_2_dist[pair] = dist

    out = np.zeros((n, n))
    for i, j in idxpairs:
        d = pair_2_dist[(seqs[i], seqs[j])]
        out[i, j] = d
        out[j, i] = d

    return out


def plot_genome_distributions(
    genomes: list[str], proteins: list[int], dists: list[float]
) -> ggplot:
    records: list[dict] = []
    records.extend([{"n": len(d), "v": "genome size"} for d in genomes])
    records.extend([{"n": d, "v": "proteome size"} for d in proteins])
    records.extend([{"n": d, "v": "genomic distances"} for d in dists])

    df = pd.DataFrame.from_records(records)
    df["v"] = pd.Categorical(
        df["v"],
        categories=["genome size", "proteome size", "genomic distances"],
        ordered=True,
    )

    avgs = df.groupby(["v"])["n"].median().reset_index()
    avgs["l"] = [f"{d:.1f}" for d in avgs["n"]]
    q01 = df.groupby(["v"])["n"].quantile(0.1).reset_index()
    q01["l"] = [f"{d:.1f}" for d in q01["n"]]
    q09 = df.groupby(["v"])["n"].quantile(0.9).reset_index()
    q09["l"] = [f"{d:.1f}" for d in q09["n"]]
    return (
        ggplot(df)
        + geom_histogram(aes(x="n", y=after_stat("width*density")), bins=10)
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
        + theme(
            figure_size=(8, 2),
            axis_title_y=element_blank(),
            axis_title_x=element_blank(),
        )
    )


def plot_cell_transcriptome(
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
                records.append({**rec, "start": dom_start, "stop": min(dom_end, n)})

                if dom_end > n:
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


# TODO: a plot for all cell molecule distributions (e.g. as boxplots)
#       and one for the selected cell, but include similar cells
def plot_cell_molecule_distributions(mol_2_conc: dict[str, float], w=6, h=0.3) -> ggplot:
    df = pd.DataFrame({"m": m, "x": x} for m, x in mol_2_conc.items())
    df["m"] = pd.Categorical(df["m"], categories=reversed(list(mol_2_conc)), ordered=True)
    return (
        ggplot(df)
        + geom_col(aes(x="m", y="x"))
        + coord_flip()
        + labs(y="concentration [mM]", x="molecule")
        + theme(figure_size=(w, h * len(mol_2_conc)))
    )


def plot_cellmap(
    df: pd.DataFrame,
    l: str,
    x: str,
    y: str,
    wrap: str,
    mapsize: int,
    w=2,
    h=2,
    ps=0.1,
    trans="identity",
) -> ggplot:
    n = len(set(df[wrap]))
    w = min(n, 3) * w
    h = math.ceil(n / 3) * h
    return (
        ggplot(df)
        + geom_point(aes(x=x, y=y, color=l), size=ps)
        + scale_y_reverse()
        + coord_fixed(ratio=1, xlim=(0, mapsize), ylim=(0, mapsize))
        + coord_cartesian(expand=False)
        + scale_color_continuous(trans=trans)
        + facet_wrap(wrap, ncol=3, scales="fixed")
        + theme(aspect_ratio=1)
        + theme(strip_background=element_blank())
        + theme(
            panel_background=element_blank(), panel_border=element_rect(colour="black", size=0.5)
        )
        + theme(panel_grid_major=element_blank(), panel_grid_minor=element_blank())
        + theme(axis_title=element_blank(), axis_text=element_blank(), axis_ticks=element_blank())
        + theme(figure_size=(w, h))
    )
