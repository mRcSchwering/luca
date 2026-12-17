from pathlib import Path

import magicsoup as ms
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from magicsoup.biology import CatalyticDomain, Cell, RegulatoryDomain, TransporterDomain
from mizani.formatters import percent_format
from plotnine import *  # pylint: disable=W0614,W0401

from src.config import DEVICE
from src.util.analysis import ani_from_jaccard, seqjaccard

_PE_WHITE_OUTLINE = [
    path_effects.Stroke(linewidth=3, foreground="white"),
    path_effects.Normal(),
]


# TODO: use hists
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
                jaccs = [seqjaccard(a, b) for a, b in zip(seqs_a, seqs_b) if a != b]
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


# TODO: use hists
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


def hists(data: dict[str, list[float]], bins=10, figsize=(8, 2)) -> ggplot:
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
        + theme(
            figure_size=figsize,
            axis_title_y=element_blank(),
            axis_title_x=element_blank(),
        )
    )


def molconcs(data: dict[str, dict[str, list[float]]], w=3, h=0.3, trans="identity") -> ggplot:
    records = []
    for bin, value in data.items():
        for mol, concs in value.items():
            for conc in concs:
                records.append({"m": mol, "c": conc, "b": bin})

    df = pd.DataFrame.from_records(records)
    df["b"] = pd.Categorical(df["b"], categories=list(data), ordered=True)
    df["m"] = pd.Categorical(df["m"], categories=reversed(list(value)), ordered=True)

    w = len(data) * w
    h = len(value) * h
    return (
        ggplot(df)
        + geom_boxplot(aes(x="m", y="c"))
        + scale_y_continuous(trans=trans)
        + coord_flip()
        + facet_grid(". ~ b")
        + labs(y="concentration [mM]")
        + theme(axis_title_y=element_blank(), figure_size=(w, h))
    )


def rugscatter(
    x: list[float], y: list[float], xlab: str, ylab: str, w=4, h=4, trans="identity"
) -> ggplot:
    df = pd.DataFrame({"x": x, "y": y})
    return (
        ggplot(df)
        + geom_jitter(aes(x="x", y="y"), alpha=0.2, size=0.01, width=0.01, height=0.01)
        + geom_rug(sides="bl")
        + coord_fixed(ratio=1, xlim=(0, 1), ylim=(0, 1))
        + scale_x_continuous(trans=trans)
        + scale_y_continuous(trans=trans)
        + labs(x=xlab, y=ylab)
        + theme(aspect_ratio=1, figure_size=(w, h))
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
def cell_molecule_distributions(mol_2_conc: dict[str, float], w=6, h=0.3) -> ggplot:
    df = pd.DataFrame({"m": m, "x": x} for m, x in mol_2_conc.items())
    df["m"] = pd.Categorical(df["m"], categories=reversed(list(mol_2_conc)), ordered=True)
    return (
        ggplot(df)
        + geom_col(aes(x="m", y="x"))
        + coord_flip()
        + labs(y="concentration [mM]", x="molecule")
        + theme(figure_size=(w, h * len(mol_2_conc)))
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
