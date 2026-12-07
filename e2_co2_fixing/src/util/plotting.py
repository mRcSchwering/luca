from pathlib import Path

import magicsoup as ms
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from mizani.formatters import percent_format
from plotnine import *  # pylint: disable=W0614,W0401

from src.experiment import CReplicator, EnergyKiller, EnergyTaxer, XReplicator
from src.util.misc import ani_from_jaccard, jaccard

_PE_WHITE_OUTLINE = [
    path_effects.Stroke(linewidth=3, foreground="white"),
    path_effects.Normal(),
]


def plot_genome_sizes(runsdir: Path) -> tuple[ggplot, str]:
    world = ms.World.from_file(rundir=runsdir)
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
    world = ms.World.from_file(rundir=runsdir)
    N2 = world.culture.N2
    n_gens = 500
    nth = n_gens // 100
    mutation_factors = [1, 10, 100]

    records = []
    for fact in mutation_factors:
        mutator = ms.Mutator(
            sub_rate=world.mutator.sub_rate * fact,
            indel_rate=world.mutator.indel_rate * fact,
        )
        orig_genomes = ms.StrArray.from_strings([ms.random_genome() for _ in range(N2)])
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
                        "mutated": n_mut / N2,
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
    world = ms.World.from_file(rundir=runsdir)
    N2 = world.culture.N2
    genomes = [ms.random_genome() for _ in range(N2)]
    idxs = world.spawn_cells(genomes=genomes)
    is_prot = (world.cells._N_e[idxs] != 0).any(dim=2)
    k_e = world.cells._k_b[idxs] / world.cells._k_f[idxs]

    df = pd.DataFrame({"Ke": k_e[is_prot].flatten()})
    stats = df.describe(percentiles=[0.1, 0.5, 0.9])
    med = stats.loc[["50%"]].melt()
    std = stats.loc[["10%", "90%"]].melt()

    return (
        ggplot(df)
        + geom_histogram(aes(x="Ke", y=after_stat("width*density")), bins=10)
        + geom_vline(aes(xintercept="value"), med, linetype="dashed", alpha=0.5)
        + geom_vline(aes(xintercept="value"), std, linetype="dashed", alpha=0.2)
        + geom_text(
            aes(x=np.inf, y=np.inf, label="value"),
            ha="right",
            va="top",
            data=med,
            size=8,
            format_string="{:.2e}",
            path_effects=_PE_WHITE_OUTLINE,
        )
        + scale_y_continuous(labels=percent_format())
        + scale_x_continuous(trans="log10")
        + theme(axis_title=element_blank(), legend_position="none")
        + theme(figure_size=(2, 1))
    ), "0-thermodynamics.png"


def plot_stoichiometry(runsdir: Path) -> tuple[ggplot, str]:
    world = ms.World.from_file(rundir=runsdir)
    N2 = world.culture.N2
    genomes = [ms.random_genome() for _ in range(N2)]
    idxs = world.spawn_cells(genomes=genomes)
    is_prot = (world.cells._N_e[idxs] != 0).any(dim=2)
    N_e = world.cells._N_b[idxs][is_prot] - world.cells._N_f[idxs][is_prot]
    N_e = N_e[N_e != 0].flatten()

    df = pd.DataFrame({"Stoichiometric number": N_e.tolist()})

    return (
        ggplot(df)
        + geom_bar(aes(x="Stoichiometric number", y=after_stat("count/sum(count)")))
        + scale_y_continuous(labels=percent_format())
        + theme(axis_title=element_blank(), legend_position="none")
        + theme(figure_size=(2, 1))
    ), "0-stoichiometry.png"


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
        for x in range(100)
    ]
    sreps = [
        {"t": "line", "p": "p(replication)", "v": "carbon [mM]", "x": x / 10, "y": _crep(x / 10)}
        for x in range(100)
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
