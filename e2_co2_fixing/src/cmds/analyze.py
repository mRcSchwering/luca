import json
from argparse import ArgumentParser

import magicsoup as ms
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.chemistry import molecules, pathways
from src.config import DEVICE, IMGSDIR, RUNSDIR
from src.experiment import CReplicator, EnergyKiller, EnergyTaxer, Mutator, XReplicator
from src.util import analysis, plotting
from src.util.misc import (
    fmt_time,
    load_state,
    print_markdown_table,
    read_hparams,
    read_scalar,
    save_ggplot,
)

_molnames = sorted(d.name for d in molecules)
_pathways = list(pathways)


def _plot_selection(**_) -> None:
    data: dict[str, dict[str, list[tuple[float, float]]]] = {
        "ATP tax [mM]": {"proteins": [(x, EnergyTaxer.tax(x)) for x in range(1000)]},
        "p(death)": {"energy [mM]": [(x / 1000, EnergyKiller.pdf(x / 1000)) for x in range(1000)]},
        "p(replication)": {
            "X [mM]": [(x / 1000, XReplicator.pdf(x / 1000)) for x in range(100_000)],
            "carbon [mM]": [(x / 1000, CReplicator.pdf(x / 1000)) for x in range(100_000)],
        },
    }
    gg = plotting.mathfuns(data=data, collab="dependency")
    save_ggplot(gg=gg, name="selection.png")


def _plot_genomes(**_) -> None:
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    n_cells = world.culture.N2
    dom_size = world.cells.genomics.dom_size_nt

    genomes = ms.StrArray.from_strings([ms.random_genome() for _ in range(n_cells)])
    proteomes = world.cells.genomics.translate_genomes(genomes=genomes)

    data = {"proteins/genome": [], "domains/protein": [], "coding bps/bp": []}
    for genome, proteome in zip(genomes, proteomes):
        n_prots = len(proteome)
        data["proteins/genome"].append(n_prots)
        if n_prots > 0:
            n_doms = sum(len(d[0]) for d in proteome)
            data["domains/protein"].append(n_doms / n_prots)
            data["coding bps/bp"].append(n_doms * dom_size / len(genome))

    gg = plotting.distros(data=data, figsize=(8, 1.5))
    save_ggplot(gg=gg, name="genomes.png")


def _plot_thermodynamics(**_) -> None:
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    n = min(world.culture.N2, 1000)

    genomes = [ms.random_genome() for _ in range(n)]
    idxs = world.spawn_cells(genomes=genomes)
    is_prot = (world.cells._N_e[idxs] != 0).any(dim=2)

    Ke = (world.cells._k_b[idxs] / world.cells._k_f[idxs])[is_prot]
    kes = Ke.flatten().tolist()

    Nb = world.cells._N_b[idxs][is_prot]
    Nf = world.cells._N_f[idxs][is_prot]
    ns = torch.cat([Nb, Nf]).flatten().tolist()

    data: dict[str, list[float]] = {"Ke": kes, "coefficient": ns}
    gg = plotting.hists(data=data, trans="log10", figsize=(4, 1))
    save_ggplot(gg=gg, name="thermodynamics.png")


def _plot_mutations(**_) -> None:
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    n = min(world.culture.N2, 1000)
    n_gens = 1000
    nth = n_gens // 100
    factors = {"default": 1, "10x": 10, "100x": 100, "1000x": 1000}

    data: dict[str, dict[str, list[tuple[float, float]]]] = {
        "mutated": {k: [] for k in factors},
        "NW-ED": {k: [] for k in factors},
        "JD": {k: [] for k in factors},
    }

    for key, fact in factors.items():
        mutator = Mutator(factor=fact)
        orig_genomes = ms.StrArray.from_strings([ms.random_genome() for _ in range(n)])
        genomes = ms.StrArray.from_strings([d for d in orig_genomes])
        for gen_i in range(n_gens + 1):
            idxs, mutated = mutator.mutator.mutate(genomes=genomes)
            genomes[idxs] = mutated
            if gen_i % nth == 0:
                seqs_a = genomes.tolist()
                seqs_b = orig_genomes.tolist()
                seqs_a_kmers = [analysis.kmers(d) for d in seqs_a]
                seqs_b_kmers = [analysis.kmers(d) for d in seqs_b]
                jccs = [analysis.jaccard(a, b) for a, b in zip(seqs_a_kmers, seqs_b_kmers)]
                nwids = [analysis.nwident(a, b) for a, b in zip(seqs_a, seqs_b)]
                m = len(jccs)
                gen = gen_i + 1
                data["mutated"][key].append((gen, sum(a != b for a, b in zip(seqs_a, seqs_b)) / n))
                data["NW-ED"][key].append((gen, 1 - np.mean(nwids)))
                data["JD"][key].append((gen, float("nan") if m < 1 else 1 - sum(jccs) / m))

    gg = plotting.timeseries(
        data=data, xlab="generation", collab="rate", trans="log10", figsize=(6, 4)
    )
    save_ggplot(gg=gg, name="mutations.png")


def _plot_proteomes(**_) -> None:
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    n = 100
    n_gens = 1000
    fact = 300
    nth = 5

    mutator = Mutator(factor=fact)
    array = ms.StrArray.from_strings([ms.random_genome() for _ in range(n)])

    genomes = array.tolist()
    idxs = world.spawn_cells(genomes=genomes).tolist()
    cells = [world.get_cell(by_idx=i) for i in idxs]
    saved_genomes = [[analysis.kmers(d) for d in genomes]]
    saved_proteomes = [[analysis.proteinset(d) for d in cells]]
    for gen_i in range(n_gens + 1):
        if gen_i % nth == 0:
            world.kill_cells()
            idxs, mutated = mutator.mutator.mutate(genomes=array)
            array[idxs] = mutated
            genomes = array.tolist()
            idxs = world.spawn_cells(genomes=genomes).tolist()
            cells = [world.get_cell(by_idx=i) for i in idxs]
            saved_genomes.append([analysis.kmers(d) for d in genomes])
            saved_proteomes.append([analysis.proteinset(d) for d in cells])

    gs = [
        1 - analysis.jaccard(a, b)
        for i in range(1, len(saved_genomes))
        for a, b in zip(saved_genomes[0], saved_genomes[i])
    ]

    ps = [
        1 - analysis.jaccard(a, b)
        for i in range(1, len(saved_proteomes))
        for a, b in zip(saved_proteomes[0], saved_proteomes[i])
    ]

    gg = plotting.rugscatter(
        x=gs, y=ps, xlab="genomic distance", ylab="proteomic distance", figsize=(3, 3)
    )
    save_ggplot(gg=gg, name="proteomes.png")


# runs


def _show_runs(initstates: str, **_) -> None:

    records = []
    for initstate in initstates:
        runs = [
            d
            for d in RUNSDIR.glob("*")
            if d.is_dir() and d.name.startswith(f"0-grow-batch-{initstate}-")
        ]
        for run in runs:
            hparams = read_hparams(
                rundir=run, scalars=["Cells/GrowthRate[1/h]", "Cells/Generation"]
            )
            records.append(
                {
                    "run": run.name,
                    "mutation rate": f"{hparams['mutator-factor']:.0f}x",
                    "final growth rate [1/h]": int(hparams["Cells/GrowthRate[1/h]"]),
                    "simulated time": fmt_time(int(hparams["step"])),
                    "wall time": fmt_time(float(int(hparams["time"]))),
                    "generation": int(hparams["Cells/Generation"]),
                    "success": "yes" if int(hparams["Cells/Generation"]) >= 200 else "",
                }
            )
    print_markdown_table(records=records)


# run


def _plot_run_cells(run: str, **_) -> None:
    rundir = RUNSDIR / run
    statedirs = [d for d in rundir.glob("*") if d.is_dir() and d.name.startswith("t=")]
    states = [int(d.name.removeprefix("t=")) for d in statedirs]

    data = {
        "Growth rate [1/h]": [
            (d.step, d.value) for d in read_scalar(rundir=rundir, tag="Cells/GrowthRate[1/h]")
        ],
        "Generation": [
            (d.step, d.value) for d in read_scalar(rundir=rundir, tag="Cells/Generation")
        ],
        "Proteome size": [
            (d.step, d.value) for d in read_scalar(rundir=rundir, tag="Cells/Proteins")
        ],
        "Passage": [(d.step, d.value) for d in read_scalar(rundir=rundir, tag="Other/Passage")],
    }
    gg = plotting.wrapped_timeseries(
        data=data, events=states, xlab="time [s]", ncol=2, figsize=(5, 3)
    )
    save_ggplot(gg=gg, label=run, name="cells.png")


def _plot_run_molecules(run: str, **_) -> None:
    rundir = RUNSDIR / run
    statedirs = [d for d in rundir.glob("*") if d.is_dir() and d.name.startswith("t=")]
    states = [int(d.name.removeprefix("t=")) for d in statedirs]

    data = {
        f"{m} [mM]": [
            (d.step, d.value) for d in read_scalar(rundir=rundir, tag=f"MoleculesInt/{m}[mM]")
        ]
        for m in _molnames
    }
    gg = plotting.wrapped_timeseries(data=data, events=states, xlab="time [s]", figsize=(8, 18))
    save_ggplot(gg=gg, label=run, name="molecules.png")


# state


def _plot_state_cells(run: str, state: str, **_) -> None:
    world = load_state(run=run, state=state)

    alive: np.ndarray = world.cells.alive.numpy()
    genomes = world.cells.genomes[alive].tolist()
    proteins = world.cells.proteins[alive].tolist()
    ages = world.cells.ages[alive].tolist()

    data: dict[str, list[float]] = {
        "genome size": [len(d) for d in genomes],
        "proteome size": proteins,
        "age [s]": ages,
    }
    gg = plotting.wrapped_densities(bkg=data, h=1.5, adjust=3)
    save_ggplot(gg=gg, label=f"{run}/{state}", name="cells.png")


def _plot_state_molecules(run: str, state: str, **_) -> None:
    world = load_state(run=run, state=state)
    m2i = world.chemistry.molname_2_idx

    cellmols = world.cells.molecules[world.cells.alive].numpy()
    bkg = {m: cellmols[:, m2i[m]].tolist() for m in _molnames}

    gg = plotting.wrapped_densities(bkg=bkg, xlab="concentration [mM]", adjust=3)
    save_ggplot(gg=gg, label=f"{run}/{state}", name="molecules.png")


def _find_state_clustering(run: str, state: str, **_) -> None:
    cutoffs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

    world = load_state(run=run, state=state)
    cell_idxs: np.ndarray = world.cells.get_cell_idxs().numpy()
    cells = [world.get_cell(by_idx=i) for i in cell_idxs]

    proteomes = [analysis.proteinset(d) for d in cells]
    S = analysis.simmatrix(eles=proteomes, fun=analysis.jaccard)

    D = 1 - S
    tree = analysis.avglinkage(D=D)

    data: dict[str, dict[str, list[float]]] = {
        "number of clusters": {},
        "cluster size": {},
        "medoid distance": {},
        "medoid silhouette": {},
    }
    for cutoff in cutoffs:
        labels = analysis.fclust(tree=tree, cutoff=cutoff)
        clsts = np.unique(labels)
        medoids = analysis.medoids(D=D, labels=labels)
        distances = analysis.medoiddists(D=D, labels=labels, medoids=medoids)
        silhouettes = analysis.silhouettes(D=D, labels=labels, medoids=medoids)
        data["number of clusters"][str(cutoff)] = [len(clsts)]
        data["cluster size"][str(cutoff)] = [np.sum(labels == c) for c in clsts]
        data["medoid distance"][str(cutoff)] = distances.tolist()
        data["medoid silhouette"][str(cutoff)] = silhouettes.tolist()

    gg = plotting.distro_series(data=data, xlab="distance cutoff", figsize=(8, 6))
    save_ggplot(gg=gg, label=f"{run}/{state}", name="clustering-cutoff.png")


def _cluster_state_cells(run: str, state: str, cutoff: float, min_size: int, **_) -> None:
    outdir = IMGSDIR / run / state
    world = load_state(run=run, state=state)
    cell_idxs: np.ndarray = world.cells.get_cell_idxs().numpy()
    cells = [world.get_cell(by_idx=i) for i in cell_idxs]

    proteomes = [analysis.proteinset(d) for d in cells]
    S = analysis.simmatrix(eles=proteomes, fun=analysis.jaccard)

    D = 1 - S
    tree = analysis.avglinkage(D=D)
    labels = analysis.fclust(tree=tree, cutoff=cutoff)

    clsts = np.unique(labels)
    medoids = analysis.medoids(D=D, labels=labels)
    silhouettes = analysis.silhouettes(D=D, labels=labels, medoids=medoids)

    data = {"medoid distance": {}, "medoid silhouette": {}}
    clstrng = {}
    for label, medoid in zip(clsts, medoids):
        members = [i for i, d in enumerate(labels) if d == label]
        clstrng[str(label)] = {
            "cells": [int(cell_idxs[i]) for i in members],
            "medoid": int(cell_idxs[medoid]),
        }
        n = len(members)
        if n >= min_size:
            print(f"Cluster {label}: {n:,} cells, medoid: {cell_idxs[medoid]}")
            data["medoid distance"][label] = D[members, medoid].tolist()
            data["medoid silhouette"][label] = silhouettes[members].tolist()

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "clustering.json").write_text(json.dumps(clstrng, indent=4))

    fig = plotting.clustering_dendrogram(
        labels=labels, linkage_matrix=tree, cutoff=cutoff, figsize=(8, 4)
    )
    fig.savefig(outdir / "clustering.png", dpi=200)
    plt.close(fig)

    gg = plotting.dodged_distros(data=data, figsize=(6, 2))
    save_ggplot(gg=gg, label=f"{run}/{state}", name="cluster-medoids.png")


# cell


def _plot_cell_transcriptome(run: str, state: str, cellidx: int, **_) -> None:
    world = load_state(run=run, state=state)
    cell = world.get_cell(by_idx=cellidx)
    gg = plotting.cell_transcriptome(cell=cell)
    save_ggplot(gg=gg, label=f"{run}/{state}/cell-{cellidx}", name="transcriptome.png")


def _plot_cell_molecules(run: str, state: str, cellidx: int, **_) -> None:
    world = load_state(run=run, state=state)
    m2i = world.chemistry.molname_2_idx

    cell = world.get_cell(by_idx=cellidx)
    hlt = {f"cell {cellidx}": {d: float(cell.molecules[m2i[d]]) for d in _molnames}}

    cellmols = world.cells.molecules[world.cells.alive].numpy()
    bkg = {m: cellmols[:, m2i[m]].tolist() for m in _molnames}

    gg = plotting.wrapped_densities(bkg=bkg, hlt=hlt, xlab="concentration [mM]", adjust=3)
    save_ggplot(gg=gg, label=f"{run}/{state}/cell-{cellidx}", name="molecules.png")


def register(parser: ArgumentParser) -> None:
    subparsers = parser.add_subparsers(required=True)

    plotsel_parser = subparsers.add_parser("selection")
    plotsel_parser.set_defaults(func=_plot_selection)

    plotgen_parser = subparsers.add_parser("genomes")
    plotgen_parser.set_defaults(func=_plot_genomes)

    plottherm_parser = subparsers.add_parser("thermodynamics")
    plottherm_parser.set_defaults(func=_plot_thermodynamics)

    plotmut_parser = subparsers.add_parser("mutations")
    plotmut_parser.set_defaults(func=_plot_mutations)

    plotprot_parser = subparsers.add_parser("proteomes")
    plotprot_parser.set_defaults(func=_plot_proteomes)

    # runs

    runs_parser = subparsers.add_parser("runs")
    runs_parser.add_argument("initstates", nargs="*", action="store", default=_pathways)
    runs_parser.set_defaults(func=_show_runs)

    # run

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("run", type=str)
    run_subparsers = run_parser.add_subparsers()

    runcells_parser = run_subparsers.add_parser("cells")
    runcells_parser.set_defaults(func=_plot_run_cells)

    runmols_parser = run_subparsers.add_parser("molecules")
    runmols_parser.set_defaults(func=_plot_run_molecules)

    # state

    state_parser = run_subparsers.add_parser("state")
    state_parser.add_argument("state", type=str)
    state_subparsers = state_parser.add_subparsers(required=True)

    statecells_parser = state_subparsers.add_parser("cells")
    statecells_parser.set_defaults(func=_plot_state_cells)

    statemols_parser = state_subparsers.add_parser("molecules")
    statemols_parser.set_defaults(func=_plot_state_molecules)

    statecutoff_parser = state_subparsers.add_parser("find-clustering")
    statecutoff_parser.set_defaults(func=_find_state_clustering)

    stateclst_parser = state_subparsers.add_parser("cluster")
    stateclst_parser.add_argument("cutoff", type=float)
    stateclst_parser.add_argument("--min-size", type=int, default=10)
    stateclst_parser.set_defaults(func=_cluster_state_cells)

    # cell

    cell_parser = state_subparsers.add_parser("cell")
    cell_parser.add_argument("cellidx", type=int)
    cell_subparsers = cell_parser.add_subparsers(required=True)

    celltrns_parser: ArgumentParser = cell_subparsers.add_parser("transcriptome")
    celltrns_parser.set_defaults(func=_plot_cell_transcriptome)

    cellmols_parser = cell_subparsers.add_parser("molecules")
    cellmols_parser.set_defaults(func=_plot_cell_molecules)
