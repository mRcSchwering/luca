from argparse import ArgumentParser

import numpy as np

from src.util import analysis, plotting
from src.util.misc import load_world, save_ggplot


def _plot_cell_distros(label: str, bins: int, **_) -> None:
    world = load_world(label=label)

    alive: np.ndarray = world.cells.alive.numpy()
    genomes = world.cells.genomes[alive].tolist()
    proteins = world.cells.proteins[alive].tolist()
    ages = world.cells.ages[alive].tolist()

    data: dict[str, list[float]] = {
        "genome size": [len(d) for d in genomes],
        "proteome size": proteins,
        "age [s]": ages,
    }
    gg = plotting.hists(data=data, bins=bins)
    save_ggplot(gg=gg, label=label, name="cell-distros.png")


def _plot_cell_similarities(label: str, **_) -> None:
    world = load_world(label=label)

    idxs: np.ndarray = world.cells.get_cell_idxs().numpy()
    cells = [world.get_cell(by_idx=i) for i in idxs]
    genomes = [c.genome for c in cells]
    genkmers = [analysis.kmers(d) for d in genomes]
    proteomes = [{str(p) for p in c.proteome} for c in cells]

    G = analysis.simmatrix(eles=genkmers, fun=analysis.jaccard)
    P = analysis.simmatrix(eles=proteomes, fun=analysis.jaccard)
    g = np.tril(G, k=1).flatten().tolist()
    p = np.tril(P, k=1).flatten().tolist()

    # TODO: k=9 is still quite large
    #       9 is recommended for 1000bp, 8 is recommended for 500bp

    # TODO: proteome strs are too specific
    #       e.g. I could remove regularoty domains

    gg = plotting.rugscatter(x=g, y=p, xlab="genomic similarity", ylab="proteomic similarity")
    save_ggplot(gg=gg, label=label, name="cell-similarities.png")


def _plot_mol_distros(label: str, age_breaks: list[int], mols: list[str], trans: str, **_) -> None:
    breaks = [0] + [int(d) for d in age_breaks]
    world = load_world(label=label)
    m2i = world.chemistry.molname_2_idx

    alive: np.ndarray = world.cells.alive.numpy()
    ages: np.ndarray = world.cells.ages[alive].numpy()
    molecules: np.ndarray = world.cells.molecules[alive].numpy()
    bins = np.digitize(ages, breaks)
    labs = [
        f"{breaks[i]}s - {breaks[i + 1]}s" if i < len(breaks) - 1 else f"> {breaks[-1]}s"
        for i in range(len(breaks))
    ]

    data: dict[str, dict[str, list[float]]] = {
        l: {m: molecules[bins == i + 1, m2i[m]].tolist() for m in mols} for i, l in enumerate(labs)
    }
    gg = plotting.molconcs(data=data, trans=trans)
    save_ggplot(gg=gg, label=label, name="molecule-distros.png")


def _find_medioid(label: str, **_) -> None:
    world = load_world(label=label)
    idxs: np.ndarray = world.cells.get_cell_idxs().numpy()
    cells = [world.get_cell(by_idx=i) for i in idxs]
    genomes = [c.genome for c in cells]
    genkmers = [analysis.kmers(d) for d in genomes]
    S = analysis.simmatrix(eles=genkmers, fun=analysis.jaccard)
    idx = analysis.medioid(M=S, minimize=False)
    print(f"Medioid index: {idx}")


def _plot_cell_transcriptome(label: str, cellidx: int, **_) -> None:
    world = load_world(label=label)
    cell = world.get_cell(by_idx=cellidx)
    gg = plotting.cell_transcriptome(cell=cell)
    save_ggplot(gg=gg, label=label, name=f"cell-{cellidx}-transcriptome.png")


def _plot_cell_molecule_distributions(label: str, cellidx: int, mols: list[str], **_) -> None:
    world = load_world(label=label)
    cell = world.get_cell(by_idx=cellidx)

    cell = world.get_cell(by_idx=cellidx)
    m2i = world.chemistry.molname_2_idx
    mol_2_conc = {d: float(cell.molecules[m2i[d]]) for d in mols}

    gg = plotting.cell_molecule_distributions(mol_2_conc=mol_2_conc)
    save_ggplot(gg=gg, label=label, name=f"cell-{cellidx}-molecule-distributions.png")


def register(parser: ArgumentParser) -> None:
    subparsers = parser.add_subparsers(required=True)

    # state

    state_parser = subparsers.add_parser("state")
    state_parser.add_argument("label", type=str)
    state_subparsers = state_parser.add_subparsers(required=True)

    celldistros_parser = state_subparsers.add_parser("cell-distributions")
    celldistros_parser.add_argument("--bins", type=int, default=10)
    celldistros_parser.set_defaults(func=_plot_cell_distros)

    cellsims_parser = state_subparsers.add_parser("cell-similarities")
    cellsims_parser.add_argument("--bins", type=int, default=10)
    cellsims_parser.set_defaults(func=_plot_cell_similarities)

    moldistros_parser = state_subparsers.add_parser("molecule-distributions")
    moldistros_parser.add_argument("--age-breaks", nargs="*", action="store", default=(50, 100))
    moldistros_parser.add_argument("--mols", nargs="*", action="store", default=("ATP", "NADPH"))
    moldistros_parser.add_argument("--trans", type=str, default="identity")
    moldistros_parser.set_defaults(func=_plot_mol_distros)

    medioid_parser = state_subparsers.add_parser("medioid")
    medioid_parser.set_defaults(func=_find_medioid)

    # cell

    cell_parser = state_subparsers.add_parser("cell")
    cell_parser.add_argument("cellidx", type=int)
    cell_subparsers = cell_parser.add_subparsers(required=True)

    trnscrptm_parser = cell_subparsers.add_parser("transcriptome")
    trnscrptm_parser.set_defaults(func=_plot_cell_transcriptome)

    moldistro_parser = cell_subparsers.add_parser("moldistros")
    moldistro_parser.add_argument("--mols", nargs="*", action="store", default=("ATP", "NADPH"))
    moldistro_parser.set_defaults(func=_plot_cell_molecule_distributions)
