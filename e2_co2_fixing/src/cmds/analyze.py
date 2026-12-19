from argparse import ArgumentParser

import numpy as np

from src.chemistry import molecules
from src.util import analysis, plotting
from src.util.misc import load_world, save_ggplot

_molnames = sorted(d.name for d in molecules)


def _plot_cell_distros(label: str, **_) -> None:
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
    gg = plotting.wrapped_densities(bkg=data, h=1.5, adjust=3)
    save_ggplot(gg=gg, label=label, name="cells.png")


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


def _plot_state_molecules(label: str, mols: list[str], **_) -> None:
    world = load_world(label=label)
    m2i = world.chemistry.molname_2_idx

    cellmols = world.cells.molecules[world.cells.alive].numpy()
    bkg = {m: cellmols[:, m2i[m]].tolist() for m in mols}

    gg = plotting.wrapped_densities(bkg=bkg, xlab="concentration [mM]", adjust=3)
    save_ggplot(gg=gg, label=label, name="molecules.png")


def _find_medioid(label: str, **_) -> None:
    world = load_world(label=label)
    cell_idxs: np.ndarray = world.cells.get_cell_idxs().numpy()
    cells = [world.get_cell(by_idx=i) for i in cell_idxs]

    genomes = [c.genome for c in cells]
    genkmers = [analysis.kmers(d) for d in genomes]
    G = analysis.simmatrix(eles=genkmers, fun=analysis.jaccard)
    idx = analysis.medioid(M=G, minimize=False)
    print(f"Genomic medioid index: {cell_idxs[idx]}")

    proteomes = [analysis.proteinset(d) for d in cells]
    P = analysis.simmatrix(eles=proteomes, fun=analysis.jaccard)
    idx = analysis.medioid(M=P, minimize=False)
    print(f"Proteomic medioid index: {cell_idxs[idx]}")


def _plot_cell_transcriptome(label: str, cellidx: int, **_) -> None:
    world = load_world(label=label)
    cell = world.get_cell(by_idx=cellidx)
    gg = plotting.cell_transcriptome(cell=cell)
    save_ggplot(gg=gg, label=f"{label}/cell-{cellidx}", name="transcriptome.png")


def _plot_cell_molecules(label: str, cellidx: int, mols: list[str], **_) -> None:
    world = load_world(label=label)
    m2i = world.chemistry.molname_2_idx

    cell = world.get_cell(by_idx=cellidx)
    hlt = {f"cell {cellidx}": {d: float(cell.molecules[m2i[d]]) for d in mols}}

    cellmols = world.cells.molecules[world.cells.alive].numpy()
    bkg = {m: cellmols[:, m2i[m]].tolist() for m in mols}

    gg = plotting.wrapped_densities(bkg=bkg, hlt=hlt, xlab="concentration [mM]", adjust=3)
    save_ggplot(gg=gg, label=f"{label}/cell-{cellidx}", name="molecules.png")


def register(parser: ArgumentParser) -> None:
    subparsers = parser.add_subparsers(required=True)

    # state

    state_parser = subparsers.add_parser("state")
    state_parser.add_argument("label", type=str)
    state_subparsers = state_parser.add_subparsers(required=True)

    statecells_parser = state_subparsers.add_parser("cells")
    statecells_parser.set_defaults(func=_plot_cell_distros)

    cellsims_parser = state_subparsers.add_parser("cell-similarities")
    cellsims_parser.add_argument("--bins", type=int, default=10)
    cellsims_parser.set_defaults(func=_plot_cell_similarities)

    statemols_parser = state_subparsers.add_parser("molecules")
    statemols_parser.add_argument("--mols", nargs="*", action="store", default=_molnames)
    statemols_parser.set_defaults(func=_plot_state_molecules)

    medioid_parser = state_subparsers.add_parser("medioid")
    medioid_parser.set_defaults(func=_find_medioid)

    # cell

    cell_parser = state_subparsers.add_parser("cell")
    cell_parser.add_argument("cellidx", type=int)
    cell_subparsers = cell_parser.add_subparsers(required=True)

    celltrns_parser: ArgumentParser = cell_subparsers.add_parser("transcriptome")
    celltrns_parser.set_defaults(func=_plot_cell_transcriptome)

    cellmols_parser = cell_subparsers.add_parser("molecules")
    cellmols_parser.add_argument("--mols", nargs="*", action="store", default=_molnames)
    cellmols_parser.set_defaults(func=_plot_cell_molecules)
