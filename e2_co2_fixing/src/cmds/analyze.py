from argparse import ArgumentParser

import magicsoup as ms
import numpy as np
import pandas as pd

from src.config import DEVICE, IMGSDIR, RUNSDIR
from src.util import analysis, plotting
from src.util.misc import get_statedir


def _load_world(label: str) -> ms.World:
    statedir = get_statedir(label)
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    world.load_state(statedir=statedir / "world")
    world.compact()
    return world


def _plot_genome_distributions(label: str, name: str, **_) -> None:
    world = _load_world(label=label)
    (IMGSDIR / name).mkdir(exist_ok=True, parents=True)

    alive: np.ndarray = world.cells.alive.numpy()
    genomes = world.cells.genomes[alive].tolist()
    proteins = world.cells.proteins[alive].tolist()
    D = analysis.reledit_dist_matrix(seqs=genomes)
    dists = np.triu(D, k=1).flatten().tolist()

    gg = plotting.plot_genome_distributions(genomes=genomes, proteins=proteins, dists=dists)
    gg.save(IMGSDIR / name / "genome-distros.png", dpi=200)


def _plot_statemap(label: str, name: str, mols: list[str], **_) -> None:
    world = _load_world(label=label)
    (IMGSDIR / name).mkdir(exist_ok=True, parents=True)

    coords = world.culture.get_cell_coords().tolist()  # (N², 2)
    idxs = world.cells.get_cell_idxs().tolist()  # (n,)
    l = "[mM]"

    records = []
    for idx in idxs:
        for m in mols:
            mi = world.chemistry.molname_2_idx[m]
            c = float(world.cells.molecules[idx, mi])
            records.append({"y": coords[idx][0], "x": coords[idx][1], l: c, "m": m})

    df = pd.DataFrame.from_records(records)
    gg = plotting.plot_cellmap(df=df, x="x", y="y", l=l, wrap="m", mapsize=world.culture.map_size)
    gg.save(IMGSDIR / name / "statemap.png", dpi=200)


def _find_prototype(label: str, **_) -> None:
    world = _load_world(label=label)

    idxs = analysis.most_common_genome_cells(world=world)
    n_cells = world.cells.get_n_cells()
    print("\nMost common genome:")
    print(
        f"Shared by {len(idxs):,} cells ({len(idxs) / n_cells * 100:.0f}%):",
        ", ".join([str(d) for d in idxs]),
    )

    genomes = world.cells.genomes[world.cells.alive.numpy()].tolist()
    D = analysis.reledit_dist_matrix(seqs=genomes)
    idx = analysis.medioid(D=D)
    print("\nRelative NW Edit Distance:")
    print(f"Medioid: {idx}")


def _plot_cell_transcriptome(label: str, name: str, cellidx: int, **_) -> None:
    world = _load_world(label=label)
    cell = world.get_cell(by_idx=cellidx)
    (IMGSDIR / name).mkdir(exist_ok=True, parents=True)
    gg = plotting.plot_cell_transcriptome(cell=cell)
    gg.save(IMGSDIR / name / f"cell-{cellidx}-transcriptome.png", dpi=200)


def _plot_cell_molecule_distributions(
    label: str, name: str, cellidx: int, mols: list[str], **_
) -> None:
    world = _load_world(label=label)
    cell = world.get_cell(by_idx=cellidx)
    (IMGSDIR / name).mkdir(exist_ok=True, parents=True)

    cell = world.get_cell(by_idx=cellidx)
    m2i = world.chemistry.molname_2_idx
    mol_2_conc = {d: float(cell.molecules[m2i[d]]) for d in mols}

    gg = plotting.plot_cell_molecule_distributions(mol_2_conc=mol_2_conc)
    gg.save(IMGSDIR / name / f"cell-{cellidx}-molecule-distributions.png", dpi=200)


def _plot_cellmap(label: str, name: str, cellidx: int, **_) -> None:
    world = _load_world(label=label)
    cell = world.get_cell(by_idx=cellidx)
    (IMGSDIR / name).mkdir(exist_ok=True, parents=True)

    coords = world.culture.get_cell_coords().tolist()  # (N², 2)
    idxs = world.cells.get_cell_idxs().tolist()  # (n,)
    genomes = world.cells.genomes.tolist()
    nls = [1 - analysis.reledit_dist(cell.genome, d) for d in genomes]
    ids = [analysis.seq_ident(cell.genome, d) for d in genomes]

    records = []
    for idx in idxs:
        records.append({"y": coords[idx][0], "x": coords[idx][1], "": nls[idx], "m": "identity"})
        records.append(
            {"y": coords[idx][0], "x": coords[idx][1], "": ids[idx], "m": "edit similarity"}
        )

    df = pd.DataFrame.from_records(records)
    gg = plotting.plot_cellmap(df=df, x="x", y="y", l="", wrap="m", mapsize=world.culture.map_size)
    gg.save(IMGSDIR / name / f"cell-{cellidx}-cellmap.png", dpi=200)


def register(parser: ArgumentParser) -> None:
    parser.add_argument("--name", type=str, default="default")
    subparsers = parser.add_subparsers(required=True)

    state_parser = subparsers.add_parser("state")
    state_parser.add_argument("label", type=str)
    state_subparsers = state_parser.add_subparsers(required=True)

    gendistro_parser = state_subparsers.add_parser("genome-distributions")
    gendistro_parser.set_defaults(func=_plot_genome_distributions)

    statemap_parser = state_subparsers.add_parser("cellmap")
    statemap_parser.add_argument("--mols", nargs="*", action="store", default=("ATP", "NADPH"))
    statemap_parser.add_argument("--trans", type=str, default="identity")
    statemap_parser.set_defaults(func=_plot_statemap)

    proto_parser = state_subparsers.add_parser("prototype")
    proto_parser.set_defaults(func=_find_prototype)

    cell_parser = state_subparsers.add_parser("cell")
    cell_parser.add_argument("cellidx", type=int)
    cell_subparsers = cell_parser.add_subparsers(required=True)

    trnscrptm_parser = cell_subparsers.add_parser("transcriptome")
    trnscrptm_parser.set_defaults(func=_plot_cell_transcriptome)

    moldistro_parser = cell_subparsers.add_parser("moldistros")
    moldistro_parser.add_argument("--mols", nargs="*", action="store", default=("ATP", "NADPH"))
    moldistro_parser.set_defaults(func=_plot_cell_molecule_distributions)

    cellmap_parser = cell_subparsers.add_parser("cellmap")
    cellmap_parser.set_defaults(func=_plot_cellmap)
