from argparse import ArgumentParser

import magicsoup as ms
import numpy as np

from src import chemistry
from src.config import DEVICE, RUNSDIR
from src.experiment import CReplicator, EnergyKiller, EnergyTaxer, XReplicator
from src.util import analysis, plotting
from src.util.chemistry_solver import ChemistrySolver
from src.util.misc import print_markdown_table, save_ggplot


def _solve_chemistry(**_) -> None:
    lines = [d for d in (chemistry.__doc__ or "").split("\n") if " -> " in d]
    solver = ChemistrySolver.from_text(lines=lines, abserr=15)
    solver.add_other_conditions(
        [
            "ATP > ADP",
            "ADP > AMP",
            "PPi > Pi",
            "NADPH > NADP",
            "FADH2 > FAD",
            "Fe-red > Fe-ox",
            "Fd-red > Fd-ox",
            "QH2 > Q",
            "acetyl-CoA > HS-CoA",
            "Ru5P > RuBP",
            "citramalyl-CoA > acetyl-CoA",
            "methyl-FH4 > FH4",
            "acetoacetyl-CoA > acetyl-CoA",
            "ATP - ADP >= 30",
            "NADPH - NADP >= 40",
            "Fd-red - Fd-ox >= 40",
            "acetyl-CoA - HS-CoA >= 30",
        ]
    )

    result = solver.solve()
    for m, e in result.items():
        print(f'{solver.n2v[m]} = Molecule("{m}", {e})')


def _show_molecules(**_) -> None:
    records = []
    for mol in sorted(chemistry.molecules):
        records.append(
            {
                "name": mol.name,
                "energy [kJ/mol]": mol.energy,
                "half-life [days]": mol.half_life,
                "diffusivity [cm²/s]": mol.diffusivity,
                "permeability [cm/s]": mol.permeability,
            }
        )
    print_markdown_table(records=records, bold_first_col=True)


def _show_reactions(**_) -> None:
    records = []
    for react in sorted(chemistry.reactions):
        energy = sum(d.energy for d in react.products) - sum(d.energy for d in react.substrates)
        records.append(
            {
                "reaction": str(react).replace("<->", "$\\rightleftharpoons$"),
                "energy [kJ/mol]": energy,
            }
        )
    print_markdown_table(records=records)


def _gen_world(map_size: int, **_) -> None:
    world = ms.World(
        chemistry=chemistry.chemistry, culture_kwargs={"map_size": map_size}, device=DEVICE
    )
    world.save(rundir=RUNSDIR)


def _ekill(x: float) -> float:
    return float(x <= EnergyKiller.e_min)


def _xrep(x: float) -> float:
    return float(x >= XReplicator.x_cost)


def _ptax(x: float) -> float:
    return x * EnergyTaxer.per_prot_cost


def _crep(x: float) -> float:
    return CReplicator.p_max * x / (x + CReplicator.k_m)


def _plot_selection(**_) -> None:
    data: dict[str, dict[str, list[tuple[float, float]]]] = {
        "ATP tax [mM]": {"proteins": [(x, _ptax(x)) for x in range(1000)]},
        "p(death)": {"energy [mM]": [(x / 1000, _ekill(x / 1000)) for x in range(1000)]},
        "p(replication)": {
            "X [mM]": [(x / 1000, _xrep(x / 1000)) for x in range(100_000)],
            "carbon [mM]": [(x / 1000, _crep(x / 1000)) for x in range(100_000)],
        },
    }
    gg = plotting.mathfuns(data=data, collab="dependency")
    save_ggplot(gg=gg, name="0-selection.png")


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

    gg = plotting.hists(data=data, figsize=(8, 2))
    save_ggplot(gg=gg, name="0-genomes.png")


def _plot_thermodynamics(**_) -> None:
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    N2 = world.culture.N2

    genomes = [ms.random_genome() for _ in range(N2)]
    idxs = world.spawn_cells(genomes=genomes)
    is_prot = (world.cells._N_e[idxs] != 0).any(dim=2)
    k_e = world.cells._k_b[idxs] / world.cells._k_f[idxs]
    kes = k_e[is_prot].flatten().tolist()
    N_e = world.cells._N_b[idxs][is_prot] - world.cells._N_f[idxs][is_prot]
    Nes = N_e[N_e != 0].flatten().abs().tolist()

    data: dict[str, list[float]] = {"Ke": kes, "Stoichiometric number": Nes}
    gg = plotting.hists(data=data, figsize=(6, 2), trans="log10")
    save_ggplot(gg=gg, name="0-thermodynamics.png")


def _plot_mutations(**_) -> None:
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    n = min(world.culture.N2, 1000)
    n_gens = 1000
    nth = n_gens // 100
    factors = {"default": 1, "10x": 10, "100x": 100, "1000x": 1000}

    data: dict[str, dict[str, list[tuple[float, float]]]] = {
        "mutated": {k: [] for k in factors},
        "NW-id": {k: [] for k in factors},
        "Jaccard": {k: [] for k in factors},
        "ANI": {k: [] for k in factors},
    }

    for key, fact in factors.items():
        mutator = ms.Mutator(sub_rate=1e-7 * fact, indel_rate=1e-8 * fact, break_rate=1e-6 * fact)
        orig_genomes = ms.StrArray.from_strings([ms.random_genome() for _ in range(n)])
        genomes = ms.StrArray.from_strings([d for d in orig_genomes])
        for gen_i in range(n_gens + 1):
            idxs, mutated = mutator.mutate(genomes=genomes)
            genomes[idxs] = mutated
            if gen_i % nth == 0:
                seqs_a = genomes.tolist()
                seqs_b = orig_genomes.tolist()
                seqs_a_kmers = [analysis.kmers(d) for d in seqs_a]
                seqs_b_kmers = [analysis.kmers(d) for d in seqs_b]
                jccs = [analysis.jaccard(a, b) for a, b in zip(seqs_a_kmers, seqs_b_kmers)]
                anis = [analysis.ani_from_jaccard(d) for d in jccs]
                nwids = [analysis.nwident(a, b) for a, b in zip(seqs_a, seqs_b)]
                m = len(anis)
                gen = gen_i + 1
                data["mutated"][key].append((gen, sum(a != b for a, b in zip(seqs_a, seqs_b)) / n))
                data["NW-id"][key].append((gen, np.mean(nwids)))
                data["Jaccard"][key].append((gen, float("nan") if m < 1 else sum(jccs) / m))
                data["ANI"][key].append((gen, float("nan") if m < 1 else sum(anis) / m))

    gg = plotting.timeseries(data=data, xlab="generation", collab="mutation")
    save_ggplot(gg=gg, name="0-mutations.png")


def _plot_proteomes(**_) -> None:
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    n = 100
    n_gens = 1000
    fact = 300
    nth = 5

    mutator = ms.Mutator(sub_rate=1e-7 * fact, indel_rate=1e-8 * fact, break_rate=1e-6 * fact)
    array = ms.StrArray.from_strings([ms.random_genome() for _ in range(n)])

    genomes = array.tolist()
    idxs = world.spawn_cells(genomes=genomes).tolist()
    cells = [world.get_cell(by_idx=i) for i in idxs]
    saved_genomes = [[analysis.kmers(d) for d in genomes]]
    saved_proteomes = [[analysis.proteinset(d) for d in cells]]
    for gen_i in range(n_gens + 1):
        if gen_i % nth == 0:
            world.kill_cells()
            idxs, mutated = mutator.mutate(genomes=array)
            array[idxs] = mutated
            genomes = array.tolist()
            idxs = world.spawn_cells(genomes=genomes).tolist()
            cells = [world.get_cell(by_idx=i) for i in idxs]
            saved_genomes.append([analysis.kmers(d) for d in genomes])
            saved_proteomes.append([analysis.proteinset(d) for d in cells])

    gs = [
        analysis.jaccard(a, b)
        for i in range(1, len(saved_genomes))
        for a, b in zip(saved_genomes[0], saved_genomes[i])
    ]

    ps = [
        analysis.jaccard(a, b)
        for i in range(1, len(saved_proteomes))
        for a, b in zip(saved_proteomes[0], saved_proteomes[i])
    ]

    gg = plotting.rugscatter(x=gs, y=ps, xlab="genomic similarity", ylab="proteomic similarity")
    save_ggplot(gg=gg, name="0-proteomes.png")


def register(parser: ArgumentParser) -> None:
    subparsers = parser.add_subparsers(required=True)

    solvechem_parser = subparsers.add_parser("solve-chemistry")
    solvechem_parser.set_defaults(func=_solve_chemistry)

    showmols_parser = subparsers.add_parser("show-molecules")
    showmols_parser.set_defaults(func=_show_molecules)

    showreacts_parser = subparsers.add_parser("show-reactions")
    showreacts_parser.set_defaults(func=_show_reactions)

    genworld_parser = subparsers.add_parser("generate-world")
    genworld_parser.add_argument("--map-size", type=int, default=128)
    genworld_parser.set_defaults(func=_gen_world)

    plotsel_parser = subparsers.add_parser("plot-selection")
    plotsel_parser.set_defaults(func=_plot_selection)

    plotgen_parser = subparsers.add_parser("plot-genomes")
    plotgen_parser.set_defaults(func=_plot_genomes)

    plottherm_parser = subparsers.add_parser("plot-thermodynamics")
    plottherm_parser.set_defaults(func=_plot_thermodynamics)

    plotmut_parser = subparsers.add_parser("plot-mutations")
    plotmut_parser.set_defaults(func=_plot_mutations)

    plotprot_parser = subparsers.add_parser("plot-proteomes")
    plotprot_parser.set_defaults(func=_plot_proteomes)
