from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path

import magicsoup as ms
from plotnine import ggplot

from src import chemistry
from src.config import DEVICE, RUNSDIR
from src.experiment import CReplicator, EnergyKiller, EnergyTaxer, XReplicator
from src.util import plotting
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


# TODO: convert into normal cmd functions
_PLOTS: dict[str, Callable[[Path], tuple[ggplot, str]]] = {
    "genomes": plotting.plot_genome_sizes,
    "mutations": plotting.plot_mutations,
    "thermodynamics": plotting.plot_thermodynamics,
}


def _gen_plots(plots: list[str] | None, **_) -> None:
    for plotname in plots or ():
        gg, name = _PLOTS[plotname](RUNSDIR)
        save_ggplot(gg=gg, name=name)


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

    showreacts_parser = subparsers.add_parser("show-reactions")
    showreacts_parser.set_defaults(func=_show_reactions)

    plotsel_parser = subparsers.add_parser("plot-selection")
    plotsel_parser.set_defaults(func=_plot_selection)
