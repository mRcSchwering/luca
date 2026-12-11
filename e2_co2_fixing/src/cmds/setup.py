from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path

import magicsoup as ms
from plotnine import ggplot

from src import chemistry
from src.config import DEVICE, IMGSDIR, RUNSDIR
from src.util import plotting
from src.util.chemistry_solver import ChemistrySolver
from src.util.misc import print_markdown_table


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


_PLOTS: dict[str, Callable[[Path], tuple[ggplot, str]]] = {
    "genomes": plotting.plot_genome_sizes,
    "mutations": plotting.plot_mutations,
    "thermodynamics": plotting.plot_thermodynamics,
    "stoichiometry": plotting.plot_stoichiometry,
    "selection": plotting.plot_selection,
}


def _gen_plots(plots: list[str] | None, **_) -> None:
    for plotname in plots or ():
        gg, name = _PLOTS[plotname](RUNSDIR)
        gg.save(IMGSDIR / name, dpi=200)


_subcmds = {
    "solve-chemistry": _solve_chemistry,
    "show-molecules": _show_molecules,
    "show-reactions": _show_reactions,
    "generate-world": _gen_world,
    "generate-plots": _gen_plots,
}


def run(**kwargs) -> None:
    subcmd = kwargs.pop("subcmd")
    _subcmds[subcmd](**kwargs)


def register(parser: ArgumentParser) -> None:
    parser.add_argument("subcmd", choices=list(_subcmds))
    parser.set_defaults(func=run)
    parser.add_argument("--map-size", type=int, default=128)
    parser.add_argument("--plots", nargs="*", action="store")
