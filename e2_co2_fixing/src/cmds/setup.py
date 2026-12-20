from argparse import ArgumentParser

import magicsoup as ms

from src import chemistry
from src.config import DEVICE, RUNSDIR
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
