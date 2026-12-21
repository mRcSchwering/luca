from argparse import ArgumentParser

import magicsoup as ms

from src.chemistry import _CO, _CO2, chemistry, cofactors, cosubstrates, pathways, substrates
from src.config import DEVICE, RUNSDIR
from src.experiment import Experiment
from src.manager import Manager
from src.util.misc import get_rundir, get_statedir, repeat

# Magicsoup:
# TODO: Cell is not exported by ms
# TODO: doublecheck mutations plot
#       use different genomic similarity or distance measures
#       also up to e.g. factor 1000
#       also try out logit transformation or log(1- p) (going from 0 to 1), or log-log (also x)
# TODO: could also show proteome similarity vs genome similarity in rug scatter
# TODO: the genome distributions would better be boxplots
#       because I expect unimodal and I am interested in the quantiles


@repeat
def _batch_culture(
    initstate: str,
    target_generation: int,
    mutator_factor: float,
    max_cell_age: float,
    max_time: int,
    min_confl: float,
    max_steps: int,
    min_growth_rate: float,
    min_growth_rate_lag_time: int,
    suspension: bool,
    **_,
) -> None:
    hparams = {
        "initstate": initstate,
        "target-generation": target_generation,
        "mutator-factor": mutator_factor,
        "max-cell-age": max_cell_age,
        "max-trial-time": max_time,
        "min-trial-confl": min_confl,
        "max-run-steps": max_steps,
        "suspension": suspension,
    }

    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    exp = Experiment(
        world=world,
        suspension=suspension,
        progressor_kwargs={"target_gen": target_generation},
        mutator_kwargs={"factor": mutator_factor},
        mediawell_kwargs={
            "subs": [d.name for d in substrates],
            "cofs": [d.name for d in cofactors],
        },
    )

    # spawning cells
    if initstate in ["random"] + list(pathways):
        print(f"\nSpawning {initstate} cells")
        n_cells = int(0.5 * world.culture.map_size**2)
        rundir = get_rundir(f"0-train-batch-{initstate}")

        if initstate == "random":
            genomes = [ms.random_genome() for _ in range(n_cells)]
        else:
            reacts = pathways[initstate]
            react_mols = {dd for d in reacts for dd in d.substrates + d.products}
            trnsp_mols = (set(cofactors + substrates + cosubstrates) & react_mols) - {_CO2, _CO}
            trnsp_prots = [ms.ProteinSynthesizer(transported_molecules=[d]) for d in trnsp_mols]
            react_prots = [ms.ProteinSynthesizer(catalyzed_reactions=[d]) for d in reacts]
            synth = ms.GenomeSynthesizer(world=world, proteins=trnsp_prots + react_prots)
            genomes = [synth.generate() for _ in range(n_cells)]

        exp.mediawell(exp)
        exp.world.spawn_cells(genomes=genomes)

    # from state
    else:
        print(f"Loading {initstate}")
        num, rest = initstate.split("-train-batch-", maxsplit=1)
        rundir = get_rundir(f"{int(num) + 1}-train-batch-{rest.split('-')[0]}")
        statedir = get_statedir(initstate)
        exp.load_state(statedir=statedir, only_world=True)

    print(f"\nStarting {rundir}\n")
    with Manager(
        rundir=rundir,
        hparams=hparams,
        chem=chemistry,
        max_steps=max_steps,
        monitor_kwargs={"mols": chemistry.molecules},
        stopper_kwargs={
            "max_age": max_cell_age,
            "max_time": max_time,
            "min_confl": min_confl,
            "min_growth_rate": min_growth_rate,
            "min_growth_rate_lag_time": min_growth_rate_lag_time,
        },
    ) as mngr:
        success, msg = mngr.run(exp)

    print(f"\nFinished run {rundir}")
    print(f"success: {success}")
    print(msg)


def register(parser: ArgumentParser) -> None:
    parser.add_argument("--suspension", action="store_true")
    subparsers = parser.add_subparsers(required=True)

    batch_parser = subparsers.add_parser("batch")
    batch_parser.add_argument("initstate", type=str)
    batch_parser.add_argument("--target-generation", type=int, default=100)
    batch_parser.add_argument("--mutator-factor", type=float, default=1)
    batch_parser.add_argument("--max-cell-age", type=float, default=1000.0)
    batch_parser.add_argument("--max-time", type=int, default=100_000)
    batch_parser.add_argument("--min-confl", type=float, default=0.01)
    batch_parser.add_argument("--max-steps", type=int, default=1_000_000)
    batch_parser.add_argument("--min-growth-rate", type=float, default=1.0)
    batch_parser.add_argument("--min-growth-rate-lag-time", type=int, default=10_000)
    batch_parser.add_argument("--n-repetitions", type=int, default=1)
    batch_parser.set_defaults(func=_batch_culture)
