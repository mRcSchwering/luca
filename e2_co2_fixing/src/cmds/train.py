from argparse import ArgumentParser

import magicsoup as ms

from src.chemistry import _ATP, chemistry, cofactors, cosubstrates, pathways, substrates
from src.config import DEVICE, RUNSDIR
from src.experiment import Experiment
from src.manager import Manager
from src.util.misc import get_rundir, get_statedir, repeat


@repeat
def _batch_culture(
    initstate: str,
    target_generation: int,
    mutator_factor: float,
    max_cell_age: float,
    max_trial_passages: int,
    max_trial_time: int,
    min_trial_confl: float,
    max_trials: int,
    max_run_steps: int,
    min_growth_rate: float,
    min_growth_rate_lag_time: int,
    **_,
) -> None:
    hparams = {
        "initstate": initstate,
        "target-generation": target_generation,
        "mutator-factor": mutator_factor,
        "max_cell_age": max_cell_age,
        "max-trial-passages": max_trial_passages,
        "max-trial-time": max_trial_time,
        "min-trial-confl": min_trial_confl,
        "max-trials": max_trials,
        "max-run-steps": max_run_steps,
    }

    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    exp = Experiment(
        world=world,
        progressor_kwargs={"target_gen": target_generation},
        mutator_kwargs={"factor": mutator_factor, "progress_range": (0.0, 1.0)},
        mediawell_kwargs={
            "subs": [d.name for d in substrates],
            "cofs": [d.name for d in cofactors],
        },
    )

    # spawning cells
    if initstate in ["random"] + list(pathways):
        print(f"Spawning {initstate} cells")
        rundir = get_rundir("0-train-batch")
        prots = []

        if initstate == "random":
            prots.append(ms.ProteinSynthesizer(transported_molecules=[_ATP]))
        else:
            reacts = pathways[initstate]
            prots.extend([ms.ProteinSynthesizer(catalyzed_reactions=[d]) for d in reacts])
            react_mols = {dd for d in reacts for dd in d.substrates + d.products}
            trnsp_mols = set(cofactors + substrates + cosubstrates) & react_mols
            prots.extend([ms.ProteinSynthesizer(transported_molecules=[d]) for d in trnsp_mols])

        synth = ms.GenomeSynthesizer(world=world, proteins=prots, target_size=1000)

        exp.mediawell(exp)
        n_cells = int(0.5 * world.culture.map_size**2)
        exp.world.spawn_cells(genomes=[synth.generate() for _ in range(n_cells)])
        exp.mediawell(exp)

    # from state
    else:
        print(f"Loading {initstate}")
        rundir = get_rundir("1-train-batch")
        statedir = get_statedir(initstate)
        exp.load_state(statedir=statedir, only_world=True)

    print(f"\nStarting {rundir}\n")
    with Manager(
        rundir=rundir,
        hparams=hparams,
        chem=chemistry,
        max_trials=max_trials,
        max_steps=max_run_steps,
        monitor_kwargs={"mols": substrates + cofactors},
        stopper_kwargs={
            "max_age": max_cell_age,
            "max_passages": max_trial_passages,
            "max_time": max_trial_time,
            "min_confl": min_trial_confl,
            "min_growth_rate": min_growth_rate,
            "min_growth_rate_lag_time": min_growth_rate_lag_time,
        },
    ) as mngr:
        success, msg = mngr.run(exp)

    print(f"\nFinished run {rundir}")
    print(f"success: {success}")
    print(msg)


def register(parser: ArgumentParser) -> None:
    subparsers = parser.add_subparsers(required=True)

    batch_parser = subparsers.add_parser("batch")
    batch_parser.add_argument("initstate", type=str)
    batch_parser.add_argument("--target-generation", type=int, default=100)
    batch_parser.add_argument("--mutator-factor", type=float, default=1)
    batch_parser.add_argument("--max-cell-age", type=float, default=1000.0)
    batch_parser.add_argument("--max-trial-passages", type=int, default=100)
    batch_parser.add_argument("--max-trial-time", type=int, default=100_000)
    batch_parser.add_argument("--min-trial-confl", type=float, default=0.01)
    batch_parser.add_argument("--max-trials", type=int, default=3)
    batch_parser.add_argument("--max-run-steps", type=int, default=1_000_000)
    batch_parser.add_argument("--min-growth-rate", type=float, default=1.0)
    batch_parser.add_argument("--min-growth-rate-lag-time", type=int, default=10_000)
    batch_parser.add_argument("--n-repetitions", type=int, default=1)
    batch_parser.set_defaults(func=_batch_culture)
