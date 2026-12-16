import logging
import shutil
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Self, TypedDict

import magicsoup as ms
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams as get_summary
from torch.utils.tensorboard.writer import Event, SessionLog

from src.experiment import Experiment
from src.util.misc import write_hparams

log = logging.getLogger(__name__)


class CheckpointerKwargs(TypedDict, total=False):
    interval: int


class Checkpointer:
    def __init__(self, rundir: Path, interval: int = 500) -> None:
        self.rundir = rundir
        self.interval = interval

    def save_state(self, exp: Experiment) -> None:
        statedir = self.rundir / f"t={exp.time}"
        exp.save_state(statedir=statedir)
        log.debug("Save state %s", statedir)

    def load_state(self, exp: Experiment, state: str) -> None:
        statedir = self.rundir / state
        exp.load_state(statedir=statedir)
        log.info("Load last state %s", statedir)

    def rm_last_state(self) -> None:
        states = self.get_sorted_states()
        if len(states) > 0:
            log.debug("Remove state %s", states[-1])
            shutil.rmtree(self.rundir / states[-1])

    def get_sorted_states(self) -> list[str]:
        statedirs = [d for d in self.rundir.glob("t=*") if d.is_dir()]
        state_times = [(d.name, int(d.name.removeprefix("t="))) for d in statedirs]
        state_times.sort(key=lambda d: d[1])
        return [d[0] for d in state_times]


class MonitorKwargs(TypedDict, total=False):
    mols: Iterable[ms.Molecule]


class Monitor:
    def __init__(self, chem: ms.Chemistry, rundir: Path, mols: Iterable[ms.Molecule] = ()):
        m2i = chem.mol_2_idx
        rundir.mkdir(parents=True, exist_ok=True)
        self.m2i = {d.name: m2i[d] for d in mols}
        self.writer = SummaryWriter(log_dir=rundir)
        self._emit_session_start(step=0)
        log.debug("Start Tensorboard logs %s", rundir)
        self.wall_time = time.time()
        self.exp_time: int = 0

    def log_summary(self, hparams: dict) -> None:
        metrics = {"Other/Progress": 0.0, "Cells/GrowthRate[1/h]": 0.0}
        flat_hparams = {
            k: ", ".join([str(dd) for dd in d]) if isinstance(d, (list, tuple)) else d
            for k, d in hparams.items()
        }
        exp, ssi, sei = get_summary(hparam_dict=flat_hparams, metric_dict=metrics)
        if self.writer.file_writer is None:
            return

        self.writer.file_writer.add_summary(exp)
        self.writer.file_writer.add_summary(ssi)
        self.writer.file_writer.add_summary(sei)
        log.debug("Log Tensorboard summary")

    def log_scalars(self, exp: Experiment) -> None:
        n_cells = exp.world.cells.get_n_cells()
        molmap = exp.world.culture.molecule_map
        for mol, idx in self.m2i.items():
            x = float(molmap[idx].mean())
            self.writer.add_scalar(f"MoleculesExt/{mol}[mM]", x, exp.time)

        if n_cells > 0:
            alive = exp.world.cells.alive
            age = float(exp.world.cells.ages[alive].float().mean())
            gen = float(exp.world.cells.generations[alive].float().mean())
            prot = float(exp.world.cells.proteins[alive].float().mean())
            self.writer.add_scalar("Cells/Total", n_cells, exp.time)
            self.writer.add_scalar("Cells/Age[s]", age, exp.time)
            self.writer.add_scalar("Cells/Generation", gen, exp.time)
            self.writer.add_scalar("Cells/Proteins", prot, exp.time)
            cellmols = exp.world.cells.molecules
            for mol, idx in self.m2i.items():
                x = float(cellmols[alive, idx].mean())
                self.writer.add_scalar(f"MoleculesInt/{mol}[mM]", x, exp.time)

        self.writer.add_scalar("Cells/GrowthRate[1/h]", exp.growth_rate, exp.time)
        self.writer.add_scalar("Other/Passage", exp.passage, exp.time)
        self.writer.add_scalar("Other/Progress", exp.progress, exp.time)

        wall_time = time.time()
        dwall = wall_time - self.wall_time
        dsim = exp.time - self.exp_time
        if dsim > 0:
            self.writer.add_scalar(f"Other/WallSimRatio[s/{dsim}s]", dwall, exp.time)
        self.wall_time = wall_time
        self.exp_time = exp.time

        log.debug("Log Tensorboard scalars")

    def close(self) -> None:
        self.writer.close()
        log.debug("Close Tensorboard logs")

    def _emit_session_start(self, step: int) -> None:
        file_writer = self.writer.file_writer
        if file_writer is None:
            return
        file_writer.add_event(Event(step=step, session_log=SessionLog(status=SessionLog.START)))


class EarlyStopperKwargs(TypedDict, total=False):
    max_age: float
    max_time: int
    min_confl: float
    min_growth_rate: float
    min_growth_rate_lag_time: int


class EarlyStopper:
    def __init__(
        self,
        max_age: float = 1000.0,
        max_time: int = 100_000,
        min_confl: float = 0.05,
        min_growth_rate: float = 1.0,
        min_growth_rate_lag_time: int = 100_000,
    ) -> None:
        self.max_age = max_age
        self.max_time = max_time
        self.min_confl = min_confl
        self.min_growth_rate = min_growth_rate
        self.min_growth_rate_lag_time = min_growth_rate_lag_time

    def __call__(self, exp: Experiment) -> bool:
        if exp.time > self.max_time:
            log.info("Reached maximum time")
            return True

        if float(exp.world.cells.get_n_cells() / exp.world.culture.map_size**2) < self.min_confl:
            log.info("Reach minimum confluence")
            return True

        if float(exp.world.cells.ages[exp.world.cells.alive].median()) > self.max_age:
            log.info("Reached maximum cell age")
            return True

        if (
            exp.time >= self.min_growth_rate_lag_time
            and not exp.growth_rate_ses > self.min_growth_rate
        ):
            log.info("Growth rate did not exceed minimum after lag phase")
            return True

        return False


class Manager:
    def __init__(
        self,
        rundir: Path,
        hparams: dict,
        chem: ms.Chemistry,
        check_interval: int = 10,
        max_steps: int = 100_000,
        checkpointer_kwargs: CheckpointerKwargs | None = None,
        monitor_kwargs: MonitorKwargs | None = None,
        stopper_kwargs: EarlyStopperKwargs | None = None,
        checkpointer: Checkpointer | None = None,
        monitor: Monitor | None = None,
        stopper: Callable[["Experiment"], bool] | None = None,
    ) -> None:
        self.step = 0
        self.time = 0.0
        self.rundir = rundir
        self.hparams = hparams
        self.check_interval = check_interval
        self.max_steps = max_steps
        self.stopper = stopper or EarlyStopper(**(stopper_kwargs or {}))
        self.checkpointer = checkpointer or Checkpointer(
            rundir=self.rundir, **(checkpointer_kwargs or {})
        )
        self.monitor = monitor or Monitor(chem=chem, rundir=self.rundir, **(monitor_kwargs or {}))
        self.rundir.mkdir(parents=True, exist_ok=True)
        write_hparams(rundir=self.rundir, data=hparams)
        log.debug("Write hparams to %s", self.rundir)

    def __enter__(self) -> Self:
        self.monitor.log_summary(hparams=self.hparams)
        return self

    def __exit__(self, *_: object) -> None:
        self.monitor.close()

    def run(self, exp: Experiment) -> tuple[bool, str | None]:
        self.step = 0
        self.time = time.time()
        exp.mediawell(exp)  # fresh medium
        self.monitor.log_scalars(exp=exp)
        self.checkpointer.save_state(exp=exp)

        while exp.progress < 1.0:
            log.debug("Advance experiment time")
            exp.advance_time()
            self.step += 1

            if self.step % self.check_interval == 0:
                self.monitor.log_scalars(exp=exp)
                if self.stopper(exp):
                    return False, "Stopped early"

            if self.step % self.checkpointer.interval == 0:
                self.checkpointer.save_state(exp=exp)

            if self.step >= self.max_steps:
                return False, "Reached maximum number of steps"

        self.checkpointer.save_state(exp=exp)
        log.info("Run complete")
        return True, None
