import json
from pathlib import Path
from typing import cast

import magicsoup as ms
import pytest
from tensorboard.backend.event_processing.event_accumulator import (  # type: ignore[import-untyped]
    EventAccumulator,
)
from tensorboard.backend.event_processing.event_file_loader import (  # type: ignore[import-untyped]
    RawEventFileLoader,
)
from tensorboard.backend.event_processing.plugin_event_accumulator import (  # type: ignore[import-untyped]
    EventAccumulator as PluginEventAccumulator,
)
from torch.utils.tensorboard.writer import Event, SessionLog

from src.chemistry import chemistry
from src.config import DEVICE
from src.experiment import Experiment
from src.manager import Checkpointer, EarlyStopper, Manager, Monitor


class _StubExperiment:
    def __init__(self, world: ms.World, time_step: int = 7, finish_at: int = -1) -> None:
        self.time = 0
        self.progress = 0.0
        self.passage = 0
        self.growth_rate = 0.0
        self.time_step = time_step
        self.world = world
        self.advance_calls = 0
        self.finish_at = finish_at

    def advance_time(self) -> None:
        self.advance_calls += 1
        self.time += self.time_step
        if self.finish_at > 0 and self.advance_calls >= self.finish_at:
            self.progress = 1.0

    def save_state(self, statedir: Path) -> None:
        statedir.mkdir(parents=True, exist_ok=True)
        payload = {"time": self.time, "progress": self.progress, "passage": self.passage}
        (statedir / "state.json").write_text(json.dumps(payload))

    def load_state(self, statedir: Path) -> None:
        payload = json.loads((statedir / "state.json").read_text())
        self.time = payload["time"]
        self.progress = payload["progress"]
        self.passage = payload["passage"]


@pytest.fixture
def exp() -> Experiment:
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": 5}, device=DEVICE)
    return cast(Experiment, _StubExperiment(world=world))


@pytest.mark.parametrize(
    "psg, time, age, confl, growth_rate, min_growth_rate, min_growth_rate_lag_time, stop",
    [
        (10, 10, 10, 0.2, 0.0, 1e6, 10_000, False),  # don't stop
        (10, 10, 10, 0.0, 0.2, 1e6, 10_000, True),  # low confluence
        (11, 10, 10, 0.2, 0.2, 1e6, 10_000, True),  # high passage
        (10, 20_001, 10, 0.2, 0.2, 1e6, 10_000, True),  # high time
        (10, 10, 11, 0.2, 0.2, 1e6, 10_000, True),  # high age
        (10, 9_999, 10, 0.2, 0.2, 0.5, 10_000, False),  # before growth check
        (10, 10_000, 10, 0.2, 0.2, 0.5, 10_000, True),  # below growth rate
        (10, 10_000, 10, 0.2, 0.5, 0.5, 10_000, True),  # growth rate must exceed
        (10, 10_000, 10, 0.2, 0.6, 0.5, 10_000, False),  # above growth rate
    ],
)
def test_early_stopping(
    exp: Experiment,
    psg: int,
    time: int,
    age: float,
    confl: float,
    growth_rate: float,
    min_growth_rate: float,
    min_growth_rate_lag_time: int,
    stop: bool,
) -> None:
    stopper = EarlyStopper(
        max_passages=10,
        max_time=20_000,
        max_age=10,
        min_confl=0.1,
        min_growth_rate=min_growth_rate,
        min_growth_rate_lag_time=min_growth_rate_lag_time,
    )

    # setup confluency
    n_cells = int(exp.world.culture.map_size**2 * confl)
    genomes = [ms.random_genome(100) for _ in range(n_cells)]
    exp.world.spawn_cells(genomes=genomes)

    # setup cell age
    exp.world.cells.ages[:] = age

    # setup time and passage
    exp.time = time
    exp.passage = psg
    exp.growth_rate = growth_rate

    # test
    assert stopper(exp) is stop


def test_checkpointer_saves_sorts_loads_removes(tmp_path: Path, exp: Experiment) -> None:
    ckpt = Checkpointer(rundir=tmp_path)
    assert len(ckpt.get_sorted_states()) == 0

    # setup some states (unordered)
    for t in [0, 50, 1000, 100]:
        exp.time = t
        ckpt.save_state(exp=exp)

    # advance time, load last state
    exp.time = cast(int, 9999)
    states = ckpt.get_sorted_states()
    assert len(states) == 4
    ckpt.load_state(exp=exp, state=states[-1])
    assert exp.time == 1000

    # rm a state, then load last state
    ckpt.rm_last_state()
    assert not (tmp_path / "t=1000").exists()
    states = ckpt.get_sorted_states()
    assert len(states) == 3
    ckpt.load_state(exp=exp, state=states[-1])
    assert exp.time == 100


def _read_steps(logdir: Path, tag: str) -> tuple[list[int], list[int]]:
    legacy = EventAccumulator(str(logdir))
    legacy.Reload()
    plugin = PluginEventAccumulator(str(logdir))
    plugin.Reload()
    return (
        [event.step for event in legacy.Scalars(tag)],
        [event.step for event in plugin.Tensors(tag)],
    )


def _read_session_start_steps(logdir: Path) -> list[int]:
    steps: list[int] = []
    for path in sorted(logdir.glob("events.out.tfevents.*")):
        for record in RawEventFileLoader(str(path)).Load():
            event = Event.FromString(record)
            if event.HasField("session_log") and event.session_log.status == SessionLog.START:
                steps.append(event.step)
    return steps


def test_monitor_logs_reverts_multiple_times(tmp_path: Path, exp: Experiment) -> None:
    monitor = Monitor(chem=chemistry, rundir=tmp_path)
    monitor.log_summary(hparams={"lr": 0.1, "tags": ["a", "b"]})

    for step in [0, 200, 400, 600]:
        exp.time = step
        monitor.log_scalars(exp=exp)

    exp.time = 200
    monitor.revert_logs(exp=exp)
    assert _read_session_start_steps(tmp_path) == [0, 201]
    assert _read_steps(tmp_path, "Other/Progress") == ([0, 200], [0, 200])

    for step in [300, 500]:
        exp.time = step
        monitor.log_scalars(exp=exp)
    monitor.writer.flush()
    assert _read_steps(tmp_path, "Other/Progress") == ([0, 200, 300, 500], [0, 200, 300, 500])

    exp.time = 0
    monitor.revert_logs(exp=exp)
    assert _read_session_start_steps(tmp_path) == [0, 201, 1]
    assert _read_steps(tmp_path, "Other/Progress") == ([0], [0])

    monitor.close()


def test_manager_run_completes(tmp_path: Path) -> None:
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": 5}, device=DEVICE)
    stub = _StubExperiment(world=world, time_step=7, finish_at=6)
    exp = cast(Experiment, stub)

    with Manager(
        rundir=tmp_path,
        hparams={"lr": 0.1},
        chem=chemistry,
        check_interval=2,
        checkpoint_interval=4,
        monitor_kwargs={"mols": chemistry.molecules[:1]},
        stopper_kwargs={"min_confl": -1},
    ) as mngr:
        ok, err = mngr.run(exp=exp)

    # check_interval=2 so logs at steps 2,4,6; step 6 sets progress=1.0 then also logs (t=42).
    # Logged at: initial t=0, then t=14, t=28, t=42.
    assert (ok, err) == (True, None)
    assert (tmp_path / "hparams.json").exists()
    print(list(tmp_path.glob("*")))
    assert (tmp_path / "t=0").is_dir()
    assert (tmp_path / f"t={4 * 7}").is_dir()
    assert (tmp_path / f"t={6 * 7}").is_dir()
    assert mngr.step == 6
    assert _read_steps(tmp_path, "Other/Progress") == ([0, 14, 28, 42], [0, 14, 28, 42])
    assert (
        f"MoleculesExt/{chemistry.molecules[0].name}[mM]"
        in EventAccumulator(str(tmp_path)).Reload().Tags()["scalars"]
    )


def test_manager_run_rolls_back_then_completes(tmp_path: Path) -> None:
    # Scenario: first trial stalls (no progress for >max_time steps); manager rolls back
    # to the initial t=0 checkpoint, resets the stopper, and the second trial completes.
    # time_step=7 and max_time=10 fails after 2 steps, rolls back, then we complete
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": 5}, device=DEVICE)
    stub = _StubExperiment(world=world, time_step=7, finish_at=3)
    exp = cast(Experiment, stub)

    with Manager(
        rundir=tmp_path,
        hparams={"lr": 0.1},
        chem=chemistry,
        max_trials=3,
        check_interval=1,
        checkpoint_interval=100,
        stopper_kwargs={"max_time": 10, "min_confl": -1},
    ) as mngr:
        ok, err = mngr.run(exp=exp)

    assert (ok, err) == (True, None)
    # advance_calls > 1: first trial had at least 1 call, rollback happened, second trial ran.
    assert stub.advance_calls > 1
    # After rollback, logs were purged to t=0; second trial logged t=10 with progress=1.0.
    steps_logged = _read_steps(tmp_path, "Other/Progress")[0]
    assert 0 in steps_logged
    assert 7 in steps_logged


def test_manager_retry_count_survives_checkpoint_overwrite(tmp_path: Path) -> None:
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": 5}, device=DEVICE)
    stub = _StubExperiment(world=world, time_step=1)
    exp = cast(Experiment, stub)
    checkpointer = Checkpointer(rundir=tmp_path)
    exp.time = 1
    checkpointer.save_state(exp=exp)
    exp.time = 0

    with Manager(
        rundir=tmp_path,
        hparams={"lr": 0.1},
        chem=chemistry,
        max_trials=3,
        check_interval=1,
        checkpoint_interval=2,
        max_steps=5,
        checkpointer=checkpointer,
        stopper=lambda e: e.time >= 2,
    ) as mngr:
        ok, err = mngr.run(exp=exp)

    assert (ok, err) == (False, "Reach maximum number of steps")
    assert stub.advance_calls == 5
    assert checkpointer.get_sorted_states() == ["t=0"]


def test_manager_resets_retry_count_only_when_checkpoint_advances(
    tmp_path: Path, exp: Experiment
) -> None:
    with Manager(rundir=tmp_path, hparams={}, chem=chemistry) as mngr:
        mngr.trial = 1
        mngr._checkpoint(exp=exp)
        assert mngr.trial == 0

        mngr.trial = 2
        mngr._checkpoint(exp=exp)
        assert mngr.trial == 2

        exp.time = 10
        mngr._checkpoint(exp=exp)
        assert mngr.trial == 0


def test_manager_run_fails(tmp_path: Path) -> None:
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": 5}, device=DEVICE)
    stub = _StubExperiment(world=world, time_step=7, finish_at=3)
    exp = cast(Experiment, stub)

    with Manager(
        rundir=tmp_path,
        hparams={"lr": 0.1},
        chem=chemistry,
        max_trials=2,
        check_interval=1,
        checkpoint_interval=10,
        stopper_kwargs={"max_time": 1},
    ) as mngr:
        ok, err = mngr.run(exp=exp)

    assert ok is False
    assert err == "No states left to load"
    assert (tmp_path / "t=0").exists()
    assert stub.advance_calls == 2
