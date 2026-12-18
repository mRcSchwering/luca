import datetime as dt
import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import magicsoup as ms
from plotnine import ggplot
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, ScalarEvent

from src.config import DEVICE, IMGSDIR, RUNSDIR


def get_rundir(name: str) -> Path:
    ts = dt.datetime.now(dt.UTC)
    name = f"{name}-{ts.strftime('%Y-%m-%dT%H:%M')}"
    return RUNSDIR / name


def get_statedir(label: str) -> Path:
    parts = label.split("/", maxsplit=1)
    rundir = RUNSDIR / Path(parts[0])
    tag = parts[1] if len(parts) > 1 else ""
    if not rundir.is_dir():
        raise ValueError(f"Directory {rundir} not found")

    statedirs = [d for d in rundir.glob("t=*") if d.is_dir()]
    state_times = [(d.name, int(d.name.removeprefix("t="))) for d in statedirs]
    state_times.sort(key=lambda d: d[1])
    states = [d[0] for d in state_times]
    if len(states) == 0:
        raise ValueError(f"No state found in {rundir}")

    if not tag:
        return rundir / states[-1]

    if tag not in states:
        raise ValueError(f"Tag {tag} not found: {states}")

    return rundir / tag


def load_world(label: str) -> ms.World:
    """Load world from state label and compact it"""
    statedir = get_statedir(label)
    world = ms.World.from_file(rundir=RUNSDIR, device=DEVICE)
    world.load_state(statedir=statedir / "world")
    world.compact()
    return world


def save_ggplot(gg: ggplot, name: str, label: str | None = None) -> None:
    """Save ggplot under images in label directory"""
    if label is None:
        gg.save(IMGSDIR / name, dpi=200)
        return

    (IMGSDIR / label).mkdir(exist_ok=True, parents=True)
    gg.save(IMGSDIR / label / name, dpi=200)


def write_hparams(rundir: Path, data: dict) -> None:
    (rundir / "hparams.json").write_text(json.dumps(data, indent=2))


def read_scalar(logdir: Path, tag: str) -> list[ScalarEvent]:
    """Read scalar tag from tensorboard logs"""
    ea = EventAccumulator(str(logdir))
    ea.Reload()
    return ea.Scalars(tag)


def print_markdown_table(
    records: list[dict],
    headers: list[str] | None = None,
    bold_header: bool = True,
    bold_first_col: bool = False,
):
    if headers is None:
        headers = list(records[0])

    rows = [[record[h] for h in headers] for record in records]

    def fmt(value, bold=False):
        value = str(value)
        return f"**{value}**" if bold else value

    header = [fmt(h, bold_header) for h in headers]
    print("| " + " | ".join(header) + " |")

    print("| " + " | ".join("---" for _ in headers) + " |")

    for row in rows:
        cells = [fmt(value, bold_first_col and i == 0) for i, value in enumerate(row)]
        print("| " + " | ".join(cells) + " |")


@contextmanager
def _repetitions(n_repetitions: int) -> Generator[range, None, None]:
    if n_repetitions < 1:
        raise ValueError("n_repetitions must be greater than zero")
    yield range(n_repetitions)


def repeat(func: Callable[..., None]) -> Callable[..., None]:
    """
    Decorate CLI command function so that it can be run `n_repetitions` times.
    """

    @wraps(func)
    def wrapper(*args: object, n_repetitions: int = 1, **kwargs: object) -> None:
        with _repetitions(n_repetitions) as repetition_indices:
            for _ in repetition_indices:
                func(*args, **kwargs)

    return wrapper
