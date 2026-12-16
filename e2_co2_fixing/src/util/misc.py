import datetime as dt
import json
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from src.config import RUNSDIR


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


def write_hparams(rundir: Path, data: dict) -> None:
    (rundir / "hparams.json").write_text(json.dumps(data, indent=2))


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


def _kmers(seq: str, k: int) -> set[str]:
    seq = seq.upper()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def jaccard(seqa: str, seqb: str, kmer: int = 21) -> float:
    """Get Jaccard similarity"""
    a = _kmers(seqa, k=kmer)
    b = _kmers(seqb, k=kmer)
    return len(a & b) / len(a | b)


def ani_from_jaccard(jacc: float, kmer: int = 21) -> float:
    """
    Get Average Nucleotide Identity (ANI)
    from Jaccard similarity using Mash equation.
    """
    if jacc <= 0:
        return 0.0  # no shared k-mers
    d = -math.log(2 * jacc / (1 + jacc)) / kmer  # Mash distance
    return 1 - d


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


def get_ses(a: float, b: float) -> float:
    """Get simple exponential smoothing of a and b"""
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return (a + b) / 2
