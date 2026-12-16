import math

import magicsoup as ms
import pytest
import torch

from src.chemistry import chemistry, cofactors, substrates
from src.config import DEVICE
from src.experiment import (
    CReplicator,
    EnergyKiller,
    EnergyTaxer,
    Experiment,
    GenerationProgressor,
    GenomeEditor,
    GrowthRateUpdater,
    MediaWell,
    Mutator,
    Passager,
    XReplicator,
)


@pytest.fixture
def world() -> ms.World:
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": 5}, device=DEVICE)
    n_cells = len(EnergyKiller(chem=chemistry).eis) + 1
    world.spawn_cells(genomes=[ms.random_genome(100) for _ in range(n_cells)])
    return world


@pytest.fixture
def exp(world: ms.World) -> Experiment:
    return Experiment(world=world)


def test_energy_killer(exp: Experiment) -> None:
    killer = EnergyKiller(chem=chemistry)
    n_cells = len(killer.eis) + 1
    world = exp.world

    for i in killer.eis:
        world.cells.molecules[:n_cells, i] = 1.0
    for cell_idx, i in enumerate(killer.eis, start=1):
        world.cells.molecules[cell_idx, i] = killer.e_min / 2

    killer(exp)

    expected_alive = torch.tensor([True] + [False] * (n_cells - 1)).to(world.device)
    assert torch.equal(world.cells.alive[:n_cells], expected_alive)


def test_energy_taxer(exp: Experiment) -> None:
    world = exp.world
    i_atp = chemistry.molname_2_idx["ATP"]
    world.cells.molecules[:2, i_atp] = torch.tensor([0.015, 0.005]).to(world.cells.molecules)
    world.cells.proteins[:2] = torch.tensor([1, 2]).to(world.cells.proteins)

    EnergyTaxer(chem=chemistry)(exp)

    assert torch.allclose(
        world.cells.molecules[:2, i_atp], torch.tensor([0.005, 0.0]).to(world.cells.molecules)
    )


def test_x_replicator(exp: Experiment) -> None:
    world = exp.world
    replicator = XReplicator(chem=chemistry)
    n_cells = len(replicator.eis) + 2
    n_missing = n_cells - int(world.cells.alive.sum())
    world.spawn_cells(genomes=[ms.random_genome(100) for _ in range(n_missing)])
    i_x = chemistry.molname_2_idx["X"]
    cellmols = world.cells.molecules

    for i in replicator.eis:
        cellmols[:n_cells, i] = 1.0
    cellmols[:n_cells, i_x] = torch.tensor([6.0, 5.0] + [6.0] * len(replicator.eis)).to(cellmols)
    for cell_idx, i in enumerate(replicator.eis, start=2):
        cellmols[cell_idx, i] = EnergyKiller.e_min / 2

    divided = replicator(exp)
    cellmols = world.cells.molecules

    expected_parents = torch.tensor([True, False] + [False] * len(replicator.eis)).to(world.device)
    assert torch.equal(divided[:n_cells], expected_parents)
    assert int(divided.sum()) == 2
    assert int(world.cells.alive.sum()) == n_cells + 1
    assert torch.allclose(cellmols[divided, i_x], torch.tensor([0.5, 0.5]).to(cellmols))
    assert cellmols[1, i_x] == 5.0
    assert torch.equal(
        cellmols[2:n_cells, i_x], torch.full((len(replicator.eis),), 6.0).to(cellmols)
    )


def test_c_replicator() -> None:
    n_per_group = 2000  # 1 low-carbon, 1 high-carbon group
    n_controls = 2  # to check low age or low energy
    n_cells = 2 * n_per_group + n_controls
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": 100}, device=DEVICE)
    genome = ms.random_genome(100)
    world.spawn_cells(genomes=[genome] * n_cells)
    exp = Experiment(world=world)

    replicator = CReplicator(chem=chemistry)
    cellmols = world.cells.molecules
    carbon_i = replicator.cis[0]
    cellmols[:n_cells] = 0
    world.cells.ages[:n_cells] = replicator.min_age
    cellmols[:n_cells, replicator.eis] = 1.0
    cellmols[:n_per_group, carbon_i] = 10.0  # low-carbon
    cellmols[n_per_group : 2 * n_per_group + n_controls, carbon_i] = 90.0  # high-carbon
    world.cells.ages[2 * n_per_group] = replicator.min_age - 1  # too young
    cellmols[2 * n_per_group + 1, replicator.eis[0]] = EnergyKiller.e_min / 2  # no energy

    carbon_total_before = cellmols[:, carbon_i].sum()

    with torch.random.fork_rng():
        torch.manual_seed(1234)
        divided = replicator(exp)

    low_carbon_rate = float(divided[:n_per_group].sum()) / n_per_group
    high_carbon_rate = float(divided[n_per_group : 2 * n_per_group].sum()) / n_per_group
    assert low_carbon_rate == pytest.approx(0.0075, abs=0.015)
    assert high_carbon_rate == pytest.approx(0.0525, abs=0.015)
    assert high_carbon_rate > low_carbon_rate
    assert not divided[2 * n_per_group : n_cells].any()
    assert torch.isclose(world.cells.molecules[:, carbon_i].sum(), carbon_total_before)


def test_mutator(exp: Experiment, monkeypatch: pytest.MonkeyPatch) -> None:
    mutator = Mutator(factor=10)
    calls: list[ms.Mutator] = []

    def record_mutation(mask: torch.Tensor, mutator: ms.Mutator | None = None) -> None:
        calls.append(mutator or exp.world.mutator)

    monkeypatch.setattr(exp.world, "mutate_cells", record_mutation)
    divided = torch.zeros(exp.world.cells.c, dtype=torch.bool)

    for progress in (0.1, 0.5, 0.9):
        exp.progress = progress
        mutator(exp, divided)

    baseline = exp.world.mutator
    assert calls[0].sub_rate == pytest.approx(baseline.sub_rate * 10)
    assert calls[0].indel_rate == pytest.approx(baseline.indel_rate * 10)
    assert calls[0].break_rate == pytest.approx(baseline.break_rate * 10)
    assert calls[1].sub_rate == pytest.approx(baseline.sub_rate * 10)
    assert calls[1].indel_rate == pytest.approx(baseline.indel_rate * 10)
    assert calls[1].break_rate == pytest.approx(baseline.break_rate * 10)
    assert calls[2].sub_rate == pytest.approx(baseline.sub_rate * 10)
    assert calls[2].indel_rate == pytest.approx(baseline.indel_rate * 10)
    assert calls[2].break_rate == pytest.approx(baseline.break_rate * 10)


def test_passager(monkeypatch: pytest.MonkeyPatch) -> None:
    map_size = 50
    world = ms.World(chemistry=chemistry, culture_kwargs={"map_size": map_size}, device=DEVICE)
    n_cells = int(map_size**2 * 0.65)
    genome = ms.random_genome(100)
    world.spawn_cells(genomes=[genome] * n_cells)
    exp = Experiment(world=world)

    resuspend_calls = 0

    def track_resuspension(mask: torch.Tensor | None = None) -> None:
        nonlocal resuspend_calls
        resuspend_calls += 1

    monkeypatch.setattr(world, "resuspend_cells", track_resuspension)
    passager = Passager(confl_range=(0.2, 0.7))

    assert not passager(exp)
    assert resuspend_calls == 0

    n_cells = int(map_size**2 * 0.75)
    world.spawn_cells(genomes=[genome] * (n_cells - world.cells.get_n_cells()))
    assert passager(exp)
    confluency = world.cells.get_n_cells() / map_size**2
    assert confluency == pytest.approx(0.2, abs=0.025)
    assert resuspend_calls == 1


def test_media_well(exp: Experiment) -> None:
    molecule_map = exp.world.culture.molecule_map
    molecule_map.fill_(0.0)

    MediaWell(chem=chemistry)(exp)

    expected = torch.full_like(molecule_map, 0.1)
    for molecule in cofactors:
        expected[chemistry.molname_2_idx[molecule.name]] = 1.0
    for molecule in substrates:
        expected[chemistry.molname_2_idx[molecule.name]] = 10.0

    assert torch.allclose(molecule_map, expected)


def test_genome_editor(exp: Experiment, monkeypatch: pytest.MonkeyPatch) -> None:
    editor = GenomeEditor(world=exp.world, progress_gt=0.5)
    update_calls = 0

    def track_update(genomes: ms.StrArray, idxs: torch.Tensor) -> None:
        nonlocal update_calls
        update_calls += 1

    monkeypatch.setattr(exp.world.cells, "update_genomes", track_update)

    for progress in (0.4, 0.5):
        exp.progress = progress
        editor(exp)
    assert update_calls == 0

    exp.progress = 0.6
    editor(exp)
    assert update_calls == 1

    exp.progress = 0.9
    editor(exp)
    assert update_calls == 1


def test_generation_progressor(exp: Experiment) -> None:
    world = exp.world
    progressor = GenerationProgressor(target_gen=100)

    world.cells.generations[world.cells.alive] = 1
    assert progressor(exp) == pytest.approx(0.01)

    world.cells.generations[world.cells.alive] = 50
    assert progressor(exp) == pytest.approx(0.5)

    world.cells.generations[world.cells.alive] = 100
    assert progressor(exp) == pytest.approx(1.0)

    world.cells.generations[world.cells.alive] = 1000
    assert progressor(exp) == pytest.approx(1.0)

    world.kill_cells()
    assert progressor(exp) == pytest.approx(0.0)


def test_growth_rate_updater(exp: Experiment) -> None:
    world = exp.world
    n0 = world.cells.get_n_cells()
    gru = GrowthRateUpdater(world=world, t0=0)

    # no cell growth after 10s
    exp.time = 10
    assert gru(exp) == pytest.approx(0.0)

    # doubled after 10s
    exp.time = 20
    world.spawn_cells(genomes=[ms.random_genome(100) for _ in range(n0)])
    assert gru(exp) == pytest.approx(math.log(2) / 10 * 3600)

    # no time passed
    assert math.isnan(gru(exp))

    # 100% died after 10s
    exp.time = 30
    world.kill_cells()
    assert math.isnan(gru(exp))

    # undefined if n0=0
    exp.time = 40
    world.spawn_cells(genomes=[ms.random_genome(100) for _ in range(n0)])
    assert math.isnan(gru(exp))

    # doubled agein after 1s
    exp.time = 41
    world.spawn_cells(genomes=[ms.random_genome(100) for _ in range(n0)])
    assert gru(exp) == pytest.approx(math.log(2) * 3600)


def test_experiment_checks_periodically(exp: Experiment, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    divided = torch.zeros(exp.world.cells.c, dtype=torch.bool)
    passager_results = iter((True, False))

    def record(name: str, result: object = None):
        def callback(*args, **kwargs):
            calls.append(name)
            return result

        return callback

    monkeypatch.setattr(exp.world, "advance_time", record("advance"))
    exp.time_step = 5
    exp.check_interval = 10
    exp.taxers = [record("taxer")]
    exp.killers = [record("killer")]
    exp.replicators = [record("replicator", divided)]
    exp.mutator = record("mutator")
    exp.passager = lambda _: calls.append("passager") or next(passager_results)
    exp.world.compact = record("compact")
    exp.mediawell = record("mediawell")
    exp.genomeeditor = record("genomeeditor")
    exp.grupdater = record("growth_rate_updater", 0.1)
    exp.progressor = record("progressor", 0.5)

    for _ in range(4):
        exp.advance_time()

    assert calls == [
        "advance",  # Advance to time 5; no check yet.
        "taxer",  # Apply energy costs.
        "killer",  # Remove cells below the energy threshold.
        "replicator",  # Divide eligible cells.
        "mutator",  # Mutate newly divided cells.
        "advance",  # Advance to time 10; check interval reached.
        "taxer",  # Apply energy costs.
        "killer",  # Remove cells below the energy threshold.
        "replicator",  # Divide eligible cells.
        "mutator",  # Mutate newly divided cells.
        "growth_rate_updater",  # Update growth rate at the check.
        "progressor",  # Update progress at the check.
        "passager",  # Check whether passage is needed.
        "compact",  # Compact after a passage.
        "mediawell",  # Replenish medium after a passage.
        "genomeeditor",  # Edit genomes after a passage.
        "advance",  # Advance to time 15; no check yet.
        "taxer",  # Apply energy costs.
        "killer",  # Remove cells below the energy threshold.
        "replicator",  # Divide eligible cells.
        "mutator",  # Mutate newly divided cells.
        "advance",  # Advance to time 20; next check interval reached.
        "taxer",  # Apply energy costs.
        "killer",  # Remove cells below the energy threshold.
        "replicator",  # Divide eligible cells.
        "mutator",  # Mutate newly divided cells.
        "growth_rate_updater",  # Update growth rate at the check.
        "progressor",  # Update progress at the check.
        "passager",  # Check whether passage is needed.
    ]
    assert exp.time == 20
    assert exp.last_check_time == 20
    assert exp.passage == 1
    assert exp.growth_rate == 0.1
    assert exp.progress == 0.5
