import math
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import magicsoup as ms
import torch

from src.chemistry import cofactors, cosubstrates, molecules, products, substrates
from src.util.analysis import ses
from src.util.mixins import StateMixin

_energy_mols = ["ATP", "NADPH"]


class EnergyKiller:
    """Kill cells if energy sources fall below minimum"""

    e_min = 0.1

    def __init__(self, chem: ms.Chemistry):
        m2i = chem.molname_2_idx
        self.eis = [m2i[m] for m in _energy_mols]

    def __call__(self, exp: "Experiment") -> None:
        masks = [exp.world.cells.molecules[:, i] < self.e_min for i in self.eis]
        mask = torch.stack(masks).any(dim=0)
        exp.world.kill_cells(mask=mask)

    @classmethod
    def pdf(cls, x: float) -> float:
        return float(x <= cls.e_min)


class EnergyTaxer:
    """Tax cells ATP per protein"""

    per_prot_cost = 0.01  # mM ATP per protein per 10s (step)

    def __init__(self, chem: ms.Chemistry) -> None:
        m2i = chem.molname_2_idx
        self.i_atp = m2i["ATP"]

    def __call__(self, exp: "Experiment") -> None:
        prot_bill = exp.world.cells.proteins * self.per_prot_cost
        exp.world.cells.molecules[:, self.i_atp] -= prot_bill
        exp.world.cells.molecules[:, self.i_atp].clamp_(0)

    @classmethod
    def tax(cls, x: float) -> float:
        return x * cls.per_prot_cost


class XReplicator:
    """Replicate cells based on X"""

    x_cost = 5  # division X cost in mM

    def __init__(self, chem: ms.Chemistry) -> None:
        m2i = chem.molname_2_idx
        self.i_x = m2i["X"]
        self.eis = [m2i[m] for m in _energy_mols]

    def __call__(self, exp: "Experiment") -> torch.Tensor:
        cell_molecules = exp.world.cells.molecules

        masks = [cell_molecules[:, i] >= EnergyKiller.e_min * 2 for i in self.eis]
        energy_mask = torch.stack(masks).all(dim=0)

        x_mask = cell_molecules[:, self.i_x] > self.x_cost

        mask = energy_mask & x_mask
        divided = exp.world.divide_cells(mask=mask)

        cell_molecules = exp.world.cells.molecules
        cell_molecules[divided, self.i_x] -= self.x_cost / 2
        cell_molecules[divided, self.i_x].clamp_(0)

        return divided

    @classmethod
    def pdf(cls, x: float) -> float:
        return float(x >= cls.x_cost)


class CReplicator:
    """Replicate cells based on fixed carbon"""

    p_max = 0.1  # maximum replication likelihood
    k_m = 100  # fixed carbon concentration at 0.5 p_max
    min_age = 100  # minimum allowed cell age for division

    def __init__(self, chem: ms.Chemistry) -> None:
        excl = substrates + cofactors + products + cosubstrates
        mols = [d.name for d in molecules if d not in excl]
        m2i = chem.molname_2_idx
        self.eis = [m2i[m] for m in _energy_mols]
        self.cis = [m2i[m] for m in mols]

    def __call__(self, exp: "Experiment") -> torch.Tensor:
        cell_molecules = exp.world.cells.molecules

        age_mask = exp.world.cells.ages >= self.min_age

        masks = [cell_molecules[:, i] >= EnergyKiller.e_min for i in self.eis]
        energy_mask = torch.stack(masks).all(dim=0)

        idxs = exp.world.idxtensor(self.cis)
        sums = cell_molecules[:, idxs].sum(dim=1)
        probs = self.p_max * sums / (sums + self.k_m)
        c_mask = exp.world.frand(exp.world.cells.c) < probs

        mask = age_mask & energy_mask & c_mask
        divided = exp.world.divide_cells(mask=mask)

        return divided

    @classmethod
    def pdf(cls, x: float) -> float:
        return cls.p_max * x / (x + cls.k_m)


class MutatorKwargs(TypedDict, total=False):
    factor: float


# TODO: andere mutator patterns
#       e.g. wenn GR niedrig, dann für ein paar generations höhere mutations
#       oder am Anfang viel, dann zunehmend weniger?
class Mutator(StateMixin):
    """Increase default mutation supply with a pattern"""

    def __init__(self, factor: float = 1) -> None:
        self.mutator = ms.Mutator(
            sub_rate=1e-7 * factor, indel_rate=1e-8 * factor, break_rate=1e-6 * factor
        )

    def __call__(self, exp: "Experiment", divided: torch.Tensor) -> None:
        mask = exp.world.idxzeros(exp.world.cells.c).to(torch.bool)
        mask[divided] = True
        exp.world.mutate_cells(mask=mask, mutator=self.mutator)


class PassagerKwargs(TypedDict, total=False):
    confl_range: tuple[float, float]


class Passager(StateMixin):
    """Passage cells if confluency is too high"""

    def __init__(self, confl_range: tuple[float, float] = (0.2, 0.7)) -> None:
        self.confl_range = confl_range

    def __call__(self, exp: "Experiment") -> bool:
        n = exp.world.cells.get_n_cells()
        if n <= self.confl_range[1] * exp.world.culture.map_size**2:
            return False

        min_cells = self.confl_range[0] * exp.world.culture.map_size**2
        keep_prob = min_cells / n
        mask = exp.world.frand(exp.world.cells.c) > keep_prob
        exp.world.kill_cells(mask=mask)
        exp.world.resuspend_cells()
        return True


class MediaWellKwargs(TypedDict, total=False):
    subs: list[str]
    cofs: list[str]


class MediaWell(StateMixin):
    """Replenish medium with individual substrate, co-factor, and other concentrations"""

    def __init__(
        self, chem: ms.Chemistry, subs: list[str] | None = None, cofs: list[str] | None = None
    ) -> None:
        if subs is None:
            subs = [d.name for d in substrates]

        if cofs is None:
            cofs = [d.name for d in cofactors]

        m2i = chem.molname_2_idx
        self.subs = [m2i[d] for d in subs]
        self.cofs = [m2i[d] for d in cofs]
        self.x_subs = 10.0
        self.x_cofs = 1.0
        self.x_trace = 0.1

    def __call__(self, exp: "Experiment") -> None:
        molmap = exp.world.culture.molecule_map
        molmap[:] = self.x_trace

        for idx in self.cofs:
            molmap[idx] = self.x_cofs

        for idx in self.subs:
            molmap[idx] = self.x_subs


class GenomeEditorKwargs(TypedDict, total=False):
    proteins: list[ms.ProteinSynthesizer]
    progress_gt: float


class GenomeEditor(StateMixin):
    """Edit genomes once progress surpasses threshold"""

    def __init__(
        self,
        world: ms.World,
        proteins: list[ms.ProteinSynthesizer] | None = None,
        progress_gt: float = 1.0,
    ) -> None:
        self.edited = False
        self.progress_gt = progress_gt
        self.synthesizer = ms.GenomeSynthesizer(world=world, proteins=proteins or [])

    def __call__(self, exp: "Experiment") -> None:
        if self.edited or exp.progress <= self.progress_gt:
            return

        alive = exp.world.cells.reconcile_host()
        idxs = alive.nonzero()[0].tolist()

        genomes = exp.world.cells.genomes.tolist()
        for idx, genome in enumerate(genomes):
            genomes[idx] = genome + self.synthesizer.generate()

        exp.world.cells.update_genomes(
            genomes=ms.StrArray.from_strings([genomes[d] for d in idxs]),
            idxs=exp.world.idxtensor(idxs),
        )
        self.edited = True


class ProgressorKwargs(TypedDict, total=False):
    target_gen: float


class GenerationProgressor(StateMixin):
    """Track normalized progress based on average living-cell generations"""

    def __init__(self, target_gen: float = 10.0) -> None:
        self.target_gen = target_gen

    def __call__(self, exp: "Experiment") -> float:
        cells = exp.world.cells
        generations = cells.generations[cells.alive].float()
        if generations.numel() == 0:
            return 0.0

        average_gen = float(generations.mean())
        return min(1.0, average_gen / self.target_gen)


class GrowthRateUpdater(StateMixin):
    """Calculate growth rate per hour based on cell counts"""

    def __init__(self, world: ms.World, t0: float) -> None:
        self.n0 = world.cells.get_n_cells()
        self.t0 = t0  # s

    def __call__(self, exp: "Experiment") -> float:
        n1 = exp.world.cells.get_n_cells()
        dt = exp.time - self.t0
        if self.n0 == 0 or dt == 0 or n1 == 0:
            self.n0 = n1
            self.t0 = exp.time
            return float("nan")

        value = math.log(n1 / self.n0) / dt  # 1/s
        self.n0 = n1
        self.t0 = exp.time
        return value * 3600  # 1/h


class Experiment(StateMixin):
    def __init__(
        self,
        world: ms.World,
        time_step: int = 10,
        check_interval: int = 100,
        suspension: bool = False,
        mutator_kwargs: MutatorKwargs | None = None,
        passager_kwargs: PassagerKwargs | None = None,
        progressor_kwargs: ProgressorKwargs | None = None,
        mediawell_kwargs: MediaWellKwargs | None = None,
        genomeeditor_kwargs: GenomeEditorKwargs | None = None,
        mutator: Callable[["Experiment", torch.Tensor], None] | None = None,
        passager: Callable[["Experiment"], bool] | None = None,
        mediawell: Callable[["Experiment"], None] | None = None,
        progressor: Callable[["Experiment"], float] | None = None,
        genomeeditor: Callable[["Experiment"], None] | None = None,
    ) -> None:
        self.time = 0
        self.last_check_time = 0
        self.check_interval = check_interval
        self.progress = 0.0
        self.growth_rate = 0.0  # per hour (SES)
        self.passage = 0
        self.suspension = suspension
        self.time_step = time_step
        self.world = world
        self.mutator = mutator or Mutator(**(mutator_kwargs or {}))
        self.passager = passager or Passager(**(passager_kwargs or {}))
        self.mediawell = mediawell or MediaWell(chem=world.chemistry, **(mediawell_kwargs or {}))
        self.progressor = progressor or GenerationProgressor(**(progressor_kwargs or {}))
        self.genomeeditor = genomeeditor or GenomeEditor(world=world, **(genomeeditor_kwargs or {}))
        self.grupdater = GrowthRateUpdater(world=world, t0=self.time)
        self.killers = [EnergyKiller(chem=world.chemistry)]
        self.taxers = [EnergyTaxer(chem=world.chemistry)]
        self.replicators = [XReplicator(chem=world.chemistry), CReplicator(chem=world.chemistry)]

    def advance_time(self) -> None:
        self.world.advance_time(n_steps=self.time_step)

        if self.suspension:
            self.world.resuspend_cells()

        for taxer in self.taxers:
            taxer(self)

        for killer in self.killers:
            killer(self)

        for replicator in self.replicators:
            divided = replicator(self)
            self.mutator(self, divided)

        self.time += self.time_step

        if self.time - self.last_check_time >= self.check_interval:
            self.last_check_time = self.time
            self.growth_rate = ses(x=self.grupdater(self), s=self.growth_rate)
            self.progress = self.progressor(self)
            if self.passager(self):
                self.passage += 1
                self.world.compact()
                self.mediawell(self)
                self.genomeeditor(self)
                self.grupdater.n0 = self.world.cells.get_n_cells()

    def save_state(self, statedir: Path, only_world: bool = False) -> None:
        self.world.save_state(statedir=statedir / "world")
        if only_world:
            return

        super().save_state(statedir=statedir)

    def load_state(self, statedir: Path, only_world: bool = False) -> None:
        self.world.load_state(statedir=statedir / "world")
        if only_world:
            return

        super().load_state(statedir=statedir)
