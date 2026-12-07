# Experiment

## Genomes

The plots below show what genome and proteome compositions can be expected.
They are derived from random genomes of 500 base pairs each.

![random genomes](./imgs/0-genomes.png)

_**Proteome distributions** derived from random genomes of 500 base paris. Numbers and bold dashed lines represent medians. Light dashed lines represent 10 and 90 percentiles._

## Thermodynamics

The simulation plays out at 293&nbsp;K (about 20&nbsp;°C).
Given the defined [chemistry](./chemistry.md) the plots below show how catalyzed reactions can be expected from random proteomes.
They are derived from cells with random genomes of 500 base pairs each.

![](./imgs/0-stoichiometry.png) ![](./imgs/0-thermodynamics.png)

_**Reaction stoichiometry and Gibbs free-energy distributions** Reaction stoichiometry (left) and Gibbs-free energy (right) distributions of enzymes and transporters derived from random genomes of 500 base pairs. Numbers and bold dashed lines represent medians. Light dashed lines represent 10 and 90 percentiles._


## Selection

Selection is governed by selective cell death and replication.
Cells die if the intracellular concentration of one of the chemical energy carriers falls below 0.1&nbsp;mM.
Energy carriers are ATP, NADPH, QH2, Fe-red, FADH2, Fd-red.
Cells replicate if at least 5&nbsp;mM X is accumulated and energy carriers are abundant enough for the cell to not die after replication.
The replication costs 5&nbsp;mM X and the descendant cells share all molecules (thus concentrations half).
These events can happen every 10&nbsp;s.
Finally, each protein is taxed with 0.01&nbsp;mM ATP per 10&nbsp;s.

![selection](./imgs/0-selection.png)

_**Selection functions** Functions that govern selection are per-protein ATP taxation (left), energy-dependent cell death (middle), and X-dependent or carbon-dependent cell replication (right). These events are evaluated every 10&nbsp;s_

Additionally, there is another mode of replication.
Cells older than 100&nbsp;s have a chance to replicate based on fixed carbon molecule concentrations.
The probability of replicating is $p = 0.1 c / (c + 10)$ where $c$ is the sum of all fixed carbon molecule concentrations.
Fixed carbon molecules are all molcules which are not substrates, co-factors, or products.
This mode of replication does not consume any molecules.


## Mutations

Mutations are applied to all dividing cells after division.
The mechanism includes substitutions, replication slippage, and homologous recombinations.
Default rates reflect a natural mutation rate.
During certain phases mutation rates can be increased by a factor.
The plots below show what to expect.

![mutations](./imgs/0-mutations.png)

_**Effect of mutations** Mutations in random genomes of 500 base pairs. Shown are fraction of mutated genomes (top), Jaccard index (middle), and average nucleotide identity (bottom) accumulated over generations at different mutation rates._

