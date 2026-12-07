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

## Mutations

Mutations are applied to all dividing cells after division.
The mechanism includes substitutions, replication slippage, and homologous recombinations.
Default rates reflect a natural mutation rate.
During certain phases mutation rates can be increased by a factor.
The plots below show what to expect.

![mutations](./imgs/0-mutations.png)

_**Effect of mutations** Mutations in random genomes of 500 base pairs. Shown are fraction of mutated genomes (top), Jaccard index (middle), and average nucleotide identity (bottom) accumulated over generations at different mutation rates._
