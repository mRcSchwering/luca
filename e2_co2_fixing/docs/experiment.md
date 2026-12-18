# Experiment

Experiments are run on a _RTX4000_ server with Quadro RTX4000 (8 GB GPU memory) by [paperspace.com](paperspace.com)
on Ubuntu 22.04 Server in region AMS1 (Paperspace).
Short test runs were done to find a good map size for the underlying hardware.
Simulation speed and cell-time throughput evaluated at 50% confluency of different `mapsize` settings.

| mapsize [voxel] | cells  | $t_{wall}$ [s] | $t_{sim}$ [s] | speed [s/s]| cell-time throughput [cell*s/s] | 
|-----|--------|-----------|----------|------|------------------|
| 256 | 33920  | 2.90      | 10       | 3.4  | 117e3            |
| 128 | 8192   | 0.71      | 10       | 14.1 | 115e3            |
| 64  | 2048   | 0.19      | 10       | 52.6 | 108e3            |

With `mapsize=128` 1 hour can be simulated in under 5 minutes while still maintaining high cell-time throughput.
A culture of 182 x 182 voxels spans about 1.64&nbsp;mm² and contains 16.4&nbsp;nL.
A molecule species concentrated at 1&nbsp;mM in the medium would thus contain a total of 16.4&nbsp;pmol or about 10e12&nbsp;molecules.

## Genomes

The plots below show what genome and proteome compositions can be expected.
They are derived from random genomes of 1000 base pairs each.

![random genomes](./imgs/0-genomes.png)

_**Proteome distributions** derived from random genomes of 1000 base paris. Numbers and bold dashed lines represent medians. Light dashed lines represent 10 and 90 percentiles._

## Thermodynamics

The simulation plays out at 293&nbsp;K (about 20&nbsp;°C).
Given the defined [chemistry](./chemistry.md) the plots below show what catalyzed reactions can be expected from random proteomes.
They are derived from cells with random genomes of 1000 base pairs each.

![reaction thermodynamics](./imgs/0-thermodynamics.png)

_**Reaction thermodynamics** Reaction Gibbs-free energy (left) and stoichiometry (right) distributions of enzymes and transporters derived from random genomes of 1000 base pairs. Numbers and bold dashed lines represent medians. Light dashed lines represent 10 and 90 percentiles._


## Selection

Selection is governed by selective cell death and replication.
Cells die if the intracellular concentration of ATP or NADPH falls below 0.1&nbsp;mM.
These molecules are required by all pathways as energy carrier or reducing agent.
Energy carriers are ATP, NADPH, QH2, Fe-red, FADH2, Fd-red.
Cells replicate if at least 5&nbsp;mM X is accumulated and energy carriers are abundant enough for the cell to not die after replication.
The replication costs 5&nbsp;mM X and the descendant cells share all molecules (thus concentrations half).
These events can happen every 10&nbsp;s.
Finally, each protein is taxed with 0.01&nbsp;mM ATP per 10&nbsp;s.

![selection](./imgs/0-selection.png)

_**Selection functions** Functions that govern selection are per-protein ATP taxation (left), energy-dependent cell death (middle), and X-dependent or carbon-dependent cell replication (right). These events are evaluated every 10&nbsp;s_

Additionally, there is another mode of replication.
Cells older than 100&nbsp;s have a chance to replicate based on intermediate fixed carbon molecule concentrations.
The probability of replicating is $p = 0.1 c / (c + 100)$ where $c$ is the sum of all fixed carbon molecule concentrations.
Fixed carbon molecules are the 28 molcule species which are not substrates, co-substrates, co-factors, or products.
This mode of replication does not consume any molecules.

## Growth

Theoretically, cells can replicate every 10 simulated seconds when accumulating X as replication mechanism (see [Selection](#selection) above).
Thus, the maximum specific growth rate $\mu$ is around 250 per hour.
With 20%-70% passaging this would mean around 30&nbsp;s between passages.
Cells that rely on intermediate fixed carbon molecule concentrations can only divide every 100&nbsp;.
Then, division depends on a likelihood calculated from fixed carbon molecule concentrations.
The expected $\mu$ given maximum concentrations of fixed carbon molecules is around 15 per hour.
That's around 300&nbsp;s between passages with 20%-70% passaging.
So, cells that adopt a metabolic pathway generating X can grow more than 15 times faster.

## Mutations

Mutations are applied to all dividing cells after division.
The mechanism includes substitutions, replication slippage, and homologous recombinations.
Default rates generate roughly 0.003 mutations per generation in genomes of 1000 base pairs.
In some experiments mutation rates are increased by a factor.
This factor increases rates of all mutation mechanisms equally.

![mutations](./imgs/0-mutations.png)

_**Effect and genomic distances** Mutations in random genomes of 1000 base pairs. Shown are (from top to bottom) fraction of mutated genomes, Needleman-Wunsch identity, 9-mer Jaccard index (middle), and its derived average nucleotide identity (bottom) accumulated over generations at different mutation rates._

The plot below shows how this affects the proteome.
Here, genomic similarity is the Jaccard index of genome 9-mers and proteomic similarity is the Jaccard index of the distinct proteins encoded.
The proteomic similarity doesn't consider kinetic parameters of catalytic or transporter domains and it doesn't consider regulatory domains.

![proteomes](./imgs/0-proteomes.png)

_**Genomic and proteomic similarities** Jaccard index of distinct proteins as proteomic similarity against Jaccard index of 9-mers as genomic similarity of increasingly mutated cells._