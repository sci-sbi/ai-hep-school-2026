# Reading list

One main text per topic is enough for this week. The others are for those who want more.

## Machine learning

**Main:** S. J. D. Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), MIT Press, 2023. The PDF is
free, and the book explains every idea with pictures before the formulas. For this week:

| chapter | read it for |
|---|---|
| 2 Supervised learning, 3 Shallow neural networks | what a network is |
| 5 Loss functions | why a loss is a negative log likelihood, and how a network answers with a distribution |
| 6 Fitting models | how the training works |
| 8 Measuring performance | overfitting, and what more training data change |
| 16 Normalizing flows, sections 16.1 to 16.3 | how a network describes a density of any shape |

- Particle Data Group, [Machine Learning](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-machine-learning.pdf), Review of
  Particle Physics. It covers the same ground in the language of particle physics, and section 41.6 is about
  simulation-based inference.

## Normalizing flows

**Main:** G. Papamakarios et al., [Normalizing Flows for Probabilistic Modeling and
Inference](https://jmlr.org/papers/v22/19-1028.html) ([arXiv](https://arxiv.org/abs/1912.02762)), 2021. This review
explains how a chain of simple maps makes a flexible density, including the splines that the network of this project uses.

## Simulation-based inference

**Main:** M. Deistler et al., [Simulation-Based Inference: A Practical Guide](https://arxiv.org/abs/2508.12939), 2025. It
goes through every step from the simulator to the checks, with examples and with advice on what to do when something
fails.

- K. Cranmer, J. Brehmer and G. Louppe, [The frontier of simulation-based
  inference](https://doi.org/10.1073/pnas.1912789117) ([arXiv](https://arxiv.org/abs/1911.01429)), 2020. A short overview,
  written for scientists, of why the likelihood is missing and which methods can replace it.

The [page about simulation-based inference](sbi.md) has more examples from physics and from other fields.

## Can you trust a posterior?

**Main:** S. Talts et al., [Validating Bayesian Inference Algorithms with Simulation-Based
Calibration](https://arxiv.org/abs/1804.06788),
2018. It describes a simple test with simulated data, and the pictures show which problem gives which shape.

- J. Hermans et al., [A Crisis In Simulation-Based Inference?](https://openreview.net/forum?id=LHAbHkt6Aq)
  ([arXiv](https://arxiv.org/abs/2110.06581)), 2022. It shows that all common methods can give posteriors that are too
  narrow, which is why the second block of the project exists.

## Reactor neutrino experiments

**Main:** JUNO Collaboration, [Measurement of reactor neutrino oscillation with the first JUNO
data](https://doi.org/10.1038/s41586-026-10538-z) ([arXiv](https://arxiv.org/abs/2511.14593)), 2026. A measurement of the
same two parameters with real data. The third block is a much simpler exercise of this type.

- JUNO Collaboration, [JUNO Physics and Detector](https://doi.org/10.1016/j.ppnp.2021.103927)
  ([arXiv](https://arxiv.org/abs/2104.02565)), 2022. Look here for the design of a large liquid scintillator detector and
  for everything else that it can measure.

## Reconstruction in liquid scintillator detectors

**Main:** Z. Qian et al., [Vertex and Energy Reconstruction in JUNO with Machine Learning
Methods](https://doi.org/10.1016/j.nima.2021.165527) ([arXiv](https://arxiv.org/abs/2101.04839)), 2021. It compares
several types of networks for a task like the one of the first block. They answer with one value for the energy and the
vertex, not with a posterior.

- Q. Liu et al., [A vertex reconstruction algorithm in the central detector of
  JUNO](https://doi.org/10.1088/1748-0221/13/09/T09005) ([arXiv](https://arxiv.org/abs/1803.09394)), 2018. The classical
  approach: a maximum likelihood fit of the hit times, with the optics of the scintillator, refraction and total
  reflection.
- A. Gavrikov, Y. Malyshkin and F. Ratnikov, [Energy reconstruction for large liquid scintillator detectors with machine
  learning techniques](https://doi.org/10.1140/epjc/s10052-022-11004-6) ([arXiv](https://arxiv.org/abs/2206.09040)), 2022.
  It shows which summaries of the charges and times carry the energy.

## Oscillations and statistics

**Main:** Particle Data Group, [Neutrino Masses, Mixing, and
Oscillations](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-neutrino-mixing.pdf), Review of Particle Physics. For this
week, section 14.4 (oscillations in vacuum) and section 14.6.4 (reactor antineutrinos) are enough.

- Particle Data Group, [Statistics](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-statistics.pdf), Review of Particle
  Physics. Section 40.2.2 has the binned and the unbinned likelihood, and section 40.4 the intervals and their coverage.
