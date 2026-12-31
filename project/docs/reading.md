# Reading list

For each topic, we recommend one main reference, which is sufficient for this project. The other references provide further
details.

## Machine learning

**Main:** S. J. D. Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), MIT Press, 2023. The book is
freely available as a PDF and illustrates each concept with figures. The following chapters are relevant for this project:

| chapter | content |
|---|---|
| 2 Supervised learning, 3 Shallow neural networks | definition of a neural network |
| 5 Loss functions | loss as a negative log-likelihood, and prediction of a distribution |
| 6 Fitting models | training |
| 8 Measuring performance | overfitting, and effect of the number of training examples |
| 16 Normalizing flows, sections 16.1 to 16.3 | description of arbitrary densities |

- Particle Data Group, [Machine Learning](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-machine-learning.pdf), Review of Particle
  Physics. This review presents the same topics from the perspective of particle physics, and section 41.6 describes
  simulation-based inference.

## Normalizing flows

**Main:** G. Papamakarios et al., [Normalizing Flows for Probabilistic Modeling and
Inference](https://jmlr.org/papers/v22/19-1028.html) ([arXiv](https://arxiv.org/abs/1912.02762)), 2021. This review describes
how a complex probability density is constructed from a simple one, e.g., a Gaussian, by a sequence of invertible
transformations. It includes the splines that are used in this project.

## Simulation-based inference

**Main:** M. Deistler et al., [Simulation-Based Inference: A Practical Guide](https://arxiv.org/abs/2508.12939), 2025. This
guide covers all steps from the simulator to the validation, with examples and with recommendations for typical problems.

- K. Cranmer, J. Brehmer, and G. Louppe, [The frontier of simulation-based inference](https://doi.org/10.1073/pnas.1912789117)
  ([arXiv](https://arxiv.org/abs/1911.01429)), 2020. This short overview explains why the likelihood of a simulator is
  intractable, and which methods can be used instead.
- A. Gavrikov et al., [Simulation-based inference for precision neutrino physics through neural Monte Carlo
  tuning](https://doi.org/10.1038/s42005-026-02499-6) ([arXiv](https://arxiv.org/abs/2507.23297),
  [code](https://github.com/sci-sbi/NeuroMCT)), 2026. In this study, networks learn the likelihood of single calibration events,
  and three parameters of the energy response of a liquid scintillator detector are determined from it. The trained networks
  are public.

Further examples from physics and other fields are given on the page about [simulation-based inference](sbi.md).

## Validation of posteriors

**Main:** S. Talts et al., [Validating Bayesian Inference Algorithms with Simulation-Based
Calibration](https://arxiv.org/abs/1804.06788), 2018. This paper describes a test with simulated data and shows how different
deficiencies of a posterior can be identified.

- J. Hermans et al., [A Crisis In Simulation-Based Inference?](https://openreview.net/forum?id=LHAbHkt6Aq)
  ([arXiv](https://arxiv.org/abs/2110.06581)), 2022. This study shows that all common methods can yield posteriors that are too
  narrow, which motivates the second block of the project.

## Reactor neutrino experiments

**Main:** JUNO Collaboration, [Measurement of reactor neutrino oscillation with the first JUNO
data](https://doi.org/10.1038/s41586-026-10538-z) ([arXiv](https://arxiv.org/abs/2511.14593)), 2026. This paper reports a
measurement of $\sin^2 \theta_{12}$ and $\Delta m^2_{21}$ with real data. The third block is a simplified version of such an
analysis.

- JUNO Collaboration, [JUNO Physics and Detector](https://doi.org/10.1016/j.ppnp.2021.103927)
  ([arXiv](https://arxiv.org/abs/2104.02565)), 2022. This review describes the design of a large liquid scintillator detector
  and its physics program.

## Reconstruction in liquid scintillator detectors

**Main:** Z. Qian et al., [Vertex and Energy Reconstruction in JUNO with Machine Learning
Methods](https://doi.org/10.1016/j.nima.2021.165527) ([arXiv](https://arxiv.org/abs/2101.04839)), 2021. This paper compares
several network architectures for a task similar to that of the first block. The networks predict single values of the energy
and the vertex instead of a posterior.

- Q. Liu et al., [A vertex reconstruction algorithm in the central detector of
  JUNO](https://doi.org/10.1088/1748-0221/13/09/T09005) ([arXiv](https://arxiv.org/abs/1803.09394)), 2018. This paper presents a
  classical reconstruction, i.e., a maximum likelihood fit of the hit times that accounts for refraction and total reflection.
- A. Gavrikov, Y. Malyshkin, and F. Ratnikov, [Energy reconstruction for large liquid scintillator detectors with machine
  learning techniques](https://doi.org/10.1140/epjc/s10052-022-11004-6) ([arXiv](https://arxiv.org/abs/2206.09040)), 2022. This
  study investigates which summary quantities of the charges and times are relevant for the energy.

## Oscillations and statistics

**Main:** Particle Data Group, [Neutrino Masses, Mixing, and
Oscillations](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-neutrino-mixing.pdf), Review of Particle Physics. Sections 14.4
(oscillations in vacuum) and 14.6.4 (reactor antineutrinos) are relevant for this project.

- Particle Data Group, [Statistics](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-statistics.pdf), Review of Particle Physics.
  Section 40.2.2 describes the binned and the unbinned likelihood, and section 40.4 describes intervals and their coverage.
