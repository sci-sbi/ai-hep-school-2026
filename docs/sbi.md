# Simulation-based inference

Simulation-based inference (SBI) goes from data back to parameters when you can simulate the data but cannot write down
their likelihood. Many fields use it, for very different questions. The project of this week, the reconstruction of flashes
in a detector, is one example of many. This page shows the idea, some of the other examples, and what you may expect in a
real experiment.

## The idea

A **simulator** is a program that takes parameters and returns data. The parameters can be the masses of two black holes or
the energy of a flash. The data can be a waveform or the light in all sensors. Random processes happen on the way, and
the program draws each of them. You can run it as often as you like. But to compute the **likelihood** of one observation, you
would have to add up all random ways that lead to it. For most simulators nobody can do this.

SBI learns from examples instead. Particle physicists have [done this for decades](https://arxiv.org/abs/1911.01429): they
fill histograms with simulated events and read the likelihood from them. This works for one or two numbers per event. Today networks do it for many numbers at
once. You draw parameters from a **prior**, simulate data for each of them, and train a network on the pairs. Then you give
it the data of the experiment, and you get back the parameters with their uncertainty.

<p align="center">
  <img src="img/sbi/forward_backward.gif" width="760" alt="Animation: the simulator turns points in the plane of two parameters into noisy oscillations, then the inference turns the oscillation of an experiment into a small region of parameters">
  <br>
  <em>The simulator goes from the parameters to the data. The inference goes back, from the data of the experiment to the
  posterior of the parameters. The star is the truth. The contours hold 68% and 95% of the posterior. In this small example
  the noise is simple, so the posterior could be computed directly.</em>
</p>

## Three ways to learn

The same simulated pairs can train a network for three different answers.

<p align="center">
  <img src="img/sbi/three_ways.png" width="760" alt="Three panels with simulated pairs of a parameter and data: the posterior at the observed data, the likelihood at a fixed parameter, and simulated pairs compared with shuffled pairs">
  <br>
  <em>Every point is one simulated example. NPE learns how the parameters are distributed for given data. NLE learns how the
  data are distributed for given parameters. NRE learns to tell true pairs from shuffled ones.</em>
</p>

| | the network learns | you get the posterior | handy when |
|---|---|---|---|
| **NPE**, neural posterior estimation | the posterior $p(\theta \mid x)$ | at once, for every new observation | many observations wait for an answer, or the answer must be fast |
| **NLE**, neural likelihood estimation | the likelihood $p(x \mid \theta)$ | with a fit or a sampler | many independent events share the same parameters, because their likelihoods multiply |
| **NRE**, neural ratio estimation | the ratio $p(x \mid \theta) / p(x)$ | with a fit or a sampler | a classifier is easier to train than a density, also for data with many numbers |

None of them is the best for everything. A [practical guide](https://arxiv.org/abs/2508.12939) helps with the choice.

## Examples from physics

The pictures of this section come from small toy simulators, not from data of the experiments. On the left are the data, on
the right is the answer. The star is the truth of the toy. Most toys are so simple that the answer could be computed
directly. The color shows which kind of SBI the real analysis uses: blue for NPE, green for NLE and violet for NRE.

### Neutrinos in the ice

IceCube looks for the places in the sky from which neutrinos come. The simulated data are the light in thousands of sensors
deep in the ice. The parameters are the two angles of the direction. In a
[recent analysis](https://arxiv.org/abs/2604.19846) NPE answers with a region on the sky of any shape. A scan of the whole
sky takes seconds instead of hours. The direction is also more precise than with the likelihood methods used before.

<p align="center">
  <img src="img/sbi/sky.png" width="760" alt="Left: strings of sensors with the light of a neutrino, colored by the arrival time. Right: a curved region on a map of the sky with the true direction inside">
  <br>
  <em>Toy example. Left: three strings of sensors. A larger circle means more light. Right: the direction of the neutrino, with a
  curved region that no single error bar can describe.</em>
</p>

### Gravitational waves

Two black holes spiral into each other, and the detectors see a short wave in noise. The parameters are the masses and spins of
the black holes, their distance, their inclination and their place in the sky. The usual samplers need hours to months for one
event. A [network trained with NPE](https://arxiv.org/abs/2106.12594) needs about 20 seconds. For eight real events it
agrees closely with the standard method.

<p align="center">
  <img src="img/sbi/gravitational_wave.png" width="760" alt="Left: a wave that becomes faster and stronger, in noise. Right: a curved region in the plane of distance and inclination">
  <br>
  <em>Toy example. Left: the wave in one of two detectors. Right: a distant source seen from the front looks similar to a closer
  one that is tilted, so the two parameters depend on each other.</em>
</p>

### Tuning a detector simulation

A simulation has parameters of its own, and calibration data have to fix them. For the neutrino detector JUNO, [two networks
learned the likelihood](https://doi.org/10.1038/s42005-026-02499-6) of simulated calibration sources for three parameters
of the light. A usual sampler then gives the posterior. The full simulation of one parameter point takes hours, while the
networks answer in a fraction of a second. In tests with simulated data the bias is close to zero, and the uncertainties are limited
by statistics.

<p align="center">
  <img src="img/sbi/calibration.png" width="760" alt="Left: the spectrum of a calibration source with a simulated curve before and after the tuning. Right: a narrow, tilted region in the plane of light yield and quenching">
  <br>
  <em>Toy example. Left: a calibration source, with the simulation before and after the tuning. Right: the two parameters
  after a fit of three sources. Quenching is the light that is lost where a particle leaves much energy on a short way.</em>
</p>

### The Higgs boson at high mass

ATLAS measures how often a Higgs boson far above its usual mass decays to four leptons. This signal interferes with the
background, so no single quantity is the best one for all signal strengths. ATLAS trains networks for the
[ratio of the densities](https://arxiv.org/abs/2412.01600) of two hypotheses. They use many quantities of every event at once,
without a histogram.
With the same collision data, the [expected significance](https://arxiv.org/abs/2412.01548) in this channel grew from 0.5σ to
1.3σ.

<p align="center">
  <img src="img/sbi/interference.png" width="760" alt="Left: spectra of the four-lepton mass for three signal strengths. Right: two curves of minus two delta log likelihood, the one from ratios for every event is narrower">
  <br>
  <em>Toy example. Left: the interference removes events at low mass and the signal adds events at high mass. Right: the scan
  from the ratios is narrower than the one from a histogram.</em>
</p>

### Galaxies

The positions of galaxies tell how much matter the universe has and how strongly it clumps. Formulas work well only on large scales.
Simulations also describe the small ones. An [analysis of about 110,000 galaxies](https://arxiv.org/abs/2211.00723) trained NPE
on 20,000 simulated surveys. Its result for the clumpiness $\sigma_8$ is 27% more precise than that of standard analyses. A
[later analysis](https://doi.org/10.1038/s41550-024-02344-2) also uses triplets of galaxies and a network that reads the whole
field, and it is more precise again.

<p align="center">
  <img src="img/sbi/galaxies.png" width="760" alt="Left: a map of galaxies with clusters and empty regions. Right: two regions in the plane of matter density and clumpiness, the one from all scales is smaller">
  <br>
  <em>Toy example. Left: a simulated field of galaxies. Right: the posterior from the large scales only, and from all scales.
  Here NPE was really trained, on 30,000 toy universes.</em>
</p>

### The air of a distant planet

The infrared light of an exoplanet carries the traces of the gases in its atmosphere. The parameters are temperatures,
the chemical composition and the clouds. In a [test with simulated spectra](https://arxiv.org/abs/2301.06575) one answer with
the standard method took more than a hundred hours on a computer cluster. NPE needs a few seconds, after one long
simulation and training. With such speed one can check the coverage on many simulated planets.

<p align="center">
  <img src="img/sbi/exoplanet.png" width="760" alt="Left: a noisy spectrum with two broad maxima between bands of water. Right: a region in the plane of water and temperature">
  <br>
  <em>Toy example. Left: the light of a planet, with dips where water absorbs. Right: how much water there is and how hot
  the planet is.</em>
</p>

## Beyond physics

The same tools work wherever people have a simulator. In neuroscience, NPE finds the
[parameters of models of neurons](https://doi.org/10.7554/eLife.56261) that agree with measured activity. In epidemiology, a
network learned from simulated outbreaks and then estimated the
[fraction of undetected infections](https://doi.org/10.1371/journal.pcbi.1009472) in the first months of COVID-19 in Germany. In
climate science, SBI inferred how fast an [Antarctic ice shelf](https://doi.org/10.1017/jog.2025.13) melts from below and how much
snow collects on it, from radar pictures of its layers.

## NPE in a real experiment

The detector of this project is a toy. A real one adds much that makes the likelihood hard to write. In
[JUNO](https://arxiv.org/abs/2511.14593) every photosensor has its own efficiency, and the two types of large sensors measure the
time with different precision. On average each large one also gives more than 20,000 signals per second without any light, the
**dark noise**. Bad sensors are left out of the analysis. The kind of the particle changes the light as well. A classical reconstruction describes the most important of these effects by hand
and averages over the rest. NPE can take the light of every sensor and learn the rest from the simulation.

**What one may expect.** These are expectations, not results, unless a link is given.

- **An uncertainty for every event**, with its true shape, as in [IceCube](https://arxiv.org/abs/2604.19846).
- **More than energy and place.** The kind of the particle, or a second event at the same time, are further parameters.
- **Speed.** The effort is in the simulation and the training. Afterwards the same posteriors can serve many analyses.
- **Events near the edge.** The first [JUNO result](https://arxiv.org/abs/2511.14593) uses events within 16.5 m of the center, away from
  the background from outside and from the complicated light near the edge. This cut keeps 80.6% of the reactor antineutrinos. With
  all of them the statistical uncertainty could fall by at most about 10%, and the background near the edge makes the gain smaller.
- **Rare signals**, where every event counts.

A better reconstruction can pay off without any network. [Super-Kamiokande](https://arxiv.org/abs/1901.03230) replaced its
reconstruction by a maximum likelihood fit that uses more of the light. The analysis could then use a volume that is 32%
larger, and the sensitivity to the order of the neutrino masses increased.

**Where to expect little.** No method can find information that the light does not carry. In the
[design of JUNO](https://arxiv.org/abs/2104.02565) the number of photons alone gives an energy resolution of 2.7% at 1 MeV, out of
3.0% in total. A network can only improve the small rest.

**The risks.** NPE believes its simulation. If the real detector is different, the posterior can be
[wrong and still look precise](https://arxiv.org/abs/2508.12939). Small errors of the network matter too. An error that is
invisible in one event adds up when an analysis combines thousands. Calibration data and checks of the coverage are therefore a
part of the method, not an extra. The second block of the project is about these checks.

## Software

- [sbi](https://github.com/sbi-dev/sbi) has NPE, NLE, NRE and checks of the results, in PyTorch.
- [BayesFlow](https://github.com/bayesflow-org/bayesflow) trains networks for posteriors, likelihoods and ratios, with PyTorch, JAX or TensorFlow.
- [Zuko](https://github.com/probabilists/zuko) has normalizing flows in PyTorch, the building blocks of NPE and NLE.

More to read: [the reading list](reading.md).
