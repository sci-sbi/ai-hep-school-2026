# Simulation-based inference

Simulation-based inference (SBI) goes from data back to parameters when you can simulate the data but cannot write down
their likelihood. Many fields use it, for very different questions. The project of this week, the reconstruction of events
in a neutrino detector, is one example of many. This page shows the idea, some of the other examples, and what you may
expect in a real experiment.

## The idea

A **simulator** is a program that takes parameters and returns data. The parameters can be the masses of two black holes or
the energy of a neutrino event. The data can be a waveform or the charges of all photomultiplier tubes (PMTs). Random
processes happen in between, and the program draws each of them. You can run it as often as you like. But to compute the
**likelihood** of one observation, you would have to integrate over all random histories that lead to it. For most
simulators nobody can do this.

SBI learns from simulated data instead. Particle physicists have [done this for
decades](https://doi.org/10.1073/pnas.1912789117) ([arXiv](https://arxiv.org/abs/1911.01429)): they fill histograms with
simulated events and read the likelihood from them. This works for one or two numbers per event. Today networks do it for
many numbers at once. You draw parameters from a **prior**, simulate data for each of them, and train a network on the
pairs. Then you give it the data of the experiment, and you get back the parameters with their uncertainty.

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
  <em>Every point is one simulated pair. NPE learns how the parameters are distributed for given data. NLE learns how the
  data are distributed for given parameters. NRE learns to tell true pairs from shuffled ones.</em>
</p>

| | the network learns | you get the posterior | handy when |
|---|---|---|---|
| **NPE**, neural posterior estimation | the posterior $p(\theta \mid x)$ | at once, for every new observation | many observations wait for an answer, or the answer must be fast |
| **NLE**, neural likelihood estimation | the likelihood $p(x \mid \theta)$ | with a fit or a sampler | many independent events share the same parameters, because their likelihoods multiply |
| **NRE**, neural ratio estimation | the ratio $p(x \mid \theta) / p(x)$ | with a fit or a sampler | a classifier is easier to train than a density, also for data with many numbers |

None of them is the best for everything. A [practical guide](https://arxiv.org/abs/2508.12939) helps with the choice.

## Examples from physics

The pictures of this section show public data and published results. The captions name the sources.

### Neutrinos in the ice

IceCube looks for the places in the sky from which neutrinos come. The simulated data are the Cherenkov light in thousands
of optical modules deep in the ice. The parameters are the two angles of the direction. In a
[recent analysis](https://arxiv.org/abs/2604.19846) NPE answers with a region on the sky of any shape. A scan of the whole
sky takes seconds instead of hours. The direction is also more precise than with the likelihood methods used before.

<p align="center">
  <img src="img/sbi/sky.png" width="760" alt="Left: a map of the sky with 25 dots, one of them in a circle. Right: the region of this neutrino, which is longer to one side">
  <br>
  <em>Left: the directions of 25 neutrino candidates for which IceCube sent an alert to other telescopes in 2026. Right: the
  <a href="https://roc-2.icecube.wisc.edu/public/alerts/">public map</a> of the one in the circle, with the regions that hold it
  with 50% and 90% probability. No single error bar describes them. NPE answers with such maps too.</em>
</p>

### Gravitational waves

Two black holes spiral into each other, and the detectors measure a short signal in noise. The parameters are the masses and
spins of the black holes, their distance, their inclination and their position in the sky. The usual samplers need hours to
months for one event. A [network trained with NPE](https://doi.org/10.1103/PhysRevLett.127.241103)
([arXiv](https://arxiv.org/abs/2106.12594)) needs about 20 seconds. For eight real events, among them the one in the
picture, it agrees closely with the standard method.

<p align="center">
  <img src="img/sbi/gravitational_wave.png" width="760" alt="Left: the measured strain, whose frequency and amplitude grow, with a smooth waveform on top. Right: a curved region in the plane of distance and inclination">
  <br>
  <em>The first gravitational wave, GW150914. Left: the <a href="https://gwosc.org/events/GW150914/">measured strain</a> in Hanford
  and the best waveform. Right: the <a href="https://dcc.ligo.org/LIGO-P1800370/public">published posterior</a> of two parameters,
  with regions of 68% and 95%. A distant source that is seen face-on looks similar to a closer one that is inclined.</em>
</p>

### Tuning a detector simulation

A simulation has parameters of its own, and calibration data have to fix them. In a study for a large liquid scintillator
detector, [two networks learned the likelihood](https://doi.org/10.1038/s42005-026-02499-6)
([arXiv](https://arxiv.org/abs/2507.23297)) of simulated calibration sources for three parameters of the energy response. A
standard sampler then gives the posterior. The full simulation of one parameter point takes hours, while the networks answer
in a fraction of a second. In tests with simulated data the bias is close to zero, and the uncertainties are limited by
statistics.

<p align="center">
  <img src="img/sbi/tuning_spectra.png" width="760" alt="Spectra of five calibration sources on a logarithmic scale, with the dashed curves of two networks on top">
  <br>
  <img src="img/sbi/tuning_posterior.png" width="760" alt="Two corner plots with the posterior of three parameters, one for each network, around the green lines of the true values">
  <br>
  <em>Two figures of <a href="https://doi.org/10.1038/s42005-026-02499-6">this paper</a>
  (<a href="https://creativecommons.org/licenses/by-nc-nd/4.0/">CC BY-NC-ND 4.0</a>). Top: the simulated spectra of five
  sources, and the densities that the networks learned (dashed). Bottom: the posterior of the three parameters for both
  networks. The green lines are the true values.</em>
</p>

### The off-shell Higgs boson

ATLAS measures the production of Higgs bosons far above their resonance mass, the **off-shell** production, in the decay to
four leptons. This signal interferes with the background, so no single observable is the best one for all signal strengths.
ATLAS trains networks for the [ratio of the densities](https://doi.org/10.1088/1361-6633/add370)
([arXiv](https://arxiv.org/abs/2412.01600)) of two hypotheses. They use many observables of every event at once, without a
histogram. With the same collision data, the [expected significance](https://doi.org/10.1088/1361-6633/adcd9a)
([arXiv](https://arxiv.org/abs/2412.01548)) in this channel grew from 0.5σ to 1.3σ.

<p align="center">
  <img src="img/sbi/higgs.png" width="760" alt="Two likelihood scans of the signal strength, expected and observed. In both panels, the curve of the density ratios is narrower than that of the histogram">
  <br>
  <em>Likelihood scan of the signal strength, based on the <a href="https://doi.org/10.17182/hepdata.156805">public tables</a> of
  ATLAS, where a narrower curve corresponds to a more precise measurement. Left: result expected in the Standard Model, i.e., for
  a dataset that is equal to its prediction. This result shows the sensitivity of the analysis. Right: result observed with the
  measured data. In both cases, the analysis with density ratios is more
  precise than the previous one with a histogram. Note that ATLAS does not derive the confidence intervals from the usual thresholds
  of these curves, but from simulated experiments (Neyman construction).</em>
</p>

### Galaxies

The positions of galaxies tell how much matter the universe has and how strongly it clusters. Analytic models work well only
on large scales. Simulations also describe the small ones. An
[analysis of about 110,000 galaxies](https://doi.org/10.1073/pnas.2218810120) ([arXiv](https://arxiv.org/abs/2211.00723))
trained NPE on 20,000 simulated galaxy samples. Its result for $\sigma_8$, the amplitude of the matter fluctuations, is 27%
more precise than that of standard analyses. A [later analysis](https://doi.org/10.1038/s41550-024-02344-2)
([arXiv](https://arxiv.org/abs/2310.15246)) also uses the bispectrum, which compares triplets of galaxies, and a network that
reads the whole field. It is more precise again.

<p align="center">
  <img src="img/sbi/galaxies.png" width="760" alt="Left: a map of galaxies with clusters, filaments and empty regions. Right: three results for the matter density and the fluctuation amplitude, the first one has the largest error bars">
  <br>
  <em>Left: 2528 galaxies of the <a href="https://data.sdss.org/sas/dr12/boss/lss/">BOSS survey</a>, in a slice of two degrees.
  Right: the results of the later analysis for three summaries of the galaxies, with 68% uncertainties.</em>
</p>

### The atmosphere of an exoplanet

The spectrum of an exoplanet carries the traces of the molecules in its atmosphere. An **atmospheric retrieval** estimates the
temperatures, the chemical composition and the clouds. In a
[test with simulated spectra](https://doi.org/10.1051/0004-6361/202245263) ([arXiv](https://arxiv.org/abs/2301.06575)) one
retrieval with nested sampling took more than a hundred hours on a computer cluster. NPE needs a few seconds, after one long
simulation and training. A [recent preprint](https://arxiv.org/abs/2611.23818) applies NPE to the observations of the planet
WASP-39 b with the James Webb Space Telescope, and its results are close to those of nested sampling.

<p align="center">
  <img src="img/sbi/exoplanet.png" width="760" alt="Left: a spectrum with broad bands of water and a strong peak of carbon dioxide at 4.3 micrometers. Right: two results for the carbon-to-oxygen ratio and the metallicity that overlap">
  <br>
  <em>Left: the <a href="https://doi.org/10.5281/zenodo.10161743">spectrum</a> of WASP-39 b
  (<a href="https://doi.org/10.1038/s41550-024-02292-x">paper</a>, <a href="https://arxiv.org/abs/2407.13893">arXiv</a>). The planet
  hides more of its star where water and carbon dioxide absorb. Right: the results of the preprint for the ratio of carbon to
  oxygen and for the metallicity, with 68% uncertainties.</em>
</p>

## Beyond physics

The same tools work wherever people have a simulator. In neuroscience, NPE finds the [parameters of models of
neurons](https://doi.org/10.7554/eLife.56261) ([bioRxiv](https://www.biorxiv.org/content/10.1101/838383)) that agree with
measured activity. In epidemiology, a network learned from simulated outbreaks and then estimated the [fraction of
undetected infections](https://doi.org/10.1371/journal.pcbi.1009472) ([arXiv](https://arxiv.org/abs/2010.00300)) in the
first months of COVID-19 in Germany. In climate science, SBI inferred how fast an [Antarctic ice
shelf](https://doi.org/10.1017/jog.2025.13) ([arXiv](https://arxiv.org/abs/2312.02997)) melts from below and how much snow
collects on it, from radar pictures of its layers.

## NPE in a real experiment

The detector of this project is a toy. A real one adds much that makes the likelihood hard to write. In a detector such as
[JUNO](https://doi.org/10.1038/s41586-026-10538-z) ([arXiv](https://arxiv.org/abs/2511.14593)) every PMT has its own
efficiency, and different types of PMTs measure the time with different precision. On average a large PMT also gives more
than 20,000 pulses per second without any light, the **dark noise**. PMTs that do not work well are excluded from the
analysis. The type of the particle changes the light as well. A classical reconstruction parameterizes the most important
of these effects and averages over the rest. NPE can take the charges and times of all PMTs and learn the rest from the
simulation.

**What one may expect.** These are expectations, not results, unless a link is given.

- **An uncertainty for every event**, with its true shape, as in [IceCube](https://arxiv.org/abs/2604.19846).
- **More than energy and vertex.** The type of the particle, or a second event at the same time (**pile-up**), are further
  parameters.
- **Speed.** The effort is in the simulation and the training. Afterwards the same posteriors can serve many analyses.
- **Events near the edge.** Analyses often use only the events in a fiducial volume, away from the external background and
  from the complicated light near the edge. In a large detector [about 80%](https://doi.org/10.1038/s41586-026-10538-z)
  ([arXiv](https://arxiv.org/abs/2511.14593)) of the reactor antineutrinos remain after such a cut. With all of them the
  statistical uncertainty could fall by at most about 10%, and the background near the edge makes the gain smaller.
- **Rare signals**, where every event counts.

A better reconstruction can pay off without any network. [Super-Kamiokande](https://doi.org/10.1093/ptep/ptz015)
([arXiv](https://arxiv.org/abs/1901.03230)) replaced its reconstruction by a maximum likelihood fit that uses more of the
light. The analysis could then use a fiducial volume that is 32% larger, and the sensitivity to the neutrino mass ordering
increased.

**Where to expect little.** No method can find information that the light does not carry. In a detector
[designed](https://doi.org/10.1016/j.ppnp.2021.103927) ([arXiv](https://arxiv.org/abs/2104.02565)) for an energy
resolution of 3.0% at 1 MeV, the statistics of the detected photons alone gives 2.7%. A network can only improve the small
rest.

**The risks.** NPE believes its simulation. If the real detector is different, the posterior can be
[wrong and still look precise](https://arxiv.org/abs/2508.12939). This is called **model misspecification**. Small errors of
the network matter too. An error that is invisible in one event adds up when an analysis combines thousands. Calibration data
and checks of the coverage are therefore a part of the method, not an extra. The second block of the project is about these
checks.

## Software

- [sbi](https://github.com/sbi-dev/sbi) has NPE, NLE, NRE and checks of the results, in PyTorch.
- [BayesFlow](https://github.com/bayesflow-org/bayesflow) trains networks for posteriors, likelihoods and ratios, with
  PyTorch, JAX or TensorFlow.
- [Zuko](https://github.com/probabilists/zuko) has normalizing flows in PyTorch, the building blocks of NPE and NLE.

More to read: [the reading list](reading.md).
