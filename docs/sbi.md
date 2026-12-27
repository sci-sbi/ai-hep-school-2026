# Simulation-based inference

Simulation-based inference (SBI) comprises statistical methods for problems in which the data can be simulated, but the
likelihood is intractable, i.e., it cannot be computed in practice. This page introduces the principle of SBI, presents examples
from several fields of physics and beyond, and discusses what can be expected from it in a real neutrino experiment. The
reconstruction of events in a neutrino detector, which is the subject of this project, is one example of many.

## Principle

A **simulator** is a program that generates data $x$ for given parameters $\theta$. For example, the parameters can be the
masses of two black holes or the energy and the vertex of a neutrino event. The corresponding data are a waveform or the charges
of all photomultiplier tubes (PMTs). In between, the simulator draws a large number of random quantities that are not observed,
the so-called **latent variables**. While the generation of data is straightforward, the **likelihood** $p(x \mid \theta)$ of an
observation is an integral over all values of the latent variables that can lead to it. For most simulators, this integral
cannot be computed.

Learning the likelihood from simulations has a [long tradition in particle physics](https://doi.org/10.1073/pnas.1912789117)
([arXiv](https://arxiv.org/abs/1911.01429)), where histograms of simulated events serve as an approximation of the likelihood.
However, this approach is limited to one or two observables per event, since the number of required simulations grows rapidly
with the number of observables. Modern SBI methods replace the histogram by a neural network and can therefore use many
observables at once. The procedure consists of three steps:

1. Parameters are drawn from a **prior**, and data are simulated for each of them.
2. A network is trained on these pairs of parameters and data.
3. The trained network is applied to the observed data and provides the parameters together with their uncertainties.

<p align="center">
  <img src="img/sbi/forward_backward.gif" width="760" alt="Animation: the simulator maps points in the plane of two parameters to noisy oscillations. The inference then maps the observed oscillation to a small region of the parameters">
  <br>
  <em>Principle of SBI. The simulator maps the parameters to the data, where the gray points are the parameters of 14 simulations. The
  inference proceeds in the opposite direction, from the observed data to the posterior of the parameters. The star marks the true values, and the contours contain 68% and 95% of
  the posterior. The noise of this example is Gaussian, and thus the posterior could also be computed directly.</em>
</p>

## Learning the posterior, the likelihood, or a ratio

The same simulated pairs can be used to train networks with three different objectives. Neural posterior estimation (NPE) learns
the distribution of the parameters for given data, while neural likelihood estimation (NLE) learns the distribution of the data
for given parameters. In neural ratio estimation (NRE), a classifier learns to distinguish the simulated pairs from pairs in
which the parameters and the data have been shuffled. Its output can be converted into a ratio of probability densities.

<p align="center">
  <img src="img/sbi/three_ways.png" width="760" alt="Three panels with simulated pairs of a parameter and data. From left to right: posterior for the observed data, likelihood for a fixed parameter, and simulated pairs together with shuffled pairs">
  <br>
  <em>Three objectives for the same simulated pairs, where each point is one pair. NPE learns the density along the horizontal line
  of the observed data, and NLE learns the density along the vertical line of a fixed parameter. NRE compares the simulated pairs
  with shuffled ones.</em>
</p>

| method | learned quantity | how the posterior is obtained | particularly suitable for |
|---|---|---|---|
| **NPE** | posterior $p(\theta \mid x)$ | directly, for every new observation | a large number of observations, fast inference, and high-dimensional data |
| **NLE** | likelihood $p(x \mid \theta)$ | with a fit or a sampler | many independent events with common parameters, if the data of each event are low-dimensional |
| **NRE** | ratio $p(x \mid \theta) / p(x)$ | with a fit or a sampler | many independent events with common parameters, and high-dimensional data |

This comparison follows a [practical guide](https://arxiv.org/abs/2508.12939) (Section 3.2 and Appendix A1), which discusses the
choice in detail. For independent events with common parameters, the likelihoods or ratios of the single events can be
multiplied, while NPE has to be trained with complete datasets. In this project, we use NPE, because the posterior is required
for each of several thousand events, and because each event is described by 128 numbers.

## Examples from physics

The figures of this section are based on public data and published results, and their sources are given in the captions.

### Neutrino directions in IceCube

The IceCube experiment searches for the sources of high-energy neutrinos from the universe. In this case, the data are the
Cherenkov light recorded by thousands of optical modules in the Antarctic ice, and the parameters are the two angles of the
neutrino direction. In a [recent analysis](https://arxiv.org/abs/2604.19846), NPE provides the posterior of the direction as a
region of arbitrary shape on the sky. With the trained network, a scan of the whole sky takes seconds instead of hours. In
addition, the direction is more precise than with the likelihood methods used before.

<p align="center">
  <img src="img/sbi/sky.png" width="760" alt="Left: map of the sky with 25 dots, one of them marked by a circle. Right: elongated probability region of this event">
  <br>
  <em>Left: directions of 25 neutrino candidates for which IceCube issued alerts to other telescopes in 2026. Right: <a
  href="https://roc-2.icecube.wisc.edu/public/alerts/">public probability map</a> of the event marked by the circle, with the
  regions that contain the direction with probabilities of 50% and 90%. These regions cannot be described by a single
  uncertainty. NPE provides maps of the same kind.</em>
</p>

### Gravitational waves

When two black holes merge, the detectors record a short signal in the presence of noise. The parameters are the masses and
spins of the black holes, the distance and inclination of the binary, and its position in the sky. With the usual samplers, the
analysis of one event takes hours to months. In contrast, a [network trained with
NPE](https://doi.org/10.1103/PhysRevLett.127.241103) ([arXiv](https://arxiv.org/abs/2106.12594)) requires about 20 seconds. For
eight observed events, including the one shown below, its results agree closely with those of the standard method.

<p align="center">
  <img src="img/sbi/gravitational_wave.png" width="760" alt="Left: measured strain with increasing frequency and amplitude, together with a smooth waveform. Right: curved region in the plane of distance and inclination">
  <br>
  <em>GW150914, the first observed gravitational wave. Left: <a href="https://gwosc.org/events/GW150914/">measured strain</a> in the
  Hanford detector and the best-fit waveform. Right: <a href="https://dcc.ligo.org/LIGO-P1800370/public">published posterior</a>
  of two parameters, with the 68% and 95% credible regions. The two parameters are correlated, since the signal of
  a distant binary that is seen face-on is similar to that of a closer one that is inclined.</em>
</p>

### Tuning of a detector simulation

The simulation of a detector has parameters of its own, which are determined with calibration data. In a study for a large
liquid scintillator detector, [two networks](https://doi.org/10.1038/s42005-026-02499-6)
([arXiv](https://arxiv.org/abs/2507.23297)) were trained to estimate the likelihood of five simulated calibration sources. This
likelihood depends on three parameters of the energy response: Birks' coefficient $k_B$, the Cherenkov light yield factor $f_C$,
and the light yield $Y$. A standard sampler then provides their posterior. While the full simulation of one set of parameters
takes hours, the networks yield the corresponding spectra in a fraction of a second. In tests with simulated data, the bias is
close to zero, and the uncertainties are limited by statistics.

<p align="center">
  <img src="img/sbi/tuning.png" width="760" alt="Left: spectrum of calibration data, which agrees with the simulation after the tuning but not before it. Right: narrow, tilted posterior region of two parameters around the true values">
  <br>
  <em>Tuning with one of the <a href="https://github.com/sci-sbi/NeuroMCT">public networks</a> of this study. Left: simulated
  calibration data of an <sup>241</sup>Am-<sup>13</sup>C neutron source, compared with the simulation before and after the tuning.
  Right: posterior of two of the three parameters, obtained from all five sources. The star marks the true values.</em>
</p>

### Off-shell production of the Higgs boson

ATLAS measures the production of Higgs bosons with a mass far above the resonance, the so-called **off-shell** production, in
the decay to four leptons. Since this signal interferes with the background, no single observable is optimal for all values of
the signal strength. Therefore, ATLAS trains networks to estimate the [ratio of the probability
densities](https://doi.org/10.1088/1361-6633/add370) ([arXiv](https://arxiv.org/abs/2412.01600)) of two hypotheses. In this way,
many observables of each event are used at once, and no histogram is needed. With the same collision data, the [expected
significance](https://doi.org/10.1088/1361-6633/adcd9a) ([arXiv](https://arxiv.org/abs/2412.01548)) in this channel increased
from 0.5σ to 1.3σ.

<p align="center">
  <img src="img/sbi/higgs.png" width="760" alt="Two likelihood scans of the signal strength, expected and observed. In both panels, the curve of the density ratios is narrower than that of the histogram">
  <br>
  <em>Likelihood scan of the signal strength, based on the <a href="https://doi.org/10.17182/hepdata.156805">public tables</a> of
  ATLAS, where a narrower curve corresponds to a more precise measurement. Left: result expected in the Standard Model, i.e., for
  a dataset that is equal to its prediction. This result shows the sensitivity of the analysis. Right: result observed with the
  measured data. It is more precise than expected, which is compatible with a statistical fluctuation (p-value of 0.11 for the
  Standard Model, i.e., 1.2σ). In both cases, the analysis with density ratios is more
  precise than the previous one with a histogram. Note that ATLAS does not derive the confidence intervals from the usual thresholds
  of these curves, but from simulated experiments (Neyman construction).</em>
</p>

### Galaxy clustering

The spatial distribution of galaxies depends on the amount of matter in the universe and on the strength of its clustering.
Analytic models describe this distribution only on large scales, while simulations are also applicable to smaller ones. An
[analysis of about 110,000 galaxies](https://doi.org/10.1073/pnas.2218810120) ([arXiv](https://arxiv.org/abs/2211.00723)) used
the power spectrum, which describes the correlation of pairs of galaxies. For this purpose, NPE was trained on 20,000 simulated
galaxy samples. The resulting constraint on $\sigma_8$, the amplitude of the matter fluctuations, is 27% more precise than that
of standard analyses. A [later analysis](https://doi.org/10.1038/s41550-024-02344-2) ([arXiv](https://arxiv.org/abs/2310.15246))
also considers the bispectrum, which describes the correlation of three galaxies, and a network that is applied to the whole
galaxy field. Both of them constrain $\sigma_8$ more precisely than the power spectrum.

<p align="center">
  <img src="img/sbi/galaxies.png" width="760" alt="Left: map of galaxies with clusters, filaments, and empty regions. Right: three measurements of the matter density and the fluctuation amplitude, where the first one has the largest uncertainties">
  <br>
  <em>Left: 2528 galaxies of the <a href="https://data.sdss.org/sas/dr12/boss/lss/">BOSS survey</a> in a slice of two degrees.
  Right: results of the later analysis for three summaries of the galaxy distribution. The error bars are 68% credible
  intervals.</em>
</p>

### Atmosphere of an exoplanet

The transmission spectrum of an exoplanet contains the signatures of the molecules in its atmosphere. An **atmospheric
retrieval** infers the temperature, the chemical composition, and the clouds from such a spectrum. In a [test with simulated
spectra](https://doi.org/10.1051/0004-6361/202245263) ([arXiv](https://arxiv.org/abs/2301.06575)), one retrieval with nested
sampling took more than a hundred hours on a computer cluster, while NPE requires a few seconds after the training. A [recent
preprint](https://arxiv.org/abs/2611.23818) applies NPE to the observations of the planet WASP-39 b with the James Webb Space
Telescope and obtains results close to those of nested sampling.

<p align="center">
  <img src="img/sbi/exoplanet.png" width="760" alt="Left: transmission spectrum with broad water bands and a pronounced carbon dioxide feature at 4.3 micrometers. Right: two compatible results for the carbon-to-oxygen ratio and the metallicity">
  <br>
  <em>Left: <a href="https://doi.org/10.5281/zenodo.10161743">spectrum</a> of WASP-39 b
  (<a href="https://doi.org/10.1038/s41550-024-02292-x">paper</a>, <a href="https://arxiv.org/abs/2407.13893">arXiv</a>). At the
  wavelengths where water and carbon dioxide absorb, the planet blocks more of the starlight. Right: results of the preprint for
  the carbon-to-oxygen ratio and the metallicity. The error bars are 68% credible intervals.</em>
</p>

## Examples beyond physics

Simulators are also widely used outside of physics. In neuroscience, NPE identifies the [parameters of neuron
models](https://doi.org/10.7554/eLife.56261) ([bioRxiv](https://www.biorxiv.org/content/10.1101/838383)) that are consistent
with the measured activity. In epidemiology, a network trained on simulated outbreaks was used to estimate the [fraction of
undetected infections](https://doi.org/10.1371/journal.pcbi.1009472) ([arXiv](https://arxiv.org/abs/2010.00300)) during the
first months of COVID-19 in Germany. In climate science, SBI was applied to radar images of the internal layers of an [Antarctic
ice shelf](https://doi.org/10.1017/jog.2025.13) ([arXiv](https://arxiv.org/abs/2312.02997)) to infer the melting at its base and
the accumulation of snow on its surface.

## NPE in a real neutrino experiment

The detector of this project is a simplified model. In a real detector, many additional effects make it difficult to formulate
the likelihood. In [JUNO](https://doi.org/10.1038/s41586-026-10538-z) ([arXiv](https://arxiv.org/abs/2511.14593)), for example,
the PMTs have individual detection efficiencies, and the time resolution depends on the PMT type. Moreover, a large PMT produces
on average more than 20,000 pulses per second in the absence of light, which is referred to as **dark noise**. In addition, PMTs
that do not work properly have to be excluded, and the dependence of the emitted light on the type of the particle has to be
included. A classical reconstruction parameterizes the most important of these effects and averages over the others. In
contrast, NPE can use the charges and times of all PMTs and learn these effects from the simulation.

### Possible benefits

Unless a reference is given, the following points are expectations and not established results.

- **Uncertainty of each event.** NPE provides the full posterior of each event, including its shape, as in
  [IceCube](https://arxiv.org/abs/2604.19846).
- **Additional parameters.** The type of the particle or the presence of a second, simultaneous event (**pile-up**) can be
  included in the inference.
- **Speed.** The computing time is spent on the simulation and the training. Afterwards, the posterior of each new event is
  obtained in a fraction of a second, and it can be used in many analyses.
- **Events near the edge.** Analyses often use only the events in a fiducial volume in order to avoid the background from
  natural radioactivity and the complicated light propagation near the edge. In a large detector, [about
  80%](https://doi.org/10.1038/s41586-026-10538-z) ([arXiv](https://arxiv.org/abs/2511.14593)) of the reactor antineutrinos
  remain after such a cut. If all of them were used, the statistical uncertainty would decrease by at most about 10%. The
  background near the edge reduces this gain.
- **Rare signals.** A more precise reconstruction is particularly valuable if only a few signal events are expected.

A better reconstruction can also be valuable without machine learning. [Super-Kamiokande](https://doi.org/10.1093/ptep/ptz015)
([arXiv](https://arxiv.org/abs/1901.03230)) replaced its reconstruction by a maximum likelihood fit that uses more of the
information in the light. As a result, the fiducial volume of the analysis could be increased by 32%, which improved the
sensitivity to the neutrino mass ordering.

### Limitations

No method can extract information that is not contained in the light. For example, a detector
[designed](https://doi.org/10.1016/j.ppnp.2021.103927) ([arXiv](https://arxiv.org/abs/2104.02565)) for an energy resolution of
3.0% at 1 MeV has a contribution of 2.7% from the statistics of the detected photons alone. Thus, a network can improve only the
small remaining part.

### Risks

NPE relies on the simulation that is used for the training. If the simulation does not describe the real detector, which is
known as **model misspecification**, the posterior can be [biased although it appears
precise](https://arxiv.org/abs/2508.12939). In addition, small inaccuracies of the network that are negligible for a single
event can accumulate in an analysis of thousands of events. Therefore, calibration data and tests of the coverage are an
essential part of the method. They are the subject of the second block of this project.

## Software

- [sbi](https://github.com/sbi-dev/sbi) provides NPE, NLE, NRE, and diagnostic tools in PyTorch.
- [BayesFlow](https://github.com/bayesflow-org/bayesflow) provides networks for posteriors, likelihoods, and ratios with
  PyTorch, JAX, or TensorFlow.
- [Zuko](https://github.com/probabilists/zuko) provides normalizing flows in PyTorch, on which NPE and NLE are often based.

Further literature is given in the [reading list](reading.md).
