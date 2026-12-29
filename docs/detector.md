# The detector and the neutrinos

In a large liquid scintillator detector, the energy of an antineutrino is converted into light. This page describes the
simplified, two-dimensional detector of this project. It explains how the light propagates to the photomultiplier tubes, why
events near the edge of the detector are difficult to reconstruct, how neutrino oscillation changes the energy spectrum, and
which backgrounds have to be considered. No previous knowledge of neutrino physics is required. The corresponding exercises are
given in the notebook [0a_detector.ipynb](../notebooks/0a_detector.ipynb).

## From an antineutrino to an event

Nuclear reactors emit electron antineutrinos. A small fraction of them interacts with the protons of the detector and produces a
positron and a neutron:

```math
\bar\nu_e + p \to e^+ + n .
```

This reaction is called **inverse beta decay (IBD)**. The positron deposits its energy in the **liquid scintillator** within a
short distance and annihilates with an electron, and the scintillator emits light. Since the region of the energy deposition is
small compared with the detector, we treat it as a point, the **vertex** $(x, y)$. In this project, an **event** is thus
characterized by its vertex and its deposited energy $E$.

The deposited energy is directly related to the energy of the antineutrino. Since the neutron receives only a small part of the
kinetic energy, $E \approx E_\nu - 0.78$ MeV. The shift is the mass difference between the neutron and the proton (1.29 MeV)
minus the electron mass (0.51 MeV). In experiments, $E$ is called the **prompt energy**, because the capture of the neutron
produces a second, delayed signal. The reaction requires an antineutrino energy of at least 1.8 MeV, and therefore the prompt
energy spectrum starts at about 1 MeV.

The light is emitted in all directions and detected by the **photomultiplier tubes (PMTs)** around the scintillator, which
convert photons into electric pulses. In this project, each PMT provides two quantities:

- the **charge**, which is given here by the number of detected photons (**photo-electrons**)
- the **first hit time**, i.e., the arrival time of the first detected photon

An event with 64 PMTs is therefore described by 128 numbers, from which we reconstruct $E$, $x$, and $y$.

<p align="center"><img src="img/detector/moving.gif" width="760" alt="Animation: the vertex of an event moves from the center to the edge of the detector. The charges of the PMTs close to it increase, and the first hit times spread between 10 and 180 ns"><br><em>Charges (left) and first hit times (right) of the PMTs for events of 4 MeV at increasing radius, from the center to the edge. The star marks the vertex. The charges are mean values and the times are medians of 200 simulated events.</em></p>

## Simplified, two-dimensional detector

[JUNO](https://arxiv.org/abs/2104.02565) is a spherical detector in China with 20,000 tons of liquid scintillator. In this
project, we use a very simplified detector, which is inspired by JUNO. It is a two-dimensional disk with the same radius, which
is surrounded by a water buffer and 64 PMTs. In two dimensions, the detector is much easier to visualize and to simulate, while
the effects at the edge remain similar. Note that it is a model for teaching and not the simulation of an experiment. In
particular, we neglect:

- the third dimension and the acrylic vessel between the scintillator and the water
- the delayed signal of the neutron, about 0.2 ms after the positron, i.e., each event consists of its prompt signal only
- the nonlinearity of the light yield and the wavelength dependence of the optical properties
- the dark noise of the PMTs

## Light propagation

<p align="center"><img src="img/detector/center_edge.gif" width="760" alt="Animation: photons spread from a vertex in the center and from a vertex near the edge. Near the edge, a part of the light is totally reflected many times and remains close to the edge"><br><em>Paths of 200 photons from a vertex in the center (left) and from a vertex at a radius of 16.8 m (right). The color of the PMTs changes from black to green with the number of detected photons.</em></p>

A photon emitted in the center needs 96 ns to reach the PMTs on a direct path. On the way, four processes can occur:

1. **Rayleigh scattering** changes the direction of the photon. Its path becomes longer, and it arrives later.
2. **Absorption** removes the photon.
3. **Refraction** changes the direction of the photon at the boundary to the water, where the speed of light is higher.
4. **Total reflection** occurs if the photon reaches the water at a grazing angle.

The direct light is totally reflected only for events near the edge. According to Snell's law, total reflection requires
$\sin\alpha \gt n_{\rm water}/n_{\rm scintillator}$, where $\alpha$ is the angle between the direction of the photon and the
normal of the boundary. For a vertex at the radius $r$ in a detector with the radius $R$, the largest possible value is
$\sin\alpha = r/R$. Thus, the direct light is totally reflected only beyond

```math
r = R \, \frac{n_{\rm water}}{n_{\rm scintillator}} = 17.7 \ {\rm m} \times \frac{1.33}{1.49} = 15.8 \ {\rm m} .
```

After a total reflection, the photon reaches the boundary again at the same angle. It is therefore **trapped** in the
scintillator until it is scattered. About one in four of these photons is absorbed before it is scattered. For events in the
center, fewer than 1% of the photons are totally reflected, and only after a scattering close to the edge.

<p align="center"><img src="img/detector/light.png" width="760" alt="Number of detected photons per MeV as a function of the radius of the vertex. The curve rises from 280 in the center to 309 at 15.5 m and decreases to 283 at the edge"><br><em>Number of detected photons per MeV as a function of the radius of the vertex. In the red region, a part of the light is totally reflected. The statistical uncertainties are smaller than the points.</em></p>

As a result, the response of the detector is not uniform, i.e., the number of detected photons for the same energy depends on
the radius. From the center to 15.5 m, it increases by 10%, since the mean path in the scintillator becomes shorter and fewer
photons are absorbed. Beyond 15.8 m, it decreases again because of the long path of the trapped photons. A similar decrease is
expected in large detectors such as JUNO ([2104.02565](https://arxiv.org/abs/2104.02565), Fig. 30).

These effects make the reconstruction near the edge difficult. Some PMTs receive no direct light at all, because the light
emitted toward them is totally reflected. In this case, the vertex lies in the **dark zone** of these PMTs. Their first hits are
late, and the charges change rapidly with the radius. While a simple analytic model does not describe this behavior accurately,
a simulation includes it. The edge is also important for the statistics of an analysis, since 20% of our detector lies beyond
15.8 m.

## Reactor antineutrinos and neutrino oscillation

The number of antineutrinos emitted by the reactors decreases with the energy, while the cross section of the inverse beta decay
increases. The product of both is a broad spectrum with a maximum at a prompt energy of 2.9 MeV.

Neutrinos can change their **flavor** during the propagation, which is known as **neutrino oscillation**. An electron
antineutrino can thus arrive as a muon or tau antineutrino, which does not produce a positron and remains undetected. At a
distance of 52.5 km, only 31% of the events are left, and this fraction depends on the energy.

<p align="center"><img src="img/detector/spectrum.png" width="760" alt="Two energy spectra: a broad distribution without oscillation, and a much lower one with a broad dip near 2.4 MeV and small, rapid oscillations"><br><em>Prompt energy spectra with and without oscillation for sin²θ₁₂ = 0.307 and Δm²₂₁ = 7.53 × 10⁻⁵ eV², without the energy resolution of the detector. Both curves are divided by the maximum of the spectrum without oscillation.</em></p>

The broad dip near 2.4 MeV is determined by two parameters. The mixing angle, which is expressed as $\sin^2\theta_{12}$,
determines its depth. The mass splitting $\Delta m^2_{21}$, i.e., the difference of two squared neutrino masses, determines its
position. These parameters are called the solar oscillation parameters, and their measurement is the final goal of this project.

<p align="center"><img src="img/detector/oscillation.gif" width="760" alt="Animation: the dip becomes deeper when sin squared theta 12 increases, and it moves to higher energies when delta m squared 21 increases"><br><em>Dependence of the spectrum on the mixing angle and on the mass splitting. The variations are much larger than the uncertainties of a recent measurement, 0.0087 and 0.12 × 10⁻⁵ eV² (<a href="https://arxiv.org/abs/2511.14593">2511.14593</a>).</em></p>

Quantitatively, oscillation is described by the **survival probability**, i.e., the probability that an electron antineutrino is
detected with its original flavor at the distance $L$, the **baseline**:

```math
P = 1 - \cos^4\theta_{13} \, \sin^2 2\theta_{12} \, \sin^2\Delta_{21} - \sin^2 2\theta_{13} \left( \cos^2\theta_{12} \, \sin^2\Delta_{31} + \sin^2\theta_{12} \, \sin^2\Delta_{32} \right) ,
```

```math
\Delta_{ij} = 1.267 \, \frac{\Delta m^2_{ij} \, [{\rm eV}^2] \; L \, [{\rm m}]}{E_\nu \, [{\rm MeV}]} .
```

- The second term describes the **slow oscillation**, which is driven by $\Delta m^2_{21}$. Its amplitude is
  $\sin^2 2\theta_{12}$, up to a factor close to one. The survival probability is lowest at $\Delta_{21} = \pi/2$, the first
  **oscillation maximum**. For a baseline of 52.5 km, it corresponds to $E = 2.4$ MeV, close to the maximum of the reactor
  spectrum.
- The third term describes the **fast oscillation**, which is driven by $\Delta m^2_{31}$. Its amplitude is small, because
  $\theta_{13}$ is small. Since $\Delta m^2_{31}$ is about 34 times larger than $\Delta m^2_{21}$, this oscillation is much
  faster. In this project, we fix $\theta_{13}$ and $\Delta m^2_{31}$.

This formula holds in vacuum. Experiments with such a baseline also include the small effect of the matter of the Earth.

## Backgrounds

In addition to the reactor antineutrinos, the data contain background events. We include the types of background that are most
relevant for this project.

### Accidental coincidences

The rock, steel, glass, and acrylic around the scintillator contain traces of **natural radioactivity**. The emitted gamma rays
enter the scintillator and deposit energy near its edge. In an experiment, a single gamma ray is rejected, since the delayed
signal of a neutron is missing. However, a second, neutron-like signal can follow by chance, and the pair is then selected as an
**accidental coincidence**. Its prompt energy is that of the gamma ray. The spectrum consists of a falling continuum and two
lines, at 1.46 MeV from potassium (⁴⁰K) and at 2.61 MeV from thallium (²⁰⁸Tl). The second line coincides with the oscillation
dip.

The number of accidental coincidences increases rapidly toward the edge. For the design of JUNO, about 70 of them per day were
expected in the whole scintillator, compared with 60 inverse beta decays ([2107.03669](https://arxiv.org/abs/2107.03669),
Section 5.3). Near the edge, their number decreases by more than a factor of two within 10 cm. In our model, the scintillator is
less pure, and neutron-like signals are therefore more frequent. We simulate three accidental coincidences per antineutrino.
Their number decreases by a factor e for every 0.3 m from the edge toward the center.

### Uniform background

Two other types of background are distributed uniformly in the scintillator. Cosmic muons produce the unstable **cosmogenic
isotopes** ⁹Li and ⁸He, whose decays can emit an electron and a neutron and thus resemble an inverse beta decay. In addition,
the decays of uranium and thorium in the Earth emit electron antineutrinos, the so-called **geoneutrinos**, with prompt energies
of up to 2.5 MeV. Neither type can be removed by a cut on the radius.

We use the rates of the first JUNO analysis, i.e., 4.3 and 1.2 events per day, compared with 33.5 reactor antineutrinos
([2511.14593](https://arxiv.org/abs/2511.14593), Table 1). Such rates are determined by independent measurements and models. For
simplicity, we assume that the expected number of these events is known exactly.

<p align="center"><img src="img/detector/background.png" width="760" alt="Left: energy spectra on a logarithmic scale. The accidental coincidences dominate below 3 MeV and have two lines, the geoneutrinos end at 2.5 MeV, and the cosmogenic isotopes have a broad spectrum. Right: number of events as a function of the radius. The accidental coincidences increase steeply beyond 16 m, and the other events increase slowly"><br><em>Expected number of events for 2,400 reactor antineutrinos as a function of the prompt energy (left) and of the radius of the vertex (right). The energy resolution of the detector is included.</em></p>

### Fiducial volume cut

Because of the accidental coincidences, analyses often exclude the edge with a **fiducial volume cut**. A JUNO-like fiducial
volume cut keeps about 80% of the reactor antineutrinos ([2511.14593](https://arxiv.org/abs/2511.14593), Table 1). In our
two-dimensional detector, this corresponds to a cut at a radius of 16 m, which keeps 82% of the antineutrinos and removes 99.7%
of the accidental coincidences. In addition, it excludes almost the complete region with total reflection. However, about one in
five antineutrinos is lost. In the third block, you investigate how much is gained if the events near the edge are included and
the vertex of each event is used in the analysis.

## Parameters of the model

| quantity | value | origin |
|---|---|---|
| radius of the scintillator | 17.7 m | JUNO-like ([2511.14593](https://arxiv.org/abs/2511.14593), [2104.02565](https://arxiv.org/abs/2104.02565)) |
| radius of the ring of PMTs | 19.4 m | our choice, which gives a water buffer of 1.7 m |
| PMTs | 64, with a photocathode coverage of 75% | our choice of the number, JUNO-like coverage ([2104.02565](https://arxiv.org/abs/2104.02565)) |
| refractive index of the scintillator | 1.49 | close to 1.498, measured at 430 nm for LAB, the main component ([1504.00987](https://arxiv.org/abs/1504.00987)) |
| refractive index of the water | 1.33 | textbook value |
| Rayleigh scattering length | 27 m | 27.0 ± 2.3 m, measured at 430 nm for LAB ([1504.00987](https://arxiv.org/abs/1504.00987)) |
| absorption length | 77 m | together with the scattering, corresponds to a JUNO-like attenuation length of 20 m ([2104.02565](https://arxiv.org/abs/2104.02565)) |
| light yield times detection efficiency of a PMT | 500 photons per MeV | our choice, which gives about 280 detected photons per MeV in the center |
| decay time of the scintillator | 5 ns | our choice |
| time resolution of a PMT (standard deviation) | 1.5 ns | our choice |
| baseline | 52.5 km | JUNO-like ([2511.14593](https://arxiv.org/abs/2511.14593)) |
| antineutrino flux of the reactors | formula with four isotopes | [0807.3203](https://arxiv.org/abs/0807.3203), Eq. 2 |
| cross section of the inverse beta decay | $\propto p_e E_e$ of the positron | [0807.3203](https://arxiv.org/abs/0807.3203), Eq. 3 |
| $\sin^2\theta_{13}$, $\Delta m^2_{31}$ | 0.022, 2.53 × 10⁻³ eV² | close to the global fit [2410.05380](https://arxiv.org/abs/2410.05380) |
| gamma lines of the accidental coincidences | 1.46 and 2.61 MeV | [2107.03669](https://arxiv.org/abs/2107.03669) |
| spectrum and number of the accidental coincidences | falling continuum and the two lines, three events per antineutrino | our choice, more than expected for JUNO |
| attenuation of the accidental coincidences | factor e within 0.3 m | our choice, weaker than expected for JUNO |
| spectrum of the cosmogenic isotopes | allowed beta spectrum with an end point of 11.2 MeV | decay of ⁹Li to the level of ⁹Be at 2.4 MeV ([ENSDF](https://www.nndc.bnl.gov/ensnds/9/Be/beta_decay.pdf)) |
| spectrum of the geoneutrinos | five beta decays in the chains of ²³⁸U and ²³²Th | [0707.3203](https://arxiv.org/abs/0707.3203), Tables III and V |
| number of cosmogenic isotopes and geoneutrinos | 0.13 and 0.04 events per antineutrino | JUNO-like ([2511.14593](https://arxiv.org/abs/2511.14593), Table 1) |

The values correspond to the defaults of `Detector` and `neutrino_sbi.neutrinos`, where they can be changed. The numbers of
events are set in the third block.

## References

| arXiv | journal | used for |
|---|---|---|
| [2511.14593](https://arxiv.org/abs/2511.14593) | [Nature 654, 343 (2026)](https://doi.org/10.1038/s41586-026-10538-z) | the dimensions of the detector, the baseline, the uniform background, and the first oscillation analysis of JUNO |
| [2104.02565](https://arxiv.org/abs/2104.02565) | [Prog. Part. Nucl. Phys. 123, 103927 (2022)](https://doi.org/10.1016/j.ppnp.2021.103927) | the design and the optical properties of the detector |
| [1504.00987](https://arxiv.org/abs/1504.00987) | [Rev. Sci. Instrum. 86, 073310 (2015)](https://doi.org/10.1063/1.4927458) | the refractive index and the scattering length of the scintillator |
| [0807.3203](https://arxiv.org/abs/0807.3203) | [Phys. Rev. D 78, 111103 (2008)](https://doi.org/10.1103/PhysRevD.78.111103) | the antineutrino flux of the reactors and the cross section |
| [2410.05380](https://arxiv.org/abs/2410.05380) | [JHEP 12 (2024) 216](https://doi.org/10.1007/JHEP12(2024)216) | the oscillation parameters |
| [2107.03669](https://arxiv.org/abs/2107.03669) | [JHEP 11 (2021) 102](https://doi.org/10.1007/JHEP11(2021)102) | the natural radioactivity and the accidental coincidences |
| [0707.3203](https://arxiv.org/abs/0707.3203) | [Phys. Rept. 453, 117 (2007)](https://doi.org/10.1016/j.physrep.2007.09.001) | the geoneutrinos |
