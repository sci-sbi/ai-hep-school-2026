# The detector and the neutrinos

A large liquid scintillator detector turns the energy of an antineutrino into light. This page explains how the light
reaches the photomultiplier tubes, why the edge of the detector is difficult, and what the energy spectrum tells about
neutrino oscillation. You do not need to know neutrino physics. The notebook
[0a_detector.ipynb](../notebooks/0a_detector.ipynb) lets you try everything yourself.

## From an antineutrino to an event

A nuclear reactor emits electron antineutrinos. Very rarely, one of them interacts with a proton in the detector and makes a
positron and a neutron:

```math
\bar\nu_e + p \to e^+ + n .
```

This reaction is the **inverse beta decay (IBD)**. The positron stops at once and annihilates with an electron. All its
energy is deposited in the **liquid scintillator**, which emits light. The region where this happens is so small compared
with the detector that we treat it as a point, the **vertex** $(x, y)$. An **event** of this project has a vertex and a
deposited energy $E$.

The deposited energy tells the energy of the antineutrino. The neutron takes away almost no energy, so
$E \approx E_\nu - 0.78$ MeV. Experiments call $E$ the **prompt energy**, because the neutron gives a second signal later. The
reaction needs an antineutrino with at least 1.8 MeV, so the prompt energies start at about 1 MeV.

The light flies in all directions to the **photomultiplier tubes (PMTs)** around the detector. A PMT turns a photon into an
electric pulse. Every PMT gives two numbers:

- the **charge**, which is here simply the number of detected photons (**photoelectrons**)
- the **first hit time**, which is the time of the first detected photon

These 128 numbers are all you get from one event. From them you reconstruct $E$, $x$ and $y$.

<p align="center"><img src="img/detector/moving.gif" width="760" alt="Animation: the vertex of an event moves from the center to the edge of the detector. The charges of the PMTs close to it grow, and the first hit times spread between 10 and 180 ns"><br><em>The vertex of a 4 MeV event moves from the center to the edge. Left: the charges of the PMTs. Right: their first hit times. Every point is the typical value of 200 events.</em></p>

**Our detector is a two-dimensional, JUNO-like detector.** [JUNO](https://arxiv.org/abs/2104.02565) is a sphere with
20 000 tons of liquid scintillator in China. We take a disc with nearly the same radius, a water buffer around it, and 64
PMTs. The disc is much easier to draw and to simulate, and it shows the same effects at the edge. It is a model for
teaching, not the simulation of an experiment. We leave out:

- the third dimension and the acrylic vessel between the scintillator and the water
- the delayed signal of the neutron, about 0.2 ms after the positron, which helps experiments to reject background
- the nonlinearity of the light yield and the wavelength of the light
- the dark noise of the PMTs

## How the light propagates

<p align="center"><img src="img/detector/center_edge.gif" width="760" alt="Animation: photons fly out from a vertex in the center and from a vertex near the edge. Near the edge a part of the light is totally reflected again and again and stays close to the edge"><br><em>200 photons from a vertex in the center (left) and from one at a radius of 16.8 m (right). Every line is the path of one photon. The PMTs turn from black to green with the number of detected photons.</em></p>

From the center the light needs 96 ns to the PMTs. Four things can happen to a photon on its path:

1. **Rayleigh scattering.** The photon changes its direction. Its path becomes longer, and it arrives late.
2. **Absorption.** The photon is lost.
3. **Refraction.** The photon enters the water and changes its direction there, because light is faster in water.
4. **Total reflection.** The photon meets the water at a grazing angle and is reflected completely.

**Total reflection happens only near the edge.** Snell's law gives total reflection for
$\sin\alpha \gt n_{\rm water}/n_{\rm scintillator}$, where $\alpha$ is the angle between the photon and the normal of the edge.
For a vertex at the radius $r$ the largest possible value is $\sin\alpha = r/R$. So total reflection starts at

```math
r = R \, \frac{n_{\rm water}}{n_{\rm scintillator}} = 17.7 \ {\rm m} \times \frac{1.33}{1.49} = 15.8 \ {\rm m} .
```

A photon that is totally reflected once meets the edge again at the same angle. It is **trapped** in the scintillator. Only a
scattering can set it free, and about one in four is absorbed before.

<p align="center"><img src="img/detector/light.png" width="760" alt="Detected photons per MeV against the radius of the vertex. The curve rises from 280 in the center to 309 at 15.5 m and falls to 283 at the edge"><br><em>The number of detected photons for each MeV. In the red region a part of the light is totally reflected. The statistical errors are smaller than the points.</em></p>

**The response of the detector is not uniform.** The same energy gives a different number of detected photons at every
radius. From the center to 15.5 m it grows by 10%, because the mean path through the scintillator becomes shorter and fewer
photons are absorbed. Beyond 15.8 m it drops again, because the path of the trapped photons is long. A similar drop is
expected in large detectors such as JUNO ([2104.02565](https://arxiv.org/abs/2104.02565), Fig. 30).

The edge is therefore hard for a reconstruction. Some PMTs get no direct light at all, because the vertex lies in their
**dark zone**. Their first hit comes late, and the charges change quickly with the radius. A simple formula for the light
does not describe this well. A simulation does. The edge also matters: 20% of our detector lies beyond 15.8 m.

## Reactor antineutrinos and their oscillation

The reactors emit fewer antineutrinos at higher energies, but the cross section of the inverse beta decay grows with the
energy. The product of both is a broad spectrum. Its maximum is at a prompt energy of 2.9 MeV.

A neutrino can change its **flavor** while it propagates. This is **neutrino oscillation**. An electron antineutrino may
arrive as a muon or tau antineutrino, which cannot make a positron, and our detector does not see it. After 52.5 km only 31%
of the events are left, and how many are left depends on the energy.

<p align="center"><img src="img/detector/spectrum.png" width="760" alt="Two energy spectra: a broad peak without oscillation, and a much lower one with a broad dip near 2.4 MeV and small fast oscillations"><br><em>Spectra of the prompt energy with sin²θ₁₂ = 0.307 and Δm²₂₁ = 7.53 × 10⁻⁵ eV², before the energy resolution. Both curves are divided by the maximum of the gray one.</em></p>

**Two parameters shape the broad dip near 2.4 MeV.** The mixing angle, written as $\sin^2\theta_{12}$, sets how deep it
is. The mass splitting $\Delta m^2_{21}$, which is the difference of two squared masses, sets at which energy it is. These are
the solar oscillation parameters, and you measure them in this project.

<p align="center"><img src="img/detector/oscillation.gif" width="760" alt="Animation: when sin squared theta 12 grows the dip becomes deeper, and when delta m squared 21 grows the dip moves to higher energies"><br><em>First the mixing changes, and then the mass splitting. The changes are much larger than the uncertainties of a recent measurement, 0.0087 and 0.12 × 10⁻⁵ eV² (<a href="https://arxiv.org/abs/2511.14593">2511.14593</a>).</em></p>

The **survival probability** is the probability that an electron antineutrino still has its flavor after the distance $L$,
the **baseline**:

```math
P = 1 - \cos^4\theta_{13} \, \sin^2 2\theta_{12} \, \sin^2\Delta_{21} - \sin^2 2\theta_{13} \left( \cos^2\theta_{12} \, \sin^2\Delta_{31} + \sin^2\theta_{12} \, \sin^2\Delta_{32} \right) ,
```

```math
\Delta_{ij} = 1.267 \, \frac{\Delta m^2_{ij} \, [{\rm eV}^2] \; L \, [{\rm m}]}{E_\nu \, [{\rm MeV}]} .
```

- The first term after the 1 is the **slow oscillation**, driven by $\Delta m^2_{21}$. Its amplitude is $\sin^2 2\theta_{12}$, up
  to a factor close to one. The survival probability is lowest where $\Delta_{21} = \pi/2$, which is the first **oscillation
  maximum**. With 52.5 km this happens at $E = 2.4$ MeV, where the reactors give many events.
- The second term is the **fast oscillation**, driven by $\Delta m^2_{31}$. Its amplitude is small because $\theta_{13}$ is small.
  The mass splitting $\Delta m^2_{31}$ is about 34 times larger than $\Delta m^2_{21}$, so this oscillation is much faster. We
  keep $\theta_{13}$ and $\Delta m^2_{31}$ fixed.

The formula holds in vacuum. Experiments with such a baseline also include the small effect of the matter of the Earth.

## External background

Rock, steel, glass and the vessel contain small amounts of **natural radioactivity**. The gamma rays enter the scintillator
and deposit energy too. Most of them stop soon, so **the external background grows toward the edge**. The gamma rays have
fixed energies. Our background has two strong lines, at 1.46 MeV from potassium (⁴⁰K) and at 2.61 MeV from thallium (²⁰⁸Tl).
Both lie below 3 MeV, where the dip is.

<p align="center"><img src="img/detector/background.png" width="760" alt="Left: energies of the background with two lines, and of the antineutrinos. Right: radii of the background, which is concentrated at the edge, and of the antineutrinos, with a line at 16.5 m"><br><em>Background and antineutrinos in our project. Left: deposited energies. Right: radii of the vertices. Each curve has the area 1.</em></p>

**Analyses often remove the edge with a fiducial volume cut.** A JUNO-like fiducial volume cut keeps the events within 16.5 m
of the center, out of 17.7 m. One reason is the external background. The other one is the complicated light near the edge.
In a sphere of this size about 80% of the reactor antineutrinos pass such a cut
([2511.14593](https://arxiv.org/abs/2511.14593), Table 1). One in five is lost.

In our detector 87% of the background lies beyond 16.5 m, and 13% of the antineutrinos. In block 3 you find out what you gain
when you keep the edge and use the vertex of every event.

## All numbers of our detector

| quantity | value | origin |
|---|---|---|
| radius of the scintillator | 17.7 m | JUNO-like ([2511.14593](https://arxiv.org/abs/2511.14593), [2104.02565](https://arxiv.org/abs/2104.02565)) |
| radius of the ring of PMTs | 19.4 m | our choice, a water buffer of 1.7 m |
| PMTs | 64, with a photocathode coverage of 75% | the number is our choice, the coverage is JUNO-like ([2104.02565](https://arxiv.org/abs/2104.02565)) |
| refractive index of the scintillator | 1.49 | close to 1.498, measured for its main component LAB at 430 nm ([1504.00987](https://arxiv.org/abs/1504.00987)) |
| refractive index of the water | 1.33 | textbook value |
| Rayleigh scattering length | 27 m | LAB at 430 nm, 27.0 ± 2.3 m ([1504.00987](https://arxiv.org/abs/1504.00987)) |
| absorption length | 77 m | gives with the scattering a JUNO-like attenuation length of 20 m ([2104.02565](https://arxiv.org/abs/2104.02565)) |
| light yield times detection efficiency of a PMT | 500 photons per MeV | our choice. About 280 of them reach a PMT and are detected |
| decay time of the scintillator | 5 ns | our choice |
| time resolution of a PMT (standard deviation) | 1.5 ns | our choice |
| baseline | 52.5 km | JUNO-like ([2511.14593](https://arxiv.org/abs/2511.14593)) |
| antineutrino flux of the reactors | formula with four isotopes | [0807.3203](https://arxiv.org/abs/0807.3203), Eq. 2 |
| cross section of the inverse beta decay | $\propto p_e E_e$ of the positron | [0807.3203](https://arxiv.org/abs/0807.3203), Eq. 3 |
| $\sin^2\theta_{13}$, $\Delta m^2_{31}$ | 0.022, 2.53 × 10⁻³ eV² | close to the global fit [2410.05380](https://arxiv.org/abs/2410.05380) |
| gamma lines of the background | 1.46 and 2.61 MeV | [2107.03669](https://arxiv.org/abs/2107.03669) |
| depth of the background | falls by a factor e in 0.6 m | our choice. In a real detector it falls faster ([2107.03669](https://arxiv.org/abs/2107.03669), Sec. 4) |
| spectrum and amount of the background | falling continuum and the two lines | our choice |

The numbers are the defaults of `Detector` and of `neutrino_sbi.neutrinos`. Change them and see what happens.

## The papers of this page

| arXiv | journal | what we took from it |
|---|---|---|
| [2511.14593](https://arxiv.org/abs/2511.14593) | [Nature 654, 343 (2026)](https://doi.org/10.1038/s41586-026-10538-z) | a large detector and its first oscillation analysis |
| [2104.02565](https://arxiv.org/abs/2104.02565) | [Prog. Part. Nucl. Phys. 123, 103927 (2022)](https://doi.org/10.1016/j.ppnp.2021.103927) | the design of this detector |
| [1504.00987](https://arxiv.org/abs/1504.00987) | [Rev. Sci. Instrum. 86, 073310 (2015)](https://doi.org/10.1063/1.4927458) | refraction and scattering in the scintillator |
| [0807.3203](https://arxiv.org/abs/0807.3203) | [Phys. Rev. D 78, 111103 (2008)](https://doi.org/10.1103/PhysRevD.78.111103) | flux of the reactors and cross section |
| [2410.05380](https://arxiv.org/abs/2410.05380) | [JHEP 12 (2024) 216](https://doi.org/10.1007/JHEP12(2024)216) | oscillation parameters |
| [2107.03669](https://arxiv.org/abs/2107.03669) | [JHEP 11 (2021) 102](https://doi.org/10.1007/JHEP11(2021)102) | natural radioactivity |
