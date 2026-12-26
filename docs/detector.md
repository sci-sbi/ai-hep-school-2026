# The detector and the neutrinos

A large tank of scintillator sees an antineutrino as a flash of light. This page explains how the light reaches the sensors,
why the edge of the detector is difficult, and what the energies of the flashes tell about neutrino oscillation. You do not
need to know neutrino physics. The notebook
[0a_detector.ipynb](../notebooks/0a_detector.ipynb) lets you try everything yourself.

## From an antineutrino to a flash

A nuclear reactor sends out electron antineutrinos. Very rarely, one of them meets a proton in the detector and makes a
positron and a neutron:

```math
\bar\nu_e + p \to e^+ + n .
```

This reaction is the **inverse beta decay**. The positron stops at once and annihilates with an electron. All its energy
goes into the **scintillator**, a liquid that turns energy into light. The place where this happens is so small compared
with the detector that we treat it as a point. This is a **flash**, with an energy $E$ and a place $(x, y)$.

The flash knows the energy of the antineutrino. The neutron takes away almost no energy, so $E \approx E_\nu - 0.78$ MeV. The
reaction needs an antineutrino with at least 1.8 MeV, so the flashes start at about 1 MeV.

The light flies in all directions to the **sensors** on the wall. Every sensor records two numbers:

- the **charge**, which is the number of photons that it has seen
- the time of the **first photon**

These 128 numbers are all you get from one event. From them you reconstruct $E$, $x$ and $y$.

<p align="center"><img src="img/detector/moving.gif" width="760" alt="Animation: a flash moves from the center to the edge of the detector. The sensors close to it get more and more light, and the times of the first photons spread between 10 and 180 ns"><br><em>A flash of 4 MeV moves from the center to the edge. Left: the light in the sensors. Right: the time of the first photon in every sensor. Every point is the typical value of 200 flashes.</em></p>

**Our detector is a flat JUNO.** JUNO is a sphere with 20 000 tons of scintillator in China. We take a disc with nearly the
same radius, a ring of water around it, and 64 sensors. The disc is much easier to draw and to simulate, and it
shows the same effects at the edge. We leave out:

- the third dimension and the acrylic wall between scintillator and water
- the second flash of the neutron, which comes about 0.2 ms later and helps real experiments to reject background
- the light that is not proportional to the energy, and the color of the light
- noise in the sensors

## The light on its way

<p align="center"><img src="img/flash.gif" width="760" alt="Animation: photons fly out from a flash in the center and from a flash near the edge. Near the edge a part of the light is totally reflected and goes around along the edge"><br><em>The same flash in the center (left) and at a radius of 16.8 m (right). Each dot is one photon. The sensors turn from black to green when they see light.</em></p>

From the center the light needs 96 ns to the sensors. Four things can happen to a photon on its way:

1. **Scattering.** The photon changes its direction. It takes a detour and comes late.
2. **Absorption.** The photon is lost.
3. **Refraction.** The photon enters the water and changes its direction there, because light is faster in water.
4. **Total reflection.** The photon meets the water at a flat angle and is sent back completely.

**Total reflection happens only near the edge.** Snell's law gives total reflection for
$\sin\alpha \gt n_{\rm water}/n_{\rm scintillator}$, where $\alpha$ is the angle between the photon and the normal of the edge.
For a flash at the radius $r$ the largest possible value is $\sin\alpha = r/R$. So total reflection starts at

```math
r = R \, \frac{n_{\rm water}}{n_{\rm scintillator}} = 17.7 \ {\rm m} \times \frac{1.33}{1.49} = 15.8 \ {\rm m} .
```

A photon that is totally reflected once meets the edge again at the same angle. It goes around and around. Only a scattering
can set it free, and often it is absorbed before.

<p align="center"><img src="img/detector/light.png" width="760" alt="Detected photons per MeV against the radius of the flash. The curve rises from 280 in the center to 309 at 15.5 m and falls to 283 at the edge"><br><em>How much light the sensors see for each MeV. In the red region a part of the light is totally reflected. The statistical errors are smaller than the points.</em></p>

**The same energy gives a different amount of light at every place.** From the center to 15.5 m the light grows by 10%, because
the mean way through the scintillator becomes shorter and fewer photons are absorbed. Beyond 15.8 m the light drops again,
because the trapped photons fly a long way. JUNO expects the same drop close to 15.5 m
([2104.02565](https://arxiv.org/abs/2104.02565), Fig. 30).

The edge is therefore hard for a reconstruction. Some sensors get no straight light at all, their first photon comes late,
and the light changes quickly with the radius. A simple formula for the light does not describe this well. A simulation does.
The edge also matters: 20% of our detector lies beyond 15.8 m.

## Reactor antineutrinos and their oscillation

The reactors send out fewer antineutrinos at higher energies, but the reaction in the detector becomes more likely. The
product of both is a broad spectrum with its maximum at 2.9 MeV.

A neutrino can change its kind while it flies. This is **oscillation**. An electron antineutrino may arrive as a
muon or tau antineutrino, which cannot make a positron, and our detector does not see it. After 52.5 km only 31% of the
flashes are left, and how many are left depends on the energy.

<p align="center"><img src="img/detector/spectrum.png" width="760" alt="Energy spectrum of the flashes without oscillation, a broad peak, and with oscillation, much lower and with a broad dip near 2.4 MeV and small fast waves"><br><em>True energies of the flashes with sin²θ₁₂ = 0.307 and Δm²₂₁ = 7.53 × 10⁻⁵ eV². Both curves are divided by the maximum of the gray one.</em></p>

**Two parameters shape the broad dip near 2.4 MeV.** The mixing parameter $\sin^2\theta_{12}$ sets how deep it is. The
difference of two squared masses, $\Delta m^2_{21}$, sets at which energy it is. These are the two parameters that you
measure in this project.

<p align="center"><img src="img/detector/oscillation.gif" width="760" alt="Animation: when sin squared theta 12 grows the dip becomes deeper, and when delta m squared 21 grows the dip moves to higher energies"><br><em>First the mixing changes, and then the mass difference. The changes are much larger than the errors of the first JUNO result, 0.0087 and 0.12 × 10⁻⁵ eV².</em></p>

The probability that an electron antineutrino is still one after the distance $L$ is

```math
P = 1 - \cos^4\theta_{13} \, \sin^2 2\theta_{12} \, \sin^2\Delta_{21} - \sin^2 2\theta_{13} \left( \cos^2\theta_{12} \, \sin^2\Delta_{31} + \sin^2\theta_{12} \, \sin^2\Delta_{32} \right) ,
```

```math
\Delta_{ij} = 1.267 \, \frac{\Delta m^2_{ij} \, [{\rm eV}^2] \; L \, [{\rm m}]}{E_\nu \, [{\rm MeV}]} .
```

- The first term after the 1 is the broad dip. Its depth is $\sin^2 2\theta_{12}$, up to a factor close to one. The dip is deepest
  where $\Delta_{21} = \pi/2$. With 52.5 km this happens at $E = 2.4$ MeV, where the reactors give many events.
- The second term makes the small fast waves. The parameter $\theta_{13}$ is small, so the waves are small. The mass
  difference $\Delta m^2_{31}$ is about 34 times larger than $\Delta m^2_{21}$, so they are fast. We keep $\theta_{13}$ and
  $\Delta m^2_{31}$ fixed.

The formula holds in vacuum. The analysis of JUNO also includes the effect of the matter of the Earth.

## Background from the outside

Rock, steel, glass and the wall of the vessel contain small amounts of radioactive elements. Their gamma rays fly into the
scintillator and make flashes too. Most of them stop soon, so **the background grows toward the edge**. The gamma rays have
fixed energies. Our background has two strong lines, at 1.46 MeV from potassium (⁴⁰K) and at 2.61 MeV from thallium (²⁰⁸Tl).
Both lie below 3 MeV, where the dip is.

<p align="center"><img src="img/detector/background.png" width="760" alt="Left: energies of the background with two lines, and of the antineutrinos. Right: radii of the background, which is concentrated at the edge, and of the antineutrinos"><br><em>Background and antineutrinos in our project. Left: true energies. Right: radii. Each curve has the area 1.</em></p>

**Experiments therefore cut the edge away.** This is the **fiducial cut**. The first oscillation result of JUNO uses flashes
within 16.5 m of the center, out of 17.7 m. One reason is the background from the outside. The other one is the difficult light near
the edge. The cut keeps 80.6% of the reactor antineutrinos ([JUNO 2025](https://arxiv.org/abs/2511.14593), Table 1). Almost
one in five is lost.

In our detector 87% of the background lies beyond 16.5 m, and 13% of the antineutrinos. In block 3 you find out what you gain
when you keep the edge and use the place of every flash.

## All numbers of our detector

| quantity | value | origin |
|---|---|---|
| radius of the scintillator | 17.7 m | JUNO: [2511.14593](https://arxiv.org/abs/2511.14593), [2104.02565](https://arxiv.org/abs/2104.02565) |
| radius of the ring of sensors | 19.4 m | our choice, water of 1.7 m. JUNO has at least 1.5 m ([2511.14593](https://arxiv.org/abs/2511.14593)) |
| sensors | 64, covering 75% of the ring | the number is our choice. The large sensors of JUNO cover 75.2% ([2104.02565](https://arxiv.org/abs/2104.02565)) |
| refractive index, scintillator | 1.49 | close to 1.498, measured for its main liquid LAB at 430 nm ([1504.00987](https://arxiv.org/abs/1504.00987)) |
| refractive index, water | 1.33 | textbook value |
| scattering length | 27 m | LAB at 430 nm, 27.0 ± 2.3 m ([1504.00987](https://arxiv.org/abs/1504.00987)) |
| absorption length | 77 m | gives with the scattering an attenuation length of 20 m, as in JUNO (more than 20 m, [2104.02565](https://arxiv.org/abs/2104.02565)) |
| light yield | 500 photons per MeV | our choice. The sensors see about 280 of them |
| decay time of the light | 5 ns | our choice |
| time resolution of a sensor | 1.5 ns | our choice |
| distance to the reactors | 52.5 km | JUNO ([2511.14593](https://arxiv.org/abs/2511.14593)) |
| flux of the reactors | formula with four isotopes | [0807.3203](https://arxiv.org/abs/0807.3203), Eq. 2 |
| probability of the reaction | $\propto p_e E_e$ of the positron | [0807.3203](https://arxiv.org/abs/0807.3203), Eq. 3 |
| $\sin^2\theta_{13}$, $\Delta m^2_{31}$ | 0.022, 2.53 × 10⁻³ eV² | close to the global fit [2410.05380](https://arxiv.org/abs/2410.05380) |
| energies of the two lines | 1.46 and 2.61 MeV | [2107.03669](https://arxiv.org/abs/2107.03669) |
| depth of the background | falls by a factor e in 0.6 m | our choice, deeper than in JUNO |
| energies and amount of the background | falling spectrum and the two lines | our choice |

The numbers are the defaults of `Detector` and of `prob_reco_school.neutrinos`. Change them and see what happens.
