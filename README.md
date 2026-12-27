# neutrino-sbi-project

[![Python 3.10 to 3.14](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**From the light of a single event to neutrino oscillation**, with simulation-based inference. This is a project for a
team at the [AI@HEP winter school 2026](https://indico.ihep.ac.cn/event/31088/), for one week with about two hours a day.
You reconstruct events in a neutrino detector with neural posterior estimation (NPE), you find out whether its posteriors
can be trusted, and you use them to measure the oscillation of reactor antineutrinos.

<p align="center">
  <img src="docs/img/photons.gif" width="660" alt="Animation: 300 photons fly out from a vertex near the edge of a round detector. Some are scattered, some are absorbed, and some are reflected again and again along the edge. The photomultiplier tubes that detect photons turn from black to green">
  <br>
  <em>An event near the edge of the detector. Every line is the path of one photon. A part of the light is trapped by total
  reflection at the water (green squares) and arrives late. From the charges and the first hit times of the photomultiplier
  tubes (PMTs) you reconstruct the vertex and the energy of the event.</em>
</p>

**Simulation-based inference (SBI)** answers a question that every field of physics knows. You can simulate what your
instrument measures, but you cannot write down the likelihood. How do you get from the data back to the parameters? Today
SBI trains networks on simulated data. The same idea works for neutrinos, black holes, the Higgs boson, galaxies and
planets, and outside of physics for neurons, epidemics and ice shelves. This project is one example of many.
[What SBI is and where it is used](docs/sbi.md).

**Seven questions for SBI.** Click on a question to see the data and the answer. The first six pictures show public data and
published results.

<details name="sbi" open>
<summary><b>Where does this neutrino come from?</b></summary>
<p align="center">
  <img src="docs/img/sbi/sky.png" width="760" alt="Left: a map of the sky with 25 dots, one of them in a circle. Right: the region of this neutrino, which is longer to one side">
  <br>
  <em>Left: 25 neutrino candidates that IceCube reported to other telescopes in 2026. Right: the
  <a href="https://roc-2.icecube.wisc.edu/public/alerts/">public map</a> of the one in the circle. NPE makes such maps
  in seconds instead of hours.</em>
</p>
</details>
<details name="sbi">
<summary><b>How far away are these two black holes?</b></summary>
<p align="center">
  <img src="docs/img/sbi/gravitational_wave.png" width="760" alt="Left: the measured strain, whose frequency and amplitude grow, with a smooth waveform on top. Right: a curved region in the plane of distance and inclination">
  <br>
  <em>The first gravitational wave, GW150914. Left: the <a href="https://gwosc.org/events/GW150914/">measured strain</a>. Right: the
  <a href="https://dcc.ligo.org/LIGO-P1800370/public">published posterior</a> of the distance and the inclination. NPE
  gives nearly the same one in 20 seconds.</em>
</p>
</details>
<details name="sbi">
<summary><b>How strong is the off-shell Higgs boson signal?</b></summary>
<p align="center">
  <img src="docs/img/sbi/higgs.png" width="760" alt="Two likelihood scans of the signal strength, expected and observed. In both panels, the curve of the density ratios is narrower than that of the histogram">
  <br>
  <em>Likelihood scan of the off-shell signal strength, based on the
  <a href="https://doi.org/10.17182/hepdata.156805">public tables</a> of ATLAS. Left: result expected in the Standard Model, i.e.,
  for a dataset that is equal to its prediction. Right: result observed with the measured data. In both cases, SBI constrains the
  signal strength more precisely than the previous analysis with a histogram.</em>
</p>
</details>
<details name="sbi">
<summary><b>How strongly does matter cluster in the universe?</b></summary>
<p align="center">
  <img src="docs/img/sbi/galaxies.png" width="760" alt="Left: a map of galaxies with clusters, filaments and empty regions. Right: three results for the matter density and the fluctuation amplitude, the first one has the largest error bars">
  <br>
  <em>Left: galaxies of the <a href="https://data.sdss.org/sas/dr12/boss/lss/">BOSS survey</a>. Right:
  <a href="https://doi.org/10.1038/s41550-024-02344-2">published results</a> (<a href="https://arxiv.org/abs/2310.15246">arXiv</a>) for three
  summaries of them.</em>
</p>
</details>
<details name="sbi">
<summary><b>What is the atmosphere of this exoplanet made of?</b></summary>
<p align="center">
  <img src="docs/img/sbi/exoplanet.png" width="760" alt="Left: a spectrum with broad bands of water and a strong peak of carbon dioxide at 4.3 micrometers. Right: two results for the carbon-to-oxygen ratio and the metallicity that overlap">
  <br>
  <em>Left: the <a href="https://doi.org/10.5281/zenodo.10161743">spectrum</a> of WASP-39 b from the James Webb Space Telescope. Right:
  <a href="https://arxiv.org/abs/2611.23818">results of a preprint</a> for its composition.</em>
</p>
</details>
<details name="sbi">
<summary><b>Which parameters tune this simulation to data?</b></summary>
<p align="center">
  <img src="docs/img/sbi/tuning.png" width="760" alt="Left: spectrum of calibration data, which agrees with the simulation after the tuning but not before it. Right: narrow, tilted posterior region of two parameters around the true values">
  <br>
  <em>Tuning of a detector simulation with the public network of <a href="https://doi.org/10.1038/s42005-026-02499-6">this
  publication</a> (<a href="https://arxiv.org/abs/2507.23297">arXiv</a>). Left: simulated calibration data of a neutron source,
  compared with the simulation before and after the tuning. Right: posterior of Birks' coefficient and the light yield.</em>
</p>
</details>
<details name="sbi">
<summary><b>Where in the detector did this event happen?</b></summary>
<p align="center">
  <img src="docs/img/sbi/event.gif" width="760" alt="Animation: photons spread from a vertex near the edge of the detector and are detected by the PMTs. Then samples of the posterior accumulate in an enlarged square around the vertex">
  <br>
  <em>Subject of this project. Left: photons of a simulated event and the charges measured by the PMTs. Right: posterior of the
  vertex, which NPE infers from the charges and the first hit times.</em>
</p>
</details>

## The project

| part | question | what you have at the end |
|---|---|---|
| Introduction | What does the detector measure, and how does a network learn? | a feeling for the light and for NPE, with three small simulators from different fields of physics |
| 1. Reconstruction | Where was the event, and what was its energy? | the vertex error of a classical fit and of NPE from the center to the edge |
| 2. Trust | Can you believe the posteriors? | the coverage, and a network that is trained for the real detector |
| 3. Physics | What do the neutrinos say? | $\sin^2 \theta_{12}$ and $\Delta m^2_{21}$ in three ways, and an answer to the question what NPE is good for |

<p align="center">
  <img src="docs/img/contour.gif" width="794" alt="Animation: the number of events increases. The energy spectrum approaches the best-fit curve, which is far below the expectation without oscillation, and the contour of the two oscillation parameters shrinks around the true values">
  <br>
  <em>Result of the third block. Top left: energy spectrum of the events within 16 m of the center, compared with the best fit and
  with the expectation without oscillation. About one sixth of these events are background. Bottom left: energy and radius of all
  events, where the background is concentrated close to the edge. Right: constraints on the oscillation parameters from the
  posteriors of all events. The star marks the true values of this simulated dataset.</em>
</p>

**The data of the experiment are simulated too.** They come from a detector that differs a little from its design, which the
notebooks call the real detector, and from oscillation parameters that nobody tells you. You find out both during the week.

**How to work.** The project is not a list of tasks for every day. The team decides who does what and when. Many steps can
run in parallel. In the introduction one half of the team can study the detector while the other half learns about NPE, and
then you tell each other. In the first block everybody trains with a different number of events. In the notebooks the tools
and the pictures are given, and you write the physics, a few lines at a time.

**The talk.** On the eighth day every team tells its story in 15 minutes: one event, its posterior, why you believe it, and
what the neutrinos say. The last slide belongs to you: where would SBI help in your own work? What is simulated, which
parameters do you look for, and what are the data?

## Start

Python 3.10 or newer and a laptop are enough. For Windows and for common problems see [docs/install.md](docs/install.md).

```bash
git clone https://github.com/sci-sbi/neutrino-sbi-project.git
cd neutrino-sbi-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
python examples/make_data.py          # simulates the events, about three minutes on eight cores
python -m jupyter lab                 # opens the notebooks
```

Then go through the notebooks in this order. Work on copies (`my_1_reconstruction.ipynb`).

| notebook | read before |
|---|---|
| [0a_detector.ipynb](notebooks/0a_detector.ipynb): look at events | [The detector and the neutrinos](docs/detector.md) |
| [0b_npe.ipynb](notebooks/0b_npe.ipynb): NPE for an event, a gravitational wave and a magnet | [Simulation-based inference](docs/sbi.md) (the idea and two examples that you like), [Machine learning for this week](docs/machine_learning.md) |
| [1_reconstruction.ipynb](notebooks/1_reconstruction.ipynb) | [Statistics on one page](docs/statistics.md) |
| [2_reliability.ipynb](notebooks/2_reliability.ipynb) | |
| [3_oscillation.ipynb](notebooks/3_oscillation.ipynb) | |

If you want to know more: [what to read](docs/reading.md), one main text per topic.

## The package in one example

```python
from neutrino_sbi import Detector, Reconstruction, draw_uniform, simulate

detector = Detector()
events = simulate(draw_uniform(20_000, detector, seed=1), detector, seed=1)  # training events with a known truth
network = Reconstruction(detector)
network.fit(events, epochs=10)  # a very short training: NPE learns the posterior of the energy and the vertex

event = simulate([[3.0, 12.0, 5.0]], detector, seed=2)  # 3 MeV at x = 12 m, y = 5 m
samples = network.sample(event, 1000)  # 1000 samples of (E, x, y) from its posterior
print(samples.mean(axis=0).round(2), samples.std(axis=0).round(2))
```

The program runs for a few seconds and answers 3.1 ± 0.2 MeV at x = 12.3 ± 1.0 m and y = 5.1 ± 0.6 m. More training events
make the answer much more precise.

The detector is a simple two-dimensional model with the size of a large liquid scintillator detector. It leaves out many
things that a real detector has. [What is in it and what is not](docs/detector.md).

## License

The code and the texts are released under the [MIT license](LICENSE). If you use this material, please cite it as described in
[CITATION.cff](CITATION.cff). The sources of the figures that show data or results of other groups are given in the captions.
