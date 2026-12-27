# neutrino-sbi-project

[![Python 3.10 to 3.14](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**From the light of a single event to neutrino oscillation**, with simulation-based inference. This is a project for a team
of PhD students at the [AI@HEP winter school 2026](https://indico.ihep.ac.cn/event/31088/), for one week with about two hours
a day. You reconstruct events in a neutrino detector with neural posterior estimation (NPE), you find out whether its
posteriors can be trusted, and you use them to measure the oscillation of reactor antineutrinos.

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

<p align="center">
  <img src="docs/img/one_idea.gif" width="794" alt="Slide show of seven questions about a neutrino, black holes, the Higgs boson, galaxies, a planet, a simulation and an event in a neutrino detector, with the data on the left and the answer on the right">
  <br>
  <em>One idea, seven questions. Left: the data. Right: the answer of an inference. All pictures come from small toy
  simulators. The last one is the question of this week.</em>
</p>

## The project

| part | question | what you have at the end |
|---|---|---|
| Introduction | What does the detector measure, and how does a network learn? | a feeling for the light and for NPE, with three small simulators from different fields of physics |
| 1. Reconstruction | Where was the event, and what was its energy? | the vertex error of a classical fit and of NPE from the center to the edge |
| 2. Trust | Can you believe the posteriors? | the coverage, and a network that is trained for the real detector |
| 3. Physics | What do the neutrinos say? | $\sin^2 \theta_{12}$ and $\Delta m^2_{21}$ in three ways, and an answer to the question what NPE is good for |

<p align="center">
  <img src="docs/img/contour.gif" width="794" alt="Animation: antineutrinos and background events appear one after another in the plane of radius and energy, and the contour of the two oscillation parameters shrinks around the true values">
  <br>
  <em>The third block. Left: reconstructed events, most of the background close to the edge. Right: what all events
  together say about the oscillation parameters, from their posteriors. The star is the truth of this simulated data
  set.</em>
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
git clone https://github.com/ArseniiGav/neutrino-sbi-project.git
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
| [0b_one_code_three_worlds.ipynb](notebooks/0b_one_code_three_worlds.ipynb): NPE for an event, a gravitational wave and a magnet | [Simulation-based inference](docs/sbi.md) (the idea and two examples that you like), [Machine learning for this week](docs/machine_learning.md) |
| [1_reconstruction.ipynb](notebooks/1_reconstruction.ipynb) | [Statistics on one page](docs/statistics.md) |
| [2_trust.ipynb](notebooks/2_trust.ipynb) | |
| [3_neutrinos.ipynb](notebooks/3_neutrinos.ipynb) | |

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

[MIT](LICENSE). If you use this material, please cite it as described in [CITATION.cff](CITATION.cff). Pictures with data or
results of other groups name their sources. The two figures of the tuning example are under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
