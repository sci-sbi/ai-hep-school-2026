# prob-reco-sbi-school

[![Python 3.10 to 3.14](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**From the light of one flash to the oscillation of neutrinos**, with simulation-based inference. This is a project for a
team of PhD students, for one week with about two hours a day. You reconstruct flashes in a neutrino detector with
neural posterior estimation (NPE), you find out whether its answers can be trusted, and you use them to measure
neutrino oscillations.

<p align="center">
  <img src="docs/img/flash.gif" width="794" alt="Animation: the photons of two flashes fly to the sensors, one flash is in the center of the detector and one near the edge, where a part of the light is totally reflected and goes around along the edge">
  <br>
  <em>The same flash of light in the center (left) and near the edge (right). Near the edge a part of the light is totally
  reflected at the water (red). It goes around and comes late. From the light in the sensors you find out where the flash
  was and how much energy it had.</em>
</p>

**Simulation-based inference (SBI)** answers a question that every field of physics knows. You can simulate what your
instrument sees, but you cannot write down the likelihood. How do you get from the data back to the parameters? SBI
trains networks on simulated examples. The same idea works for neutrinos, black holes, the Higgs boson, galaxies and
planets, and outside of physics for neurons, epidemics and ice shelves. This project is one example of many.
[What SBI is and where it is used](docs/sbi.md).

<p align="center">
  <img src="docs/img/one_idea.gif" width="794" alt="Slide show of seven questions with data on the left and the answer on the right: the direction of a neutrino, the distance of two black holes, the strength of the Higgs boson at high mass, the clumping of matter, the temperature of a planet, the parameters of a simulation and the place of a flash">
  <br>
  <em>One idea, seven questions. Left: the data. Right: the answer of an inference. All pictures come from small toy
  simulators. The last one is the question of this week.</em>
</p>

## The project

| part | question | what you have at the end |
|---|---|---|
| Introduction | What does the detector see, and how does a network learn? | a feeling for the light and for NPE, with three small simulators from different fields of physics |
| 1. Reconstruction | What happened in the event? | the precision of a classical fit and of NPE from the center to the edge |
| 2. Trust | Can you believe the posteriors? | the coverage, and a network that is right for the real detector |
| 3. Physics | What do the neutrinos say? | $\sin^2 \theta_{12}$ and $\Delta m^2_{21}$ in three ways, and an answer to the question what NPE is good for |

<p align="center">
  <img src="docs/img/contour.gif" width="794" alt="Animation: antineutrinos and background events appear one after another in the plane of radius and energy, and the contour of the two oscillation parameters shrinks around the true values">
  <br>
  <em>The third block. Left: flashes appear in the detector, most of the background close to the edge. Right: what all
  flashes together say about the oscillation, from their posteriors. The star is the truth of this simulated data.</em>
</p>

**How to work.** The project is not a list of tasks for every day. The team decides who does what and when. Many steps can
run in parallel. In the introduction one half of the team can meet the detector while the other half learns about NPE, and
then you tell each other. In the first block everybody trains with another number of examples. In the notebooks the tools
and the pictures are given, and you write the physics, a few lines at a time.

**The talk.** On the eighth day every team tells its story in 15 minutes: one event, its posterior, why you believe it, and
what the neutrinos say. The last slide belongs to you: where would SBI help in your own work? What is simulated, which
parameters do you look for, and what are the data?

## Start

Python 3.10 or newer and a laptop are enough. For Windows and for common problems see [docs/install.md](docs/install.md).

```bash
git clone https://github.com/ArseniiGav/prob-reco-sbi-school.git
cd prob-reco-sbi-school
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
python examples/make_data.py          # simulates the examples, about three minutes on eight cores
python -m jupyter lab                 # opens the notebooks
```

Then go through the notebooks in this order. Work on copies (`my_1_reconstruction.ipynb`).

| notebook | read before |
|---|---|
| [0a_detector.ipynb](notebooks/0a_detector.ipynb): look at flashes | [The detector and the neutrinos](docs/detector.md) |
| [0b_one_code_three_worlds.ipynb](notebooks/0b_one_code_three_worlds.ipynb): NPE for a flash, a gravitational wave and a magnet | [Simulation-based inference](docs/sbi.md) (the idea and two examples that you like), [Machine learning for this week](docs/machine_learning.md) |
| [1_reconstruction.ipynb](notebooks/1_reconstruction.ipynb) | [Statistics on one page](docs/statistics.md) |
| [2_trust.ipynb](notebooks/2_trust.ipynb) | |
| [3_neutrinos.ipynb](notebooks/3_neutrinos.ipynb) | |

If you want to know more: [what to read](docs/reading.md), one main text per topic.

## The package in one example

```python
from prob_reco_school import Detector, Reconstruction, simulate, uniform_flashes

detector = Detector()
examples = simulate(uniform_flashes(20_000, detector, seed=1), detector, seed=1)  # flashes with a known truth
network = Reconstruction(detector)
network.fit(examples, epochs=10)  # a very short training: NPE learns the posterior of the energy and the place

event = simulate([[3.0, 12.0, 5.0]], detector, seed=2)  # 3 MeV at x = 12 m, y = 5 m
samples = network.sample(event, 1000)  # 1000 samples of (E, x, y) from its posterior
print(samples.mean(axis=0).round(2), samples.std(axis=0).round(2))
```

The program runs for a few seconds and answers 3.1 ± 0.2 MeV at x = 12.3 ± 1.0 m and y = 5.1 ± 0.6 m. More examples make the
answer much more precise.

The detector is a simple model with the sizes of a large liquid-scintillator detector. It is flat, and it leaves out many
things that a real detector has. [What is in it and what is not](docs/detector.md).

## License

[MIT](LICENSE). If you use this material, please cite it as described in [CITATION.cff](CITATION.cff).
