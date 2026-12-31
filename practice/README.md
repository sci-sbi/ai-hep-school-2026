<a href="https://github.com/sci-sbi">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/sci-sbi-dark.svg">
    <img align="right" src="img/sci-sbi-light.svg" alt="Sci-SBI" width="190">
  </picture>
</a>

# Practice

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../LICENSE)

**How heavy were the two black holes of the first gravitational wave?** A practice on simulation-based inference with the real
data of LIGO: you train a network on simulated signals, and you ask it for the posterior of the chirp mass. You write five lines
of code, and the notebook runs in a few minutes without a GPU.

**Start here: [sci-sbi.github.io/ai-hep-school-2026/practice](https://sci-sbi.github.io/ai-hep-school-2026/practice/)**

- In the browser: [open the notebook in Colab](https://colab.research.google.com/github/sci-sbi/ai-hep-school-2026/blob/main/practice/black_holes.ipynb).
- On your computer: `pip install numpy torch matplotlib jupyter`, download [black_holes.ipynb](black_holes.ipynb), and open it with
  `jupyter lab black_holes.ipynb`. The first cell downloads the data.

The practice belongs to the lecture "Simulation-based inference for scientific applications" at the
[AI@HEP winter school](https://indico.ihep.ac.cn/event/31088/), 4 January 2027.

## Data

This practice has made use of data obtained from the Gravitational Wave Open Science Center ([gwosc.org](https://gwosc.org)), a
service of the LIGO Scientific Collaboration, the Virgo Collaboration, and KAGRA. The file `gw150914.npz` holds 0.4 seconds of
the event [GW150914](https://gwosc.org/events/GW150914/) and the noise of both detectors before and after it. All data are whitened.
The simulated wave is IMRPhenomB ([Ajith et al., Phys. Rev. Lett. 106, 241101 (2011)](https://doi.org/10.1103/PhysRevLett.106.241101)).

## License

The code and the texts are released under the [MIT license](../LICENSE).
