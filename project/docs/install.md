# Installation

The project requires Python 3.10 or newer on Linux, macOS, or Windows. A laptop without a graphics card is sufficient. The
environment requires about 2 GB of disk space, and the simulated events require 100 MB.

## Linux and macOS

```bash
git clone https://github.com/sci-sbi/ai-hep-school-2026.git
cd ai-hep-school-2026/project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
python examples/make_data.py          # simulates the events, about three minutes on eight cores
python -m jupyter lab                 # opens the notebooks
```

In each new terminal, the environment has to be activated again with `source .venv/bin/activate`.

## Windows

```powershell
git clone https://github.com/sci-sbi/ai-hep-school-2026.git
cd ai-hep-school-2026/project
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
python examples/make_data.py
python -m jupyter lab
```

If PowerShell does not run the activation script, it can be allowed for the current window with
`Set-ExecutionPolicy -Scope Process RemoteSigned`.

## PyTorch without support for graphics cards

On Linux, `pip` installs PyTorch together with the libraries for graphics cards, which require several gigabytes. Since they are
not needed in this project, the smaller version can be installed first:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[notebooks]"
```

## Use of a graphics card

The simulation and the training can also run on an NVIDIA graphics card, although this is not necessary:

```python
events = simulate(truth, detector, device="cuda")
network = Reconstruction(detector).to("cuda")
```

## Installation without internet access

In a group with a slow internet connection, one person can prepare the installation for the others. For this purpose, the
folder of the repository with `project/data/simulation/` and all packages is copied to the other computers:

```bash
python -m pip download -d wheels ".[notebooks]" hatchling editables          # with internet access
python -m pip install --no-index --find-links wheels -e ".[notebooks]"       # without internet access
```

This procedure requires the same operating system and the same version of Python on all computers.

## Common problems

| problem | solution |
|---|---|
| `ModuleNotFoundError: No module named 'neutrino_sbi'` in a notebook | The notebook uses a different environment. Start JupyterLab from the activated environment. |
| `FileNotFoundError: ../data/simulation/train.npz` | Run `python examples/make_data.py` in the folder `project`, or save the two files of the [release](https://github.com/sci-sbi/ai-hep-school-2026/releases/tag/events) in `project/data/simulation/`. |
| The memory of the computer is not sufficient. | Close other programs, and use fewer training events, e.g., `train[slice(0, 100_000)]`. |
| The training is very slow. | Connect the laptop to a power supply, or use 100,000 training events. The results are nearly as good. |

The installation can be tested with `python -m pip install -e ".[dev]"` followed by `python -m pytest`.
