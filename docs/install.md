# Installation

You need Python 3.10 or newer on Linux, macOS or Windows. A laptop is enough. There is no need for a graphics card. The
environment takes about 2 GB of disk, and the simulated events 100 MB.

## Linux and macOS

```bash
git clone https://github.com/ArseniiGav/prob-reco-sbi-school.git
cd prob-reco-sbi-school
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
python examples/make_data.py          # simulates the events, about three minutes on eight cores
python -m jupyter lab                 # opens the notebooks
```

In every new terminal, activate the environment again with `source .venv/bin/activate`.

## Windows

```powershell
git clone https://github.com/ArseniiGav/prob-reco-sbi-school.git
cd prob-reco-sbi-school
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
python examples/make_data.py
python -m jupyter lab
```

If PowerShell refuses to run the activation script, allow it for this window with
`Set-ExecutionPolicy -Scope Process RemoteSigned`.

## A smaller PyTorch

On Linux, `pip` installs PyTorch with the libraries for graphics cards, several gigabytes. This project does not need
them. Install the small version first:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[notebooks]"
```

## With a graphics card

The simulation and the training also run on an NVIDIA card, but nothing in the project needs it:

```python
events = simulate(truth, detector, device="cuda")
network = Reconstruction(detector).to("cuda")
```

## Without a good connection

One member of the team can prepare everything for the others: the folder of the repository with `data/simulation/`, and in
it all packages.

```bash
python -m pip download -d wheels ".[notebooks]" hatchling editables          # with internet
python -m pip install --no-index --find-links wheels -e ".[notebooks]"       # without internet
```

This works between computers with the same operating system and the same version of Python.

## Common problems

| what you see | what helps |
|---|---|
| `ModuleNotFoundError: No module named 'prob_reco_school'` in a notebook | The notebook runs in another environment. Start JupyterLab from the activated environment. |
| `FileNotFoundError: ../data/simulation/train.npz` | Run `python examples/make_data.py` in the main folder. |
| The computer runs out of memory | Close other programs, and use fewer training events, for example `train[slice(0, 100_000)]`. |
| A training is very slow | A laptop on battery is slower. Use 100 000 training events. The result is nearly as good. |

To check the installation, run the tests: `python -m pip install -e ".[dev]"` and then `python -m pytest`.
