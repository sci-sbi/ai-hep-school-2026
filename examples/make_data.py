"""Simulate the flashes of the project: about three minutes on eight cores, 100 MB in ``data/simulation/``.

Run it once from the root of the repository::

    python examples/make_data.py

The files hold flashes of the detector as it was designed:

- ``train.npz``: 300 000 flashes from the prior, the examples for NPE and for the light map
- ``test.npz``: 20 000 more flashes from the prior, never used for a training
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from prob_reco_school import Detector, simulate, uniform_flashes

FILES = {"train": (300_000, 1), "test": (20_000, 2)}  # number of flashes, seed


def main() -> None:
    """Simulate every file that does not exist yet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("data/simulation"), help="where the files go")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    options = parser.parse_args()
    detector = Detector()
    for name, (n, seed) in FILES.items():
        path = options.folder / f"{name}.npz"
        if path.exists():
            print(f"{path} exists already")
            continue
        print(f"simulating {n} flashes for {path}", flush=True)
        start = time.perf_counter()
        events = simulate(uniform_flashes(n, detector, seed=seed), detector, seed=seed, device=options.device)
        events.save(path)
        print(f"{path}: {n} flashes, {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
