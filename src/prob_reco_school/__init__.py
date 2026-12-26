"""Probabilistic event reconstruction with simulation-based inference: the tools of a one-week team project.
"""

import torch


__version__ = "0.1.0"

__all__ = [
]


def _warm_up() -> None:
    """Use the vector math of PyTorch once with one thread.

    The first call with many threads can otherwise give one thread a different code path, with errors of 1e-4.
    """
    x = torch.linspace(0.1, 0.9, 8)
    for function in (torch.sin, torch.cos, torch.sqrt, torch.log, torch.log1p, torch.exp, torch.tanh, torch.atanh):
        function(x)
    torch.atan2(x, x)


_warm_up()
