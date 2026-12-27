"""Rational-quadratic splines with one set of knots per value (Durkan et al., arXiv:1906.04032).

A spline is a smooth increasing curve through ``K + 1`` knots on ``[-B, B]``, and the straight line ``z = t`` outside.
Its ``3 K - 1`` raw parameters come from a network: ``K`` widths, ``K`` heights and ``K - 1`` slopes at the inner knots.
All raw parameters equal to zero give the straight line.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["n_spline_parameters", "spline", "spline_inverse"]

SMALLEST = 1e-3  #: lower limit of the widths and heights (as a fraction of ``2 B``) and of the slopes


def n_spline_parameters(bins: int) -> int:
    """Return the number of raw parameters of a spline with ``bins`` bins."""
    return 3 * bins - 1


def _knots(raw: Tensor, bound: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return the positions of the knots on both axes and the slopes there, each ``[..., K + 1]``."""
    k = (raw.shape[-1] + 1) // 3

    def positions(sizes: Tensor) -> Tensor:
        share = SMALLEST + (1 - SMALLEST * k) * torch.softmax(sizes, dim=-1)
        inner = 2 * bound * torch.cumsum(share, dim=-1)[..., :-1] - bound
        end = inner.new_full((*inner.shape[:-1], 1), bound)
        return torch.cat([-end, inner, end], dim=-1)

    slopes = SMALLEST + F.softplus(raw[..., 2 * k :] + math.log(math.expm1(1 - SMALLEST)))
    one = slopes.new_ones((*slopes.shape[:-1], 1))
    return positions(raw[..., :k]), positions(raw[..., k : 2 * k]), torch.cat([one, slopes, one], dim=-1)


def _bin(value: Tensor, axis: Tensor, x: Tensor, y: Tensor, d: Tensor) -> tuple[Tensor, ...]:
    """Return the corner, the size and both slopes of the bin of every value, found on ``axis``."""
    k = (torch.searchsorted(axis, value.unsqueeze(-1), right=True) - 1).clamp(0, axis.shape[-1] - 2)

    def take(v: Tensor, i: Tensor) -> Tensor:
        return v.gather(-1, i).squeeze(-1)

    x0, y0 = take(x, k), take(y, k)
    return x0, take(x, k + 1) - x0, y0, take(y, k + 1) - y0, take(d, k), take(d, k + 1)


def spline(t: Tensor, raw: Tensor, bound: float) -> tuple[Tensor, Tensor]:
    """Map every value through its spline.

    Parameters
    ----------
    t
        Values, shape ``[M]``.
    raw
        Raw parameters, one spline per value, shape ``[M, 3 K - 1]``.
    bound
        Half-width ``B`` of the curved part.

    Returns
    -------
    tuple of Tensor
        ``z`` and ``log(dz/dt)``, shape ``[M]``.
    """
    x, y, d = _knots(raw, bound)
    inside, tc = t.abs() <= bound, t.clamp(-bound, bound)
    x0, w, y0, h, d0, d1 = _bin(tc, x.contiguous(), x, y, d)
    s, xi = h / w, (tc - x0) / w
    q = xi * (1 - xi)
    below = s + (d0 + d1 - 2 * s) * q
    z = y0 + h * (s * xi**2 + d0 * q) / below
    slope = s**2 * (d1 * xi**2 + 2 * s * q + d0 * (1 - xi) ** 2) / below**2
    return torch.where(inside, z, t), torch.where(inside, torch.log(slope), torch.zeros_like(t))


def spline_inverse(z: Tensor, raw: Tensor, bound: float) -> Tensor:
    """Map values back through their splines: the exact inverse of :func:`spline`."""
    x, y, d = _knots(raw, bound)
    inside, zc = z.abs() <= bound, z.clamp(-bound, bound)
    x0, w, y0, h, d0, d1 = _bin(zc, y.contiguous(), x, y, d)
    s, dy = h / w, zc - y0
    bend = dy * (d0 + d1 - 2 * s)
    a, b, c = h * (s - d0) + bend, h * d0 - bend, -s * dy
    xi = 2 * c / (-b - torch.sqrt((b * b - 4 * a * c).clamp(min=0)))
    return torch.where(inside, x0 + xi * w, z)
