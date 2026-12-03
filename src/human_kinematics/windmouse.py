"""Negative-control WindMouse baseline trajectory generator.

Implements the classic gravity-plus-wind discrete cursor walk used as a
non-physiological baseline against Plamondon Sigma-Lognormal trajectories.
"""

from __future__ import annotations

import math
import random

__all__ = [
    "wind_mouse_path",
    "windmouse_path",
]


def wind_mouse_path(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    G: float = 9,
    W: float = 3,
    M: float = 15,
    D: float = 12,
    seed: int | None = None,
) -> list[tuple[int, int]]:
    """List of integer ``(x, y)`` points from start to end using WindMouse gravity/wind."""
    rng = random.Random(seed)
    pts = [(int(round(x0)), int(round(y0)))]
    vx = vy = wx = wy = 0.0
    cx, cy = float(x0), float(y0)
    dist = math.hypot(x1 - cx, y1 - cy)
    while dist >= 1:
        wmag = min(W, dist)
        if dist >= D:
            wx = wx / math.sqrt(3) + (2 * rng.random() - 1) * wmag / math.sqrt(5)
            wy = wy / math.sqrt(3) + (2 * rng.random() - 1) * wmag / math.sqrt(5)
        else:
            wx /= math.sqrt(3)
            wy /= math.sqrt(3)
            if M < 3:
                M = rng.random() * 3 + 3
            else:
                M /= math.sqrt(5)
        vx += wx + G * (x1 - cx) / dist
        vy += wy + G * (y1 - cy) / dist
        vmag = math.hypot(vx, vy)
        if vmag > M:
            vclip = M / 2 + rng.random() * M / 2
            vx = vx / vmag * vclip
            vy = vy / vmag * vclip
        cx += vx
        cy += vy
        dist = math.hypot(x1 - cx, y1 - cy)
        p = (int(round(cx)), int(round(cy)))
        if p != pts[-1]:
            pts.append(p)
    end = (int(round(x1)), int(round(y1)))
    if pts[-1] != end:
        pts.append(end)
    return pts


windmouse_path = wind_mouse_path
