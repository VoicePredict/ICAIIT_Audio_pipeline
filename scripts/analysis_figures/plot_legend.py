from __future__ import annotations

from typing import Iterable

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _finite_points(x: Iterable[float], y: Iterable[float]) -> np.ndarray:
    pts = np.column_stack([np.asarray(list(x), dtype=float), np.asarray(list(y), dtype=float)])
    if pts.size == 0:
        return np.empty((0, 2), dtype=float)
    return pts[np.isfinite(pts).all(axis=1)]


def place_legend_away_from_data(
    *,
    ax: Axes,
    fig: Figure,
    data_x: Iterable[float],
    data_y: Iterable[float],
    ncol: int = 3,
    fontsize: float | None = None,
) -> None:
    points = _finite_points(data_x, data_y)
    candidates = [
        {"loc": "upper right", "bbox_to_anchor": (1, 1)},
        {"loc": "upper left", "bbox_to_anchor": (0, 1)},
        {"loc": "lower right", "bbox_to_anchor": (1, 0)},
        {"loc": "lower left", "bbox_to_anchor": (0, 0)},
        {"loc": "upper center", "bbox_to_anchor": (0.5, 1)},
        {"loc": "lower center", "bbox_to_anchor": (0.5, 0)},
        {"loc": "center left", "bbox_to_anchor": (0, 0.5)},
        {"loc": "center right", "bbox_to_anchor": (1, 0.5)},
        {"loc": "upper left", "bbox_to_anchor": (1.01, 1)},
        {"loc": "lower left", "bbox_to_anchor": (1.01, 0)},
        {"loc": "lower center", "bbox_to_anchor": (0.5, -0.12)},
        {"loc": "upper center", "bbox_to_anchor": (0.5, 1.12)},
    ]

    best_candidate = None
    best_score = None

    for i, candidate in enumerate(candidates):
        legend_kwargs = {"borderaxespad": 0.1, "ncol": ncol, **candidate}
        if fontsize is not None:
            legend_kwargs["fontsize"] = fontsize
        legend = ax.legend(**legend_kwargs)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox_data = legend.get_window_extent(renderer=renderer).transformed(ax.transData.inverted())
        x0, x1 = sorted((bbox_data.x0, bbox_data.x1))
        y0, y1 = sorted((bbox_data.y0, bbox_data.y1))
        if points.size:
            inside = (
                (points[:, 0] >= x0)
                & (points[:, 0] <= x1)
                & (points[:, 1] >= y0)
                & (points[:, 1] <= y1)
            )
            overlap_count = int(inside.sum())
        else:
            overlap_count = 0
        outside_penalty = 1 if i >= 8 else 0
        score = (overlap_count, outside_penalty, bbox_data.width * bbox_data.height)

        if best_score is None or score < best_score:
            best_score = score
            best_candidate = candidate
        legend.remove()

    if best_candidate is None:
        legend_kwargs = {"borderaxespad": 0.1, "ncol": ncol}
    else:
        legend_kwargs = {"borderaxespad": 0.1, "ncol": ncol, **best_candidate}
    if fontsize is not None:
        legend_kwargs["fontsize"] = fontsize
    ax.legend(**legend_kwargs)
