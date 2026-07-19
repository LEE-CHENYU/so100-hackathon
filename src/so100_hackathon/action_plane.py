"""Fit a bounded two-dimensional joint-action plane from supervised trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def fit_action_plane(
    root: Path,
    directions: int = 16,
    stroke_peak_ticks: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted(root.glob("episode_*.jsonl"))
    goals: list[list[int]] = []
    for path in paths:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("event") == "point":
                goal = record.get("goal_raw")
                if isinstance(goal, list) and len(goal) == 6:
                    goals.append([int(value) for value in goal])
    if len(goals) < 100:
        raise RuntimeError(f"need at least 100 supervised points under {root}; found {len(goals)}")
    samples = np.asarray(goals, dtype=float)
    # Downsample dense holds so they do not dominate the covariance.
    keep = np.r_[True, np.max(np.abs(np.diff(samples, axis=0)), axis=1) >= 2]
    samples = samples[keep]
    center = np.median(samples, axis=0)
    centered = samples[:, :5] - center[:5]
    _, singular_values, vectors = np.linalg.svd(centered, full_matrices=False)
    variance = singular_values**2
    explained = variance / variance.sum()
    components = vectors[:2]
    strokes: list[np.ndarray] = []
    for angle in np.linspace(0, 2 * np.pi, directions, endpoint=False):
        direction = np.cos(angle) * components[0] + np.sin(angle) * components[1]
        stroke = np.zeros(6)
        stroke[:5] = direction / max(np.max(np.abs(direction)), 1e-9) * stroke_peak_ticks
        strokes.append(np.rint(stroke).astype(int))
    robust_low = np.percentile(samples, 1, axis=0)
    robust_high = np.percentile(samples, 99, axis=0)
    robust_low[5] = center[5]
    robust_high[5] = center[5]
    return np.asarray(strokes), robust_low, robust_high, explained[:2]
