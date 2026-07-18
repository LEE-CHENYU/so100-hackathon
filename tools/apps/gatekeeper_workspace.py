"""Analyze and safely replay the constrained two-arm gatekeeper workspace.

The learned 2-D coordinates are a PCA projection of normalized joint state. They are
useful for envelope monitoring, but physical replay always uses the original six raw
joint streams with independent servo-limit and per-step clamps.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import tyro

from so100_hackathon.feetech import (
    ADDR_MAX_POSITION_LIMIT,
    ADDR_MIN_POSITION_LIMIT,
    FeetechBus,
)

ARM_SPECS = {
    "black": ("leader", "/dev/cu.usbmodem5A7A0187191"),
    "white": ("follower", "/dev/cu.usbmodem5C4C1264891"),
}


@dataclass
class Config:
    catalog_port: int = 51235
    dataset: str = "gatekeeper_fork_space_v2"
    output: Path = Path("learned/gatekeeper_workspace_v2.json")
    replay_arm: str | None = None
    replay_episode: str | None = None
    execute: bool = False
    speed: float = 0.25
    max_step_ticks: int = 8
    clamp_tolerance_ticks: int = 20


def _episode_ids(dataset: rr.catalog.DatasetEntry, episode: str) -> list[str]:
    table = dataset.segment_table().to_pandas()
    names = table["property:RecordingInfo:name"].map(lambda value: value[0])
    ids = table.loc[names == episode, "rerun_segment_id"].tolist()
    if not ids:
        raise ValueError(f"episode {episode!r} not found")
    return ids


def load_positions(dataset: rr.catalog.DatasetEntry, episode: str, entity: str) -> tuple[np.ndarray, np.ndarray]:
    view = dataset.filter_segments(_episode_ids(dataset, episode))
    frame = view.filter_contents([f"{entity}/position_raw"]).reader(index="time").to_pandas()
    values_column = next(column for column in frame.columns if str(column).endswith("Scalars:scalars"))
    values = np.stack(frame[values_column].dropna().tolist()).astype(float)
    times = frame.loc[frame[values_column].notna(), "time"].astype("int64").to_numpy() / 1e9
    # The logger emits one isolated pose before camera discovery. Remove it when the
    # following gap is large so replay does not wait at a disconnected timestamp.
    if len(times) > 1 and times[1] - times[0] > 1.0:
        return times[1:], values[1:]
    return times, values


def fit_arm(dataset: rr.catalog.DatasetEntry, arm: str) -> dict[str, object]:
    entity, _port = ARM_SPECS[arm]
    episodes = [f"{arm}_fork_demo_01", f"{arm}_fork_demo_02"]
    samples = np.concatenate([load_positions(dataset, episode, entity)[1] for episode in episodes])
    low = np.percentile(samples, 1, axis=0)
    high = np.percentile(samples, 99, axis=0)
    center = np.median(samples, axis=0)
    scale = np.maximum(high - low, 1.0)
    normalized = (samples - center) / scale
    normalized -= normalized.mean(axis=0)
    _u, singular, basis = np.linalg.svd(normalized, full_matrices=False)
    explained = singular**2 / np.sum(singular**2)
    plane = normalized @ basis[:2].T
    plane_low, plane_high = np.percentile(plane, [1, 99], axis=0)
    return {
        "episodes": episodes,
        "joint_center_raw": center.round(4).tolist(),
        "joint_scale_raw": scale.round(4).tolist(),
        "demonstrated_low_raw": low.round(4).tolist(),
        "demonstrated_high_raw": high.round(4).tolist(),
        "pca_basis_2d": basis[:2].round(8).tolist(),
        "pca_explained_variance": explained[:2].round(8).tolist(),
        "pca_explained_variance_total": round(float(explained[:2].sum()), 8),
        "plane_low": plane_low.round(6).tolist(),
        "plane_high": plane_high.round(6).tolist(),
        "field_x": [0.0, 0.6] if arm == "white" else [0.4, 1.0],
        "overlap_x": [0.4, 0.6],
    }


def read_limits(port: str) -> tuple[np.ndarray, np.ndarray]:
    bus = FeetechBus(port)
    try:
        low = [bus._read_register(i, ADDR_MIN_POSITION_LIMIT, 2) for i in bus.motor_ids]
        high = [bus._read_register(i, ADDR_MAX_POSITION_LIMIT, 2) for i in bus.motor_ids]
        return np.asarray(low), np.asarray(high)
    finally:
        bus.close()


def validate_replay(values: np.ndarray, low: np.ndarray, high: np.ndarray, tolerance: int = 10) -> np.ndarray:
    clipped = np.clip(values, low, high)
    correction = np.abs(clipped - values)
    largest = float(correction.max())
    if largest > tolerance:
        row, joint = np.unravel_index(np.argmax(correction), correction.shape)
        raise ValueError(
            f"trajectory exceeds clamp tolerance at sample {row}, motor {joint + 1}: "
            f"{values[row, joint]:.0f} not in [{low[joint]}, {high[joint]}], correction {largest:.0f} ticks"
        )
    count = int(np.count_nonzero(correction))
    if count:
        print(f"servo-limit clamp: {count} values, largest correction {largest:.0f} ticks")
    return clipped


def execute_replay(port: str, values: np.ndarray, times: np.ndarray, speed: float, max_step: int) -> None:
    if not 0 < speed <= 0.5:
        raise ValueError("physical replay speed must be in (0, 0.5]")
    bus = FeetechBus(port)
    try:
        current = np.asarray(bus.read_positions(attempts=2), dtype=float)
        # Take ownership from a possibly frozen pose without a stale-goal jump.
        bus.set_torque(False)
        bus.sync_write_goal(np.rint(current).astype(int).tolist())
        bus.set_torque(True)
        # Approach the first recorded pose with bounded raw-tick increments.
        target = values[0]
        while np.max(np.abs(target - current)) > max_step:
            current += np.clip(target - current, -max_step, max_step)
            bus.sync_write_goal(np.rint(current).astype(int).tolist())
            time.sleep(1 / 30)
        bus.sync_write_goal(np.rint(target).astype(int).tolist())
        previous = target.copy()
        previous_t = times[0]
        for timestamp, target in zip(times[1:], values[1:], strict=True):
            delta = target - previous
            steps = max(1, int(np.ceil(np.max(np.abs(delta)) / max_step)))
            dt = max(0.001, (timestamp - previous_t) / speed / steps)
            for step in range(1, steps + 1):
                goal = previous + delta * step / steps
                bus.sync_write_goal(np.rint(goal).astype(int).tolist())
                time.sleep(dt)
            previous, previous_t = target, timestamp
    finally:
        # Replay is fail-safe: release the moving arm on normal exit or any exception.
        try:
            bus.set_torque(False)
        finally:
            bus.close()


def main(config: Config) -> None:
    client = rr.catalog.CatalogClient(f"rerun+http://localhost:{config.catalog_port}")
    dataset = client.get_dataset(name=config.dataset)
    model = {
        "dataset": config.dataset,
        "coordinate_system": {
            "field": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
            "overlap_x": [0.4, 0.6],
            "overlap_rule": "seeded_50_50_then_latch_until_exit",
        },
        "arms": {arm: fit_arm(dataset, arm) for arm in ARM_SPECS},
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(json.dumps(model, indent=2) + "\n")
    print(f"workspace model: {config.output}")
    for arm in ARM_SPECS:
        total_value = model["arms"][arm]["pca_explained_variance_total"]
        if not isinstance(total_value, (int, float)):
            raise TypeError(f"invalid PCA explained variance for {arm}: {total_value!r}")
        total = float(total_value)
        print(f"{arm}: 2-D plane explains {100 * total:.1f}% of demonstrated variance")

    if config.replay_arm is None and config.replay_episode is None:
        return
    if config.replay_arm not in ARM_SPECS or config.replay_episode is None:
        raise ValueError("pass both --replay-arm {black,white} and --replay-episode")
    entity, port = ARM_SPECS[config.replay_arm]
    times, values = load_positions(dataset, config.replay_episode, entity)
    low, high = read_limits(port)
    values = validate_replay(values, low, high, config.clamp_tolerance_ticks)
    peak_step = int(np.max(np.abs(np.diff(values, axis=0))))
    duration = float((times[-1] - times[0]) / config.speed)
    print(f"replay validation passed: {len(values)} samples, {duration:.1f}s at {config.speed:.2f}x, peak recorded step {peak_step} ticks")
    if not config.execute:
        print("dry run only; pass --execute after clearing the arena")
        return
    execute_replay(port, values, times, config.speed, config.max_step_ticks)


if __name__ == "__main__":
    main(tyro.cli(Config))
