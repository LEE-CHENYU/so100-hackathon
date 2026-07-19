"""Human-in-the-loop safe workspace exploration for an SO-101 arm."""

from __future__ import annotations

import json
import os
import random
import select
import sys
import termios
import threading
import time
import tty
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Literal

import cv2
import numpy as np

from so100_hackathon.action_plane import fit_action_plane
from so100_hackathon.cameras import _cameras_in_opencv_order
from so100_hackathon.feetech import ADDR_MAX_POSITION_LIMIT, ADDR_MIN_POSITION_LIMIT, FeetechBus
from so100_hackathon.gemini_advisor import GeminiAdvisorWorker, GeminiDirectionalAdvisor
from so100_hackathon.visual_clearance import OnlineVisualClearanceModel, predict_from_manifest, train_from_manifest
from so100_hackathon.visual_reward import TemporalVisualReward

Label = Literal["safe", "ground", "high", "obstacle"]

STROKE_VARIANTS = np.asarray(
    [
        [300, -105, 60, -10, 0, 0],
        [260, -170, 25, 30, 0, 0],
        [230, -45, 125, -35, 0, 0],
        [180, -135, -55, 45, 0, 0],
        [320, 15, -80, 20, 0, 0],
        [-300, 105, -60, 10, 0, 0],
        [-260, 170, -25, -30, 0, 0],
        [-230, 45, -125, 35, 0, 0],
        [80, 180, -100, 40, 0, 0],
        [120, 60, 160, -60, 0, 0],
        [60, -220, -20, 70, 0, 0],
        [150, 0, 0, 100, 0, 0],
    ],
    dtype=int,
)


@dataclass
class Config:
    port: str = "/dev/cu.usbmodem5C4C1264891"
    leader_port: str = "/dev/cu.usbmodem5C4C1263471"
    gripper_hold_raw: int = 822
    policy: Path = Path("learned/white_clearance_policy_v1.json")
    anchor_name: str = "white_neutral_low_clearance"
    output: Path = Path("learned/white_gripper_plane_samples_v1.jsonl")
    prior_penalty_samples: tuple[Path, ...] = (Path("learned/white_active_clearance_samples_v3.jsonl"),)
    visual_model: Path = Path("learned/white_gripper_visual_clearance_v1.json")
    temporal_visual_reward_model: Path = Path("learned/visual_clearance_sequence_v3.onnx")
    supervised_trajectory_dir: Path = Path("learned/supervised_relative_trajectories")
    action_plane_directions: int = 16
    boundary_explore_every: int = 3
    boundary_margin: float = 0.92
    boundary_arrival_ticks: int = 45
    execute: bool = False
    seed: int = 7
    max_trials: int = 0
    trial_seconds: float = 1.5
    control_hz: float = 30.0
    max_step_ticks: int = 3
    # Coordinated slanted stroke. Wrist roll and gripper stay at the safe anchor.
    stroke_delta_ticks: tuple[int, int, int, int, int, int] = (300, -105, 60, -10, 0, 0)
    initial_scale: float = 0.15
    minimum_scale: float = 0.08
    maximum_scale: float = 0.35
    max_segment_ticks: int = 60
    neutral_envelope_ticks: tuple[int, int, int, int, int, int] = (350, 250, 180, 120, 0, 0)
    neutral_refresh_trials: int = 12
    ground_escape_step_ticks: int = 5
    penalty_correction_ticks: int = 24
    kernel_bandwidth: float = 0.22
    reject_risk: float = 0.58
    candidate_variants: int = 24
    gradient_steps: int = 4
    gradient_step_ticks: float = 18.0
    neutral_tolerance_ticks: int = 55
    neutral_attempts: int = 8
    neutral_correction_ticks: int = 24
    leader_max_delta_ticks: tuple[int, int, int, int, int, int] = (4095, 4095, 4095, 4095, 4095, 0)
    leader_max_step_ticks: int = 8
    trapped_after_penalties: int = 2
    reverse_variation_fraction: float = 0.22
    gemini_advisor: bool = False
    gemini_model: str = "gemini-2.5-flash-lite"
    gemini_env_file: Path = Path("/Users/chenyusu/causal_orchid/.env")
    gemini_input_usd_per_million: float | None = None
    gemini_output_usd_per_million: float | None = None
    automatic_ground_confidence: float = 0.50
    temporal_unsafe_threshold: float = 0.75


class LeaderEscape:
    """Single-writer leader clutch used only by the trainer's recovery loops."""

    def __init__(self, leader: FeetechBus, follower: FeetechBus, config: Config, low: np.ndarray, high: np.ndarray) -> None:
        self.leader = leader
        self.follower = follower
        self.max_delta = np.asarray(config.leader_max_delta_ticks, dtype=float)
        self.max_step = config.leader_max_step_ticks
        self.low = low
        self.high = high
        self.gripper_hold_raw = config.gripper_hold_raw
        self.connected = False
        self.leader_origin = np.zeros(6)
        self.follower_origin = np.zeros(6)
        self.follower_goal = np.zeros(6)
        self.last_trace: list[dict[str, object]] = []
        self.leader.set_torque(False)

    def toggle(self) -> None:
        self.connected = not self.connected
        if self.connected:
            self.last_trace = []
            self.leader_origin = np.asarray(self.leader.read_positions(attempts=2), dtype=float)
            self.follower_origin = np.asarray(self.follower.read_positions(attempts=2), dtype=float)
            self.follower_origin[5] = self.gripper_hold_raw
            self.follower_goal = self.follower_origin.copy()
            print("LEADER CONNECTED: automatic recovery paused; joints 1-5 enabled, gripper locked")
        else:
            print("LEADER DISCONNECTED: follower holding; automatic neutral recovery resumed")

    def step(self) -> None:
        leader_now = np.asarray(self.leader.read_positions(attempts=2), dtype=float)
        delta = np.clip(leader_now - self.leader_origin, -self.max_delta, self.max_delta)
        target = np.clip(self.follower_origin + delta, self.low, self.high)
        target[5] = self.gripper_hold_raw
        self.follower_goal += np.clip(target - self.follower_goal, -self.max_step, self.max_step)
        self.follower.sync_write_goal(np.rint(self.follower_goal).astype(int).tolist())
        follower_now = self.follower.read_positions(attempts=2)
        self.last_trace.append(
            {
                "timestamp": time.time(),
                "leader_raw": leader_now.astype(int).tolist(),
                "follower_raw": follower_now,
                "goal_raw": np.rint(self.follower_goal).astype(int).tolist(),
            }
        )


@dataclass
class Sample:
    timestamp: float
    trial: int
    label: Label
    target_raw: list[int]
    measured_raw: list[int]
    ground_risk: float
    high_risk: float
    obstacle_risk: float
    direction_variant: int
    novelty: float
    exploration_scale: float
    visual_manifest: str
    visual_prediction: str
    visual_confidence: float
    fork_tip: object
    trajectory_center_raw: list[int]
    recovery_raw: list[int]
    temporal_unsafe_probability: float
    visual_reward: float


class CameraRecorder:
    """Continuously buffer timestamped JPEGs from the two named arena cameras."""

    camera_names = ("Innomaker-U20CAM-1080p-S1", "icspring camera")

    def __init__(self, root: Path, fps: float = 10.0, buffer_seconds: float = 20.0) -> None:
        self.root = root
        self.period = 1 / fps
        self.frames: deque[tuple[float, dict[str, bytes]]] = deque(maxlen=int(fps * buffer_seconds))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._run, name="active-training-cameras", daemon=True)

    def start(self) -> None:
        self.thread.start()
        if not self.ready_event.wait(timeout=15):
            raise RuntimeError("timed out waiting for both training cameras")
        if self.error is not None:
            raise RuntimeError(f"camera startup failed: {self.error}") from self.error

    def close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=3)

    def _run(self) -> None:
        devices = _cameras_in_opencv_order() or []

        def open_captures() -> list[tuple[str, cv2.VideoCapture]]:
            opened: list[tuple[str, cv2.VideoCapture]] = []
            for name in self.camera_names:
                index = next(index for index, (device_name, _) in enumerate(devices) if device_name == name)
                capture = cv2.VideoCapture(index)
                if not capture.isOpened():
                    raise RuntimeError(f"could not open {name} at OpenCV index {index}")
                opened.append((name, capture))
            for name, capture in opened:
                for _attempt in range(20):
                    ok, _ = capture.read()
                    if ok:
                        break
                    time.sleep(0.05)
                else:
                    raise RuntimeError(f"camera warm-up failed for {name} after 20 attempts")
            return opened

        ever_connected = False
        while not self.stop_event.is_set():
            captures: list[tuple[str, cv2.VideoCapture]] = []
            try:
                captures = open_captures()
                ever_connected = True
                self.ready_event.set()
                consecutive_failures = 0
                while not self.stop_event.is_set():
                    started = time.monotonic()
                    encoded: dict[str, bytes] = {}
                    for name, capture in captures:
                        ok, frame = capture.read()
                        if not ok:
                            consecutive_failures += 1
                            break
                        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                        if not ok:
                            raise RuntimeError(f"JPEG encoding failed for {name}")
                        encoded[name] = jpeg.tobytes()
                    else:
                        consecutive_failures = 0
                        with self.lock:
                            self.frames.append((time.monotonic(), encoded))
                        time.sleep(max(0, self.period - (time.monotonic() - started)))
                        continue
                    if consecutive_failures >= 10:
                        print("camera dropout: reconnecting both visual streams")
                        break
                    time.sleep(0.05)
            except Exception as error:
                if not ever_connected:
                    self.error = error
                    self.ready_event.set()
                    return
                print(f"camera reconnect warning: {error}")
            finally:
                for _, capture in captures:
                    capture.release()
            time.sleep(0.5)

    def save_window(self, trial: int, started: float, ended: float, feedback_time: float) -> Path:
        if self.error is not None:
            raise RuntimeError(f"camera recorder stopped: {self.error}") from self.error
        with self.lock:
            selected = [(timestamp, frames) for timestamp, frames in self.frames if started <= timestamp <= ended]
        stale = False
        if not selected:
            with self.lock:
                selected = list(self.frames)[-1:]
            stale = True
        if not selected:
            raise RuntimeError(f"no camera frame has ever been buffered for trial {trial}")
        trial_dir = self.root / f"trial_{trial:06d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "trial": trial,
            "feedback_time_monotonic": feedback_time,
            "camera_status": "stale_nearest_frame" if stale else "synchronized",
            "frames": [],
        }
        for frame_index, (timestamp, frames) in enumerate(selected):
            entry = {"index": frame_index, "timestamp_monotonic": timestamp, "cameras": {}}
            for camera_name, jpeg in frames.items():
                label = "side" if camera_name.startswith("Innomaker") else "overhead"
                path = trial_dir / f"{frame_index:04d}_{label}.jpg"
                path.write_bytes(jpeg)
                entry["cameras"][label] = str(path)
            manifest["frames"].append(entry)
        manifest_path = trial_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest_path


class RawKeyboard:
    def __enter__(self) -> RawKeyboard:
        if not sys.stdin.isatty():
            raise RuntimeError("active trainer requires an interactive terminal")
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def read(self) -> str | None:
        readable, _, _ = select.select([self._fd], [], [], 0)
        return os.read(self._fd, 1).decode(errors="ignore") if readable else None


class PenaltyModel:
    """Small-data kernel model over normalized joint deltas."""

    def __init__(self, anchor: np.ndarray, span: np.ndarray, bandwidth: float) -> None:
        self.anchor = anchor
        self.span = np.maximum(span, 1)
        self.bandwidth = bandwidth
        self.points: dict[str, list[np.ndarray]] = {"safe": [], "ground": [], "high": [], "obstacle": []}

    def normalized(self, pose: np.ndarray) -> np.ndarray:
        return (pose - self.anchor) / self.span

    def risk(self, pose: np.ndarray, label: Literal["ground", "high", "obstacle"]) -> float:
        if not self.points[label]:
            return 0.0
        point = self.normalized(pose)
        distances = [float(np.sum((point - known) ** 2)) for known in self.points[label]]
        return float(np.exp(-min(distances) / (2 * self.bandwidth**2)))

    def risk_gradient(self, pose: np.ndarray, label: Literal["ground", "high", "obstacle"]) -> tuple[float, np.ndarray]:
        """Kernel risk and its gradient with respect to raw joint ticks."""
        if not self.points[label]:
            return 0.0, np.zeros_like(pose, dtype=float)
        point = self.normalized(pose)
        nearest = min(self.points[label], key=lambda known: float(np.sum((point - known) ** 2)))
        difference = point - nearest
        risk = float(np.exp(-float(np.sum(difference**2)) / (2 * self.bandwidth**2)))
        gradient = -risk * difference / (self.bandwidth**2 * self.span)
        return risk, gradient

    def combined_gradient(self, pose: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        risks: dict[str, float] = {}
        gradient = np.zeros_like(pose, dtype=float)
        for label in ("ground", "high", "obstacle"):
            risk, label_gradient = self.risk_gradient(pose, label)
            risks[label] = risk
            gradient += label_gradient
        return risks, gradient

    def novelty(self, pose: np.ndarray) -> float:
        """Normalized distance to the nearest confirmed-safe waypoint."""
        if not self.points["safe"]:
            return 1.0
        point = self.normalized(pose)
        return min(float(np.linalg.norm(point - known)) for known in self.points["safe"])

    def add(self, pose: np.ndarray, label: Label) -> None:
        if label in self.points:
            self.points[label].append(self.normalized(pose))

    def learned_correction(self, pose: np.ndarray, label: Literal["ground", "high"], step_ticks: int) -> np.ndarray | None:
        """Average nearby unsafe-to-safe transitions into one bounded local correction."""
        reference_label = "ground" if label == "high" and self.points["ground"] else label
        direction_sign = -1.0 if label == "high" and reference_label == "ground" else 1.0
        if not self.points[reference_label] or not self.points["safe"]:
            return None
        point = self.normalized(pose)
        unsafe_neighbors = sorted(self.points[reference_label], key=lambda known: float(np.sum((point - known) ** 2)))[:12]
        corrections: list[np.ndarray] = []
        weights: list[float] = []
        for unsafe in unsafe_neighbors:
            safe = min(self.points["safe"], key=lambda known: float(np.sum((unsafe - known) ** 2)))
            corrections.append((safe - unsafe) * self.span)
            weights.append(float(np.exp(-np.sum((point - unsafe) ** 2) / max(2 * self.bandwidth**2, 1e-6))))
        correction = np.average(np.stack(corrections), axis=0, weights=np.asarray(weights) + 1e-6)
        correction[5] = 0
        peak = float(np.max(np.abs(correction[:5])))
        if peak < 1:
            return None
        return direction_sign * correction / peak * step_ticks


def load_anchor(path: Path, name: str) -> np.ndarray:
    policy = json.loads(path.read_text())
    for anchor in policy.get("red_block_anchors", []):
        if anchor.get("name") == name:
            pose = anchor.get("pose_raw") or anchor.get("base_pose_raw")
            if pose is None or len(pose) != 6:
                break
            return np.asarray(pose, dtype=int)
    raise ValueError(f"anchor {name!r} with a six-motor pose not found in {path}")


def key_label(key: str | None) -> Label | Literal["quit", "pause"] | None:
    if key == " ":
        return "ground"
    if key == "\t":
        return "high"
    if key in {"\r", "\n"}:
        return "obstacle"
    if key in {"q", "Q", "\x1b"}:
        return "quit"
    if key in {"p", "P"}:
        return "pause"
    return None


def wait_while_paused(keyboard: RawKeyboard) -> Literal["quit"] | None:
    print("PAUSED: follower holding; press P to resume or Q/ESC to stop")
    while True:
        event = key_label(keyboard.read())
        if event == "pause":
            print("RESUMED")
            return None
        if event == "quit":
            return "quit"
        time.sleep(0.02)


def run_leader_override(keyboard: RawKeyboard, leader_escape: LeaderEscape, control_hz: float) -> Literal["quit", "leader_override"]:
    if not leader_escape.connected:
        leader_escape.toggle()
    while leader_escape.connected:
        key = keyboard.read()
        if key in {"b", "B"}:
            leader_escape.toggle()
            return "leader_override"
        if key_label(key) == "quit":
            leader_escape.toggle()
            return "quit"
        leader_escape.step()
        time.sleep(1 / control_hz)
    return "leader_override"


def move_bounded(
    bus: FeetechBus,
    target: np.ndarray,
    keyboard: RawKeyboard,
    max_step: int,
    control_hz: float,
    accept_penalties: bool = True,
    leader_escape: LeaderEscape | None = None,
) -> Label | Literal["quit", "leader_override"] | None:
    current = np.asarray(bus.read_positions(attempts=2), dtype=float)
    while float(np.max(np.abs(target - current))) > max_step:
        key = keyboard.read()
        if key in {"b", "B"} and leader_escape is not None:
            return run_leader_override(keyboard, leader_escape, control_hz)
        event = key_label(key)
        if event == "pause":
            event = wait_while_paused(keyboard)
        if not accept_penalties and event != "quit":
            event = None
        if event is not None:
            return event
        current += np.clip(target - current, -max_step, max_step)
        bus.sync_write_goal(np.rint(current).astype(int).tolist())
        time.sleep(1 / control_hz)
    bus.sync_write_goal(target.astype(int).tolist())
    key = keyboard.read()
    if key in {"b", "B"} and leader_escape is not None:
        return run_leader_override(keyboard, leader_escape, control_hz)
    event = key_label(key)
    if event == "pause":
        event = wait_while_paused(keyboard)
    return event if accept_penalties or event == "quit" else None


def settle_neutral(
    bus: FeetechBus,
    anchor: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    max_step: int,
    control_hz: float,
    tolerance: int,
    attempts: int,
    correction_ticks: int,
    keyboard: RawKeyboard | None = None,
    leader_escape: LeaderEscape | None = None,
) -> tuple[np.ndarray, bool]:
    """Closed-loop return that compensates loaded-servo bias in measured position."""
    command = anchor.astype(float).copy()
    measured = np.asarray(bus.read_positions(attempts=2), dtype=int)
    for attempt in range(1, attempts + 1):
        current = np.asarray(bus.read_positions(attempts=2), dtype=float)
        while float(np.max(np.abs(command - current))) > max_step:
            if keyboard is not None:
                key = keyboard.read()
                if key in {"b", "B"} and leader_escape is not None:
                    override_event = run_leader_override(keyboard, leader_escape, control_hz)
                    current = np.asarray(bus.read_positions(attempts=2), dtype=float)
                    if override_event == "quit":
                        return current.astype(int), False
                    print(f"LEADER OVERRIDE COMPLETE: automatic neutral target canceled at {current.astype(int).tolist()}")
                    return current.astype(int), True
                elif key_label(key) == "pause":
                    if wait_while_paused(keyboard) == "quit":
                        return current.astype(int), False
                elif key_label(key) == "quit":
                    return current.astype(int), False
            if leader_escape is not None and leader_escape.connected:
                leader_escape.step()
                current = np.asarray(bus.read_positions(attempts=2), dtype=float)
                time.sleep(1 / control_hz)
                continue
            current += np.clip(command - current, -max_step, max_step)
            bus.sync_write_goal(np.rint(current).astype(int).tolist())
            time.sleep(1 / control_hz)
        bus.sync_write_goal(np.rint(command).astype(int).tolist())
        time.sleep(0.35)
        measured = np.asarray(bus.read_positions(attempts=2), dtype=int)
        error = anchor - measured
        print(f"neutral check {attempt}/{attempts}: measured={measured.tolist()} max_error={int(np.max(np.abs(error)))}")
        if int(np.max(np.abs(error))) <= tolerance:
            return measured, True
        command += np.clip(error, -correction_ticks, correction_ticks)
        command = np.clip(command, low, high)
    return measured, False


def propose(
    rng: random.Random,
    center: np.ndarray,
    neutral_anchor: np.ndarray,
    strokes: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    scale: float,
    model: PenaltyModel,
    reject_risk: float,
    candidate_variants: int,
    gradient_steps: int,
    gradient_step_ticks: float,
    max_segment_ticks: int,
    neutral_envelope: np.ndarray,
) -> tuple[np.ndarray, float, float, float, int, float]:
    candidates: list[tuple[float, float, np.ndarray, dict[str, float], int]] = []
    for candidate_index in range(candidate_variants):
        variant_index = candidate_index % len(strokes)
        stroke = strokes[variant_index]
        amplitude = rng.uniform(0.85, 1.15) * scale
        jitter = np.asarray([rng.uniform(-0.14, 0.14) if value else 0.0 for value in stroke])
        target = center + stroke * amplitude + np.abs(stroke) * jitter
        for _ in range(gradient_steps):
            _, gradient = model.combined_gradient(target)
            peak = float(np.max(np.abs(gradient)))
            if peak < 1e-12:
                break
            target -= gradient / peak * gradient_step_ticks
            target = np.clip(target, low, high)
            # The wall-side neutral is a hard boundary: do not explore farther toward it.
            target[0] = max(target[0], neutral_anchor[0])
        target = np.rint(np.clip(target, low, high)).astype(int)
        target = np.clip(target, center - max_segment_ticks, center + max_segment_ticks)
        target = np.clip(target, neutral_anchor - neutral_envelope, neutral_anchor + neutral_envelope)
        if float(np.max(np.abs(target - center))) < 0.15 * float(np.max(np.abs(stroke))) * scale:
            continue
        risks, _ = model.combined_gradient(target)
        candidates.append((max(risks.values()), model.novelty(target), target, risks, variant_index))
    if not candidates:
        raise RuntimeError("no direction variant produced a meaningful local move")
    viable = [candidate for candidate in candidates if candidate[0] < reject_risk]
    if viable:
        # Expand the safe frontier: novelty wins, with a tiny seeded tie-breaker.
        peak_risk, novelty, target, risks, variant_index = max(viable, key=lambda candidate: candidate[1] + rng.random() * 1e-4)
    else:
        peak_risk, novelty, target, risks, variant_index = min(candidates, key=lambda candidate: candidate[0])
    if peak_risk >= reject_risk:
        print(f"warning: best gradient variant risk {peak_risk:.2f} exceeds reject threshold {reject_risk:.2f}")
    return target, risks["ground"], risks["high"], risks["obstacle"], variant_index, novelty


def action_plane_boundary_targets(
    anchor: np.ndarray, strokes: np.ndarray, low: np.ndarray, high: np.ndarray, margin: float
) -> list[np.ndarray]:
    """Project each supervised plane direction to a reachable bounded endpoint."""
    targets: list[np.ndarray] = []
    for stroke in strokes:
        positive_limits = []
        for joint in range(5):
            if stroke[joint] > 0:
                positive_limits.append((high[joint] - anchor[joint]) / stroke[joint])
            elif stroke[joint] < 0:
                positive_limits.append((low[joint] - anchor[joint]) / stroke[joint])
        distance = max(0.0, min(positive_limits, default=0.0)) * margin
        target = np.rint(anchor + stroke * distance).astype(int)
        target = np.clip(target, low, high)
        target[5] = anchor[5]
        targets.append(target)
    return targets


def boundary_step(
    center: np.ndarray, destination: np.ndarray, model: PenaltyModel, max_segment_ticks: int, direction_index: int
) -> tuple[np.ndarray, float, float, float, int, float]:
    delta = destination - center
    peak = max(float(np.max(np.abs(delta[:5]))), 1.0)
    target = np.rint(center + delta / peak * min(peak, max_segment_ticks)).astype(int)
    target[5] = center[5]
    risks, _ = model.combined_gradient(target)
    return target, risks["ground"], risks["high"], risks["obstacle"], 1000 + direction_index, model.novelty(target)


def propose_reverse_escape(
    rng: random.Random,
    center: np.ndarray,
    reverse_direction: np.ndarray,
    neutral_anchor: np.ndarray,
    neutral_envelope: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    model: PenaltyModel,
    candidate_count: int,
    max_segment_ticks: int,
    variation_fraction: float,
) -> tuple[np.ndarray, float, float, float, int, float]:
    """Choose a varied step opposite the measured failed displacement."""
    peak = float(np.max(np.abs(reverse_direction[:5])))
    if peak < 1:
        reverse_direction = neutral_anchor - center
        peak = max(float(np.max(np.abs(reverse_direction[:5]))), 1.0)
    base = reverse_direction / peak * max_segment_ticks
    candidates: list[tuple[float, float, np.ndarray, dict[str, float], int]] = []
    for variant in range(candidate_count):
        jitter = np.asarray([rng.uniform(-1, 1) * variation_fraction * max_segment_ticks for _ in range(6)])
        jitter[5] = 0
        target = np.rint(center + base + jitter).astype(int)
        target[5] = center[5]
        target = np.clip(target, low, high)
        target = np.clip(target, neutral_anchor - neutral_envelope, neutral_anchor + neutral_envelope)
        risks, _ = model.combined_gradient(target)
        candidates.append((max(risks.values()), model.novelty(target), target, risks, variant))
    risk, novelty, target, risks, variant = min(candidates, key=lambda item: item[0] - 0.08 * item[1])
    print(f"TRAPPED: reverse variation {variant} risk={risk:.2f} target={target.tolist()}")
    return target, risks["ground"], risks["high"], risks["obstacle"], -(variant + 1), novelty


def append_sample(path: Path, sample: Sample) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(asdict(sample), separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def append_event(path: Path, event: dict[str, object]) -> None:
    """Durably append a trial lifecycle event, including partial trials."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(event, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_samples(path: Path, model: PenaltyModel) -> int:
    if not path.exists():
        return 0
    loaded = 0
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            label = record["label"]
            measured = np.asarray(record["measured_raw"], dtype=int)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid training sample at {path}:{line_number}: {error}") from error
        if label not in {"safe", "ground", "high", "obstacle"} or measured.shape != (6,):
            raise ValueError(f"invalid training sample at {path}:{line_number}")
        model.add(measured, label)
        loaded += 1
    return loaded


def main(config: Config) -> None:
    if config.max_step_ticks < 1 or config.control_hz <= 0:
        raise ValueError("max-step-ticks and control-hz must be positive")
    anchor = load_anchor(config.policy, config.anchor_name)
    anchor[5] = config.gripper_hold_raw
    plane_low: np.ndarray | None = None
    plane_high: np.ndarray | None = None
    if config.supervised_trajectory_dir.exists():
        strokes, plane_low, plane_high, plane_explained = fit_action_plane(config.supervised_trajectory_dir, config.action_plane_directions)
        print(f"supervised 2-D action plane: {100 * plane_explained.sum():.1f}% variance, {len(strokes)} directions")
    else:
        strokes = STROKE_VARIANTS.copy()
        strokes[0] = np.asarray(config.stroke_delta_ticks, dtype=int)
    span = np.max(np.abs(strokes), axis=0)
    neutral_envelope = np.asarray(config.neutral_envelope_ticks, dtype=int)
    print(f"neutral anchor: {anchor.tolist()}")
    print("keys: SPACE=ground  TAB=too high  ENTER=obstacle  Q/ESC=stop")
    if not config.execute:
        print("dry run only; pass --execute after clearing the arena")
        return

    bus = FeetechBus(config.port)
    camera_root = config.output.parent / f"{config.output.stem}_frames"
    event_log = config.output.with_name(f"{config.output.stem}_events.jsonl")
    cameras = CameraRecorder(camera_root)
    rng = random.Random(config.seed)
    scale = config.initial_scale
    model = PenaltyModel(anchor, span, config.kernel_bandwidth)
    visual_model = OnlineVisualClearanceModel(config.visual_model)
    temporal_reward_model = TemporalVisualReward(config.temporal_visual_reward_model)
    advisor = GeminiDirectionalAdvisor(
        config.gemini_env_file,
        config.gemini_model,
        input_usd_per_million=config.gemini_input_usd_per_million,
        output_usd_per_million=config.gemini_output_usd_per_million,
    )
    advisor_worker = GeminiAdvisorWorker(advisor) if config.gemini_advisor and advisor.available else None
    loaded = load_samples(config.output, model)
    prior_loaded = sum(load_samples(path, model) for path in config.prior_penalty_samples if path != config.output)
    trial = loaded
    session_trials = 0
    if loaded:
        print(f"loaded {loaded} prior labels from {config.output}")
    if prior_loaded:
        print(f"loaded {prior_loaded} historical penalty labels for recovery gradients")
    print(f"Gemini advisor: {'ENABLED ' + config.gemini_model if advisor_worker is not None else 'DISABLED (no API key or flag off)'}")
    print(
        f"Modal temporal reward: {'ENABLED ' + str(config.temporal_visual_reward_model) if temporal_reward_model.available else 'DISABLED (ONNX artifact not downloaded)'}"
    )
    low = np.asarray([bus._read_register(i, ADDR_MIN_POSITION_LIMIT, 2) for i in bus.motor_ids])
    high = np.asarray([bus._read_register(i, ADDR_MAX_POSITION_LIMIT, 2) for i in bus.motor_ids])
    anchor = np.clip(anchor, low, high)
    action_low = low.copy()
    action_high = high.copy()
    if plane_low is not None and plane_high is not None:
        action_low = np.minimum(anchor, np.maximum(low, np.rint(plane_low).astype(int)))
        action_high = np.maximum(anchor, np.minimum(high, np.rint(plane_high).astype(int)))
        neutral_envelope = np.maximum(neutral_envelope, np.maximum(anchor - action_low, action_high - anchor))
        neutral_envelope[5] = 0
        print(f"action-plane bounds: low={action_low.tolist()} high={action_high.tolist()}")
    boundary_targets = action_plane_boundary_targets(anchor, strokes, action_low, action_high, config.boundary_margin)
    print(f"boundary coverage: {len(boundary_targets)} supervised-plane endpoints at {100 * config.boundary_margin:.0f}% reach")
    leader = FeetechBus(config.leader_port)
    leader_escape = LeaderEscape(leader, bus, config, low, high)
    active_trial: tuple[int, float] | None = None

    def checkpoint_interruption(reason: str) -> None:
        nonlocal active_trial
        if active_trial is None:
            return
        interrupted_trial, interrupted_started = active_trial
        interrupted_at = time.monotonic()
        measured = bus.read_positions(attempts=2)
        manifest = cameras.save_window(interrupted_trial, interrupted_started, interrupted_at, interrupted_at)
        append_event(
            event_log,
            {
                "event": "trial_interrupted",
                "timestamp": time.time(),
                "trial": interrupted_trial,
                "reason": reason,
                "measured_raw": measured,
                "visual_manifest": str(manifest),
            },
        )
        active_trial = None

    try:
        cameras.start()
        print(f"recording side + overhead visual sequences under {camera_root}")
        with RawKeyboard() as keyboard:
            print("Starting in 3 seconds. Keep hands outside the arena.")
            print("leader status: DISCONNECTED; B=connect during recovery, P=pause/resume")
            time.sleep(3)
            # Take ownership without allowing a stale stored goal to move the arm.
            current = bus.read_positions(attempts=2)
            bus.set_torque(False)
            bus.sync_write_goal(current)
            bus.set_torque(True)
            initialized_pose, initialized = settle_neutral(
                bus,
                anchor,
                low,
                high,
                config.max_step_ticks,
                config.control_hz,
                config.neutral_tolerance_ticks,
                config.neutral_attempts,
                config.neutral_correction_ticks,
                keyboard,
                leader_escape,
            )
            if not initialized:
                raise RuntimeError(f"neutral initialization failed; measured pose {initialized_pose.tolist()}")
            print("neutral initialization verified; exploration enabled")
            last_safe = initialized_pose.copy()
            current_center = initialized_pose.copy()
            consecutive_penalties = 0
            trapped = False
            reverse_direction = np.zeros(6, dtype=int)
            pending_gemini_guidance: dict[str, object] | None = None
            friction_veto_streak = 0
            latest_temporal_unsafe_probability = 0.0
            clearance_override_requested = False
            advisor_ignore_before_trial = 0
            boundary_index = loaded % len(boundary_targets)
            active_boundary_target: np.ndarray | None = None
            neutral_refresh_pending = False

            if key_label(keyboard.read()) == "quit":
                return

            while config.max_trials == 0 or session_trials < config.max_trials:
                if advisor_worker is not None and (advisor_result := advisor_worker.poll()) is not None:
                    advised_trial, advice, advisor_error = advisor_result
                    if advice is not None:
                        if advised_trial < advisor_ignore_before_trial:
                            print(
                                f"GEMINI trial {advised_trial}: stale after supervised intervention; "
                                f"ignored (freshness barrier={advisor_ignore_before_trial})"
                            )
                            continue
                        pending_gemini_guidance = advice
                        print(
                            f"GEMINI trial {advised_trial}: {advice.get('direction')} "
                            f"joints={advice.get('joint_delta_signs')} local_friction={advice.get('local_friction')} "
                            f"gemini_friction={advice.get('friction_risk')} "
                            f"visual={advice.get('visual_risk')} — {advice.get('reason')}"
                        )
                        usage = advice.get("gemini_usage")
                        if isinstance(usage, dict):
                            print(
                                f"GEMINI COST: request tokens={usage.get('input_tokens')} in + "
                                f"{usage.get('output_tokens')} out, request=${float(usage.get('request_cost_usd_paid_tier_estimate', 0)):.6f}, "
                                f"session total=${float(usage.get('session_cost_usd_paid_tier_estimate', 0)):.6f} "
                                "(paid-tier estimate; free-tier billing may be $0)"
                            )
                        append_event(
                            event_log,
                            {
                                "event": "gemini_directional_advice",
                                "timestamp": time.time(),
                                "trial": advised_trial,
                                "model": config.gemini_model,
                                "advice": advice,
                            },
                        )
                    else:
                        print(f"Gemini advisor warning for trial {advised_trial}: {advisor_error}")
                trial += 1
                session_trials += 1
                trial_started = time.monotonic() - 0.2
                trajectory_center = current_center.copy()
                if trapped:
                    target, ground_risk, high_risk, obstacle_risk, direction_variant, novelty = propose_reverse_escape(
                        rng,
                        current_center,
                        reverse_direction,
                        anchor,
                        neutral_envelope,
                        action_low,
                        action_high,
                        model,
                        config.candidate_variants,
                        config.max_segment_ticks,
                        config.reverse_variation_fraction,
                    )
                elif active_boundary_target is not None or (
                    config.boundary_explore_every > 0 and session_trials % config.boundary_explore_every == 0
                ):
                    if active_boundary_target is None:
                        active_boundary_target = boundary_targets[boundary_index].copy()
                        print(f"BOUNDARY OBJECTIVE {boundary_index + 1}/{len(boundary_targets)}: {active_boundary_target.tolist()}")
                    target, ground_risk, high_risk, obstacle_risk, direction_variant, novelty = boundary_step(
                        current_center, active_boundary_target, model, config.max_segment_ticks, boundary_index
                    )
                else:
                    target, ground_risk, high_risk, obstacle_risk, direction_variant, novelty = propose(
                        rng,
                        current_center,
                        anchor,
                        strokes,
                        action_low,
                        action_high,
                        scale,
                        model,
                        config.reject_risk,
                        config.candidate_variants,
                        config.gradient_steps,
                        config.gradient_step_ticks,
                        config.max_segment_ticks,
                        neutral_envelope,
                    )
                target[5] = config.gripper_hold_raw
                if pending_gemini_guidance is not None:
                    direction = pending_gemini_guidance.get("direction")
                    local_friction = pending_gemini_guidance.get("local_friction")
                    friction_risk = float(local_friction.get("risk", 0)) if isinstance(local_friction, dict) else 0.0
                    visual_risk_value = pending_gemini_guidance.get("visual_risk", 0)
                    visual_risk = float(visual_risk_value) if isinstance(visual_risk_value, (int, float)) else 0.0
                    friction_veto_streak = friction_veto_streak + 1 if friction_risk >= 0.55 else 0
                    confirmed_contact = (
                        visual_risk >= 0.65
                        or latest_temporal_unsafe_probability >= config.temporal_unsafe_threshold
                        or (friction_risk >= 0.70 and friction_veto_streak >= 2)
                    )
                    if direction == "up" and confirmed_contact:
                        target = last_safe.copy()
                        clearance_override_requested = True
                        print(
                            "GEMINI CLEARANCE HOLD: Cartesian lift mapping is not trusted at this posture; "
                            f"holding {target.tolist()} — press B and demonstrate a visible lift"
                        )
                    elif confirmed_contact:
                        target = last_safe.copy()
                        print(
                            f"FUSED CONTACT VETO: friction={friction_risk:.2f} streak={friction_veto_streak} "
                            f"gemini_visual={visual_risk:.2f} modal_visual={latest_temporal_unsafe_probability:.2f}; "
                            f"holding last safe waypoint {target.tolist()}"
                        )
                    pending_gemini_guidance = None
                print(
                    f"trial {trial} variant={direction_variant} scale={scale:.3f} "
                    f"novelty={novelty:.3f} risk(g={ground_risk:.2f},h={high_risk:.2f},o={obstacle_risk:.2f}) "
                    f"target={target.tolist()}"
                )
                append_event(
                    event_log,
                    {
                        "event": "trial_started",
                        "timestamp": time.time(),
                        "trial": trial,
                        "target_raw": target.tolist(),
                        "trajectory_center_raw": trajectory_center.tolist(),
                        "direction_variant": direction_variant,
                        "exploration_scale": scale,
                        "risks": {"ground": ground_risk, "high": high_risk, "obstacle": obstacle_risk},
                    },
                )
                active_trial = (trial, trial_started)
                event = move_bounded(bus, target, keyboard, config.max_step_ticks, config.control_hz, leader_escape=leader_escape)
                deadline = time.monotonic() + config.trial_seconds
                while event is None and time.monotonic() < deadline:
                    key = keyboard.read()
                    event = run_leader_override(keyboard, leader_escape, config.control_hz) if key in {"b", "B"} else key_label(key)
                    if event == "pause":
                        paused_at = time.monotonic()
                        event = wait_while_paused(keyboard)
                        deadline += time.monotonic() - paused_at
                    time.sleep(0.01)
                feedback_time = time.monotonic()
                measured = np.asarray(bus.read_positions(attempts=2), dtype=int)
                if event in {"quit", "leader_override"}:
                    manifest = cameras.save_window(trial, trial_started, time.monotonic(), feedback_time)
                    append_event(
                        event_log,
                        {
                            "event": "leader_override" if event == "leader_override" else "trial_interrupted",
                            "timestamp": time.time(),
                            "trial": trial,
                            "measured_raw": measured.tolist(),
                            "visual_manifest": str(manifest),
                        },
                    )
                    active_trial = None
                    if event == "leader_override":
                        current_center = measured.copy()
                        if (trapped or clearance_override_requested) and leader_escape.last_trace:
                            visual = train_from_manifest(manifest, feedback_time, "safe", visual_model)
                            prediction = visual["prediction_before_update"]
                            confidence = visual["confidence_before_update"]
                            if not isinstance(prediction, str) or not isinstance(confidence, (int, float)):
                                raise RuntimeError("visual model returned an invalid prediction")
                            sampled_trace = leader_escape.last_trace[::6]
                            for point in sampled_trace:
                                follower_raw = point["follower_raw"]
                                goal_raw = point["goal_raw"]
                                if not isinstance(follower_raw, list) or not isinstance(goal_raw, list):
                                    raise RuntimeError("leader escape trace contains invalid joint positions")
                                safe_pose = np.asarray(follower_raw, dtype=int)
                                model.add(safe_pose, "safe")
                                append_sample(
                                    config.output,
                                    Sample(
                                        time.time(),
                                        trial,
                                        "safe",
                                        [int(value) for value in goal_raw],
                                        safe_pose.tolist(),
                                        0.0,
                                        0.0,
                                        0.0,
                                        -1000,
                                        model.novelty(safe_pose),
                                        scale,
                                        str(manifest),
                                        prediction,
                                        float(confidence),
                                        visual["fork_tip"],
                                        trajectory_center.tolist(),
                                        measured.tolist(),
                                        0.0,
                                        1.0,
                                    ),
                                )
                            append_event(
                                event_log,
                                {
                                    "event": "trap_escape_demonstration",
                                    "timestamp": time.time(),
                                    "trial": trial,
                                    "points_60hz": leader_escape.last_trace,
                                    "learned_safe_points_10hz": len(sampled_trace),
                                    "visual_manifest": str(manifest),
                                },
                            )
                            last_safe = measured.copy()
                            consecutive_penalties = 0
                            trapped = False
                            clearance_override_requested = False
                            advisor_ignore_before_trial = trial + 1
                            print(
                                f"SUPERVISED CLEARANCE LEARNED: saved {len(leader_escape.last_trace)} control points, trained {len(sampled_trace)} safe poses"
                            )
                        print(f"LEADER OVERRIDE COMPLETE: discarded prior target; new center={measured.tolist()}")
                        continue
                    break
                label: Label = "safe" if event is None else event  # type: ignore[assignment]
                manifest = cameras.save_window(trial, trial_started, time.monotonic(), feedback_time)
                if temporal_reward_model.available:
                    latest_temporal_unsafe_probability = temporal_reward_model.unsafe_probability(
                        manifest, measured.astype(int).tolist(), target.astype(int).tolist()
                    )
                else:
                    latest_temporal_unsafe_probability = 0.0
                visual_reward = (
                    -1.0
                    if label != "safe"
                    else float(np.clip((config.temporal_unsafe_threshold - latest_temporal_unsafe_probability) / config.temporal_unsafe_threshold, -1, 1))
                )
                preview_prediction, preview_confidence = predict_from_manifest(manifest, feedback_time, visual_model)
                if label == "safe" and preview_prediction == "ground" and preview_confidence >= config.automatic_ground_confidence:
                    label = "ground"
                    visual_reward = -1.0
                    print(f"AUTO GROUND INTERLOCK: local vision predicted ground at {100 * preview_confidence:.1f}%; safe waypoint rejected")
                print(
                    f"TEMPORAL REWARD: unsafe={latest_temporal_unsafe_probability:.3f} reward={visual_reward:+.3f} "
                    f"source={'modal-onnx' if temporal_reward_model.available else 'unavailable'}"
                )
                append_event(
                    event_log,
                    {
                        "event": "feedback_recorded",
                        "timestamp": time.time(),
                        "trial": trial,
                        "label": label,
                        "measured_raw": measured.tolist(),
                        "visual_manifest": str(manifest),
                        "temporal_unsafe_probability": latest_temporal_unsafe_probability,
                        "visual_reward": visual_reward,
                    },
                )
                if advisor_worker is not None:
                    submitted = advisor_worker.submit(
                        trial,
                        manifest,
                        bus.read_telemetry(),
                        target.astype(int).tolist(),
                        label,
                    )
                    if not submitted:
                        print("Gemini advisor busy; skipped this trial to avoid a request backlog")
                model.add(measured, label)
                if label == "safe":
                    if trapped:
                        print("TRAPPED CLEARED: reverse variation marked safe; normal exploration restored")
                    consecutive_penalties = 0
                    trapped = False
                    scale = min(config.maximum_scale, scale * 1.02)
                    last_safe = measured.copy()
                    current_center = measured.copy()
                    recovery = measured.copy()
                    recovery_event = None
                    print(f"trajectory extended from safe waypoint {current_center.tolist()}")
                    if active_boundary_target is not None and int(np.max(np.abs(current_center - active_boundary_target))) <= config.boundary_arrival_ticks:
                        print(f"BOUNDARY REACHED {boundary_index + 1}/{len(boundary_targets)} at {current_center.tolist()}")
                        boundary_index = (boundary_index + 1) % len(boundary_targets)
                        active_boundary_target = None
                else:
                    consecutive_penalties += 1
                    reverse_direction = trajectory_center - measured
                    reverse_direction[5] = 0
                    if consecutive_penalties >= config.trapped_after_penalties:
                        trapped = True
                        print(f"TRAPPED DETECTED after {consecutive_penalties} consecutive penalties; reverse direction={reverse_direction.tolist()}")
                    scale = max(config.minimum_scale, scale * 0.72)
                    if active_boundary_target is not None:
                        print(f"BOUNDARY ABANDONED after {label}; advancing to the next endpoint")
                        boundary_index = (boundary_index + 1) % len(boundary_targets)
                        active_boundary_target = None
                    if label in {"ground", "high"}:
                        correction_ticks = min(config.max_segment_ticks, config.penalty_correction_ticks * consecutive_penalties)
                        learned_correction = model.learned_correction(measured, label, correction_ticks)
                        if learned_correction is None:
                            recovery = measured + np.clip(last_safe - measured, -correction_ticks, correction_ticks)
                            correction_source = "bounded-last-safe fallback"
                        else:
                            recovery = np.rint(measured + learned_correction).astype(int)
                            correction_source = "learned unsafe-to-safe gradient"
                        recovery = np.clip(recovery, action_low, action_high)
                        recovery[5] = config.gripper_hold_raw
                        print(
                            f"{label.upper()} CORRECTION: step={correction_ticks} source={correction_source} "
                            f"target={recovery.tolist()} repeated={consecutive_penalties}"
                        )
                        recovery_event = move_bounded(
                            bus,
                            recovery,
                            keyboard,
                            config.ground_escape_step_ticks,
                            config.control_hz,
                            accept_penalties=False,
                            leader_escape=leader_escape,
                        )
                        if recovery_event == "leader_override":
                            recovery = np.asarray(bus.read_positions(attempts=2), dtype=int)
                            current_center = recovery.copy()
                            print(f"LEADER OVERRIDE COMPLETE: automatic {label} correction canceled at {recovery.tolist()}")
                        elif recovery_event != "quit":
                            current_center = recovery.copy()
                            scale = config.minimum_scale
                            print(f"{label} local correction completed at {recovery.tolist()}; awaiting next safety label")
                    else:
                        correction_ticks = min(config.max_segment_ticks, config.penalty_correction_ticks * consecutive_penalties)
                        recovery = measured + np.clip(trajectory_center - measured, -correction_ticks, correction_ticks)
                        recovery = np.clip(recovery, action_low, action_high)
                        recovery[5] = config.gripper_hold_raw
                        print(f"OBSTACLE: reversing recent motion by at most {correction_ticks} ticks to {recovery.tolist()}")
                        recovery_event = move_bounded(
                            bus,
                            recovery,
                            keyboard,
                            config.max_step_ticks,
                            config.control_hz,
                            accept_penalties=False,
                            leader_escape=leader_escape,
                        )
                        if recovery_event == "leader_override":
                            recovery = np.asarray(bus.read_positions(attempts=2), dtype=int)
                            print(f"LEADER OVERRIDE COMPLETE: automatic retreat canceled at {recovery.tolist()}")
                        current_center = recovery.copy()
                # Neutral is an episode boundary; within an episode we branch from the
                # latest safe waypoint and only backtrack one failed segment.
                if recovery_event == "quit":
                    break
                time.sleep(0.15)
                visual = train_from_manifest(manifest, feedback_time, label, visual_model)
                prediction = visual["prediction_before_update"]
                confidence = visual["confidence_before_update"]
                if not isinstance(prediction, str) or not isinstance(confidence, (int, float)):
                    raise RuntimeError("visual model returned an invalid prediction")
                print(f"visual before update: {prediction} ({100 * confidence:.1f}%)")
                append_sample(
                    config.output,
                    Sample(
                        time.time(),
                        trial,
                        label,
                        target.tolist(),
                        measured.tolist(),
                        ground_risk,
                        high_risk,
                        obstacle_risk,
                        direction_variant,
                        novelty,
                        scale,
                        str(manifest),
                        prediction,
                        float(confidence),
                        visual["fork_tip"],
                        trajectory_center.tolist(),
                        recovery.tolist(),
                        latest_temporal_unsafe_probability,
                        visual_reward,
                    ),
                )
                append_event(
                    event_log,
                    {
                        "event": "trial_completed",
                        "timestamp": time.time(),
                        "trial": trial,
                        "recovery_raw": recovery.tolist(),
                    },
                )
                active_trial = None
                if config.neutral_refresh_trials > 0 and session_trials % config.neutral_refresh_trials == 0:
                    neutral_refresh_pending = True
                    if active_boundary_target is not None:
                        print("periodic neutral refresh deferred until boundary objective completes or is abandoned")
                if neutral_refresh_pending and active_boundary_target is None:
                    refreshed_pose, refreshed = settle_neutral(
                        bus,
                        anchor,
                        low,
                        high,
                        config.max_step_ticks,
                        config.control_hz,
                        config.neutral_tolerance_ticks,
                        config.neutral_attempts,
                        config.neutral_correction_ticks,
                        keyboard,
                        leader_escape,
                    )
                    if not refreshed:
                        raise RuntimeError(f"periodic neutral refresh failed at {refreshed_pose.tolist()}")
                    current_center = refreshed_pose.copy()
                    last_safe = refreshed_pose.copy()
                    scale = config.initial_scale
                    neutral_refresh_pending = False
                    print(f"periodic neutral refresh verified at {refreshed_pose.tolist()}")
    except KeyboardInterrupt:
        checkpoint_interruption("keyboard_interrupt")
        print("\nInterrupted; returning to neutral")
    except Exception:
        checkpoint_interruption("exception")
        raise
    finally:
        try:
            final_pose, final_ok = settle_neutral(
                bus,
                anchor,
                low,
                high,
                config.max_step_ticks,
                config.control_hz,
                config.neutral_tolerance_ticks,
                config.neutral_attempts,
                config.neutral_correction_ticks,
                leader_escape=leader_escape,
            )
            print(f"holding measured neutral: {final_pose.tolist()} verified={final_ok}")
        finally:
            cameras.close()
            leader.set_torque(False)
            leader.close()
            bus.close()
