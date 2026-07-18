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

from so100_hackathon.cameras import _cameras_in_opencv_order
from so100_hackathon.feetech import ADDR_MAX_POSITION_LIMIT, ADDR_MIN_POSITION_LIMIT, FeetechBus
from so100_hackathon.visual_clearance import OnlineVisualClearanceModel, train_from_manifest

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
    policy: Path = Path("learned/white_clearance_policy_v1.json")
    anchor_name: str = "white_neutral_low_clearance"
    output: Path = Path("learned/white_active_clearance_samples_v3.jsonl")
    visual_model: Path = Path("learned/white_visual_clearance_model_v1.json")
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
    ground_escape_delta_ticks: tuple[int, int, int, int, int, int] = (0, -120, 100, 0, 0, 0)
    ground_escape_step_ticks: int = 5
    kernel_bandwidth: float = 0.22
    reject_risk: float = 0.58
    candidate_variants: int = 24
    gradient_steps: int = 4
    gradient_step_ticks: float = 18.0
    neutral_tolerance_ticks: int = 55
    neutral_attempts: int = 8
    neutral_correction_ticks: int = 24
    leader_max_delta_ticks: tuple[int, int, int, int, int, int] = (240, 800, 800, 320, 320, 0)
    leader_max_step_ticks: int = 8
    trapped_after_penalties: int = 2
    reverse_variation_fraction: float = 0.22


class LeaderEscape:
    """Single-writer leader clutch used only by the trainer's recovery loops."""

    def __init__(self, leader: FeetechBus, follower: FeetechBus, config: Config, low: np.ndarray, high: np.ndarray) -> None:
        self.leader = leader
        self.follower = follower
        self.max_delta = np.asarray(config.leader_max_delta_ticks, dtype=float)
        self.max_step = config.leader_max_step_ticks
        self.low = low
        self.high = high
        self.connected = False
        self.leader_origin = np.zeros(6)
        self.follower_origin = np.zeros(6)
        self.follower_goal = np.zeros(6)
        self.leader.set_torque(False)

    def toggle(self) -> None:
        self.connected = not self.connected
        if self.connected:
            self.leader_origin = np.asarray(self.leader.read_positions(attempts=2), dtype=float)
            self.follower_origin = np.asarray(self.follower.read_positions(attempts=2), dtype=float)
            self.follower_goal = self.follower_origin.copy()
            print("LEADER CONNECTED: automatic recovery paused; joints 1-5 enabled, gripper locked")
        else:
            print("LEADER DISCONNECTED: follower holding; automatic neutral recovery resumed")

    def step(self) -> None:
        leader_now = np.asarray(self.leader.read_positions(attempts=2), dtype=float)
        delta = np.clip(leader_now - self.leader_origin, -self.max_delta, self.max_delta)
        target = np.clip(self.follower_origin + delta, self.low, self.high)
        target[5] = self.follower_origin[5]
        self.follower_goal += np.clip(target - self.follower_goal, -self.max_step, self.max_step)
        self.follower.sync_write_goal(np.rint(self.follower_goal).astype(int).tolist())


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
    strokes = STROKE_VARIANTS.copy()
    strokes[0] = np.asarray(config.stroke_delta_ticks, dtype=int)
    span = np.max(np.abs(strokes), axis=0)
    neutral_envelope = np.asarray(config.neutral_envelope_ticks, dtype=int)
    ground_escape_delta = np.asarray(config.ground_escape_delta_ticks, dtype=int)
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
    loaded = load_samples(config.output, model)
    trial = loaded
    session_trials = 0
    if loaded:
        print(f"loaded {loaded} prior labels from {config.output}")
    low = np.asarray([bus._read_register(i, ADDR_MIN_POSITION_LIMIT, 2) for i in bus.motor_ids])
    high = np.asarray([bus._read_register(i, ADDR_MAX_POSITION_LIMIT, 2) for i in bus.motor_ids])
    anchor = np.clip(anchor, low, high)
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

            if key_label(keyboard.read()) == "quit":
                return

            while config.max_trials == 0 or session_trials < config.max_trials:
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
                        low,
                        high,
                        model,
                        config.candidate_variants,
                        config.max_segment_ticks,
                        config.reverse_variation_fraction,
                    )
                else:
                    target, ground_risk, high_risk, obstacle_risk, direction_variant, novelty = propose(
                        rng,
                        current_center,
                        anchor,
                        strokes,
                        low,
                        high,
                        scale,
                        model,
                        config.reject_risk,
                        config.candidate_variants,
                        config.gradient_steps,
                        config.gradient_step_ticks,
                        config.max_segment_ticks,
                        neutral_envelope,
                    )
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
                        print(f"LEADER OVERRIDE COMPLETE: discarded prior target; new center={measured.tolist()}")
                        continue
                    break
                label: Label = "safe" if event is None else event  # type: ignore[assignment]
                manifest = cameras.save_window(trial, trial_started, time.monotonic(), feedback_time)
                append_event(
                    event_log,
                    {
                        "event": "feedback_recorded",
                        "timestamp": time.time(),
                        "trial": trial,
                        "label": label,
                        "measured_raw": measured.tolist(),
                        "visual_manifest": str(manifest),
                    },
                )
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
                else:
                    consecutive_penalties += 1
                    reverse_direction = trajectory_center - measured
                    reverse_direction[5] = 0
                    if consecutive_penalties >= config.trapped_after_penalties:
                        trapped = True
                        print(f"TRAPPED DETECTED after {consecutive_penalties} consecutive penalties; reverse direction={reverse_direction.tolist()}")
                    scale = max(config.minimum_scale, scale * 0.72)
                    if label == "ground":
                        escape = np.clip(measured + ground_escape_delta, low, high)
                        print(f"GROUND: lifting clear first via {escape.tolist()}")
                        recovery_event = move_bounded(
                            bus,
                            escape,
                            keyboard,
                            config.ground_escape_step_ticks,
                            config.control_hz,
                            accept_penalties=False,
                            leader_escape=leader_escape,
                        )
                        if recovery_event == "leader_override":
                            recovery = np.asarray(bus.read_positions(attempts=2), dtype=int)
                            current_center = recovery.copy()
                            print(f"LEADER OVERRIDE COMPLETE: automatic ground recovery canceled at {recovery.tolist()}")
                        elif recovery_event != "quit":
                            recovery, recovered = settle_neutral(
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
                            if not recovered:
                                raise RuntimeError(f"ground escape reached lift pose but neutral recovery failed at {recovery.tolist()}")
                            last_safe = recovery.copy()
                            current_center = recovery.copy()
                            scale = config.minimum_scale
                            print(f"ground recovery verified at neutral {recovery.tolist()}")
                        else:
                            recovery = escape.copy()
                    else:
                        recovery = last_safe.copy()
                        print(f"PENALTY {label}: retreating one segment to {recovery.tolist()}")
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
