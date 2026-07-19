"""Guide a follower from an uncalibrated leader using relative joint deltas."""

from __future__ import annotations

import json
import os
import select
import signal
import sys
import termios
import time
import tty
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TextIO

import numpy as np

from so100_hackathon.apis.active_clearance_trainer import CameraRecorder
from so100_hackathon.feetech import ADDR_MAX_POSITION_LIMIT, ADDR_MIN_POSITION_LIMIT, ADDR_TORQUE_ENABLE, FeetechBus


class RawKeyboard:
    def __enter__(self) -> RawKeyboard:
        if not sys.stdin.isatty():
            raise RuntimeError("relative leader guide requires an interactive terminal")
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


def enable_follower_transactionally(bus: FeetechBus, attempts: int = 5) -> None:
    motor_order = [3, *[motor_id for motor_id in bus.motor_ids if motor_id != 3]]
    try:
        for motor_id in motor_order:
            for attempt in range(attempts):
                try:
                    bus._write_register(motor_id, ADDR_TORQUE_ENABLE, 1, 1)
                    time.sleep(0.12)
                    break
                except RuntimeError:
                    if attempt + 1 == attempts:
                        raise
                    time.sleep(0.05)
    except RuntimeError:
        for motor_id in motor_order:
            with suppress(RuntimeError):
                bus._write_register(motor_id, ADDR_TORQUE_ENABLE, 0, 1)
        raise


@dataclass
class Config:
    leader_port: str = "/dev/cu.usbmodem5C4C1263471"
    follower_port: str = "/dev/cu.usbmodem5C4C1264891"
    gripper_hold_raw: int = 822
    gain: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    # Joint order: shoulder pan, shoulder lift, elbow flex, wrist flex,
    # wrist roll, gripper.  Vertical escape joints need substantially more
    # authority than lateral/wrist joints; the gripper remains locked by gain.
    max_delta_ticks: tuple[int, int, int, int, int, int] = (4095, 4095, 4095, 4095, 4095, 0)
    max_step_ticks: int = 8
    control_hz: float = 60.0
    output: Path = Path("learned/supervised_relative_trajectories")


def main(config: Config) -> None:
    leader = FeetechBus(config.leader_port)
    follower = FeetechBus(config.follower_port)
    cameras = CameraRecorder(config.output / "frames", fps=10.0, buffer_seconds=30.0)
    running = True
    session_ready = False
    cameras_started = False
    recording_stream: TextIO | None = None
    recording_started = 0.0
    recording_episode = 0
    recording_points = 0

    def finish_recording(reason: str) -> None:
        nonlocal recording_stream
        if recording_stream is None:
            return
        ended = time.monotonic()
        recording_stream.write(json.dumps({"event": "episode_end", "reason": reason, "timestamp": time.time()}) + "\n")
        recording_stream.flush()
        os.fsync(recording_stream.fileno())
        recording_stream.close()
        manifest = cameras.save_window(recording_episode, recording_started, ended, ended)
        print(f"RECORDED episode {recording_episode}: {recording_points} points, visuals={manifest}")
        recording_stream = None

    def stop(_signal: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        config.output.mkdir(parents=True, exist_ok=True)
        leader.set_torque(False)
        leader_origin = np.asarray(leader.read_positions(attempts=2), dtype=float)
        follower_origin = np.asarray(follower.read_positions(attempts=2), dtype=float)
        follower_goal = follower_origin.copy()
        gain = np.asarray(config.gain, dtype=float)
        max_delta = np.asarray(config.max_delta_ticks, dtype=float)
        low = np.asarray([follower._read_register(i, ADDR_MIN_POSITION_LIMIT, 2) for i in follower.motor_ids])
        high = np.asarray([follower._read_register(i, ADDR_MAX_POSITION_LIMIT, 2) for i in follower.motor_ids])
        follower_origin = np.clip(follower_origin, low, high)
        follower_origin[5] = config.gripper_hold_raw
        follower_goal = follower_origin.copy()
        follower.sync_write_goal(np.rint(follower_origin).astype(int).tolist())
        enable_follower_transactionally(follower)
        cameras.start()
        cameras_started = True
        session_ready = True
        print(f"leader zero:   {leader_origin.astype(int).tolist()}")
        print(f"follower zero: {follower_origin.astype(int).tolist()}")
        print("relative guide CONNECTED; R=start/stop episode, B=disconnect/reconnect, Ctrl-C=save and stop")
        connected = True
        previous_report = time.monotonic()
        with RawKeyboard() as keyboard:
            while running:
                key = keyboard.read()
                if key is not None and key.lower() == "r":
                    if recording_stream is None:
                        recording_episode = int(time.time() * 1000)
                        recording_started = time.monotonic() - 0.2
                        recording_points = 0
                        path = config.output / f"episode_{recording_episode}.jsonl"
                        recording_stream = path.open("a", buffering=1)
                        recording_stream.write(
                            json.dumps(
                                {
                                    "event": "episode_start",
                                    "timestamp": time.time(),
                                    "leader_origin_raw": leader_origin.astype(int).tolist(),
                                    "follower_origin_raw": follower_origin.astype(int).tolist(),
                                }
                            )
                            + "\n"
                        )
                        print(f"RECORDING episode {recording_episode}; perform one supervised trajectory, then press R")
                    else:
                        finish_recording("operator_stop")
                if key is not None and key.lower() == "b":
                    connected = not connected
                    if connected:
                        leader_origin = np.asarray(leader.read_positions(attempts=2), dtype=float)
                        follower_origin = follower_goal.copy()
                        print("CONNECTED: current poses re-zeroed; leader motion enabled")
                    else:
                        print("DISCONNECTED: follower holding its current goal")

                if connected:
                    leader_now = np.asarray(leader.read_positions(attempts=2), dtype=float)
                    delta = np.clip(leader_now - leader_origin, -max_delta, max_delta)
                    target = np.clip(follower_origin + gain * delta, low, high)
                    target[5] = config.gripper_hold_raw
                    follower_goal += np.clip(target - follower_goal, -config.max_step_ticks, config.max_step_ticks)
                    follower.sync_write_goal(np.rint(follower_goal).astype(int).tolist())
                    if recording_stream is not None:
                        follower_now = follower.read_positions(attempts=2)
                        recording_stream.write(
                            json.dumps(
                                {
                                    "event": "point",
                                    "timestamp": time.time(),
                                    "elapsed": time.monotonic() - recording_started,
                                    "leader_raw": leader_now.astype(int).tolist(),
                                    "follower_raw": follower_now,
                                    "goal_raw": np.rint(follower_goal).astype(int).tolist(),
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        recording_points += 1
                        if recording_points % 30 == 0:
                            recording_stream.flush()
                            os.fsync(recording_stream.fileno())
                    if time.monotonic() - previous_report >= 1:
                        print(f"leader delta={np.rint(delta).astype(int).tolist()} follower goal={np.rint(follower_goal).astype(int).tolist()}")
                        previous_report = time.monotonic()
                time.sleep(1 / config.control_hz)
    finally:
        try:
            finish_recording("session_stop")
            leader.set_torque(False)
        finally:
            if cameras_started:
                cameras.close()
            if not session_ready:
                for motor_id in follower.motor_ids:
                    with suppress(RuntimeError):
                        follower._write_register(motor_id, ADDR_TORQUE_ENABLE, 0, 1)
            leader.close()
            follower.close()
