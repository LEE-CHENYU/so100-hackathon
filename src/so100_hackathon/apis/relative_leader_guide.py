"""Guide a follower from an uncalibrated leader using relative joint deltas."""

from __future__ import annotations

import os
import select
import signal
import sys
import termios
import time
import tty
from dataclasses import dataclass
from types import TracebackType

import numpy as np

from so100_hackathon.feetech import ADDR_MAX_POSITION_LIMIT, ADDR_MIN_POSITION_LIMIT, FeetechBus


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


@dataclass
class Config:
    leader_port: str = "/dev/cu.usbmodem5C4C1263471"
    follower_port: str = "/dev/cu.usbmodem5C4C1264891"
    gain: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    # Joint order: shoulder pan, shoulder lift, elbow flex, wrist flex,
    # wrist roll, gripper.  Vertical escape joints need substantially more
    # authority than lateral/wrist joints; the gripper remains locked by gain.
    max_delta_ticks: tuple[int, int, int, int, int, int] = (240, 800, 800, 320, 320, 0)
    max_step_ticks: int = 8
    control_hz: float = 60.0


def main(config: Config) -> None:
    leader = FeetechBus(config.leader_port)
    follower = FeetechBus(config.follower_port)
    running = True

    def stop(_signal: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        leader.set_torque(False)
        leader_origin = np.asarray(leader.read_positions(attempts=2), dtype=float)
        follower_origin = np.asarray(follower.read_positions(attempts=2), dtype=float)
        follower_goal = follower_origin.copy()
        gain = np.asarray(config.gain, dtype=float)
        max_delta = np.asarray(config.max_delta_ticks, dtype=float)
        low = np.asarray([follower._read_register(i, ADDR_MIN_POSITION_LIMIT, 2) for i in follower.motor_ids])
        high = np.asarray([follower._read_register(i, ADDR_MAX_POSITION_LIMIT, 2) for i in follower.motor_ids])
        follower.sync_write_goal(np.rint(follower_origin).astype(int).tolist())
        follower.set_torque(True)
        print(f"leader zero:   {leader_origin.astype(int).tolist()}")
        print(f"follower zero: {follower_origin.astype(int).tolist()}")
        print("relative guide CONNECTED; B=disconnect/reconnect, Ctrl-C=hold and stop")
        connected = True
        previous_report = time.monotonic()
        with RawKeyboard() as keyboard:
            while running:
                key = keyboard.read()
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
                    follower_goal += np.clip(target - follower_goal, -config.max_step_ticks, config.max_step_ticks)
                    follower.sync_write_goal(np.rint(follower_goal).astype(int).tolist())
                    if time.monotonic() - previous_report >= 1:
                        print(f"leader delta={np.rint(delta).astype(int).tolist()} follower goal={np.rint(follower_goal).astype(int).tolist()}")
                        previous_report = time.monotonic()
                time.sleep(1 / config.control_hz)
    finally:
        try:
            leader.set_torque(False)
        finally:
            leader.close()
            follower.close()
