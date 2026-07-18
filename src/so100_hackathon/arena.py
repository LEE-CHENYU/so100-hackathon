"""Camera-only perception and reward state machine for two-arm table soccer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    area: float


@dataclass(frozen=True)
class ArenaGeometry:
    play_x_min: float = 0.10
    play_x_max: float = 0.95
    play_y_min: float = 0.15
    play_y_max: float = 0.95
    goal_x: float = 0.22
    goal_y_min: float = 0.25
    goal_y_max: float = 0.75


@dataclass(frozen=True)
class TrackerConfig:
    attack_direction: int = -1
    hsv_low: tuple[int, int, int] = (35, 60, 45)
    hsv_high: tuple[int, int, int] = (90, 255, 255)
    min_area_px: float = 250.0
    min_toward_speed: float = 0.04
    min_return_speed: float = 0.03
    min_travel: float = 0.03
    timeout_s: float = 5.0


class Outcome(StrEnum):
    WAITING = "waiting"
    IN_PLAY = "in_play"
    ATTACKER_WIN = "attacker_win"
    GOALKEEPER_WIN = "goalkeeper_win"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class EpisodeUpdate:
    outcome: Outcome
    detection: Detection | None
    velocity_x: float
    attacker_reward: float
    goalkeeper_reward: float


def detect_largest_blob(frame_bgr: np.ndarray, config: TrackerConfig) -> Detection | None:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(config.hsv_low), np.array(config.hsv_high))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < config.min_area_px:
        return None
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    height, width = frame_bgr.shape[:2]
    return Detection(
        x=float(moments["m10"] / moments["m00"]) / width,
        y=float(moments["m01"] / moments["m00"]) / height,
        area=area,
    )


class EpisodeTracker:
    def __init__(self, geometry: ArenaGeometry, config: TrackerConfig) -> None:
        self.geometry = geometry
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.outcome = Outcome.WAITING
        self.started_at: float | None = None
        self.previous: tuple[float, Detection] | None = None
        self.origin_x: float | None = None
        self.max_progress_x: float | None = None
        self.saw_toward_motion = False

    def update(self, timestamp: float, detection: Detection | None) -> EpisodeUpdate:
        if detection is not None and not (
            self.geometry.play_x_min <= detection.x <= self.geometry.play_x_max
            and self.geometry.play_y_min <= detection.y <= self.geometry.play_y_max
        ):
            detection = None
        velocity_x = 0.0
        if detection is not None and self.previous is not None:
            previous_time, previous_detection = self.previous
            dt = timestamp - previous_time
            if dt > 0:
                velocity_x = (detection.x - previous_detection.x) / dt
        if detection is not None:
            self.previous = (timestamp, detection)
            if self.origin_x is None:
                self.origin_x = detection.x
            progress_x = self.config.attack_direction * detection.x
            self.max_progress_x = progress_x if self.max_progress_x is None else max(self.max_progress_x, progress_x)

        if self.outcome in {Outcome.ATTACKER_WIN, Outcome.GOALKEEPER_WIN, Outcome.TIMEOUT}:
            return self._result(detection, velocity_x)

        toward_travel = (
            detection is not None
            and self.origin_x is not None
            and self.config.attack_direction * (detection.x - self.origin_x) >= self.config.min_travel
        )
        toward_velocity = self.config.attack_direction * velocity_x
        if toward_travel and toward_velocity >= self.config.min_toward_speed:
            self.saw_toward_motion = True
            if self.started_at is None:
                self.started_at = timestamp
            self.outcome = Outcome.IN_PLAY

        if detection is not None and self.saw_toward_motion:
            in_corridor = self.geometry.goal_y_min <= detection.y <= self.geometry.goal_y_max
            crossed_goal = self.config.attack_direction * (detection.x - self.geometry.goal_x) >= 0
            return_travel = (
                self.max_progress_x is not None and self.max_progress_x - self.config.attack_direction * detection.x >= self.config.min_travel
            )
            if crossed_goal and in_corridor:
                self.outcome = Outcome.ATTACKER_WIN
            elif return_travel and toward_velocity <= -self.config.min_return_speed:
                self.outcome = Outcome.GOALKEEPER_WIN

        if self.started_at is not None and timestamp - self.started_at >= self.config.timeout_s:
            self.outcome = Outcome.TIMEOUT
        return self._result(detection, velocity_x)

    def _result(self, detection: Detection | None, velocity_x: float) -> EpisodeUpdate:
        attacker_reward = 1.0 if self.outcome == Outcome.ATTACKER_WIN else 0.0
        goalkeeper_reward = 1.0 if self.outcome == Outcome.GOALKEEPER_WIN else 0.0
        if self.outcome == Outcome.TIMEOUT:
            attacker_reward = goalkeeper_reward = -0.1
        return EpisodeUpdate(self.outcome, detection, velocity_x, attacker_reward, goalkeeper_reward)
