"""Run the camera-only table-soccer tracker without connecting either arm."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import cv2
import tyro

from so100_hackathon.arena import ArenaGeometry, EpisodeTracker, Outcome, TrackerConfig, detect_largest_blob


@dataclass
class ArenaTrackerConfig:
    camera: int = 0
    geometry: ArenaGeometry = field(default_factory=ArenaGeometry)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    show: bool = True


def main(config: ArenaTrackerConfig) -> None:
    capture = cv2.VideoCapture(config.camera)
    if not capture.isOpened():
        raise SystemExit(f"camera {config.camera} failed to open")
    episode = EpisodeTracker(config.geometry, config.tracker)
    print("camera-only tracker running; press r to reset, q to quit", flush=True)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise SystemExit("camera stopped delivering frames")
            now = time.monotonic()
            detection = detect_largest_blob(frame, config.tracker)
            update = episode.update(now, detection)
            print(json.dumps(asdict(update), default=str), flush=True)
            if config.show:
                height, width = frame.shape[:2]
                goal_x = int(config.geometry.goal_x * width)
                cv2.line(
                    frame, (goal_x, int(config.geometry.goal_y_min * height)), (goal_x, int(config.geometry.goal_y_max * height)), (0, 0, 255), 2
                )
                if detection is not None:
                    cv2.circle(frame, (int(detection.x * width), int(detection.y * height)), 8, (255, 0, 0), 2)
                cv2.putText(frame, update.outcome.value, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow("SO-101 self-play arena", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") or update.outcome not in {Outcome.WAITING, Outcome.IN_PLAY}:
                    episode.reset()
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main(tyro.cli(ArenaTrackerConfig))
