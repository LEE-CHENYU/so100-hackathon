import cv2
import numpy as np

from so100_hackathon.arena import ArenaGeometry, Detection, EpisodeTracker, Outcome, TrackerConfig, detect_largest_blob


def test_detect_largest_green_blob() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.rectangle(frame, (80, 30), (120, 70), (0, 255, 0), -1)
    detection = detect_largest_blob(frame, TrackerConfig(min_area_px=100.0))
    assert detection is not None
    assert 0.49 < detection.x < 0.51
    assert 0.49 < detection.y < 0.51


def test_attacker_scores_on_goal_crossing() -> None:
    tracker = EpisodeTracker(ArenaGeometry(goal_x=0.8), TrackerConfig(attack_direction=1, min_toward_speed=0.01))
    tracker.update(0.0, Detection(0.2, 0.5, 500.0))
    tracker.update(1.0, Detection(0.5, 0.5, 500.0))
    result = tracker.update(2.0, Detection(0.85, 0.5, 500.0))
    assert result.outcome == Outcome.ATTACKER_WIN
    assert result.attacker_reward == 1.0


def test_goalkeeper_scores_on_return() -> None:
    tracker = EpisodeTracker(ArenaGeometry(goal_x=0.8), TrackerConfig(attack_direction=1, min_toward_speed=0.01, min_return_speed=0.01))
    tracker.update(0.0, Detection(0.2, 0.5, 500.0))
    tracker.update(1.0, Detection(0.6, 0.5, 500.0))
    result = tracker.update(2.0, Detection(0.4, 0.5, 500.0))
    assert result.outcome == Outcome.GOALKEEPER_WIN
    assert result.goalkeeper_reward == 1.0


def test_detection_outside_playfield_is_ignored() -> None:
    tracker = EpisodeTracker(ArenaGeometry(play_y_min=0.2), TrackerConfig(min_toward_speed=0.01))
    result = tracker.update(0.0, Detection(0.5, 0.05, 500.0))
    assert result.detection is None
    assert result.outcome == Outcome.WAITING


def test_detection_at_left_edge_is_ignored() -> None:
    tracker = EpisodeTracker(ArenaGeometry(play_x_min=0.1), TrackerConfig())
    result = tracker.update(0.0, Detection(0.02, 0.5, 500.0))
    assert result.detection is None


def test_centroid_jitter_does_not_start_episode() -> None:
    tracker = EpisodeTracker(ArenaGeometry(), TrackerConfig(attack_direction=1, min_toward_speed=0.01, min_travel=0.03))
    tracker.update(0.0, Detection(0.5, 0.5, 500.0))
    tracker.update(0.01, Detection(0.501, 0.5, 500.0))
    result = tracker.update(0.02, Detection(0.499, 0.5, 500.0))
    assert result.outcome == Outcome.WAITING


def test_right_to_left_attack_scores_at_left_goal() -> None:
    tracker = EpisodeTracker(ArenaGeometry(goal_x=0.22), TrackerConfig(attack_direction=-1, min_toward_speed=0.01))
    tracker.update(0.0, Detection(0.9, 0.5, 500.0))
    tracker.update(1.0, Detection(0.5, 0.5, 500.0))
    result = tracker.update(2.0, Detection(0.2, 0.5, 500.0))
    assert result.outcome == Outcome.ATTACKER_WIN
