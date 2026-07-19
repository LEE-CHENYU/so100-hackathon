"""Online visual fork-tip and clearance model for active SO-101 training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LABELS = ("safe", "ground", "high", "obstacle")


@dataclass
class TipDetection:
    found: bool
    x: float
    y: float
    width: float
    height: float
    confidence: float

    def features(self) -> list[float]:
        return [float(self.found), self.x, self.y, self.width, self.height, self.confidence]


def detect_fork_tip(image: np.ndarray, camera: str) -> TipDetection:
    """Locate a dark elongated fork component over the green arena."""
    height, width = image.shape[:2]
    if camera == "side":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 130)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 25, minLineLength=35, maxLineGap=12)
        endpoints: list[tuple[int, int]] = []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                midpoint_x, midpoint_y = (x1 + x2) / 2, (y1 + y2) / 2
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                if 0.55 * width < midpoint_x < 0.78 * width and 0.22 * height < midpoint_y < 0.72 * height and dy > 1.1 * dx:
                    endpoints.append((int(x1 if y1 >= y2 else x2), int(max(y1, y2))))
        if endpoints:
            lowest = max(y for _, y in endpoints)
            tip_group = [(x, y) for x, y in endpoints if y >= lowest - 20]
            tip_x = round(float(np.median([x for x, _ in tip_group])))
            tip_y = round(float(np.median([y for _, y in tip_group])))
            xs, ys = zip(*endpoints, strict=True)
            return TipDetection(
                True,
                tip_x / width,
                tip_y / height,
                (max(xs) - min(xs)) / width,
                (max(ys) - min(ys)) / height,
                float(np.clip(len(tip_group) / 4, 0, 1)),
            )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # The white arm occupies the right half of the arena in both installed views.
    if camera == "side":
        x0, x1, y0, y1 = int(0.48 * width), int(0.86 * width), int(0.20 * height), int(0.82 * height)
    else:
        x0, x1, y0, y1 = int(0.20 * width), int(0.90 * width), int(0.08 * height), int(0.92 * height)
    roi = hsv[y0:y1, x0:x1]
    dark = cv2.inRange(roi, np.array([0, 0, 0], dtype=np.uint8), np.array([179, 210, 145], dtype=np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, np.ndarray, tuple[int, int, int, int]]] = []
    roi_area = max(1, roi.shape[0] * roi.shape[1])
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 12 <= area <= 0.08 * roi_area:
            continue
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if max(box_width / roi.shape[1], box_height / roi.shape[0]) < 0.035:
            continue
        elongation = max(box_height / max(box_width, 1), box_width / max(box_height, 1))
        if elongation < 1.35:
            continue
        bottom = y + box_height
        score = 1.8 * bottom / roi.shape[0] + min(elongation, 8) / 8 - 0.3 * area / roi_area
        candidates.append((score, contour, (x, y, box_width, box_height)))
    if not candidates:
        return TipDetection(False, 0.0, 0.0, 0.0, 0.0, 0.0)
    score, contour, (x, y, box_width, box_height) = max(candidates, key=lambda candidate: candidate[0])
    tip_local = contour[contour[:, 0, 1].argmax(), 0]
    tip_x, tip_y = int(tip_local[0] + x0), int(tip_local[1] + y0)
    if camera == "overhead" and tip_y / height > 0.88:
        return TipDetection(False, 0.0, 0.0, 0.0, 0.0, 0.0)
    confidence = float(np.clip(score / 2.8, 0, 1))
    return TipDetection(
        True,
        tip_x / width,
        tip_y / height,
        box_width / width,
        box_height / height,
        confidence,
    )


def annotate_tip(image: np.ndarray, detection: TipDetection, label: str) -> np.ndarray:
    annotated = image.copy()
    if detection.found:
        height, width = image.shape[:2]
        center = (round(detection.x * width), round(detection.y * height))
        cv2.circle(annotated, center, 12, (0, 0, 255), 3)
        cv2.putText(annotated, f"fork tip: {label}", (center[0] + 15, center[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return annotated


class OnlineVisualClearanceModel:
    """Tiny replay-trained softmax model over two-camera tip geometry."""

    feature_count = 13  # bias + six side features + six overhead features

    def __init__(self, path: Path, learning_rate: float = 0.08, l2: float = 1e-4) -> None:
        self.path = path
        self.learning_rate = learning_rate
        self.l2 = l2
        self.weights = np.zeros((len(LABELS), self.feature_count), dtype=float)
        self.examples: list[dict[str, object]] = []
        if path.exists():
            state = json.loads(path.read_text())
            weights = np.asarray(state.get("weights", self.weights), dtype=float)
            if weights.shape == self.weights.shape:
                self.weights = weights
            self.examples = list(state.get("examples", []))

    @staticmethod
    def vector(side: TipDetection, overhead: TipDetection) -> np.ndarray:
        return np.asarray([1.0, *side.features(), *overhead.features()], dtype=float)

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        logits = self.weights @ features
        logits -= logits.max()
        exp = np.exp(logits)
        return exp / exp.sum()

    def update(self, side: TipDetection, overhead: TipDetection, label: str) -> tuple[str, float]:
        features = self.vector(side, overhead)
        prediction_before = self.probabilities(features)
        self.examples.append({"features": features.tolist(), "label": label})
        # Replay all human labels so rare collision classes are not forgotten.
        rng = np.random.default_rng(len(self.examples))
        for _ in range(120):
            for index in rng.permutation(len(self.examples)):
                example = self.examples[int(index)]
                x = np.asarray(example["features"], dtype=float)
                target = LABELS.index(str(example["label"]))
                probabilities = self.probabilities(x)
                error = probabilities
                error[target] -= 1
                self.weights -= self.learning_rate * (error[:, None] * x[None, :] + self.l2 * self.weights)
        self.save()
        predicted_index = int(np.argmax(prediction_before))
        return LABELS[predicted_index], float(prediction_before[predicted_index])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        state = {"labels": LABELS, "weights": self.weights.tolist(), "examples": self.examples}
        self.path.write_text(json.dumps(state, indent=2) + "\n")


def predict_from_manifest(
    manifest_path: Path,
    feedback_time: float,
    model: OnlineVisualClearanceModel,
) -> tuple[str, float]:
    """Predict clearance without updating the model or annotating frames."""
    manifest = json.loads(manifest_path.read_text())
    frame = min(manifest["frames"], key=lambda item: abs(float(item["timestamp_monotonic"]) - feedback_time))
    detections: dict[str, TipDetection] = {}
    for camera in ("side", "overhead"):
        image_path = Path(frame["cameras"][camera])
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"could not read prediction frame {image_path}")
        detections[camera] = detect_fork_tip(image, camera)
    probabilities = model.probabilities(model.vector(detections["side"], detections["overhead"]))
    predicted_index = int(np.argmax(probabilities))
    return LABELS[predicted_index], float(probabilities[predicted_index])


def train_from_manifest(
    manifest_path: Path,
    feedback_time: float,
    label: str,
    model: OnlineVisualClearanceModel,
) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text())
    frame = min(manifest["frames"], key=lambda item: abs(float(item["timestamp_monotonic"]) - feedback_time))
    detections: dict[str, TipDetection] = {}
    annotated_paths: dict[str, str] = {}
    for camera in ("side", "overhead"):
        image_path = Path(frame["cameras"][camera])
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"could not read training frame {image_path}")
        detection = detect_fork_tip(image, camera)
        detections[camera] = detection
        annotated_path = image_path.with_name(f"{image_path.stem}_tip.jpg")
        cv2.imwrite(str(annotated_path), annotate_tip(image, detection, label))
        annotated_paths[camera] = str(annotated_path)
    prediction, confidence = model.update(detections["side"], detections["overhead"], label)
    result = {
        "feedback_frame_index": frame["index"],
        "fork_tip": {camera: detection.__dict__ for camera, detection in detections.items()},
        "annotated_frames": annotated_paths,
        "prediction_before_update": prediction,
        "confidence_before_update": confidence,
        "human_label": label,
    }
    manifest["visual_analysis"] = result
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return result
