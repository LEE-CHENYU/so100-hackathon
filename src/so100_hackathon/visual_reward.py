"""Local ONNX inference for the Modal-trained temporal clearance reward."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict, cast

import cv2
import numpy as np

SEQUENCE_LENGTH = 8
IMAGE_SIZE = 160
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class ManifestFrame(TypedDict):
    index: int
    cameras: dict[str, str]


def _sequence_frames(manifest_path: Path) -> list[ManifestFrame]:
    manifest = json.loads(manifest_path.read_text())
    feedback_index = manifest.get("visual_analysis", {}).get("feedback_frame_index")
    feedback_position = next((index for index, item in enumerate(manifest["frames"]) if item["index"] == feedback_index), len(manifest["frames"]) - 1)
    candidates = cast(list[ManifestFrame], manifest["frames"][: feedback_position + 1])
    positions = [round(index * (len(candidates) - 1) / (SEQUENCE_LENGTH - 1)) for index in range(SEQUENCE_LENGTH)]
    return [candidates[position] for position in positions]


def _image_tensor(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"could not read visual reward frame {path}")
    rgb = cv2.cvtColor(cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2RGB)
    tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
    return (tensor - MEAN) / STD


class TemporalVisualReward:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.session = None
        if model_path.exists():
            import onnxruntime as ort

            self.session = ort.InferenceSession(str(model_path), providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])

    @property
    def available(self) -> bool:
        return self.session is not None

    def unsafe_probability(self, manifest_path: Path, measured_raw: list[int], target_raw: list[int]) -> float:
        if self.session is None:
            raise RuntimeError("temporal visual reward model is not available")
        frames = _sequence_frames(manifest_path)
        cameras = {
            camera: np.stack([_image_tensor(Path(frame["cameras"][camera])) for frame in frames])[None, ...]
            for camera in ("side", "overhead")
        }
        measured = np.asarray(measured_raw[:5], dtype=np.float32)
        target = np.asarray(target_raw[:5], dtype=np.float32)
        pose = np.concatenate(((measured - 2048) / 2048, (target - 2048) / 2048, np.clip((target - measured) / 512, -1, 1)))[None, :]
        logit = float(self.session.run(None, {"side": cameras["side"], "overhead": cameras["overhead"], "pose": pose})[0][0])
        return float(1 / (1 + np.exp(-np.clip(logit, -30, 30))))
