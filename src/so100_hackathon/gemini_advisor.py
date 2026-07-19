"""Low-rate Gemini visual and motor-resistance advisor for clearance training."""

from __future__ import annotations

import base64
import json
import os
import queue
import threading
import urllib.request
from pathlib import Path

import cv2

from so100_hackathon.feetech import MotorTelemetry


def _env_value(path: Path, name: str) -> str | None:
    if value := os.environ.get(name):
        return value
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.strip().startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _low_resolution_jpeg(path: Path, width: int = 320) -> str:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"could not read advisor frame {path}")
    scale = min(1.0, width / image.shape[1])
    resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 62])
    if not ok:
        raise RuntimeError(f"could not encode advisor frame {path}")
    return base64.b64encode(encoded.tobytes()).decode()


class GeminiDirectionalAdvisor:
    def __init__(
        self,
        env_file: Path,
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 12.0,
        input_usd_per_million: float | None = None,
        output_usd_per_million: float | None = None,
    ) -> None:
        self.api_key = _env_value(env_file, "GEMINI_API_KEY")
        self.model = model
        self.timeout_seconds = timeout_seconds
        lite = model == "gemini-2.5-flash-lite"
        self.input_usd_per_million = input_usd_per_million if input_usd_per_million is not None else (0.10 if lite else 0.30)
        self.output_usd_per_million = output_usd_per_million if output_usd_per_million is not None else (0.40 if lite else 2.50)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.request_count = 0

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def advise(
        self,
        manifest_path: Path,
        telemetry: list[MotorTelemetry],
        goal_raw: list[int],
        label: str,
    ) -> dict[str, object]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        manifest = json.loads(manifest_path.read_text())
        frames = manifest.get("frames", [])
        if not frames:
            raise RuntimeError("advisor manifest has no frames")
        camera_paths = frames[-1].get("cameras", {})
        parts: list[dict[str, object]] = []
        for camera_name in ("side", "overhead"):
            if path := camera_paths.get(camera_name):
                parts.append({"text": f"{camera_name} camera:"})
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": _low_resolution_jpeg(Path(path))}})

        motor_state = []
        local_joint_friction: list[float] = []
        for joint, (motor, goal) in enumerate(zip(telemetry, goal_raw, strict=True), start=1):
            tracking_error = goal - motor.position_raw
            friction = 0.45 * min(abs(tracking_error) / 80, 1) + 0.30 * min(abs(motor.current_ma) / 250, 1) + 0.25 * min(abs(motor.load_pct) / 35, 1)
            if abs(motor.speed_ticks_s) > 80:
                friction *= 0.6
            local_joint_friction.append(round(friction, 3))
            motor_state.append(
                {
                    "joint": joint,
                    "position": motor.position_raw,
                    "goal": goal,
                    "tracking_error": tracking_error,
                    "speed_ticks_s": motor.speed_ticks_s,
                    "load_pct": motor.load_pct,
                    "current_ma": motor.current_ma,
                    "temperature_c": motor.temperature_c,
                }
            )
        prompt = (
            "You advise a five-joint SO-101 arm moving its bare gripper just above a tabletop. "
            "Use the wide side view for field direction. Use the tight close-up view only for gripper clearance/contact. "
            "Inspect motor resistance signals. The gripper is locked. "
            "Do not infer a fixed lift mapping from encoder signs; gripper Cartesian motion depends on posture. "
            "Give a conservative directional clue for the next exploration, not an absolute pose. "
            "High tracking error together with current/load suggests friction or contact. "
            "Avoid the ground, gate, obstacles, and excessive height. Return only JSON with keys: "
            "Never suggest downward motion; clearance has priority. Return only JSON with keys: "
            "direction (one of left,right,forward,backward,up,reverse,hold), "
            "joint_delta_signs (exactly five integers, each -1, 0, or 1), confidence (0..1), "
            "friction_risk (0..1), visual_risk (0..1), reason (under 25 words).\n"
            f"Human label for the completed trial: {label}\nMotor state: {json.dumps(motor_state, separators=(',', ':'))}"
        )
        parts.append({"text": prompt})
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 512,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            result = json.loads(response.read())
        usage = result.get("usageMetadata", {})
        input_tokens = int(usage.get("promptTokenCount", 0))
        output_tokens = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        request_cost = (input_tokens * self.input_usd_per_million + output_tokens * self.output_usd_per_million) / 1_000_000
        self.request_count += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_usd += request_cost
        parts = result["candidates"][0]["content"]["parts"]
        text = "\n".join(str(part.get("text", "")) for part in parts)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise RuntimeError(f"Gemini returned no JSON object: {text[:160]!r}")
        advice = json.loads(text[start : end + 1])
        signs = advice.get("joint_delta_signs")
        if isinstance(signs, list) and len(signs) == 6 and signs[5] == 0:
            signs = signs[:5]
            advice["joint_delta_signs"] = signs
        if not isinstance(signs, list) or len(signs) != 5 or any(value not in {-1, 0, 1} for value in signs):
            raise RuntimeError(f"Gemini returned invalid joint_delta_signs: {signs!r}")
        advice["local_friction"] = {
            "risk": max(local_joint_friction[:5]),
            "joint_scores": local_joint_friction,
            "suspect_joints": [index + 1 for index, score in enumerate(local_joint_friction[:5]) if score >= 0.55],
        }
        advice["gemini_usage"] = {
            "request": self.request_count,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": int(usage.get("totalTokenCount", input_tokens + output_tokens)),
            "request_cost_usd_paid_tier_estimate": request_cost,
            "session_input_tokens": self.total_input_tokens,
            "session_output_tokens": self.total_output_tokens,
            "session_cost_usd_paid_tier_estimate": self.total_cost_usd,
        }
        return advice


class GeminiAdvisorWorker:
    """One-request-at-a-time daemon worker that cannot block motor control."""

    def __init__(self, advisor: GeminiDirectionalAdvisor) -> None:
        self.advisor = advisor
        self.requests: queue.Queue[tuple[int, Path, list[MotorTelemetry], list[int], str]] = queue.Queue(maxsize=1)
        self.results: queue.Queue[tuple[int, dict[str, object] | None, str | None]] = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="gemini-directional-advisor", daemon=True)
        self.thread.start()

    def submit(
        self,
        trial: int,
        manifest_path: Path,
        telemetry: list[MotorTelemetry],
        goal_raw: list[int],
        label: str,
    ) -> bool:
        try:
            self.requests.put_nowait((trial, manifest_path, telemetry, goal_raw, label))
        except queue.Full:
            return False
        return True

    def poll(self) -> tuple[int, dict[str, object] | None, str | None] | None:
        try:
            return self.results.get_nowait()
        except queue.Empty:
            return None

    def _run(self) -> None:
        while True:
            trial, manifest, telemetry, goal, label = self.requests.get()
            try:
                advice = self.advisor.advise(manifest, telemetry, goal, label)
                self.results.put((trial, advice, None))
            except Exception as error:
                self.results.put((trial, None, str(error)))
            finally:
                self.requests.task_done()
