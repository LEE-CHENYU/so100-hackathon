"""Train a project-owned two-camera clearance classifier on Modal."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import TypedDict, cast

import modal

APP_NAME = "so101-visual-clearance"
DATA_VOLUME = "so101-clearance-dataset"
MODEL_VOLUME = "so101-clearance-models"
DEFAULT_SYNC_STATE = Path("learned/modal_visual_sync_state.json")
DATASET_VERSION = 3
SEQUENCE_LENGTH = 8
IMAGE_SIZE = 160

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
model_volume = modal.Volume.from_name(MODEL_VOLUME, create_if_missing=True)
training_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "onnx==1.18.0",
    "torch==2.7.1",
    "torchvision==0.22.1",
    "pillow==11.2.1",
)


class UploadRecord(TypedDict):
    sample_id: str
    trial: int
    label: str
    source_label: str
    side: list[Path]
    overhead: list[Path]
    pose: list[float]


class RemoteRecord(TypedDict):
    sample_id: str
    trial: int
    label: str
    source_label: str
    side: list[str]
    overhead: list[str]
    pose: list[float]


class SyncState(TypedDict):
    dataset_version: int
    uploaded_samples: list[str]
    trained_samples: list[str]


def _feedback_sequence(manifest_path: Path) -> dict[str, list[Path]]:
    manifest = json.loads(manifest_path.read_text())
    feedback_index = manifest.get("visual_analysis", {}).get("feedback_frame_index")
    feedback_position = next((index for index, item in enumerate(manifest["frames"]) if item["index"] == feedback_index), len(manifest["frames"]) - 1)
    candidates = manifest["frames"][: feedback_position + 1]
    positions = [round(index * (len(candidates) - 1) / (SEQUENCE_LENGTH - 1)) for index in range(SEQUENCE_LENGTH)]
    return {camera: [Path(candidates[position]["cameras"][camera]) for position in positions] for camera in ("side", "overhead")}


def build_upload_index(sample_paths: list[Path]) -> list[UploadRecord]:
    """Merge label streams while deduplicating only within each source trial."""
    by_sample: dict[str, UploadRecord] = {}
    for samples_path in sample_paths:
        if not samples_path.exists():
            continue
        source = samples_path.stem
        for line in samples_path.read_text().splitlines():
            sample = json.loads(line)
            trial = int(sample["trial"])
            sample_id = f"{source}:{trial}"
            label = str(sample["label"])
            if label not in {"safe", "ground", "obstacle", "high"}:
                continue
            sequence = _feedback_sequence(Path(sample["visual_manifest"]))
            measured = [int(value) for value in sample["measured_raw"][:5]]
            target = [int(value) for value in sample["target_raw"][:5]]
            by_sample[sample_id] = {
                "sample_id": sample_id,
                "trial": trial,
                "label": "safe" if label == "safe" else "unsafe",
                "source_label": label,
                "side": sequence["side"],
                "overhead": sequence["overhead"],
                "pose": [(value - 2048) / 2048 for value in measured]
                + [(value - 2048) / 2048 for value in target]
                + [max(-1.0, min(1.0, (goal - actual) / 512)) for actual, goal in zip(measured, target, strict=True)],
            }
    return list(by_sample.values())


def upload_records(records: list[UploadRecord], uploaded_samples: set[str]) -> int:
    """Refresh the remote index and transfer image pairs Modal has not seen yet."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        index_path = Path(temporary_directory) / "index.jsonl"
        remote_records = []
        with data_volume.batch_upload(force=True) as upload:
            for row in records:
                sample_id = row["sample_id"]
                historical_v2 = sample_id.startswith("white_active_clearance_samples_v3:")
                remote_stem = hashlib.sha256(sample_id.encode()).hexdigest()[:16]
                remote: dict[str, object] = dict(row)
                for camera in ("side", "overhead"):
                    remote_paths = []
                    for frame_index, local_path in enumerate(row[camera]):
                        suffix = local_path.suffix.lower() or ".jpg"
                        remote_path = (
                            f"sequences_v2/{row['trial']:06d}_{camera}_{frame_index:02d}{suffix}"
                            if historical_v2
                            else f"sequences_v{DATASET_VERSION}/{remote_stem}_{camera}_{frame_index:02d}{suffix}"
                        )
                        if not historical_v2 and sample_id not in uploaded_samples:
                            upload.put_file(local_path, remote_path)
                        remote_paths.append(remote_path)
                    remote[camera] = remote_paths
                remote_records.append(remote)
            index_path.write_text("\n".join(json.dumps(row) for row in remote_records) + "\n")
            upload.put_file(index_path, "index.jsonl")
    return sum(
        not row["sample_id"].startswith("white_active_clearance_samples_v3:") and row["sample_id"] not in uploaded_samples for row in records
    )


@app.function(
    image=training_image,
    gpu="T4",
    timeout=60 * 60,
    volumes={"/dataset": data_volume, "/models": model_volume},
)
def train(epochs: int = 8, batch_size: int = 32, resume: bool = True) -> dict[str, object]:
    import torch  # pyrefly: ignore [missing-import]
    from PIL import Image
    from torch import nn  # pyrefly: ignore [missing-import]
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler  # pyrefly: ignore [missing-import]
    from torchvision import models, transforms  # pyrefly: ignore [missing-import]

    records = cast(list[RemoteRecord], [json.loads(line) for line in Path("/dataset/index.jsonl").read_text().splitlines()])
    train_rows = [row for row in records if int(hashlib.sha256(row["sample_id"].encode()).hexdigest(), 16) % 5]
    val_rows = [row for row in records if int(hashlib.sha256(row["sample_id"].encode()).hexdigest(), 16) % 5 == 0]

    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    validation_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    class PairedFrames(Dataset):
        def __init__(self, rows: list[RemoteRecord], transform) -> None:
            self.rows = rows
            self.transform = transform

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            side = torch.stack([self.transform(Image.open(f"/dataset/{path}").convert("RGB")) for path in row["side"]])
            overhead = torch.stack([self.transform(Image.open(f"/dataset/{path}").convert("RGB")) for path in row["overhead"]])
            pose = torch.tensor(row["pose"], dtype=torch.float32)
            return side, overhead, pose, torch.tensor(float(row["label"] == "unsafe"))

    class TwoViewClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            self.encoder = backbone.features
            self.encoder.requires_grad_(False)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(nn.Linear(576 * 4 + 15, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1))

        def encode(self, sequence):
            batch, frames, channels, height, width = sequence.shape
            encoded = self.pool(self.encoder(sequence.reshape(batch * frames, channels, height, width))).flatten(1).reshape(batch, frames, -1)
            return torch.cat((encoded.mean(dim=1), encoded[:, -1] - encoded[:, 0]), dim=1)

        def forward(self, side, overhead, pose):
            return self.head(torch.cat((self.encode(side), self.encode(overhead), pose), dim=1)).squeeze(1)

    train_dataset = PairedFrames(train_rows, train_transform)
    labels = [int(row["label"] == "unsafe") for row in train_rows]
    counts = [max(1, labels.count(0)), max(1, labels.count(1))]
    sampler = WeightedRandomSampler([1.0 / counts[label] for label in labels], len(labels), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)
    val_loader = DataLoader(PairedFrames(val_rows, validation_transform), batch_size=batch_size, shuffle=False, num_workers=4)

    device = torch.device("cuda")
    model = TwoViewClassifier().to(device)
    artifact = Path(f"/models/visual_clearance_sequence_v{DATASET_VERSION}.pt")
    resumed = False
    if resume and artifact.exists():
        checkpoint = torch.load(artifact, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        resumed = True
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=4e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    history = []
    best_balanced_accuracy = -1.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        for side, overhead, pose, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(side.to(device), overhead.to(device), pose.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = unsafe_correct = unsafe_total = safe_correct = safe_total = 0
        with torch.no_grad():
            for side, overhead, pose, target in val_loader:
                prediction = torch.sigmoid(model(side.to(device), overhead.to(device), pose.to(device))).cpu() >= 0.5
                expected = target >= 0.5
                correct += int((prediction == expected).sum())
                total += len(target)
                unsafe_correct += int((prediction & expected).sum())
                unsafe_total += int(expected.sum())
                safe_correct += int((~prediction & ~expected).sum())
                safe_total += int((~expected).sum())
        unsafe_recall = unsafe_correct / max(unsafe_total, 1)
        safe_recall = safe_correct / max(safe_total, 1)
        metrics = {
            "epoch": epoch + 1,
            "validation_accuracy": correct / max(total, 1),
            "unsafe_recall": unsafe_recall,
            "safe_recall": safe_recall,
            "balanced_accuracy": (unsafe_recall + safe_recall) / 2,
        }
        history.append(metrics)
        if metrics["balanced_accuracy"] > best_balanced_accuracy:
            best_balanced_accuracy = metrics["balanced_accuracy"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(json.dumps(metrics), flush=True)

    torch.save(
        {
            "model": best_state,
            "history": history,
            "best_balanced_accuracy": best_balanced_accuracy,
            "labels": ["safe", "unsafe"],
            "dataset_version": DATASET_VERSION,
            "sequence_length": SEQUENCE_LENGTH,
            "trained_samples": [row["sample_id"] for row in records],
        },
        artifact,
    )
    model.load_state_dict(best_state)
    model.eval()
    onnx_artifact = Path(f"/models/visual_clearance_sequence_v{DATASET_VERSION}.onnx")
    torch.onnx.export(
        model,
        (
            torch.zeros(1, SEQUENCE_LENGTH, 3, IMAGE_SIZE, IMAGE_SIZE, device=device),
            torch.zeros(1, SEQUENCE_LENGTH, 3, IMAGE_SIZE, IMAGE_SIZE, device=device),
            torch.zeros(1, 15, device=device),
        ),
        onnx_artifact,
        input_names=["side", "overhead", "pose"],
        output_names=["unsafe_logit"],
        dynamic_axes={"side": {0: "batch"}, "overhead": {0: "batch"}, "pose": {0: "batch"}, "unsafe_logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    model_volume.commit()
    return {
        "train_samples": len(train_rows),
        "validation_samples": len(val_rows),
        "resumed": resumed,
        "artifact": str(artifact),
        "onnx_artifact": str(onnx_artifact),
        "history": history,
    }


@app.local_entrypoint()
def main(
    samples: str = "learned/white_active_clearance_samples_v3.jsonl,learned/white_gripper_plane_samples_v1.jsonl",
    epochs: int = 8,
    batch_size: int = 12,
    upload_only: bool = False,
    watch: bool = False,
    min_new_labels: int = 12,
    poll_seconds: float = 3.0,
    sync_state: str = str(DEFAULT_SYNC_STATE),
) -> None:
    sample_paths = [Path(value.strip()) for value in samples.split(",") if value.strip()]
    state_path = Path(sync_state)
    state: SyncState
    if state_path.exists():
        state = cast(SyncState, json.loads(state_path.read_text()))
    else:
        state = {"dataset_version": DATASET_VERSION, "uploaded_samples": [], "trained_samples": []}
    if state.get("dataset_version") != DATASET_VERSION:
        state = {"dataset_version": DATASET_VERSION, "uploaded_samples": [], "trained_samples": []}
    while True:
        records = build_upload_index(sample_paths)
        uploaded_samples = set(state["uploaded_samples"])
        trained_samples = set(state["trained_samples"])
        current_samples = {row["sample_id"] for row in records}
        uploaded = upload_records(records, uploaded_samples)
        state["uploaded_samples"] = sorted(current_samples)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        print(f"Modal sync: {uploaded} new, {len(records)} total paired trial samples")

        new_labels = current_samples - trained_samples
        should_train = not upload_only and (not watch or len(new_labels) >= min_new_labels)
        if should_train:
            result = train.remote(epochs=epochs, batch_size=batch_size, resume=True)  # pyrefly: ignore [invalid-param-spec]
            print(json.dumps(result, indent=2))
            state["trained_samples"] = sorted(current_samples)
            state_path.write_text(json.dumps(state, indent=2) + "\n")
        if not watch:
            return
        time.sleep(max(1.0, poll_seconds))
