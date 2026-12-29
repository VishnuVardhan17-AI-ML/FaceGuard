
import os
import csv
import random
import struct

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models.detector import FaceGuardDetector
from models.purifier import FaceGuardPurifier
from models.generator import FaceGuardGenerator
from models.face_recognition import FaceRecognitionModel
from training.recordio_dataset import FaceRecordIODataset


# ---------------- CONFIGURATION ----------------

SEED = 42
DATASET_ROOT = "datasets/download/faces_webface_112x112"

RECOGNIZER_CHECKPOINT = "results/checkpoints/face_recognition_best.pth"
GENERATOR_CHECKPOINT = "results/checkpoints/generator_best.pth"
PURIFIER_CHECKPOINT = "results/checkpoints/purifier_generator_best.pth"

OUTPUT_CHECKPOINT = "results/checkpoints/detector_generator_best.pth"
HISTORY_PATH = "results/detector_generator_training_history.csv"

BATCH_SIZE = 4
EPOCHS = 5
MAX_IMAGES = 4000
LEARNING_RATE = 0.0002
EPSILON = 0.03

random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
os.makedirs("results/checkpoints", exist_ok=True)


# ---------------- IDENTITY-DISJOINT SPLIT ----------------

base_dataset = FaceRecordIODataset(DATASET_ROOT)
identity_indices = {}

with open(base_dataset.rec_path, "rb") as rec_file:
    for index, (record_id, offset) in enumerate(base_dataset.records):
        rec_file.seek(offset + 8)
        header = struct.unpack("<IfQQ", rec_file.read(24))
        identity = int(round(header[1]))
        identity_indices.setdefault(identity, []).append(index)

identities = list(identity_indices.keys())
random.shuffle(identities)

selected = []
selected_count = 0

for identity in identities:
    count = len(identity_indices[identity])
    if MAX_IMAGES and selected_count + count > MAX_IMAGES:
        continue
    selected.append(identity)
    selected_count += count

if len(selected) < 2:
    raise RuntimeError("Not enough identities for train/validation split.")

split = max(1, int(len(selected) * 0.9))
train_ids = selected[:split]
val_ids = selected[split:]

if not val_ids:
    val_ids = [train_ids.pop()]

train_indices = [
    i for identity in train_ids for i in identity_indices[identity]
]
val_indices = [
    i for identity in val_ids for i in identity_indices[identity]
]


class IndexedFaceDataset(Dataset):
    def __init__(self, source, indices):
        self.source = source
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.source[self.indices[index]]


train_dataset = IndexedFaceDataset(base_dataset, train_indices)
val_dataset = IndexedFaceDataset(base_dataset, val_indices)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

print("Train images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Train identities:", len(train_ids))
print("Validation identities:", len(val_ids))


# ---------------- LOAD MODELS ----------------

recognizer = FaceRecognitionModel(num_classes=10572).to(device)
recognizer.load_state_dict(
    torch.load(RECOGNIZER_CHECKPOINT, map_location=device, weights_only=True)
)
recognizer.eval()

for parameter in recognizer.parameters():
    parameter.requires_grad = False

generator = FaceGuardGenerator(epsilon=EPSILON).to(device)
generator.load_state_dict(
    torch.load(GENERATOR_CHECKPOINT, map_location=device, weights_only=True)
)
generator.eval()

for parameter in generator.parameters():
    parameter.requires_grad = False

purifier = FaceGuardPurifier().to(device)
purifier.load_state_dict(
    torch.load(PURIFIER_CHECKPOINT, map_location=device, weights_only=True)
)
purifier.eval()

for parameter in purifier.parameters():
    parameter.requires_grad = False

detector = FaceGuardDetector(num_classes=2).to(device)

optimizer = torch.optim.Adam(
    detector.parameters(), lr=LEARNING_RATE
)
criterion = nn.CrossEntropyLoss()


# ---------------- ADVERSARIAL INPUTS ----------------

def make_adversarial(images, training):
    choice = random.randrange(3) if training else 0

    if choice == 0:
        # Generator adversarial samples
        with torch.no_grad():
            adversarial, _ = generator.generate(images)
        return adversarial.detach()

    if choice == 1:
        # FGSM samples
        source = images.detach().clone().requires_grad_(True)
        embeddings = recognizer(source)[0]
        loss = embeddings.square().mean()
        gradient = torch.autograd.grad(loss, source)[0]

        return (
            images + EPSILON * gradient.sign()
        ).clamp(0, 1).detach()

    # Bounded random perturbation (PGD-style pilot)
    adversarial = images.clone()
    for _ in range(3):
        step = torch.empty_like(images).uniform_(
            -EPSILON / 3, EPSILON / 3
        )
        adversarial = (adversarial + step).clamp(0, 1)

    return adversarial.detach()


# ---------------- DETECTOR PIPELINE ----------------

def detector_inputs(images):
    with torch.no_grad():
        purified = purifier.purify(images)
        residual = images - purified

    return residual


def run_epoch(loader, training):
    detector.train(training)

    total_loss = 0.0
    correct = 0
    total = 0
    batches = 0

    for images, _ in loader:
        images = images.to(device=device, dtype=torch.float32)

        adversarial = make_adversarial(images, training)

        # Balanced clean and adversarial samples
        combined_images = torch.cat([images, adversarial], dim=0)

        labels = torch.cat([
            torch.zeros(images.size(0), dtype=torch.long),
            torch.ones(images.size(0), dtype=torch.long)
        ]).to(device)

        residual = detector_inputs(combined_images)
        logits = detector(combined_images, residual)

        loss = criterion(logits, labels)

        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        predictions = logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.numel()
        total_loss += loss.item()
        batches += 1

    return (
        total_loss / max(1, batches),
        correct / max(1, total)
    )


# ---------------- TRAINING ----------------

best_val_loss = float("inf")

with open(HISTORY_PATH, "w", newline="") as history_file:
    writer = csv.writer(history_file)
    writer.writerow([
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy"
    ])

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            train_loader, training=True
        )

        # Validation uses fixed Generator adversarial samples.
        val_loss, val_accuracy = run_epoch(
            val_loader, training=False
        )

        writer.writerow([
            epoch + 1,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy
        ])
        history_file.flush()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(detector.state_dict(), OUTPUT_CHECKPOINT)
            print("Saved new best detector checkpoint.")

print("\nDetector training completed.")
print("Best validation loss:", best_val_loss)
print("Checkpoint:", OUTPUT_CHECKPOINT)
print("History:", HISTORY_PATH)
