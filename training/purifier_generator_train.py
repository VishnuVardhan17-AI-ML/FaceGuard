
import os
import csv
import random
import struct

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from models.generator import FaceGuardGenerator
from models.purifier import FaceGuardPurifier
from models.face_recognition import FaceRecognitionModel
from training.recordio_dataset import FaceRecordIODataset


# ---------------- CONFIGURATION ----------------

SEED = 42
DATASET_ROOT = "datasets/download/faces_webface_112x112"

RECOGNIZER_CHECKPOINT = "results/checkpoints/face_recognition_best.pth"
GENERATOR_CHECKPOINT = "results/checkpoints/generator_best.pth"

OUTPUT_CHECKPOINT = "results/checkpoints/purifier_generator_best.pth"
HISTORY_PATH = "results/purifier_generator_training_history.csv"

BATCH_SIZE = 4
EPOCHS = 5
MAX_IMAGES = 4000
LEARNING_RATE = 0.0002
EPSILON = 0.03
IDENTITY_WEIGHT = 0.2

random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
os.makedirs("results/checkpoints", exist_ok=True)


# ---------------- IDENTITY-WISE SPLIT ----------------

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
    index for identity in train_ids
    for index in identity_indices[identity]
]

val_indices = [
    index for identity in val_ids
    for index in identity_indices[identity]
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
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

print("Train images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Train identities:", len(train_ids))
print("Validation identities:", len(val_ids))


# ---------------- LOAD FROZEN MODELS ----------------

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
optimizer = torch.optim.Adam(
    purifier.parameters(), lr=LEARNING_RATE
)


# ---------------- CORRUPTION METHODS ----------------

def make_corrupted(images):
    choice = random.randrange(4)

    if choice == 0:
        # Generator adversarial images
        with torch.no_grad():
            corrupted, _ = generator.generate(images)

    elif choice == 1:
        # FGSM
        source = images.detach().clone().requires_grad_(True)
        embeddings = recognizer(source)[0]
        loss = embeddings.square().mean()
        gradient = torch.autograd.grad(loss, source)[0]
        corrupted = (
            images + EPSILON * gradient.sign()
        ).clamp(0, 1).detach()

    elif choice == 2:
        # Random bounded perturbation (PGD-style pilot)
        corrupted = images.clone()
        for _ in range(3):
            step = torch.empty_like(images).uniform_(
                -EPSILON / 3, EPSILON / 3
            )
            corrupted = (corrupted + step).clamp(0, 1)
        corrupted = corrupted.detach()

    else:
        # Gaussian noise
        corrupted = (
            images + torch.randn_like(images) * 0.02
        ).clamp(0, 1)

    return corrupted


# ---------------- TRAIN / VALIDATION ----------------

def run_epoch(loader, training):
    purifier.train(training)

    total_losses = []
    reconstruction_losses = []
    identity_losses = []

    for images, _ in loader:
        images = images.to(device=device, dtype=torch.float32)
        corrupted = make_corrupted(images)

        if training:
            optimizer.zero_grad()

        purified = purifier.purify(corrupted)

        reconstruction_loss = F.l1_loss(purified, images)

        with torch.no_grad():
            clean_embeddings = F.normalize(
                recognizer(images)[0], dim=1
            )

        # Keep gradients through purifier, not recognizer parameters.
        purified_embeddings = F.normalize(
            recognizer(purified)[0], dim=1
        )

        identity_loss = (
            1 - F.cosine_similarity(
                purified_embeddings, clean_embeddings, dim=1
            )
        ).mean()

        loss = (
            reconstruction_loss
            + IDENTITY_WEIGHT * identity_loss
        )

        if training:
            loss.backward()
            optimizer.step()

        total_losses.append(loss.item())
        reconstruction_losses.append(reconstruction_loss.item())
        identity_losses.append(identity_loss.item())

    def average(values):
        return sum(values) / max(1, len(values))

    return (
        average(total_losses),
        average(reconstruction_losses),
        average(identity_losses)
    )


best_val_loss = float("inf")

with open(HISTORY_PATH, "w", newline="") as history_file:
    writer = csv.writer(history_file)
    writer.writerow([
        "epoch",
        "train_loss",
        "val_loss",
        "train_reconstruction",
        "val_reconstruction",
        "train_identity",
        "val_identity"
    ])

    for epoch in range(EPOCHS):
        train_loss, train_rec, train_id = run_epoch(
            train_loader, training=True
        )

        with torch.enable_grad():
            val_loss, val_rec, val_id = run_epoch(
                val_loader, training=False
            )

        writer.writerow([
            epoch + 1,
            train_loss,
            val_loss,
            train_rec,
            val_rec,
            train_id,
            val_id
        ])
        history_file.flush()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"Val Reconstruction: {val_rec:.5f} | "
            f"Val Identity: {val_id:.5f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                purifier.state_dict(),
                OUTPUT_CHECKPOINT
            )
            print("Saved new best purifier checkpoint.")

print("\nPurifier training completed.")
print("Best validation loss:", best_val_loss)
print("Checkpoint:", OUTPUT_CHECKPOINT)
print("History:", HISTORY_PATH)
