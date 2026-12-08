
import os
import random
import struct
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

from models.purifier import FaceGuardPurifier
from models.face_recognition import FaceRecognitionModel
from training.recordio_dataset import FaceRecordIODataset


# ---------------- CONFIGURATION ----------------

SEED = 42
DATASET_ROOT = "datasets/download/faces_webface_112x112"

RECOGNIZER_CHECKPOINT = "results/checkpoints/face_recognition_best.pth"
OUTPUT_CHECKPOINT = "results/checkpoints/purifier_adversarial_best.pth"

MAX_IMAGES = 10000
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.0002

EPSILON = 0.03
PGD_ALPHA = 0.006
PGD_STEPS = 5

IDENTITY_WEIGHT = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- SAME-IDENTITY PAIRS ----------------

class SameIdentityPairDataset(Dataset):

    def __init__(self, base_dataset, max_images):
        self.base_dataset = base_dataset
        self.indices = list(range(min(max_images, len(base_dataset))))

        self.identity_map = defaultdict(list)

        # Read labels directly from RecordIO headers.
        # This avoids decoding every image just to obtain labels.
        with open(base_dataset.rec_path, "rb") as record_file:

            for index in self.indices:
                record_id, offset = base_dataset.records[index]

                record_file.seek(offset)

                magic, length = struct.unpack(
                    "<II", record_file.read(8)
                )

                header = record_file.read(24)

                if magic != base_dataset.MAGIC or len(header) != 24:
                    raise RuntimeError(
                        f"Invalid RecordIO header: {record_id}"
                    )

                flag, label, image_id, image_id2 = struct.unpack(
                    "<IfQQ", header
                )

                if flag != 0:
                    continue

                self.identity_map[int(round(label))].append(index)

        # Keep only identities having at least two images.
        self.identity_map = {
            identity: indices
            for identity, indices in self.identity_map.items()
            if len(indices) >= 2
        }

        self.valid_indices = [
            index
            for indices in self.identity_map.values()
            for index in indices
        ]

        if not self.valid_indices:
            raise RuntimeError("No identities with multiple images found.")

        self.index_to_identity = {}

        for identity, indices in self.identity_map.items():
            for index in indices:
                self.index_to_identity[index] = identity

        print("Images used:", len(self.valid_indices))
        print("Identities used:", len(self.identity_map))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, item):

        anchor_index = self.valid_indices[item]
        identity = self.index_to_identity[anchor_index]

        possible_references = self.identity_map[identity]

        reference_index = random.choice(possible_references)

        while reference_index == anchor_index:
            reference_index = random.choice(possible_references)

        anchor, _ = self.base_dataset[anchor_index]
        reference, _ = self.base_dataset[reference_index]

        return anchor, reference


# ---------------- ATTACK GENERATION ----------------

def generate_pgd(model, images, references):

    original = images.detach()
    adversarial = original.clone()

    with torch.no_grad():
        reference_embeddings, _ = model(references)

    for _ in range(PGD_STEPS):

        adversarial = adversarial.detach().requires_grad_(True)

        embeddings, _ = model(adversarial)

        similarity = F.cosine_similarity(
            embeddings,
            reference_embeddings,
            dim=1
        )

        loss = -similarity.mean()

        gradients = torch.autograd.grad(
            loss, adversarial
        )[0]

        adversarial = (
            adversarial.detach()
            + PGD_ALPHA * gradients.sign()
        )

        delta = torch.clamp(
            adversarial - original,
            min=-EPSILON,
            max=EPSILON
        )

        adversarial = (original + delta).clamp(0, 1)

    return adversarial.detach()


def generate_fgsm(model, images, references):

    original = images.detach()
    adversarial = original.clone().requires_grad_(True)

    with torch.no_grad():
        reference_embeddings, _ = model(references)

    embeddings, _ = model(adversarial)

    similarity = F.cosine_similarity(
        embeddings,
        reference_embeddings,
        dim=1
    )

    loss = -similarity.mean()

    gradients = torch.autograd.grad(
        loss, adversarial
    )[0]

    return (
        original + EPSILON * gradients.sign()
    ).clamp(0, 1).detach()


def generate_gaussian(images):

    sigma = torch.empty(
        images.size(0), 1, 1, 1,
        device=images.device
    ).uniform_(0.01, 0.05)

    return (
        images + torch.randn_like(images) * sigma
    ).clamp(0, 1)


def generate_adversarial_input(model, images, references):

    choice = random.choice(["pgd", "fgsm", "gaussian"])

    if choice == "pgd":
        return generate_pgd(model, images, references)

    if choice == "fgsm":
        return generate_fgsm(model, images, references)

    return generate_gaussian(images)


# ---------------- TRAINING ----------------

def calculate_loss(purifier, recognizer, corrupted, clean):

    estimated_noise = purifier(corrupted)

    purified = (
        corrupted - estimated_noise
    ).clamp(0, 1)

    # Pixel reconstruction loss.
    reconstruction_loss = F.l1_loss(purified, clean)

    # Preserve identity-related embeddings.
    purified_embeddings, _ = recognizer(purified)
    clean_embeddings, _ = recognizer(clean)

    identity_loss = (
        1.0 - F.cosine_similarity(
            purified_embeddings,
            clean_embeddings,
            dim=1
        )
    ).mean()

    total_loss = (
        reconstruction_loss
        + IDENTITY_WEIGHT * identity_loss
    )

    return total_loss, reconstruction_loss, identity_loss


def evaluate(purifier, recognizer, loader):

    purifier.eval()

    total_loss = 0.0
    total_reconstruction = 0.0
    total_identity = 0.0
    total_samples = 0

    with torch.no_grad():

        for clean, references in loader:

            clean = clean.to(DEVICE)
            references = references.to(DEVICE)

            # Fixed FGSM validation corruption.
            corrupted = generate_gaussian(clean)

            loss, reconstruction, identity = calculate_loss(
                purifier,
                recognizer,
                corrupted,
                clean
            )

            batch_size = clean.size(0)

            total_loss += loss.item() * batch_size
            total_reconstruction += reconstruction.item() * batch_size
            total_identity += identity.item() * batch_size
            total_samples += batch_size

    return (
        total_loss / total_samples,
        total_reconstruction / total_samples,
        total_identity / total_samples
    )


def main():

    set_seed(SEED)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not os.path.exists(RECOGNIZER_CHECKPOINT):
        raise FileNotFoundError(
            "Face recognition checkpoint not found: "
            + RECOGNIZER_CHECKPOINT
        )

    # Dataset.
    base_dataset = FaceRecordIODataset(DATASET_ROOT)

    dataset = SameIdentityPairDataset(
        base_dataset,
        MAX_IMAGES
    )

    train_size = int(len(dataset) * 0.9)
    val_size = len(dataset) - train_size

    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    # Load trained face recognizer.
    recognizer = FaceRecognitionModel().to(DEVICE)

    state = torch.load(
        RECOGNIZER_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    recognizer.load_state_dict(state)
    recognizer.eval()

    for parameter in recognizer.parameters():
        parameter.requires_grad = False

    # Purifier.
    purifier = FaceGuardPurifier().to(DEVICE)

    optimizer = torch.optim.Adam(
        purifier.parameters(),
        lr=LEARNING_RATE
    )

    os.makedirs(
        os.path.dirname(OUTPUT_CHECKPOINT),
        exist_ok=True
    )

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        purifier.train()

        train_total = 0.0
        train_reconstruction = 0.0
        train_identity = 0.0
        total_samples = 0

        for clean, references in train_loader:

            clean = clean.to(DEVICE, non_blocking=True)
            references = references.to(DEVICE, non_blocking=True)

            # Generate FGSM, PGD or Gaussian corruption.
            corrupted = generate_adversarial_input(
                recognizer,
                clean,
                references
            )

            optimizer.zero_grad(set_to_none=True)

            loss, reconstruction, identity = calculate_loss(
                purifier,
                recognizer,
                corrupted,
                clean
            )

            loss.backward()
            optimizer.step()

            batch_size = clean.size(0)

            train_total += loss.item() * batch_size
            train_reconstruction += reconstruction.item() * batch_size
            train_identity += identity.item() * batch_size
            total_samples += batch_size

        train_loss = train_total / total_samples
        train_recon = train_reconstruction / total_samples
        train_id = train_identity / total_samples

        val_loss, val_recon, val_id = evaluate(
            purifier,
            recognizer,
            val_loader
        )

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}\n"
            f"Train Loss: {train_loss:.6f} | "
            f"Train Reconstruction: {train_recon:.6f} | "
            f"Train Identity: {train_id:.6f}\n"
            f"Validation Loss: {val_loss:.6f} | "
            f"Validation Reconstruction: {val_recon:.6f} | "
            f"Validation Identity: {val_id:.6f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                purifier.state_dict(),
                OUTPUT_CHECKPOINT
            )

            print("Best adversarial purifier checkpoint saved.")

    print("\nAdversarial purifier training complete.")
    print("Best validation loss:", best_val_loss)
    print("Checkpoint:", OUTPUT_CHECKPOINT)


if __name__ == "__main__":
    main()
