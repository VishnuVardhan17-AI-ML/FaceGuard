import os
import sys
import random
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.face_recognition import FaceRecognitionModel
from models.purifier import FaceGuardPurifier
from models.detector import FaceGuardDetector
from training.recordio_dataset import FaceRecordIODataset
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from attacks.mifgsm import mifgsm_attack
from attacks.cw_l2_canonical import cw_l2_attack


DATA_DIR = ROOT / "datasets" / "download" / "faces_webface_112x112"
CHECKPOINT_DIR = ROOT / "results" / "checkpoints"

RECOGNIZER_PATH = CHECKPOINT_DIR / "face_recognition_best.pth"
PURIFIER_PATH = CHECKPOINT_DIR / "purifier_adversarial_best.pth"
OUTPUT_PATH = CHECKPOINT_DIR / "detector_fast_best.pth"
RESUME_PATH = CHECKPOINT_DIR / "detector_fast_resume.pth"

BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 0.0002
EPSILON = 0.03
SEED = 42

# Save a resumable checkpoint every N completed training batches.
SAVE_EVERY_STEPS = 100

# Keep the full dataset and full validation set.
NUM_WORKERS = 0


def load_weights(model, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format: {path}")

    checkpoint = {
        key.removeprefix("module."): value
        for key, value in checkpoint.items()
    }
    model.load_state_dict(checkpoint)
    return model


class SameIdentityPairs(Dataset):
    def __init__(self, base_dataset, indices, labels):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.labels = labels
        self.by_identity = defaultdict(list)

        for index in self.indices:
            self.by_identity[labels[index]].append(index)

        self.indices = [
            index for index in self.indices
            if len(self.by_identity[labels[index]]) >= 2
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        identity = self.labels[index]
        candidates = self.by_identity[identity]

        reference_index = index
        while reference_index == index:
            reference_index = random.choice(candidates)

        image, _ = self.base_dataset[index]
        reference, _ = self.base_dataset[reference_index]
        return image.float(), reference.float()


def atomic_save(payload, destination):
    """Write to a temporary file first so an interrupted save won't corrupt the last checkpoint."""
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def save_resume_checkpoint(
    detector, optimizer, scaler, epoch, next_step, best_val_loss, device
):
    payload = {
        "epoch": epoch,  # zero-based epoch currently being trained
        "next_step": next_step,  # next batch index to process in this epoch
        "best_val_loss": best_val_loss,
        "model_state_dict": detector.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        ),
    }
    atomic_save(payload, RESUME_PATH)


def restore_rng_state(state, device):
    """Restore RNG states on the device expected by PyTorch.

    The resume checkpoint is loaded with map_location=device. On CUDA this
    also moves the CPU RNG ByteTensor to CUDA, but torch.set_rng_state()
    requires a CPU ByteTensor. Convert RNG tensors back to CPU explicitly.
    """
    if "python_rng_state" in state:
        random.setstate(state["python_rng_state"])

    if state.get("torch_rng_state") is not None:
        cpu_rng_state = torch.as_tensor(
            state["torch_rng_state"], dtype=torch.uint8, device="cpu"
        )
        torch.set_rng_state(cpu_rng_state)

    cuda_rng_states = state.get("cuda_rng_state")
    if device.type == "cuda" and cuda_rng_states is not None:
        cpu_cuda_rng_states = [
            torch.as_tensor(rng_state, dtype=torch.uint8, device="cpu")
            for rng_state in cuda_rng_states
        ]
        torch.cuda.set_rng_state_all(cpu_cuda_rng_states)


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    for path in (RECOGNIZER_PATH, PURIFIER_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required checkpoint not found: {path}")

    print("Loading full RecordIO dataset...")
    dataset = FaceRecordIODataset(str(DATA_DIR))

    print("Reading identity labels...")
    labels = [int(dataset[i][1]) for i in range(len(dataset))]
    identities = sorted(set(labels))

    # Keep identity-disjoint train/validation split.
    split_rng = random.Random(SEED)
    split_rng.shuffle(identities)
    split = int(len(identities) * 0.8)
    train_ids = set(identities[:split])
    val_ids = set(identities[split:])

    train_indices = [
        i for i, label in enumerate(labels) if label in train_ids
    ]
    val_indices = [
        i for i, label in enumerate(labels) if label in val_ids
    ]

    train_data = SameIdentityPairs(dataset, train_indices, labels)
    val_data = SameIdentityPairs(dataset, val_indices, labels)

    train_data = Subset(train_data, range(min(2000, len(train_data))))
    val_data = Subset(val_data, range(min(200, len(val_data))))

    if not len(train_data) or not len(val_data):
        raise RuntimeError("Not enough identities to create train/validation pairs.")

    print(f"Full images in dataset: {len(dataset):,}")
    print(f"Training pairs available: {len(train_data):,}")
    print(f"Validation pairs available: {len(val_data):,}")

    recognizer = FaceRecognitionModel(num_classes=10572).to(device)
    load_weights(recognizer, RECOGNIZER_PATH, device)
    recognizer.eval()
    for parameter in recognizer.parameters():
        parameter.requires_grad_(False)

    purifier = FaceGuardPurifier().to(device)
    load_weights(purifier, PURIFIER_PATH, device)
    purifier.eval()
    for parameter in purifier.parameters():
        parameter.requires_grad_(False)

    detector = FaceGuardDetector().to(device)
    optimizer = torch.optim.AdamW(
        detector.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def make_detector_inputs(images):
        with torch.no_grad():
            purified = purifier.purify(images)
            residual = images - purified
        return images, residual

    best_val_loss = float("inf")
    start_epoch = 0
    start_step = 0

    if RESUME_PATH.exists():
        print("Loading resume checkpoint...")
        state = torch.load(
            RESUME_PATH, map_location=device, weights_only=False
        )
        detector.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])

        best_val_loss = state.get("best_val_loss", float("inf"))
        if "next_step" in state:
            # New format: epoch is the zero-based epoch currently in progress,
            # or the next epoch when next_step is zero after validation.
            start_epoch = int(state["epoch"])
            start_step = int(state["next_step"])
        else:
            # Legacy checkpoint: saved only after a completed epoch.
            # Its epoch field is zero-based, so continue with the next epoch.
            start_epoch = int(state["epoch"]) + 1
            start_step = 0
        restore_rng_state(state, device)

        print(
            f"Resuming at epoch {start_epoch + 1}/{EPOCHS}, "
            f"next step {start_step + 1}"
        )
    elif OUTPUT_PATH.exists():
        print("No resume checkpoint found; loading best detector weights.")
        detector.load_state_dict(
            torch.load(OUTPUT_PATH, map_location=device, weights_only=True)
        )

    else:
        initial_path = CHECKPOINT_DIR / "detector_best.pth"
        if not initial_path.exists():
            raise FileNotFoundError(f"Initial detector checkpoint not found: {initial_path}")
        print("Loading original best detector weights for fast fine-tuning.")
        detector.load_state_dict(
            torch.load(initial_path, map_location=device, weights_only=True)
        )
    for epoch in range(start_epoch, EPOCHS):
        # A deterministic permutation lets a restarted process continue at
        # the correct batch offset instead of reshuffling the whole epoch.
        epoch_generator = torch.Generator()
        epoch_generator.manual_seed(SEED + epoch)
        epoch_order = torch.randperm(
            len(train_data), generator=epoch_generator
        ).tolist()

        epoch_step = start_step if epoch == start_epoch else 0
        if epoch_step > 0:
            print(f"Skipping already-saved batches: {epoch_step}")

        detector.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        # Build a loader only from the not-yet-processed part of this epoch.
        remaining_order = epoch_order[epoch_step * BATCH_SIZE:]
        train_loader = DataLoader(
            Subset(train_data, remaining_order),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=(device.type == "cuda"),
        )
        total_steps = (len(train_data) + BATCH_SIZE - 1) // BATCH_SIZE

        for local_step, (images, references) in enumerate(train_loader):
            step = epoch_step + local_step
            images = images.to(device, non_blocking=True).clamp(0, 1)
            references = references.to(device, non_blocking=True).clamp(0, 1)

            if step % 20 == 0:
                adversarial = cw_l2_attack(
                    recognizer, images, references,
                    steps=10,
                    verification_threshold=0.4055,
                    binary_search_steps=1,
                    initial_const=10.0,
                    abort_early=True
                )
            elif step % 3 == 0:
                adversarial = fgsm_attack(
                    recognizer, images, references, epsilon=EPSILON
                )
            elif step % 3 == 1:
                adversarial = pgd_attack(
                    recognizer, images, references,
                    epsilon=EPSILON, alpha=0.005, steps=5
                )
            else:
                adversarial = mifgsm_attack(
                    recognizer, images, references,
                    epsilon=EPSILON, alpha=0.005, steps=5
                )
            clean_images, clean_residual = make_detector_inputs(images)
            adv_images, adv_residual = make_detector_inputs(adversarial)

            detector_images = torch.cat([clean_images, adv_images], dim=0)
            detector_residuals = torch.cat(
                [clean_residual, adv_residual], dim=0
            )
            targets = torch.cat([
                torch.zeros(images.size(0), dtype=torch.long, device=device),
                torch.ones(images.size(0), dtype=torch.long, device=device),
            ])

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = detector(detector_images, detector_residuals)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item() * targets.size(0)
            train_correct += (logits.argmax(dim=1) == targets).sum().item()
            train_total += targets.size(0)

            completed_step = step + 1
            if completed_step % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Step {completed_step}/{total_steps}"
                )

            if completed_step % SAVE_EVERY_STEPS == 0:
                save_resume_checkpoint(
                    detector, optimizer, scaler, epoch,
                    completed_step, best_val_loss, device
                )
                print(
                    f"Resume checkpoint saved at epoch {epoch + 1}, "
                    f"step {completed_step}."
                )

        # Save a boundary checkpoint before validation. If validation is
        # interrupted, resume will rerun validation without repeating training.
        save_resume_checkpoint(
            detector, optimizer, scaler, epoch,
            total_steps, best_val_loss, device
        )
        print("Training epoch finished; checkpoint saved before validation.")

        detector.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        val_loader = DataLoader(
            val_data,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=(device.type == "cuda"),
        )

        # Attacks need gradients with respect to input images, even in validation.
        for val_step, (images, references) in enumerate(val_loader, start=1):
            images = images.to(device, non_blocking=True).clamp(0, 1)
            references = references.to(device, non_blocking=True).clamp(0, 1)

            adversarial = pgd_attack(
                recognizer, images, references,
                epsilon=EPSILON, alpha=0.005, steps=5
            )

            clean_images, clean_residual = make_detector_inputs(images)
            adv_images, adv_residual = make_detector_inputs(adversarial)

            detector_images = torch.cat([clean_images, adv_images], dim=0)
            detector_residuals = torch.cat(
                [clean_residual, adv_residual], dim=0
            )
            targets = torch.cat([
                torch.zeros(images.size(0), dtype=torch.long, device=device),
                torch.ones(images.size(0), dtype=torch.long, device=device),
            ])

            with torch.no_grad():
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=(device.type == "cuda"),
                ):
                    logits = detector(detector_images, detector_residuals)
                    loss = criterion(logits, targets)

            val_loss_sum += loss.item() * targets.size(0)
            val_correct += (logits.argmax(dim=1) == targets).sum().item()
            val_total += targets.size(0)

            if val_step % 100 == 0:
                print(
                    f"Validation epoch {epoch + 1}/{EPOCHS} | "
                    f"Step {val_step}/{len(val_loader)}"
                )

        train_loss = train_loss_sum / max(train_total, 1)
        train_accuracy = train_correct / max(train_total, 1)
        val_loss = val_loss_sum / max(val_total, 1)
        val_accuracy = val_correct / max(val_total, 1)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(
            f"Train Loss: {train_loss:.6f} | "
            f"Train Accuracy: {train_accuracy:.4f}"
        )
        print(
            f"Validation Loss: {val_loss:.6f} | "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            atomic_save(detector.state_dict(), OUTPUT_PATH)
            print("Best detector checkpoint saved.")

        # Advance the resume pointer only after validation has completed.
        next_epoch = epoch + 1
        save_resume_checkpoint(
            detector, optimizer, scaler, next_epoch,
            0, best_val_loss, device
        )
        print("Resume checkpoint saved.")

        start_step = 0

    print("\nDetector training complete.")
    print("Best validation loss:", best_val_loss)
    print("Checkpoint:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
