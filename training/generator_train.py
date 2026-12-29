import os
import csv
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from models.generator import FaceGuardGenerator
from models.face_recognition import FaceRecognitionModel
from training.recordio_dataset import FaceRecordIODataset


SEED = 42
DATASET_ROOT = "datasets/download/faces_webface_112x112"
RECOGNIZER_CHECKPOINT = "results/checkpoints/face_recognition_best.pth"
OUTPUT_DIR = "results/checkpoints"
HISTORY_PATH = "results/generator_training_history.csv"

BATCH_SIZE = 4
EPOCHS = 10
MAX_IMAGES = 4000
LEARNING_RATE = 0.0002
EPSILON = 0.03

random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
os.makedirs(OUTPUT_DIR, exist_ok=True)

dataset = FaceRecordIODataset(DATASET_ROOT)

if len(dataset) < 2:
    raise RuntimeError("Dataset has insufficient images.")

if MAX_IMAGES and len(dataset) > MAX_IMAGES:
    dataset, _ = random_split(
        dataset,
        [MAX_IMAGES, len(dataset) - MAX_IMAGES],
        generator=torch.Generator().manual_seed(SEED)
    )

val_size = max(1, int(0.1 * len(dataset)))
train_size = len(dataset) - val_size

train_set, val_set = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

recognizer = FaceRecognitionModel(num_classes=10572).to(device)
recognizer.load_state_dict(
    torch.load(RECOGNIZER_CHECKPOINT, map_location=device, weights_only=True)
)
recognizer.eval()

for parameter in recognizer.parameters():
    parameter.requires_grad = False

generator = FaceGuardGenerator(epsilon=EPSILON).to(device)
optimizer = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE)

def unpack_batch(batch):
    images = batch[0] if isinstance(batch, (tuple, list)) else batch
    return images.to(device=device, dtype=torch.float32)

def objective(images):
    noise = torch.randn(images.size(0), 8, images.size(2), images.size(3), device=device)
    perturbation = generator(images, noise)
    adversarial = (images + perturbation).clamp(0, 1)

    with torch.no_grad():
        clean_embeddings = F.normalize(recognizer(images)[0], dim=1)

    adversarial_embeddings = F.normalize(recognizer(adversarial)[0], dim=1)

    similarity = F.cosine_similarity(
        adversarial_embeddings, clean_embeddings, dim=1
    )

    attack_loss = similarity.mean()
    perturbation_loss = perturbation.abs().mean()

    total_loss = attack_loss + 0.05 * perturbation_loss
    return total_loss, attack_loss.detach(), perturbation_loss.detach()

best_val_loss = float("inf")

with open(HISTORY_PATH, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["epoch", "train_loss", "val_loss", "train_similarity", "val_similarity"])

    for epoch in range(EPOCHS):
        generator.train()
        train_losses, train_similarities = [], []

        for batch in train_loader:
            images = unpack_batch(batch)
            optimizer.zero_grad()

            loss, attack_loss, _ = objective(images)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_similarities.append(attack_loss.item())

        generator.eval()
        val_losses, val_similarities = [], []

        with torch.no_grad():
            for batch in val_loader:
                images = unpack_batch(batch)
                loss, attack_loss, _ = objective(images)
                val_losses.append(loss.item())
                val_similarities.append(attack_loss.item())

        train_loss = sum(train_losses) / max(1, len(train_losses))
        val_loss = sum(val_losses) / max(1, len(val_losses))
        train_similarity = sum(train_similarities) / max(1, len(train_similarities))
        val_similarity = sum(val_similarities) / max(1, len(val_similarities))

        writer.writerow([
            epoch + 1, train_loss, val_loss,
            train_similarity, val_similarity
        ])
        file.flush()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train: {train_loss:.5f} | Val: {val_loss:.5f} | "
            f"Train Sim: {train_similarity:.5f} | Val Sim: {val_similarity:.5f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                generator.state_dict(),
                os.path.join(OUTPUT_DIR, "generator_best.pth")
            )

print("Generator training completed.")
print("Best validation loss:", best_val_loss)
print("History:", HISTORY_PATH)
