import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

from models.purifier import FaceGuardPurifier
from training.recordio_dataset import FaceRecordIODataset


def add_noise(images):
    sigma = torch.empty(
        images.size(0), 1, 1, 1, device=images.device
    ).uniform_(0.01, 0.05)

    noisy = (images + torch.randn_like(images) * sigma).clamp(0, 1)
    target_noise = noisy - images
    return noisy, target_noise


def main():
    random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dataset = FaceRecordIODataset(
        "datasets/download/faces_webface_112x112"
    )

    total = min(10000, len(dataset))
    subset = Subset(dataset, range(total))

    train_size = int(total * 0.9)
    val_size = total - train_size

    train_set, val_set = random_split(
        subset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_set, batch_size=8, shuffle=True, num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_set, batch_size=8, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    model = FaceGuardPurifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    criterion = nn.MSELoss()

    os.makedirs("results/checkpoints", exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(5):
        model.train()
        train_total = 0.0

        for images, _ in train_loader:
            images = images.to(device, non_blocking=True)
            noisy, target_noise = add_noise(images)

            predicted_noise = model(noisy)
            loss = criterion(predicted_noise, target_noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_total += loss.item() * images.size(0)

        train_loss = train_total / len(train_set)

        model.eval()
        val_total = 0.0

        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device, non_blocking=True)
                noisy, target_noise = add_noise(images)

                predicted_noise = model(noisy)
                loss = criterion(predicted_noise, target_noise)
                val_total += loss.item() * images.size(0)

        val_loss = val_total / len(val_set)

        print(
            f"Epoch {epoch + 1}/5 | "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                model.state_dict(),
                "results/checkpoints/purifier_gaussian_best.pth"
            )
            print("Best checkpoint saved.")

    print("Training complete.")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    main()
