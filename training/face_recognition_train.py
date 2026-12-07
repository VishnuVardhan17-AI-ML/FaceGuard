import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from models.face_recognition import FaceRecognitionModel
from training.recordio_dataset import FaceRecordIODataset


def main():
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dataset = FaceRecordIODataset(
        "datasets/download/faces_webface_112x112",
        transform=transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
    )

    total = len(dataset)
    val_size = int(total * 0.1)
    train_size = total - val_size

    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(
        train_set, batch_size=32, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_set, batch_size=32, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda")
    )

    model = FaceRecognitionModel(num_classes=10572).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs("results/checkpoints", exist_ok=True)
    best_val_accuracy = 0.0

    for epoch in range(3):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0

        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                embeddings, logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_count += labels.size(0)

            if (step + 1) % 500 == 0:
                print(
                    f"Epoch {epoch + 1}/3 | Step {step + 1}/{len(train_loader)} "
                    f"| Loss: {loss.item():.4f}"
                )

        train_loss = train_loss_sum / train_count
        train_accuracy = train_correct / train_count

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, dtype=torch.long, non_blocking=True)

                with torch.autocast(device_type=device.type, enabled=use_amp):
                    embeddings, logits = model(images)
                    loss = criterion(logits, labels)

                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_count += labels.size(0)

        val_loss = val_loss_sum / val_count
        val_accuracy = val_correct / val_count

        print(
            f"Epoch {epoch + 1}/3 | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(),
                       "results/checkpoints/face_recognition_best.pth")
            print("Best face recognition checkpoint saved.")

    print("Training complete.")
    print("Best validation accuracy:", best_val_accuracy)


if __name__ == "__main__":
    main()
