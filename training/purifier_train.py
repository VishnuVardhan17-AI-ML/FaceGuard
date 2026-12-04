import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from models.purifier import FaceGuardPurifier
from training.recordio_dataset import FaceRecordIODataset

def main():
    device = torch.device("cpu")
    print("Device:", device)

    dataset = FaceRecordIODataset("datasets/download/CASIA-WebFace")
    dataset = Subset(dataset, range(min(2000, len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    model = FaceGuardPurifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    model.train()

    for epoch in range(1):
        total_loss = 0.0

        for images, _ in loader:
            images = images.to(device)

            noise = torch.randn_like(images) * 0.03
            noisy_images = (images + noise).clamp(0, 1)
            target_noise = noisy_images - images

            predicted_noise = model(noisy_images)
            loss = criterion(predicted_noise, target_noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print("Epoch:", epoch + 1, "Loss:", total_loss / len(loader))

    os.makedirs("results/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "results/checkpoints/purifier_smoke_test.pth")
    print("Checkpoint saved successfully")

if __name__ == "__main__":
    main()