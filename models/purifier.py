import torch
import torch.nn as nn

class FaceGuardPurifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1)
        )

        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, images):
        return self.network(images)

    def purify(self, images):
        estimated_noise = self.forward(images)
        return (images - estimated_noise).clamp(0, 1)

    def repeated_purify(self, images, iterations=1):
        purified = images

        for _ in range(iterations):
            purified = self.purify(purified)

        return purified
