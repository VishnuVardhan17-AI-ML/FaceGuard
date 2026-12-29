import torch
import torch.nn as nn


class FaceGuardGenerator(nn.Module):
    """
    Generates bounded adversarial perturbations from an image and random noise.
    G(x, z) -> perturbation
    """

    def __init__(self, noise_channels=8, base_channels=32, epsilon=0.03):
        super().__init__()
        self.epsilon = epsilon

        self.network = nn.Sequential(
            nn.Conv2d(3 + noise_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 3, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, images, noise=None):
        batch, _, height, width = images.shape

        if noise is None:
            noise = torch.randn(
                batch, 8, height, width,
                device=images.device,
                dtype=images.dtype
            )

        if noise.shape != (batch, 8, height, width):
            raise ValueError("Noise must have shape [B, 8, H, W]")

        combined = torch.cat([images, noise], dim=1)
        perturbation = self.epsilon * self.network(combined)

        return perturbation

    def generate(self, images, noise=None):
        perturbation = self.forward(images, noise)
        adversarial = (images + perturbation).clamp(0, 1)
        return adversarial, perturbation
