
import torch
import torch.nn as nn


class FaceGuardDetector(nn.Module):
    """
    Binary adversarial detector.

    Input:
        Original RGB image + purifier residual (6 channels)

    Output:
        Logits for:
            0 = Clean
            1 = Adversarial
    """

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, images, residual):
        if images.ndim != 4 or residual.ndim != 4:
            raise ValueError("Inputs must have shape [B, C, H, W]")

        if images.shape != residual.shape:
            raise ValueError("Images and residuals must have identical shapes")

        if images.shape[1] != 3:
            raise ValueError("Expected RGB images with 3 channels")

        combined = torch.cat(
            [images, residual],
            dim=1
        )

        features = self.features(combined)
        logits = self.classifier(features)

        return logits

    @torch.no_grad()
    def predict(self, images, purifier):
        """
        Predict clean/adversarial labels.

        Returns:
            predictions: class indices
            probabilities: class probabilities
        """

        self.eval()
        purifier.eval()

        purified = purifier.purify(images)
        residual = images - purified

        logits = self.forward(images, residual)
        probabilities = torch.softmax(logits, dim=1)

        predictions = probabilities.argmax(dim=1)

        return predictions, probabilities