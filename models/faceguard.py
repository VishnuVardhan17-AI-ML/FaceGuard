import torch
import torch.nn as nn

from models.generator import FaceGuardGenerator
from models.purifier import FaceGuardPurifier
from models.detector import FaceGuardDetector


class FaceGuardSystem(nn.Module):
    def __init__(self, purification_iterations=1):
        super().__init__()

        self.generator = FaceGuardGenerator()
        self.purifier = FaceGuardPurifier()
        self.detector = FaceGuardDetector()

        self.purification_iterations = purification_iterations

    def generate_adversarial(self, images, noise=None):
        return self.generator.generate(images, noise)

    def forward(self, images, noise=None):
        adversarial, perturbation = self.generate_adversarial(
            images, noise
        )

        purified = self.purifier.repeated_purify(
            adversarial,
            iterations=self.purification_iterations
        )

        residual = adversarial - purified

        detector_logits = self.detector(adversarial, residual)
        detector_probabilities = torch.softmax(detector_logits, dim=1)

        return {
            "adversarial": adversarial,
            "perturbation": perturbation,
            "purified": purified,
            "residual": residual,
            "detector_logits": detector_logits,
            "detector_probabilities": detector_probabilities,
            "detector_predictions": detector_logits.argmax(dim=1)
        }

    def defend(self, images):
        purified = self.purifier.repeated_purify(
            images,
            iterations=self.purification_iterations
        )

        residual = images - purified
        logits = self.detector(images, residual)
        probabilities = torch.softmax(logits, dim=1)

        return purified, logits.argmax(dim=1), probabilities
