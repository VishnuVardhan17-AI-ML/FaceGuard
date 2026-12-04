import torch
import torch.nn as nn
from torchvision import models

class FaceRecognitionModel(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()

        self.backbone = models.resnet18(weights=None)
        input_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.embedding = nn.Linear(input_features, embedding_dim)

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.embedding(features)
        return nn.functional.normalize(embeddings, p=2, dim=1)

if __name__ == "__main__":
    model = FaceRecognitionModel()
    sample = torch.randn(2, 3, 112, 112)
    output = model(sample)

    print("Input shape:", sample.shape)
    print("Embedding shape:", output.shape)
    print("Embedding norms:", output.norm(dim=1))