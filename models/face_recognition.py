import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FaceRecognitionModel(nn.Module):
    def __init__(self, embedding_dim=512, num_classes=10572):
        super().__init__()

        self.backbone = models.resnet18(weights=None)
        input_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.embedding = nn.Linear(input_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        raw_embeddings = self.embedding(features)
        embeddings = F.normalize(raw_embeddings, p=2, dim=1)
        logits = self.classifier(raw_embeddings)

        return embeddings, logits


if __name__ == "__main__":
    model = FaceRecognitionModel()
    sample = torch.randn(2, 3, 112, 112)

    embeddings, logits = model(sample)

    print("Embedding shape:", embeddings.shape)
    print("Logits shape:", logits.shape)
    print("Embedding norms:", embeddings.norm(dim=1))
