import torch
import torch.nn as nn
import torch.nn.functional as F
import torchattacks


class VerificationAttackModel(nn.Module):
    def __init__(self, model, references, scale=20.0, dlr=False):
        super().__init__()
        self.model = model
        self.references = references
        self.scale = scale
        self.dlr = dlr

    def forward(self, images):
        embeddings, _ = self.model(images)

        with torch.no_grad():
            reference_embeddings, _ = self.model(self.references)

        similarity = F.cosine_similarity(
            embeddings, reference_embeddings, dim=1
        )
        score = self.scale * (similarity - 0.4055)

        zero = torch.zeros_like(score)

        if self.dlr:
            return torch.stack([
                score,
                zero,
                -torch.ones_like(score),
                -2 * torch.ones_like(score)
            ], dim=1)

        return torch.stack([
            -score,
            score,
            zero
        ], dim=1)


def auto_verification_attack(name, model, images, references,
                             epsilon=0.03):
    is_dlr = name == "APGD-DLR"

    wrapper = VerificationAttackModel(
        model, references, dlr=is_dlr
    ).to(images.device)
    wrapper.eval()

    labels = torch.full(
        (images.size(0),),
        0 if is_dlr else 1,
        dtype=torch.long,
        device=images.device
    )

    if name == "APGD-CE":
        attack = torchattacks.APGD(
            wrapper, norm="Linf", eps=epsilon,
            steps=10, n_restarts=1, loss="ce"
        )
    elif name == "APGD-DLR":
        attack = torchattacks.APGD(
            wrapper, norm="Linf", eps=epsilon,
            steps=10, n_restarts=1, loss="dlr"
        )
    elif name == "FAB":
        attack = torchattacks.FAB(
            wrapper, norm="Linf", eps=epsilon,
            steps=10, n_restarts=1, n_classes=3
        )
    elif name == "Square":
        attack = torchattacks.Square(
            wrapper, norm="Linf", eps=epsilon,
            n_queries=500, n_restarts=1
        )
    else:
        raise ValueError(f"Unknown AutoAttack method: {name}")

    return attack(images, labels).detach()
