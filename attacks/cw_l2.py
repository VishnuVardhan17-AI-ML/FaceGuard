
import torch
import torch.nn.functional as F


def cw_l2_attack(
    model,
    images,
    reference_images,
    steps=100,
    learning_rate=0.01,
    confidence=0.0
):
    """
    Simplified CW-style untargeted face verification attack.
    Minimizes L2 distortion while reducing reference similarity.
    """

    original = images.detach().clone()
    adversarial = original.clone().requires_grad_(True)

    optimizer = torch.optim.Adam(
        [adversarial],
        lr=learning_rate
    )

    with torch.no_grad():
        reference_embeddings, _ = model(reference_images)

    for _ in range(steps):
        optimizer.zero_grad()

        embeddings, _ = model(adversarial)

        similarity = F.cosine_similarity(
            embeddings,
            reference_embeddings,
            dim=1
        )

        l2_distance = (
            (adversarial - original) ** 2
        ).flatten(1).sum(dim=1)

        attack_loss = F.relu(similarity - confidence)

        loss = (l2_distance + attack_loss).mean()

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            adversarial.clamp_(0, 1)

    return adversarial.detach()
