
import torch
import torch.nn.functional as F


def pgd_attack(
    model,
    images,
    reference_images,
    epsilon=0.03,
    alpha=0.005,
    steps=10
):
    original = images.detach().clone()
    adversarial = original.clone()

    with torch.no_grad():
        reference_embeddings, _ = model(reference_images)

    for _ in range(steps):
        adversarial = adversarial.detach().requires_grad_(True)

        embeddings, _ = model(adversarial)

        similarity = F.cosine_similarity(
            embeddings,
            reference_embeddings,
            dim=1
        )

        loss = -similarity.mean()

        gradients = torch.autograd.grad(
            loss, adversarial
        )[0]

        adversarial = adversarial.detach() + alpha * gradients.sign()

        delta = torch.clamp(
            adversarial - original,
            min=-epsilon,
            max=epsilon
        )

        adversarial = (original + delta).clamp(0, 1)

    return adversarial.detach()
