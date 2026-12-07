
import torch
import torch.nn.functional as F


def mifgsm_attack(
    model,
    images,
    reference_images,
    epsilon=0.03,
    alpha=0.005,
    steps=10,
    decay=1.0
):
    original = images.detach().clone()
    adversarial = original.clone()
    momentum = torch.zeros_like(original)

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

        grad_norm = gradients.abs().mean(
            dim=(1, 2, 3), keepdim=True
        )

        normalized_gradients = gradients / (grad_norm + 1e-12)

        momentum = decay * momentum + normalized_gradients

        adversarial = adversarial.detach() + alpha * momentum.sign()

        delta = torch.clamp(
            adversarial - original,
            min=-epsilon,
            max=epsilon
        )

        adversarial = (original + delta).clamp(0, 1)

    return adversarial.detach()
