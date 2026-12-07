
import torch
import torch.nn.functional as F


def eot_pgd_attack(
    model,
    images,
    reference_images,
    epsilon=0.03,
    alpha=0.005,
    steps=10,
    eot_samples=5
):
    original = images.detach().clone()
    adversarial = original.clone()

    with torch.no_grad():
        reference_embeddings, _ = model(reference_images)

    for _ in range(steps):
        adversarial = adversarial.detach().requires_grad_(True)
        total_gradient = torch.zeros_like(adversarial)

        for _ in range(eot_samples):
            brightness = torch.empty(
                adversarial.size(0), 1, 1, 1,
                device=adversarial.device
            ).uniform_(0.9, 1.1)

            transformed = (
                adversarial * brightness
            ).clamp(0, 1)

            embeddings, _ = model(transformed)

            similarity = F.cosine_similarity(
                embeddings,
                reference_embeddings,
                dim=1
            )

            loss = -similarity.mean()

            gradient = torch.autograd.grad(
                loss, adversarial
            )[0]

            total_gradient += gradient.detach()

        average_gradient = total_gradient / eot_samples

        adversarial = adversarial.detach() + (
            alpha * average_gradient.sign()
        )

        delta = torch.clamp(
            adversarial - original,
            min=-epsilon,
            max=epsilon
        )

        adversarial = (original + delta).clamp(0, 1)

    return adversarial.detach()
