
import torch
import torch.nn.functional as F


def bpda_pgd_attack(
    model,
    images,
    reference_images,
    purifier,
    epsilon=0.03,
    alpha=0.005,
    steps=10
):
    original = images.detach().clone()
    adversarial = original.clone()

    with torch.no_grad():
        purified_reference = purifier.purify(reference_images)
        reference_embeddings, _ = model(purified_reference)

    for _ in range(steps):
        adversarial = adversarial.detach().requires_grad_(True)

        purified = purifier.purify(adversarial)

        # BPDA: forward uses purifier; backward approximates identity.
        bpda_output = adversarial + (
            purified - adversarial
        ).detach()

        embeddings, _ = model(bpda_output)

        similarity = F.cosine_similarity(
            embeddings,
            reference_embeddings,
            dim=1
        )

        loss = -similarity.mean()

        gradient = torch.autograd.grad(
            loss, adversarial
        )[0]

        adversarial = adversarial.detach() + (
            alpha * gradient.sign()
        )

        delta = torch.clamp(
            adversarial - original,
            min=-epsilon,
            max=epsilon
        )

        adversarial = (original + delta).clamp(0, 1)

    return adversarial.detach()
