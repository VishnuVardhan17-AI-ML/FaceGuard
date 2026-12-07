
import torch
import torch.nn.functional as F


def fgsm_attack(model, images, reference_images, epsilon=0.03):
    """
    Untargeted face verification dodging attack.
    Reduces cosine similarity with genuine reference images.
    """

    original = images.detach().clone()
    adversarial = original.clone().requires_grad_(True)

    with torch.no_grad():
        reference_embeddings, _ = model(reference_images)

    adversarial_embeddings, _ = model(adversarial)

    similarity = F.cosine_similarity(
        adversarial_embeddings,
        reference_embeddings,
        dim=1
    )

    loss = -similarity.mean()

    gradients = torch.autograd.grad(loss, adversarial)[0]

    adversarial = (
        original + epsilon * gradients.sign()
    ).clamp(0, 1)

    return adversarial.detach()
