import torch
import torch.nn.functional as F

def fgsm_attack(model, images, reference_images, epsilon=0.03):
    """
    Untargeted face verification dodging attack.
    Reduces cosine similarity with genuine reference images.
    """

    adversarial_images = images.detach().clone()
    adversarial_images.requires_grad_(True)

    with torch.no_grad():
        reference_embeddings = model(reference_images)

    adversarial_embeddings = model(adversarial_images)

    similarity = F.cosine_similarity(
        adversarial_embeddings,
        reference_embeddings,
        dim=1
    )

    loss = -similarity.mean()

    gradients = torch.autograd.grad(
        loss, adversarial_images
    )[0]

    adversarial_images = (
        images + epsilon * gradients.sign()
    ).clamp(0, 1)

    return adversarial_images.detach()
