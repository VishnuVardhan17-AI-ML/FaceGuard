import torch
import torch.nn.functional as F

def bpda_pgd_attack(model, images, reference_images, purifier, epsilon=0.03, alpha=0.005, steps=10):
    original = images.detach().clone()
    adversarial = original.clone()

    with torch.no_grad():
        reference_embeddings = model(purifier(reference_images))

    for _ in range(steps):
        adversarial.requires_grad_(True)
        purified = purifier(adversarial)
        bpda_output = adversarial + (purified - adversarial).detach()
        embeddings = model(bpda_output)
        similarity = F.cosine_similarity(embeddings, reference_embeddings, dim=1)
        loss = -similarity.mean()
        gradient = torch.autograd.grad(loss, adversarial)[0]
        adversarial = adversarial.detach() + alpha * gradient.sign()
        delta = torch.clamp(adversarial - original, min=-epsilon, max=epsilon)
        adversarial = (original + delta).clamp(0, 1)

    return adversarial.detach()
