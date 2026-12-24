import torch
import torch.nn.functional as F


def _get_embeddings(model, images):
    """Support models returning either embeddings or (embeddings, logits)."""
    output = model(images)
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def cw_l2_attack(
    model,
    images,
    reference_images,
    steps=1000,
    learning_rate=0.01,
    confidence=0.0,
    verification_threshold=0.4055,
    binary_search_steps=9,
    initial_const=1e-2,
    abort_early=True,
):
    """
    CW-L2 untargeted face-verification dodging attack.

    Objective:
        L2(x_adv, x) + c * max(similarity - (threshold - confidence), 0)

    Images must be float tensors in [0, 1].
    The attack minimizes L2 distortion while reducing cosine similarity
    below the verification threshold.

    Returns:
        Adversarial images with the same shape as `images`.
    """

    if images.shape != reference_images.shape:
        raise ValueError(
            "images and reference_images must have identical shapes."
        )

    if images.min() < 0 or images.max() > 1:
        raise ValueError("Input images must be in the [0, 1] range.")

    if steps < 1 or binary_search_steps < 1:
        raise ValueError("steps and binary_search_steps must be positive.")

    device = images.device
    original = images.detach()
    references = reference_images.detach()

    batch_size = original.shape[0]

    # Keep model weights fixed; gradients are required only for the input.
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            reference_embeddings = F.normalize(
                _get_embeddings(model, references), p=2, dim=1
            )

        # Map [0, 1] pixels to [-1, 1], then initialize tanh-space variable.
        original_scaled = original * 2.0 - 1.0
        original_scaled = original_scaled.clamp(-0.999999, 0.999999)

        w_original = torch.atanh(original_scaled)

        lower_bound = torch.zeros(batch_size, device=device)
        upper_bound = torch.full(
            (batch_size,), float("inf"), device=device
        )
        constants = torch.full(
            (batch_size,), initial_const, device=device
        )

        best_l2 = torch.full(
            (batch_size,), float("inf"), device=device
        )
        best_adversarial = original.clone()

        target_similarity = verification_threshold - confidence

        for search_step in range(binary_search_steps):
            w = (w_original.detach() + 1e-3 * torch.randn_like(w_original)).requires_grad_(True)

            optimizer = torch.optim.Adam(
                [w], lr=learning_rate
            )

            batch_best_l2 = torch.full(
                (batch_size,), float("inf"), device=device
            )
            batch_best_adversarial = original.clone()
            batch_success = torch.zeros(
                batch_size, dtype=torch.bool, device=device
            )

            previous_loss = float("inf")

            for iteration in range(steps):
                optimizer.zero_grad(set_to_none=True)

                # tanh output is always in [-1, 1].
                adversarial_scaled = torch.tanh(w)

                # Convert back to [0, 1].
                adversarial = (adversarial_scaled + 1.0) / 2.0

                embeddings = F.normalize(
                    _get_embeddings(model, adversarial), p=2, dim=1
                )

                similarity = F.cosine_similarity(
                    embeddings, reference_embeddings, dim=1
                )

                l2_distance = (
                    (adversarial - original)
                    .flatten(1)
                    .pow(2)
                    .sum(dim=1)
                )

                attack_loss = F.relu(
                    similarity - target_similarity
                )

                per_sample_loss = (
                    l2_distance + constants * attack_loss
                )

                loss = per_sample_loss.sum()
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    success = similarity < target_similarity

                    improved = (
                        success
                        & (l2_distance < batch_best_l2)
                    )

                    batch_best_l2[improved] = l2_distance[improved]
                    batch_best_adversarial[improved] = (
                        adversarial[improved]
                    )
                    batch_success |= success

                # Early stopping check.
                if abort_early and iteration % max(steps // 10, 1) == 0:
                    current_loss = loss.item()

                    if current_loss > previous_loss * 0.9999:
                        break

                    previous_loss = current_loss

            # Update global best successful adversarial examples.
            with torch.no_grad():
                improved_global = (
                    batch_success & (batch_best_l2 < best_l2)
                )

                best_l2[improved_global] = (
                    batch_best_l2[improved_global]
                )
                best_adversarial[improved_global] = (
                    batch_best_adversarial[improved_global]
                )

                # Binary search: success -> smaller c; failure -> larger c.
                succeeded = batch_success

                upper_bound[succeeded] = torch.minimum(
                    upper_bound[succeeded],
                    constants[succeeded],
                )

                lower_bound[~succeeded] = torch.maximum(
                    lower_bound[~succeeded],
                    constants[~succeeded],
                )

                finite_upper = torch.isfinite(upper_bound)

                constants[finite_upper] = (
                    lower_bound[finite_upper]
                    + upper_bound[finite_upper]
                ) / 2.0

                constants[~finite_upper] *= 10.0

        # Keep original images for samples where no successful attack was found.
        successful_samples = torch.isfinite(best_l2)

        result = original.clone()
        result[successful_samples] = best_adversarial[successful_samples]

        return result.detach()

    finally:
        model.train(was_training)
