
import pickle
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from io import BytesIO
from torchvision import transforms

from models.face_recognition import FaceRecognitionModel
from models.purifier import FaceGuardPurifier

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from attacks.mifgsm import mifgsm_attack
from attacks.cw_l2 import cw_l2_attack
from attacks.eot_pgd import eot_pgd_attack
from attacks.bpda_pgd import bpda_pgd_attack


def calculate_accuracy(threshold, scores, labels):
    predictions = scores >= threshold
    return np.mean(predictions == labels)


def calculate_fold_thresholds(scores, labels, folds, thresholds_grid):
    fold_thresholds = []

    for fold_index in range(len(folds)):
        train_indices = np.concatenate([
            folds[i]
            for i in range(len(folds))
            if i != fold_index
        ])

        train_scores = scores[train_indices]
        train_labels = labels[train_indices]

        accuracies = np.array([
            calculate_accuracy(t, train_scores, train_labels)
            for t in thresholds_grid
        ])

        best_threshold = float(
            thresholds_grid[np.argmax(accuracies)]
        )

        fold_thresholds.append(best_threshold)

        print(
            f"Fold {fold_index + 1}/10 "
            f"Threshold: {best_threshold:.4f}"
        )

    pair_thresholds = np.empty(len(labels), dtype=np.float32)

    for fold_index, fold_indices in enumerate(folds):
        pair_thresholds[fold_indices] = fold_thresholds[fold_index]

    return pair_thresholds


def calculate_asr(clean_scores, adversarial_scores, thresholds):
    eligible = clean_scores >= thresholds
    successful = eligible & (adversarial_scores < thresholds)

    if eligible.sum() == 0:
        return 0.0, 0

    return (
        float(successful.sum() / eligible.sum()),
        int(eligible.sum())
    )


def extract_embeddings(model, images, device, purifier=None):
    embeddings_list = []

    with torch.no_grad():
        for start in range(0, len(images), 32):
            batch = images[start:start + 32]

            if purifier is not None:
                batch = purifier.purify(batch)

            with torch.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):
                embeddings, _ = model(batch)

            embeddings_list.append(embeddings.float())

            processed = min(start + 32, len(images))
            if processed % 1000 == 0 or processed == len(images):
                print(f"Processed embeddings: {processed}/{len(images)}")

    return torch.cat(embeddings_list, dim=0)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load LFW dataset
    with open(
        "datasets/download/faces_webface_112x112/lfw.bin", "rb"
    ) as f:
        images, issame = pickle.load(f, encoding="bytes")

    labels = np.asarray(issame, dtype=bool)

    print("Total images:", len(images))
    print("Total pairs:", len(labels))
    print("Genuine pairs:", int(labels.sum()))

    # Load models
    model = FaceRecognitionModel(
        num_classes=10572
    ).to(device)

    purifier = FaceGuardPurifier().to(device)

    model.load_state_dict(torch.load(
        "results/checkpoints/face_recognition_best.pth",
        map_location=device,
        weights_only=True
    ))

    purifier.load_state_dict(torch.load(
        "results/checkpoints/purifier_gaussian_best.pth",
        map_location=device,
        weights_only=True
    ))

    model.eval()
    purifier.eval()

    # Convert LFW images to tensors
    transform = transforms.ToTensor()
    image_tensors = []

    for img_bytes in images:
        image = Image.open(
            BytesIO(img_bytes)
        ).convert("RGB")

        image_tensors.append(transform(image))

    all_images = torch.stack(image_tensors).to(device)

    # Extract original clean embeddings
    print("\nExtracting original clean embeddings...")

    clean_embeddings = extract_embeddings(
        model, all_images, device
    )

    clean_scores = F.cosine_similarity(
        clean_embeddings[0::2],
        clean_embeddings[1::2],
        dim=1
    ).cpu().numpy()

    # Extract purified clean embeddings
    print("\nExtracting purified clean embeddings...")

    purified_embeddings = extract_embeddings(
        model, all_images, device, purifier
    )

    purified_scores = F.cosine_similarity(
        purified_embeddings[0::2],
        purified_embeddings[1::2],
        dim=1
    ).cpu().numpy()

    # Deterministic 10-fold threshold calibration
    num_folds = 10

    folds = np.array_split(
        np.arange(len(labels)), num_folds
    )

    thresholds_grid = np.linspace(-1.0, 1.0, 4001)

    print("\nOriginal clean threshold calibration")

    pair_thresholds = calculate_fold_thresholds(
        clean_scores,
        labels,
        folds,
        thresholds_grid
    )

    print("\nPurified clean threshold calibration")

    purified_pair_thresholds = calculate_fold_thresholds(
        purified_scores,
        labels,
        folds,
        thresholds_grid
    )

    # Select genuine pairs
    genuine_indices = np.where(labels)[0]

    first_indices = genuine_indices * 2
    second_indices = first_indices + 1

    attack_images = all_images[first_indices]
    reference_images = all_images[second_indices]

    clean_genuine_scores = clean_scores[labels]
    genuine_thresholds = pair_thresholds[labels]

    purified_genuine_scores = purified_scores[labels]
    purified_genuine_thresholds = purified_pair_thresholds[labels]

    print("\nClean genuine-pair baseline")
    print(
        "Mean cosine similarity:",
        round(float(clean_genuine_scores.mean()), 4)
    )

    print("\nPurified genuine-pair baseline")
    print(
        "Mean cosine similarity:",
        round(float(purified_genuine_scores.mean()), 4)
    )

    # Run attacks
    attack_names = [
        "FGSM",
        "PGD",
        "MI-FGSM",
        "CW-L2",
        "EOT-PGD",
        "BPDA-PGD"
    ]

    for name in attack_names:
        print(f"\nRunning {name}...")

        adversarial_scores = []
        max_perturbation = 0.0

        for start in range(0, len(attack_images), 16):
            batch_images = attack_images[start:start + 16]
            batch_references = reference_images[start:start + 16]

            # Generate adversarial images
            if name == "FGSM":
                adversarial = fgsm_attack(
                    model, batch_images, batch_references
                )

            elif name == "PGD":
                adversarial = pgd_attack(
                    model, batch_images, batch_references
                )

            elif name == "MI-FGSM":
                adversarial = mifgsm_attack(
                    model, batch_images, batch_references
                )

            elif name == "CW-L2":
                adversarial = cw_l2_attack(
                    model,
                    batch_images,
                    batch_references,
                    steps=100
                )

            elif name == "EOT-PGD":
                adversarial = eot_pgd_attack(
                    model,
                    batch_images,
                    batch_references,
                    steps=10,
                    eot_samples=5
                )

            else:
                adversarial = bpda_pgd_attack(
                    model,
                    batch_images,
                    batch_references,
                    purifier,
                    steps=10
                )

            # Validate adversarial images
            if not torch.isfinite(adversarial).all():
                raise RuntimeError(
                    f"{name}: Non-finite adversarial values"
                )

            if adversarial.min().item() < 0 or adversarial.max().item() > 1:
                raise RuntimeError(
                    f"{name}: Pixel range violation"
                )

            batch_perturbation = (
                adversarial - batch_images
            ).abs().max().item()

            max_perturbation = max(
                max_perturbation,
                batch_perturbation
            )

            if name != "CW-L2" and batch_perturbation > 0.03001:
                raise RuntimeError(
                    f"{name}: Epsilon constraint exceeded"
                )

            # Evaluate BPDA through purifier + recognizer
            with torch.no_grad():

                if name == "BPDA-PGD":
                    eval_adversarial = purifier.purify(adversarial)
                    eval_references = purifier.purify(batch_references)
                else:
                    eval_adversarial = adversarial
                    eval_references = batch_references

                adv_embeddings, _ = model(eval_adversarial)
                reference_embeddings, _ = model(eval_references)

                scores = F.cosine_similarity(
                    adv_embeddings,
                    reference_embeddings,
                    dim=1
                )

            adversarial_scores.extend(
                scores.cpu().numpy()
            )

            processed = min(
                start + 16,
                len(attack_images)
            )

            print(
                f"Processed {processed}/{len(attack_images)}"
            )

        # Convert only after all batches are complete
        adversarial_scores = np.asarray(
            adversarial_scores
        )

        # Use matching clean baseline and thresholds
        if name == "BPDA-PGD":
            baseline_scores = purified_genuine_scores
            evaluation_thresholds = purified_genuine_thresholds
        else:
            baseline_scores = clean_genuine_scores
            evaluation_thresholds = genuine_thresholds

        asr, eligible_count = calculate_asr(
            baseline_scores,
            adversarial_scores,
            evaluation_thresholds
        )

        similarity_reduction = (
            baseline_scores.mean()
            - adversarial_scores.mean()
        )

        print(f"\n{name} Results")
        print("ASR:", round(asr, 4))
        print("Eligible genuine pairs:", eligible_count)

        print(
            "Mean adversarial similarity:",
            round(float(adversarial_scores.mean()), 4)
        )

        print(
            "Mean similarity reduction:",
            round(float(similarity_reduction), 4)
        )

        print(
            "Maximum perturbation:",
            round(max_perturbation, 6)
        )

    print("\nAll attack evaluations completed.")


if __name__ == "__main__":
    main()
