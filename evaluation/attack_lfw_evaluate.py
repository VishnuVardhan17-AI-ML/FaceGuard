
import os
import csv
import json
import pickle
from datetime import datetime, timezone
from io import BytesIO

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from models.face_recognition import FaceRecognitionModel
from models.purifier import FaceGuardPurifier

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from attacks.mifgsm import mifgsm_attack
from attacks.cw_l2_canonical import cw_l2_attack
from attacks.eot_pgd import eot_pgd_attack
from attacks.bpda_pgd import bpda_pgd_attack
from attacks.autoattack_verification import auto_verification_attack


# ---------------- CONFIGURATION ----------------

RESULTS_DIR = "results/evaluations"
DATASET_PATH = "datasets/download/faces_webface_112x112/lfw.bin"

MODEL_CHECKPOINT = "results/checkpoints/face_recognition_best.pth"

PURIFIER_CHECKPOINTS = {
    "Gaussian": "results/checkpoints/purifier_gaussian_best.pth",
    "Adversarial": "results/checkpoints/purifier_adversarial_best.pth"
}

EPSILON = 0.03
NUM_FOLDS = 10
BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- METRICS ----------------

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
            calculate_accuracy(
                threshold,
                train_scores,
                train_labels
            )
            for threshold in thresholds_grid
        ])

        best_threshold = float(
            thresholds_grid[np.argmax(accuracies)]
        )

        fold_thresholds.append(best_threshold)

        print(
            f"Fold {fold_index + 1}/{len(folds)} "
            f"threshold: {best_threshold:.4f}"
        )

    pair_thresholds = np.empty(
        len(labels),
        dtype=np.float32
    )

    for fold_index, fold_indices in enumerate(folds):
        pair_thresholds[fold_indices] = fold_thresholds[fold_index]

    return pair_thresholds, fold_thresholds


def calculate_asr(clean_scores, adversarial_scores, thresholds):

    eligible = clean_scores >= thresholds
    successful = eligible & (adversarial_scores < thresholds)

    eligible_count = int(eligible.sum())

    if eligible_count == 0:
        return 0.0, 0

    return (
        float(successful.sum() / eligible_count),
        eligible_count
    )


# ---------------- MODEL LOADING ----------------

def load_models():

    model = FaceRecognitionModel(
        num_classes=10572
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    purifiers = {}

    for name, checkpoint_path in PURIFIER_CHECKPOINTS.items():

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Missing {name} purifier checkpoint: "
                f"{checkpoint_path}"
            )

        purifier = FaceGuardPurifier().to(DEVICE)

        purifier.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )
        )

        purifier.eval()

        for parameter in purifier.parameters():
            parameter.requires_grad = False

        purifiers[name] = purifier

    return model, purifiers


# ---------------- EMBEDDING EXTRACTION ----------------

def extract_embeddings(model, images, purifier=None):

    embeddings_list = []

    with torch.no_grad():

        for start in range(0, len(images), 32):

            batch = images[start:start + 32]

            if purifier is not None:
                batch = purifier.purify(batch)

            embeddings, _ = model(batch)

            embeddings_list.append(embeddings.float())

    return torch.cat(embeddings_list, dim=0)


def calculate_pair_scores(model, images, purifier=None):

    embeddings = extract_embeddings(
        model,
        images,
        purifier
    )

    scores = F.cosine_similarity(
        embeddings[0::2],
        embeddings[1::2],
        dim=1
    )

    return scores.cpu().numpy()


# ---------------- ATTACK GENERATION ----------------

def generate_attack(
    name,
    model,
    images,
    references,
    purifier=None
):

    if name == "FGSM":

        return fgsm_attack(
            model,
            images,
            references,
            epsilon=EPSILON
        )

    if name == "PGD":

        return pgd_attack(
            model,
            images,
            references,
            epsilon=EPSILON,
            alpha=0.005,
            steps=100
        )

    if name == "MI-FGSM":

        return mifgsm_attack(
            model,
            images,
            references
        )

    if name == "CW-L2":

        return cw_l2_attack(
            model,
            images,
            references,
            steps=1000,
            verification_threshold=0.4055,
            binary_search_steps=9
        )

    if name == "EOT-PGD":

        return eot_pgd_attack(
            model,
            images,
            references,
            steps=10,
            eot_samples=5
        )

    if name == "BPDA-PGD":

        if purifier is None:
            raise ValueError(
                "BPDA-PGD requires a purifier."
            )

        return bpda_pgd_attack(
            model,
            images,
            references,
            purifier,
            epsilon=EPSILON,
            alpha=0.005,
            steps=10
        )

    if name in ("APGD-CE", "APGD-DLR", "FAB", "Square"):
        return auto_verification_attack(
            name,
            model,
            images,
            references,
            epsilon=EPSILON
        )

    raise ValueError(f"Unknown attack: {name}")


# ---------------- PIPELINE EVALUATION ----------------

def evaluate_attack(
    attack_name,
    model,
    purifier,
    attack_images,
    reference_images,
    clean_scores,
    thresholds
):

    adversarial_scores = []
    max_perturbation = 0.0

    for start in range(0, len(attack_images), BATCH_SIZE):

        batch_images = attack_images[
            start:start + BATCH_SIZE
        ]

        batch_references = reference_images[
            start:start + BATCH_SIZE
        ]

        # BPDA is adaptive to the current purifier.
        # Other attacks are generated against the recognizer.
        adversarial = generate_attack(
            attack_name,
            model,
            batch_images,
            batch_references,
            purifier=purifier if attack_name == "BPDA-PGD" else None
        )

        if not torch.isfinite(adversarial).all():
            raise RuntimeError(
                f"{attack_name}: Non-finite values detected."
            )

        if adversarial.min().item() < 0 or adversarial.max().item() > 1:
            raise RuntimeError(
                f"{attack_name}: Pixel range violation."
            )

        batch_perturbation = (
            adversarial - batch_images
        ).abs().max().item()

        max_perturbation = max(
            max_perturbation,
            batch_perturbation
        )

        if (
            attack_name != "CW-L2"
            and batch_perturbation > EPSILON + 0.00001
        ):
            raise RuntimeError(
                f"{attack_name}: Epsilon constraint exceeded."
            )

        # Apply the selected defense pipeline.
        with torch.no_grad():

            if purifier is not None:
                defended_images = purifier.purify(adversarial)
                defended_references = purifier.purify(batch_references)
            else:
                defended_images = adversarial
                defended_references = batch_references

            embeddings, _ = model(defended_images)
            reference_embeddings, _ = model(defended_references)

            scores = F.cosine_similarity(
                embeddings,
                reference_embeddings,
                dim=1
            )

        adversarial_scores.extend(
            scores.float().cpu().numpy()
        )

        processed = min(
            start + BATCH_SIZE,
            len(attack_images)
        )

        print(
            f"  Processed {processed}/{len(attack_images)}"
        )

    adversarial_scores = np.asarray(
        adversarial_scores,
        dtype=np.float32
    )

    asr, eligible_count = calculate_asr(
        clean_scores,
        adversarial_scores,
        thresholds
    )

    return {
        "attack": attack_name,
        "asr": float(asr),
        "eligible_genuine_pairs": int(eligible_count),
        "total_genuine_pairs": int(len(clean_scores)),
        "mean_clean_similarity": float(clean_scores.mean()),
        "mean_adversarial_similarity": float(adversarial_scores.mean()),
        "mean_similarity_reduction": float(
            clean_scores.mean() - adversarial_scores.mean()
        ),
        "max_perturbation": float(max_perturbation),
        "epsilon": EPSILON if attack_name != "CW-L2" else None
    }


# ---------------- REPORT SAVING ----------------

def save_results(results, metadata, calibration):

    os.makedirs(RESULTS_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = os.path.join(
        RESULTS_DIR,
        f"three_pipeline_attack_results_{timestamp}.csv"
    )

    json_path = os.path.join(
        RESULTS_DIR,
        f"three_pipeline_attack_results_{timestamp}.json"
    )

    if results:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0].keys())
            )

            writer.writeheader()
            writer.writerows(results)

    report = {
        "metadata": metadata,
        "threshold_calibration": calibration,
        "attack_results": results
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nReports saved:")
    print("CSV:", csv_path)
    print("JSON:", json_path)


# ---------------- MAIN ----------------

def main():

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load LFW.
    with open(DATASET_PATH, "rb") as file:
        images, issame = pickle.load(
            file,
            encoding="bytes"
        )

    labels = np.asarray(issame, dtype=bool)

    print("Total images:", len(images))
    print("Total pairs:", len(labels))
    print("Genuine pairs:", int(labels.sum()))
    print("Impostor pairs:", int((~labels).sum()))

    # Load recognizer and purifiers.
    model, purifiers = load_models()

    # Convert images.
    transform = transforms.ToTensor()
    image_tensors = []

    for image_bytes in images:

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image_tensors.append(transform(image))

    all_images = torch.stack(image_tensors).to(DEVICE)

    # Select genuine pairs.
    genuine_indices = np.where(labels)[0]

    first_indices = genuine_indices * 2
    second_indices = first_indices + 1

    attack_images = all_images[first_indices]
    reference_images = all_images[second_indices]

    folds = np.array_split(
        np.arange(len(labels)),
        NUM_FOLDS
    )

    thresholds_grid = np.linspace(
        -1.0,
        1.0,
        4001
    )

    pipelines = {
        "Baseline": None,
        **purifiers
    }

    results = []
    calibration = {}

    # Calibrate each pipeline independently.
    pipeline_baselines = {}

    for pipeline_name, purifier in pipelines.items():

        print(f"\n{'=' * 50}")
        print("Pipeline:", pipeline_name)
        print("Extracting clean pair scores...")

        clean_scores = calculate_pair_scores(
            model,
            all_images,
            purifier
        )

        pair_thresholds, fold_thresholds = calculate_fold_thresholds(
            clean_scores,
            labels,
            folds,
            thresholds_grid
        )

        genuine_scores = clean_scores[labels]
        genuine_thresholds = pair_thresholds[labels]

        pipeline_baselines[pipeline_name] = (
            genuine_scores,
            genuine_thresholds
        )

        calibration[pipeline_name] = {
            "fold_thresholds": fold_thresholds,
            "mean_clean_genuine_similarity": float(
                genuine_scores.mean()
            ),
            "clean_accuracy": float(
                np.mean(
                    [
                        calculate_accuracy(
                            fold_thresholds[i],
                            clean_scores[folds[i]],
                            labels[folds[i]]
                        )
                        for i in range(NUM_FOLDS)
                    ]
                )
            )
        }

    # Attacks.
    standard_attacks = [
        "FGSM",
        "PGD",
        "MI-FGSM",
        "CW-L2",
        "EOT-PGD",
        "APGD-CE",
        "APGD-DLR",
        "FAB",
        "Square"
    ]

    # Run all standard attacks through all pipelines.
    for pipeline_name, purifier in pipelines.items():

        clean_scores, thresholds = pipeline_baselines[pipeline_name]

        for attack_name in standard_attacks:

            print(f"\nPipeline: {pipeline_name} | Attack: {attack_name}")

            result = evaluate_attack(
                attack_name,
                model,
                purifier,
                attack_images,
                reference_images,
                clean_scores,
                thresholds
            )

            result["pipeline"] = pipeline_name
            result["evaluation_type"] = "standard_attack"

            results.append(result)

            print(
                f"ASR: {result['asr']:.4f} | "
                f"Mean similarity reduction: "
                f"{result['mean_similarity_reduction']:.4f}"
            )

    # Adaptive BPDA for each purifier.
    for pipeline_name in ["Gaussian", "Adversarial"]:

        purifier = purifiers[pipeline_name]

        clean_scores, thresholds = pipeline_baselines[pipeline_name]

        print(
            f"\nPipeline: {pipeline_name} | "
            "Attack: Adaptive BPDA-PGD"
        )

        result = evaluate_attack(
            "BPDA-PGD",
            model,
            purifier,
            attack_images,
            reference_images,
            clean_scores,
            thresholds
        )

        result["pipeline"] = pipeline_name
        result["evaluation_type"] = "adaptive_bpda"

        results.append(result)

        print(
            f"ASR: {result['asr']:.4f} | "
            f"Mean similarity reduction: "
            f"{result['mean_similarity_reduction']:.4f}"
        )

    metadata = {
        "evaluation": "LFW three-pipeline adversarial verification-dodging evaluation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(DEVICE),
        "dataset": "LFW",
        "total_images": int(len(images)),
        "total_pairs": int(len(labels)),
        "genuine_pairs": int(labels.sum()),
        "impostor_pairs": int((~labels).sum()),
        "num_folds": NUM_FOLDS,
        "threshold_grid_points": len(thresholds_grid),
        "attack_batch_size": BATCH_SIZE,
        "epsilon": EPSILON,
        "model_checkpoint": MODEL_CHECKPOINT,
        "purifier_checkpoints": PURIFIER_CHECKPOINTS,
        "notes": [
            "ASR measures genuine-pair verification dodging.",
            "Thresholds are calibrated independently for each pipeline.",
            "FGSM, PGD, MI-FGSM, CW-L2 and EOT-PGD are generated against the recognizer and evaluated through each pipeline.",
            "BPDA-PGD is generated adaptively against each purifier separately.",
            "CW-L2 is a simplified CW-style implementation without an epsilon cap.",
            "These results are specific to this model, dataset and evaluation setup.",
            "This evaluation does not establish comprehensive adversarial robustness."
        ]
    }

    save_results(
        results,
        metadata,
        calibration
    )

    print("\nAll three-pipeline evaluations completed.")


if __name__ == "__main__":
    main()
