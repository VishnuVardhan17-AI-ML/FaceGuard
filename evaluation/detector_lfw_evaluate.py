
import os
import csv
import pickle
from io import BytesIO
from datetime import datetime

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from models.face_recognition import FaceRecognitionModel
from models.purifier import FaceGuardPurifier
from models.detector import FaceGuardDetector
from attacks.pgd import pgd_attack


DATASET_PATH = "datasets/download/faces_webface_112x112/lfw.bin"

RECOGNIZER_PATH = "results/checkpoints/face_recognition_best.pth"
PURIFIER_PATH = "results/checkpoints/purifier_adversarial_best.pth"
DETECTOR_PATH = "results/checkpoints/detector_best.pth"

RESULTS_DIR = "results/evaluations"

BATCH_SIZE = 4
EPSILON = 0.03

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_checkpoint(model, path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    state = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


def load_models():
    recognizer = FaceRecognitionModel(
        num_classes=10572
    ).to(DEVICE)

    recognizer = load_checkpoint(
        recognizer,
        RECOGNIZER_PATH
    )

    purifier = FaceGuardPurifier().to(DEVICE)

    purifier = load_checkpoint(
        purifier,
        PURIFIER_PATH
    )

    detector = FaceGuardDetector().to(DEVICE)

    detector = load_checkpoint(
        detector,
        DETECTOR_PATH
    )

    for model in [recognizer, purifier, detector]:
        for parameter in model.parameters():
            parameter.requires_grad = (
                model is recognizer
            )

    return recognizer, purifier, detector


def decode_images(image_bytes):
    transform = transforms.ToTensor()

    batch = []

    for data in image_bytes:
        image = Image.open(
            BytesIO(data)
        ).convert("RGB")

        batch.append(transform(image))

    return torch.stack(batch).to(DEVICE)


def detector_scores(detector, purifier, images):
    with torch.no_grad():
        purified = purifier.purify(images)
        residual = images - purified

        logits = detector(images, residual)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    return probabilities[:, 1].cpu().numpy()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Device:", DEVICE)
    print("Loading LFW dataset...")

    with open(DATASET_PATH, "rb") as f:
        images, issame = pickle.load(
            f,
            encoding="bytes"
        )

    labels = np.asarray(issame, dtype=bool)

    genuine_indices = np.where(labels)[0]

    print("Total images:", len(images))
    print("Total pairs:", len(labels))
    print("Genuine pairs:", len(genuine_indices))

    print("\nLoading models...")

    recognizer, purifier, detector = load_models()

    print("All models loaded.")

    clean_scores = []
    adversarial_scores = []

    print("\nStarting PGD evaluation...")

    for start in range(
        0,
        len(genuine_indices),
        BATCH_SIZE
    ):
        pair_indices = genuine_indices[
            start:start + BATCH_SIZE
        ]

        probe_bytes = []
        reference_bytes = []

        for pair_index in pair_indices:
            probe_bytes.append(images[2 * pair_index])
            reference_bytes.append(images[2 * pair_index + 1])

        probes = decode_images(probe_bytes)
        references = decode_images(reference_bytes)

        # Clean detector scores
        clean_batch_scores = detector_scores(
            detector,
            purifier,
            probes
        )

        clean_scores.extend(clean_batch_scores.tolist())

        # Generate adversarial probes
        adversarial = pgd_attack(
            recognizer,
            probes,
            references,
            epsilon=EPSILON,
            alpha=0.005,
            steps=10
        )

        adversarial = adversarial.detach().clamp(0, 1)

        # Adversarial detector scores
        adversarial_batch_scores = detector_scores(
            detector,
            purifier,
            adversarial
        )

        adversarial_scores.extend(
            adversarial_batch_scores.tolist()
        )

        processed = min(
            start + BATCH_SIZE,
            len(genuine_indices)
        )

        if processed % 100 == 0 or processed == len(genuine_indices):
            print(
                f"Processed {processed}/"
                f"{len(genuine_indices)} genuine pairs"
            )

    y_true = np.concatenate([
        np.zeros(len(clean_scores)),
        np.ones(len(adversarial_scores))
    ])

    y_scores = np.concatenate([
        np.asarray(clean_scores),
        np.asarray(adversarial_scores)
    ])

    y_pred = (y_scores >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_true, y_scores)

    matrix = confusion_matrix(y_true, y_pred)

    print("\n========== LFW DETECTOR RESULTS ==========")
    print("Clean samples:", len(clean_scores))
    print("Adversarial samples:", len(adversarial_scores))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))
    print("\nConfusion Matrix:")
    print(matrix)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = os.path.join(
        RESULTS_DIR,
        f"detector_lfw_pgd_{timestamp}.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "sample_type",
            "adversarial_probability",
            "true_label",
            "predicted_label"
        ])

        for score in clean_scores:
            writer.writerow([
                "Clean",
                score,
                0,
                int(score >= 0.5)
            ])

        for score in adversarial_scores:
            writer.writerow([
                "PGD",
                score,
                1,
                int(score >= 0.5)
            ])

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    main()