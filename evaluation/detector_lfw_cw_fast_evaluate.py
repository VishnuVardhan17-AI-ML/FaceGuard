
import os
import csv
import pickle
from io import BytesIO
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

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

from attacks.cw_l2_canonical import cw_l2_attack


# ---------------- CONFIGURATION ----------------

DATASET_PATH = "datasets/download/faces_webface_112x112/lfw.bin"

RECOGNIZER_PATH = "results/checkpoints/face_recognition_best.pth"
PURIFIER_PATH = "results/checkpoints/purifier_adversarial_best.pth"
DETECTOR_PATH = "results/checkpoints/detector_fast_best.pth"

RESULTS_DIR = "results/evaluations"

BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- MODEL LOADING ----------------

def load_checkpoint(model, path):

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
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

    # Recognizer gradients are required for CW-L2.
    for parameter in recognizer.parameters():
        parameter.requires_grad = True

    # Purifier and detector are used only for inference.
    for parameter in purifier.parameters():
        parameter.requires_grad = False

    for parameter in detector.parameters():
        parameter.requires_grad = False

    return recognizer, purifier, detector


# ---------------- IMAGE LOADING ----------------

def decode_images(image_bytes):

    transform = transforms.ToTensor()

    batch = []

    for data in image_bytes:

        image = Image.open(
            BytesIO(data)
        ).convert("RGB")

        batch.append(transform(image))

    return torch.stack(batch).to(DEVICE)


# ---------------- DETECTOR SCORES ----------------

def detector_scores(detector, purifier, images):

    with torch.no_grad():

        purified = purifier.purify(images)

        residual = images - purified

        logits = detector(
            images,
            residual
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    return probabilities[:, 1].cpu().numpy()


# ---------------- MAIN EVALUATION ----------------

def main():

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    print("Device:", DEVICE)

    print("Loading LFW dataset...")

    with open(DATASET_PATH, "rb") as f:

        images, issame = pickle.load(
            f,
            encoding="bytes"
        )

    labels = np.asarray(
        issame,
        dtype=bool
    )

    genuine_indices = np.where(labels)[0][:100]

    print("Total images:", len(images))
    print("Total pairs:", len(labels))
    print("Genuine pairs:", len(genuine_indices))

    print("\nLoading models...")

    recognizer, purifier, detector = load_models()

    print("All models loaded.")

    # Store evaluation results.
    clean_scores = []
    adversarial_scores = []

    # Store attack diagnostics.
    l2_distances = []
    linf_distances = []

    clean_similarities = []
    adversarial_similarities = []

    print("\nStarting CW-L2 evaluation...")

    # Process genuine pairs.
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

            probe_bytes.append(
                images[2 * pair_index]
            )

            reference_bytes.append(
                images[2 * pair_index + 1]
            )

        probes = decode_images(probe_bytes)

        references = decode_images(reference_bytes)

        # 1. Clean detector scores.
        clean_batch_scores = detector_scores(
            detector,
            purifier,
            probes
        )

        clean_scores.extend(
            clean_batch_scores.tolist()
        )

        # 2. Generate CW-L2 adversarial samples.
        adversarial = cw_l2_attack(
            recognizer,
            probes,
            references,
            steps=100,
            verification_threshold=0.4055,
            binary_search_steps=3,
            initial_const=10.0,
            abort_early=True
        )

        adversarial = adversarial.detach().clamp(0, 1)

        # 3. Measure perturbation magnitude.
        perturbation = adversarial - probes

        batch_l2 = torch.linalg.vector_norm(
            perturbation.flatten(start_dim=1),
            ord=2,
            dim=1
        )

        batch_linf = perturbation.abs().flatten(
            start_dim=1
        ).max(dim=1).values

        l2_distances.extend(
            batch_l2.cpu().tolist()
        )

        linf_distances.extend(
            batch_linf.cpu().tolist()
        )

        # 4. Measure face verification similarity.
        with torch.no_grad():

            clean_probe_emb, _ = recognizer(probes)

            reference_emb, _ = recognizer(references)

            adv_probe_emb, _ = recognizer(adversarial)

            clean_sim = F.cosine_similarity(
                clean_probe_emb,
                reference_emb,
                dim=1
            )

            adv_sim = F.cosine_similarity(
                adv_probe_emb,
                reference_emb,
                dim=1
            )

        clean_similarities.extend(
            clean_sim.cpu().tolist()
        )

        adversarial_similarities.extend(
            adv_sim.cpu().tolist()
        )

        # 5. Adversarial detector scores.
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

    # ---------------- CW-L2 ATTACK SUCCESS RATE ----------------

    clean_array = np.asarray(clean_similarities)
    adv_array = np.asarray(adversarial_similarities)

    initially_accepted = clean_array >= 0.4055
    successful_dodges = adv_array < 0.4055

    eligible_count = int(initially_accepted.sum())
    success_count = int((initially_accepted & successful_dodges).sum())

    attack_success_rate = (
        success_count / eligible_count * 100
        if eligible_count > 0 else 0.0
    )

    print("\nCanonical CW-L2 ASR:")
    print(f"Initially accepted pairs: {eligible_count}")
    print(f"Successful dodges: {success_count}")
    print(f"Attack Success Rate: {attack_success_rate:.2f}%")

# ---------------- DETECTOR METRICS ----------------

    y_true = np.concatenate([
        np.zeros(len(clean_scores)),
        np.ones(len(adversarial_scores))
    ])

    y_scores = np.concatenate([
        np.asarray(clean_scores),
        np.asarray(adversarial_scores)
    ])

    y_pred = (
        y_scores >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        y_scores
    )

    matrix = confusion_matrix(
        y_true,
        y_pred
    )

    # ---------------- ATTACK DIAGNOSTICS ----------------

    mean_l2 = float(np.mean(l2_distances))

    mean_linf = float(np.mean(linf_distances))

    mean_clean_similarity = float(
        np.mean(clean_similarities)
    )

    mean_adversarial_similarity = float(
        np.mean(adversarial_similarities)
    )

    similarity_reduction = (
        mean_clean_similarity -
        mean_adversarial_similarity
    )

    print("\n========== CW-L2 ATTACK DIAGNOSTICS ==========")

    print("Mean L2 perturbation:", round(mean_l2, 6))

    print("Mean Linf perturbation:", round(mean_linf, 6))

    print(
        "Mean clean similarity:",
        round(mean_clean_similarity, 6)
    )

    print(
        "Mean adversarial similarity:",
        round(mean_adversarial_similarity, 6)
    )

    print(
        "Mean similarity reduction:",
        round(similarity_reduction, 6)
    )

    # ---------------- DETECTOR RESULTS ----------------

    print("\n========== LFW CW-L2 DETECTOR RESULTS ==========")

    print("Clean samples:", len(clean_scores))

    print("Adversarial samples:", len(adversarial_scores))

    print("Accuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("F1 Score:", round(f1, 4))

    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")

    print(matrix)

    # ---------------- SAVE CSV ----------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = os.path.join(
        RESULTS_DIR,
        f"detector_lfw_cw_canonical_{timestamp}.csv"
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
            "predicted_label",
            "l2_perturbation",
            "linf_perturbation",
            "clean_similarity",
            "adversarial_similarity"
        ])

        for i, score in enumerate(clean_scores):

            writer.writerow([
                "Clean",
                score,
                0,
                int(score >= 0.5),
                "",
                "",
                clean_similarities[i],
                ""
            ])

        for i, score in enumerate(adversarial_scores):

            writer.writerow([
                "CW-L2",
                score,
                1,
                int(score >= 0.5),
                l2_distances[i],
                linf_distances[i],
                clean_similarities[i],
                adversarial_similarities[i]
            ])

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    main()





