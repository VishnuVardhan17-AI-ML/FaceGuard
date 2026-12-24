import pickle
import csv
import os
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image
from io import BytesIO
from torchvision import transforms
from sklearn.metrics import roc_auc_score

from models.face_recognition import FaceRecognitionModel


def calculate_accuracy(threshold, scores, labels):
    predictions = scores >= threshold
    return np.mean(predictions == labels)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    output_dir = Path("results/evaluations")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "lfw_10fold_checkpoint.csv"

    with open("datasets/download/faces_webface_112x112/lfw.bin", "rb") as f:
        images, issame = pickle.load(f, encoding="bytes")

    labels = np.asarray(issame, dtype=bool)

    model = FaceRecognitionModel(num_classes=10572).to(device)
    checkpoint = torch.load(
        "results/checkpoints/face_recognition_best.pth",
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(checkpoint)
    model.eval()

    transform = transforms.ToTensor()
    embeddings = []

    with torch.no_grad():
        for start in range(0, len(images), 32):
            batch_images = []

            for img_bytes in images[start:start + 32]:
                image = Image.open(BytesIO(img_bytes)).convert("RGB")
                batch_images.append(transform(image))

            batch = torch.stack(batch_images).to(device)

            with torch.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):
                batch_embeddings, _ = model(batch)

            embeddings.append(batch_embeddings.float().cpu())

            processed = min(start + 32, len(images))
            if processed % 1000 == 0 or processed == len(images):
                print(f"Processed {processed}/{len(images)} images")

    embeddings = torch.cat(embeddings, dim=0)

    similarities = F.cosine_similarity(
        embeddings[0::2],
        embeddings[1::2]
    ).numpy()

    num_folds = 10
    folds = np.array_split(np.arange(len(labels)), num_folds)
    thresholds = np.linspace(-1.0, 1.0, 4001)

    # Resume completed folds, if a compatible checkpoint CSV exists.
    completed = {}

    if csv_path.exists():
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (
                    int(row["total_pairs"]) == len(labels)
                    and int(row["total_images"]) == len(images)
                    and int(row["num_folds"]) == num_folds
                ):
                    completed[int(row["fold"])] = row

        print(f"Resume file found. Completed folds: {len(completed)}/10")

    else:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "fold", "threshold", "test_accuracy",
                    "total_pairs", "total_images", "num_folds"
                ]
            )
            writer.writeheader()

    for fold_index in range(num_folds):
        fold_number = fold_index + 1

        if fold_number in completed:
            print(f"Fold {fold_number}/10 already saved — skipping")
            continue

        test_indices = folds[fold_index]
        train_indices = np.concatenate([
            folds[i] for i in range(num_folds) if i != fold_index
        ])

        train_scores = similarities[train_indices]
        train_labels = labels[train_indices]

        train_accuracies = np.array([
            calculate_accuracy(t, train_scores, train_labels)
            for t in thresholds
        ])

        best_threshold = float(thresholds[np.argmax(train_accuracies)])

        test_accuracy = float(calculate_accuracy(
            best_threshold,
            similarities[test_indices],
            labels[test_indices]
        ))

        row = {
            "fold": fold_number,
            "threshold": best_threshold,
            "test_accuracy": test_accuracy,
            "total_pairs": len(labels),
            "total_images": len(images),
            "num_folds": num_folds
        }

        # Save and flush immediately after each completed fold.
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())

        completed[fold_number] = row

        print(
            f"Fold {fold_number}/10 | "
            f"Threshold: {best_threshold:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f} | SAVED"
        )

    # Final summary from all ten saved folds.
    if len(completed) == num_folds:
        ordered = [completed[i] for i in range(1, num_folds + 1)]
        fold_accuracies = [float(r["test_accuracy"]) for r in ordered]
        fold_thresholds = [float(r["threshold"]) for r in ordered]

        print("\nLFW 10-Fold Cross-Validation Results")
        print("Images:", len(images))
        print("Pairs:", len(labels))
        print("Mean Accuracy:", round(float(np.mean(fold_accuracies)), 4))
        print("Std Accuracy:", round(float(np.std(fold_accuracies)), 4))
        print("Mean Threshold:", round(float(np.mean(fold_thresholds)), 4))
        print("ROC-AUC:", round(float(roc_auc_score(labels, similarities)), 4))
        print("All 10 folds saved to:", csv_path)
    else:
        print(f"Evaluation incomplete: {len(completed)}/10 folds saved.")
        print("Run this command again to resume.")


if __name__ == "__main__":
    main()
