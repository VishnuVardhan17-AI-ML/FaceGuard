
import pickle
import numpy as np
import torch
import torch.nn.functional as F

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

    with open(
        "datasets/download/faces_webface_112x112/lfw.bin", "rb"
    ) as f:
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
                print(f"Processed {processed}/{len(images)}")

    embeddings = torch.cat(embeddings, dim=0)

    similarities = F.cosine_similarity(
        embeddings[0::2],
        embeddings[1::2]
    ).numpy()

    # Ten deterministic folds
    num_folds = 10
    folds = np.array_split(np.arange(len(labels)), num_folds)

    thresholds = np.linspace(-1.0, 1.0, 4001)
    fold_accuracies = []
    fold_thresholds = []

    for fold_index in range(num_folds):
        test_indices = folds[fold_index]

        train_indices = np.concatenate([
            folds[i]
            for i in range(num_folds)
            if i != fold_index
        ])

        train_scores = similarities[train_indices]
        train_labels = labels[train_indices]

        train_accuracies = np.array([
            calculate_accuracy(t, train_scores, train_labels)
            for t in thresholds
        ])

        best_threshold = float(
            thresholds[np.argmax(train_accuracies)]
        )

        test_accuracy = calculate_accuracy(
            best_threshold,
            similarities[test_indices],
            labels[test_indices]
        )

        fold_thresholds.append(best_threshold)
        fold_accuracies.append(float(test_accuracy))

        print(
            f"Fold {fold_index + 1}/10 | "
            f"Threshold: {best_threshold:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f}"
        )

    print("\nLFW 10-Fold Cross-Validation Results")
    print("Images:", len(images))
    print("Pairs:", len(labels))
    print("Mean Accuracy:", round(float(np.mean(fold_accuracies)), 4))
    print("Std Accuracy:", round(float(np.std(fold_accuracies)), 4))
    print("Mean Threshold:", round(float(np.mean(fold_thresholds)), 4))
    print("ROC-AUC:", round(float(roc_auc_score(labels, similarities)), 4))


if __name__ == "__main__":
    main()
