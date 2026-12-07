
import pickle
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from io import BytesIO
from torchvision import transforms
from sklearn.metrics import roc_auc_score

from models.face_recognition import FaceRecognitionModel
from models.purifier import FaceGuardPurifier


def get_embeddings(model, images, device):
    embeddings = []

    with torch.no_grad():
        for start in range(0, len(images), 32):
            batch_images = []

            for img_bytes in images[start:start + 32]:
                image = Image.open(BytesIO(img_bytes)).convert("RGB")
                batch_images.append(transforms.ToTensor()(image))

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

    return torch.cat(embeddings, dim=0)


def calculate_accuracy(threshold, scores, labels):
    predictions = scores >= threshold
    return np.mean(predictions == labels)


def evaluate_10_fold(scores, labels):
    folds = np.array_split(np.arange(len(labels)), 10)
    thresholds = np.linspace(-1.0, 1.0, 4001)

    fold_accuracies = []
    fold_thresholds = []

    for fold_index in range(10):
        test_indices = folds[fold_index]

        train_indices = np.concatenate([
            folds[i] for i in range(10) if i != fold_index
        ])

        train_scores = scores[train_indices]
        train_labels = labels[train_indices]

        train_accuracies = np.array([
            calculate_accuracy(t, train_scores, train_labels)
            for t in thresholds
        ])

        threshold = float(thresholds[np.argmax(train_accuracies)])

        accuracy = calculate_accuracy(
            threshold,
            scores[test_indices],
            labels[test_indices]
        )

        fold_thresholds.append(threshold)
        fold_accuracies.append(float(accuracy))

        print(
            f"Fold {fold_index + 1}/10 | "
            f"Threshold: {threshold:.4f} | "
            f"Accuracy: {accuracy:.4f}"
        )

    return (
        float(np.mean(fold_accuracies)),
        float(np.std(fold_accuracies)),
        float(np.mean(fold_thresholds))
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    with open(
        "datasets/download/faces_webface_112x112/lfw.bin", "rb"
    ) as f:
        images, issame = pickle.load(f, encoding="bytes")

    labels = np.asarray(issame, dtype=bool)

    recognition_model = FaceRecognitionModel(
        num_classes=10572
    ).to(device)

    recognition_checkpoint = torch.load(
        "results/checkpoints/face_recognition_best.pth",
        map_location=device,
        weights_only=True
    )
    recognition_model.load_state_dict(recognition_checkpoint)
    recognition_model.eval()

    purifier = FaceGuardPurifier().to(device)

    purifier_checkpoint = torch.load(
        "results/checkpoints/purifier_gaussian_best.pth",
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" in purifier_checkpoint:
        purifier.load_state_dict(
            purifier_checkpoint["model_state_dict"]
        )
    else:
        purifier.load_state_dict(purifier_checkpoint)

    purifier.eval()

    print("\nExtracting clean embeddings...")
    clean_embeddings = get_embeddings(
        recognition_model, images, device
    )

    print("\nPurifying LFW images...")
    transform = transforms.ToTensor()
    purified_embeddings = []
    mse_values = []

    with torch.no_grad():
        for start in range(0, len(images), 32):
            batch_images = []

            for img_bytes in images[start:start + 32]:
                image = Image.open(BytesIO(img_bytes)).convert("RGB")
                batch_images.append(transform(image))

            batch = torch.stack(batch_images).to(device)

            purified = purifier.purify(batch)

            mse = F.mse_loss(
                purified, batch, reduction="none"
            ).mean(dim=(1, 2, 3))

            mse_values.extend(mse.cpu().tolist())

            with torch.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):
                batch_embeddings, _ = recognition_model(purified)

            purified_embeddings.append(batch_embeddings.float().cpu())

            processed = min(start + 32, len(images))
            if processed % 1000 == 0 or processed == len(images):
                print(f"Purified {processed}/{len(images)}")

    purified_embeddings = torch.cat(
        purified_embeddings, dim=0
    )

    clean_scores = F.cosine_similarity(
        clean_embeddings[0::2],
        clean_embeddings[1::2]
    ).numpy()

    purified_scores = F.cosine_similarity(
        purified_embeddings[0::2],
        purified_embeddings[1::2]
    ).numpy()

    identity_similarity = F.cosine_similarity(
        clean_embeddings,
        purified_embeddings
    ).mean().item()

    clean_accuracy, clean_std, clean_threshold = evaluate_10_fold(
        clean_scores, labels
    )

    print("\nPurified 10-Fold Evaluation")
    purified_accuracy, purified_std, purified_threshold = evaluate_10_fold(
        purified_scores, labels
    )

    print("\n========== PURIFIER LFW RESULTS ==========")
    print(f"Clean Mean Accuracy: {clean_accuracy:.4f}")
    print(f"Clean Std Accuracy: {clean_std:.4f}")
    print(f"Clean Mean Threshold: {clean_threshold:.4f}")

    print(f"Purified Mean Accuracy: {purified_accuracy:.4f}")
    print(f"Purified Std Accuracy: {purified_std:.4f}")
    print(f"Purified Mean Threshold: {purified_threshold:.4f}")

    print(
        "Clean ROC-AUC:",
        round(float(roc_auc_score(labels, clean_scores)), 4)
    )
    print(
        "Purified ROC-AUC:",
        round(float(roc_auc_score(labels, purified_scores)), 4)
    )

    print(
        "Mean Clean-to-Purified Embedding Similarity:",
        round(identity_similarity, 4)
    )

    print(
        "Mean Image MSE Change:",
        round(float(np.mean(mse_values)), 6)
    )


if __name__ == "__main__":
    main()
