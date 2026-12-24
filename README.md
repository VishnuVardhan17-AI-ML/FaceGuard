# 🛡️ FaceGuard
### Adversarially Robust Face Recognition System

**An AI/ML research project focused on understanding, evaluating, and defending face recognition systems against adversarial attacks.**

FaceGuard explores the vulnerability of deep learning-based face recognition systems to adversarial perturbations. It implements multiple adversarial attack techniques and investigates a defense pipeline combining image purification and adversarial sample detection.

---

## 📌 1. Project Overview

Face recognition systems are widely used in authentication and identity verification. However, carefully crafted adversarial perturbations can manipulate their predictions and similarity scores.

FaceGuard aims to:

- Develop a deep learning-based face recognition model.
- Generate adversarial examples using different attack algorithms.
- Implement a CNN-based image purification module.
- Detect adversarial samples using a trained detector.
- Evaluate model performance using face verification benchmarks.

## 🏗️ 2. System Architecture

The following diagram illustrates the overall FaceGuard pipeline.

```mermaid
flowchart TD
    A["Input Face Images"] --> B["Face Recognition Model"]
    B --> C["Adversarial Attack Generation"]

    C --> D["FGSM"]
    C --> E["PGD / MI-FGSM"]
    C --> F["CW-L2"]

    D --> G["Clean & Adversarial Samples"]
    E --> G
    F --> G

    G --> H["FaceGuard Defense"]

    H --> I["CNN Image Purifier"]
    H --> J["Adversarial Detector"]

    I --> K["Purified Image / Residual"]
    K --> J

    J --> L["Clean or Adversarial Classification"]
    L --> M["Performance Evaluation"]
```

## 📂 3. Project Structure

```text
FaceGuard/
│
├── attacks/
│   ├── fgsm.py
│   ├── pgd.py
│   ├── mifgsm.py
│   ├── cw_l2.py
│   ├── cw_l2_canonical.py
│   ├── cw_l2_simplified.py
│   ├── eot_pgd.py
│   └── bpda_pgd.py
│
├── models/
│   ├── face_recognition.py
│   ├── purifier.py
│   └── detector.py
│
├── training/
│   ├── face_recognition_train.py
│   ├── purifier_train.py
│   ├── detector_train.py
│   ├── detector_train_fast.py
│   └── recordio_dataset.py
│
├── evaluation/
│   ├── lfw_evaluate.py
│   ├── attack_lfw_evaluate.py
│   ├── purifier_lfw_evaluate.py
│   ├── detector_lfw_evaluate.py
│   ├── detector_lfw_cw_evaluate.py
│   └── detector_lfw_cw_canonical_evaluate.py
│
├── datasets/
│
├── results/
│   └── evaluations/
│
├── tests/
├── requirements.txt
└── README.md
```

## 📊 4. Datasets

### CASIA-WebFace
- Used for face recognition model development and training.
- Contains face images belonging to multiple identities.
- Used in the RecordIO-based training pipeline.

### Labeled Faces in the Wild (LFW)
- Used for face verification experiments.
- Contains 12,000 images and 6,000 verification pairs in the dataset version used in this project.
- Used for baseline and adversarial evaluation.

**Note:** Dataset files are not included in this GitHub repository. They must be downloaded separately.

## ⚔️ 5. Implemented Adversarial Attacks

| Attack | Description |
|---|---|
| FGSM | Fast Gradient Sign Method |
| PGD | Projected Gradient Descent |
| MI-FGSM | Momentum Iterative Fast Gradient Sign Method |
| CW-L2 | Carlini & Wagner L2 Attack |
| EOT-PGD | Expectation Over Transformation PGD |
| BPDA-PGD | Backward Pass Differentiable Approximation PGD |

These methods are used to investigate how adversarial perturbations affect face recognition performance.

## 🛡️ 6. FaceGuard Defense Framework

### Image Purifier
A CNN-based purification module designed to reduce adversarial noise and perturbations in input face images.

### Adversarial Detector
A neural network designed to classify samples as:

- **Clean:** Normal face image.
- **Adversarial:** Potentially manipulated face image.

The detector uses image information and purification residuals as input features.

## 💻 7. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image processing and model utilities |
| NumPy | Numerical computation |
| Pillow | Image handling |
| Git & GitHub | Version control and project hosting |

## ⚙️ 8. Installation

### Prerequisites
- Python 3.11
- Git
- Windows / Linux / macOS
- CPU or compatible PyTorch environment

### Clone the Repository

```bash
git clone https://github.com/VishnuVardhan17-AI-ML/FaceGuard.git
cd FaceGuard
```

### Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use the dependency versions specified in `requirements.txt`.

## ▶️ 9. Running the Project

Run commands from the FaceGuard project root after configuring the required datasets and model checkpoints.

### Train Face Recognition Model

```powershell
python training\face_recognition_train.py
```

### Train Image Purifier

```powershell
python training\purifier_train.py
```

### Train Adversarial Detector

```powershell
python training\detector_train.py
```

### Fast Detector Fine-tuning Pilot

```powershell
python training\detector_train_fast.py
```

### Evaluate Face Recognition

```powershell
python evaluation\lfw_evaluate.py
```

### Evaluate Adversarial Attacks

```powershell
python evaluation\attack_lfw_evaluate.py
```

### Evaluate CW-L2 Detector

```powershell
python evaluation\detector_lfw_cw_canonical_evaluate.py
```

**Important:** Training and evaluation scripts require their corresponding datasets and trained checkpoints. Check the paths configured in each script before execution.

## 📈 10. Experimental Results

### 10.1 Face Recognition Baseline

The following results were obtained from the LFW baseline evaluation.

| Metric | Result |
|---|---:|
| Mean Accuracy | **94.92%** |
| Standard Deviation | 1.00% |
| ROC-AUC | 0.9879 |
| Mean Verification Threshold | 0.4055 |

### 10.2 Fast Detector Fine-tuning Pilot

| Metric | Result |
|---|---:|
| Training Samples | 2,000 |
| Validation Samples | 200 |
| Epochs | 1 |
| Training Accuracy | 98.52% |
| Validation Accuracy | 99.25% |

These results represent a limited pilot experiment, not a full-scale detector benchmark.

### 10.3 CW-L2 Adversarial Evaluation

The canonical CW-L2 evaluation was performed using 100 genuine LFW verification pairs.

| Metric | Result |
|---|---:|
| Initially Accepted Pairs | 94 |
| Successful Dodges | 94 |
| Attack Success Rate | **100.00%** |
| Mean L2 Perturbation | 0.682309 |
| Mean Linf Perturbation | 0.038692 |
| Mean Clean Similarity | 0.677158 |
| Mean Adversarial Similarity | 0.395029 |
| Detector Accuracy | 50.00% |
| Precision | 0.00 |
| Recall | 0.00 |
| F1 Score | 0.00 |
| ROC-AUC | 0.6355 |

**Key Observation:** The detector failed to identify the generated CW-L2 adversarial samples in this pilot evaluation. This demonstrates that the current defense requires further improvement.

The results are preliminary experimental findings and do not establish complete adversarial robustness.

## ⚠️ 11. Limitations

- The detector currently shows weak performance against CW-L2 adversarial examples.
- Fast detector fine-tuning was performed using a limited subset of training data.
- Additional testing against adaptive adversarial attacks is required.
- CPU-based training and evaluation can be computationally expensive.
- Larger-scale experiments are needed to establish generalization.

## 🚀 12. Future Improvements

- Improve adversarial detector generalization.
- Explore stronger adversarial training strategies.
- Improve image purification techniques.
- Evaluate against adaptive and unseen attacks.
- Perform larger-scale experiments.
- Improve inference speed and computational efficiency.

## 👨‍💻 13. Author

**Vishnu Vardhan**

B.Tech – Artificial Intelligence and Machine Learning

**GitHub:** [VishnuVardhan17-AI-ML](https://github.com/VishnuVardhan17-AI-ML)

**Project Repository:** [FaceGuard](https://github.com/VishnuVardhan17-AI-ML/FaceGuard)

## 📜 14. License

This project is intended for educational and research purposes. No separate open-source license has been specified yet.
