
import torch
from models.face_recognition import FaceRecognitionModel
from models.purifier import FaceGuardPurifier

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from attacks.mifgsm import mifgsm_attack
from attacks.cw_l2 import cw_l2_attack
from attacks.eot_pgd import eot_pgd_attack
from attacks.bpda_pgd import bpda_pgd_attack


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = FaceRecognitionModel().to(device)
    purifier = FaceGuardPurifier().to(device)

    recognition_path = "results/checkpoints/face_recognition_best.pth"
    purifier_path = "results/checkpoints/purifier_gaussian_best.pth"

    model.load_state_dict(
        torch.load(recognition_path, map_location=device, weights_only=True)
    )
    purifier.load_state_dict(
        torch.load(purifier_path, map_location=device, weights_only=True)
    )

    model.eval()
    purifier.eval()

    images = torch.rand(2, 3, 112, 112, device=device)
    references = torch.rand(2, 3, 112, 112, device=device)

    attacks = {
        "FGSM": lambda: fgsm_attack(model, images, references),
        "PGD": lambda: pgd_attack(model, images, references),
        "MI-FGSM": lambda: mifgsm_attack(model, images, references),
        "CW-L2": lambda: cw_l2_attack(
            model, images, references, steps=5
        ),
        "EOT-PGD": lambda: eot_pgd_attack(
            model, images, references, steps=2, eot_samples=2
        ),
        "BPDA-PGD": lambda: bpda_pgd_attack(
            model, images, references, purifier, steps=2
        ),
    }

    for name, attack_function in attacks.items():
        try:
            adversarial = attack_function()

            perturbation = adversarial - images
            max_change = perturbation.abs().max().item()

            assert adversarial.shape == images.shape
            assert torch.isfinite(adversarial).all()
            assert adversarial.min().item() >= 0
            assert adversarial.max().item() <= 1

            if name != "CW-L2":
                assert max_change <= 0.03001, (
                    f"{name}: epsilon constraint exceeded"
                )

            print(
                f"{name}: PASS | "
                f"Max perturbation: {max_change:.6f}"
            )

        except Exception as error:
            print(f"{name}: FAIL | {error}")

    print("Attack smoke test completed.")


if __name__ == "__main__":
    main()
