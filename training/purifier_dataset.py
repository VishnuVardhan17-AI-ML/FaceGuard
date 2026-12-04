from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class PurifierDataset(Dataset):
    def __init__(self, root_dir, image_size=112):
        self.root = Path(root_dir)
        self.clean_dir = self.root / "clean"
        self.noisy_dir = self.root / "noisy"

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

        clean_files = {
            p.name for p in self.clean_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        noisy_files = {
            p.name for p in self.noisy_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }

        if clean_files != noisy_files:
            raise ValueError(
                f"Filename mismatch. Missing noisy: {sorted(clean_files - noisy_files)[:5]}, "
                f"missing clean: {sorted(noisy_files - clean_files)[:5]}"
            )

        self.filenames = sorted(clean_files)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        filename = self.filenames[index]

        clean = Image.open(self.clean_dir / filename).convert("RGB")
        noisy = Image.open(self.noisy_dir / filename).convert("RGB")

        return self.transform(noisy), self.transform(clean)
