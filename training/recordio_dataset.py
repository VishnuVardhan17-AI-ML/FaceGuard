
import os
import struct
from PIL import Image
from io import BytesIO

import torch
from torch.utils.data import Dataset
from torchvision import transforms

class FaceRecordIODataset(Dataset):
    MAGIC = 0xCED7230A
    HEADER_SIZE = 24

    def __init__(self, root, transform=None):
        self._file = None
        self._pid = None
        self.root = root
        self.rec_path = os.path.join(root, "train.rec")
        self.idx_path = os.path.join(root, "train.idx")

        self.transform = transform or transforms.ToTensor()
        self.records = []

        with open(self.idx_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    record_id, offset = map(int, parts[:2])
                    if record_id != 0:
                        self.records.append((record_id, offset))

        valid_records = []

        with open(self.rec_path, "rb") as f:
            for record_id, offset in self.records:
                f.seek(offset)
                magic, length = struct.unpack("<II", f.read(8))
                header = struct.unpack("<IfQQ", f.read(24))

                if magic == self.MAGIC and header[0] == 0:
                    valid_records.append((record_id, offset))

        self.records = valid_records

        if not self.records:
            raise RuntimeError("No records found in train.idx")

    def __len__(self):
        return len(self.records)

    def _get_file(self):
        pid = os.getpid()

        if self._file is None or self._pid != pid:
            if self._file is not None:
                self._file.close()

            self._file = open(self.rec_path, "rb")
            self._pid = pid

        return self._file

    def __getitem__(self, index):
        record_id, offset = self.records[index]
        f = self._get_file()

        f.seek(offset)
        magic, length = struct.unpack("<II", f.read(8))

        if magic != self.MAGIC:
            raise ValueError(
                f"Invalid RecordIO magic at record {record_id}"
            )

        data = f.read(length)

        if len(data) != length:
            raise ValueError(
                f"Incomplete record: {record_id}"
            )

        if len(data) < self.HEADER_SIZE:
            raise ValueError(
                f"Record header too short: {record_id}"
            )

        flag, label, image_id, image_id2 = struct.unpack(
            "<IfQQ", data[:self.HEADER_SIZE]
        )

        if flag != 0:
            raise NotImplementedError(
                f"Unsupported RecordIO header flag: {flag}"
            )

        image_bytes = data[self.HEADER_SIZE:]

        with Image.open(BytesIO(image_bytes)) as image:
            image = image.convert("RGB")

            if self.transform:
                image = self.transform(image)

        return image, int(round(label))

    def __del__(self):
        file_handle = getattr(self, "_file", None)
        if file_handle is not None:
            file_handle.close()