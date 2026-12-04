
import struct
from collections import Counter
from pathlib import Path

root = Path("datasets/download/CASIA-WebFace")
entries = [line.split() for line in (root / "train.idx").open() if line.strip()]

labels = Counter()
images = 0
bad_records = 0

with (root / "train.rec").open("rb") as f:
    for key, offset in entries:
        f.seek(int(offset))
        magic, length = struct.unpack("<II", f.read(8))
        header = struct.unpack("<IfQQ", f.read(24))

        if header[0] == 0:
            images += 1
            labels[int(round(header[1]))] += 1
        elif header[0] != 2:
            bad_records += 1

print("Image records:", images)
print("Unique image labels:", len(labels))
print("Label range:", min(labels), "to", max(labels))
print("Unusual flags:", bad_records)
print("Total images across labels:", sum(labels.values()))