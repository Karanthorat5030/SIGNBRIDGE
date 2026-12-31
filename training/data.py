import hashlib
import random
from pathlib import Path

from PIL import Image
from torchvision import transforms as T

CLASSES = (
    [str(i) for i in range(1, 10)]
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TRAIN_TF = T.Compose([
    T.Resize((256, 256)),
    T.RandomCrop(224),
    T.RandomRotation(8),
    T.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    ),
    T.ToTensor(),
    T.Normalize(MEAN, STD)
])

EVAL_TF = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(MEAN, STD)
])


def scan(root="dataset/raw/indian"):

    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(f"Dataset not found: {root}")

    classes = {}
    seen = {}
    corrupt = 0
    duplicates = 0

    for label in CLASSES:

        folder = root / label

        if not folder.is_dir():
            raise RuntimeError(f"Missing class folder: {label}")

        classes[label] = []

        for path in sorted(folder.iterdir()):

            if path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".bmp"
            }:
                continue

            try:
                with Image.open(path) as im:
                    im.load()
                    image = im.convert("RGB")

                digest = hashlib.sha256(
                    image.tobytes()
                ).hexdigest()

                if digest in seen:
                    duplicates += 1
                    continue

                seen[digest] = label
                classes[label].append(str(path))

            except Exception:
                corrupt += 1

    if corrupt:
        print(f"Warning: {corrupt} corrupt images skipped.")

    if duplicates:
        print(f"Exact duplicates skipped: {duplicates}")

    return classes, {
        "classes": len(classes),
        "total_images": sum(len(v) for v in classes.values()),
        "corrupt": corrupt,
        "duplicates": duplicates
    }


def split(classes, val=0.15, test=0.15, seed=42):

    random.seed(seed)

    names = CLASSES

    output = {
        "train": [],
        "val": [],
        "test": []
    }

    for index, label in enumerate(names):

        files = list(classes[label])
        random.shuffle(files)

        n = len(files)
        n_val = int(n * val)
        n_test = int(n * test)

        train_files = files[:n - n_val - n_test]
        val_files = files[n - n_val - n_test:n - n_test]
        test_files = files[n - n_test:]

        output["train"].extend(
            [(f, index) for f in train_files]
        )

        output["val"].extend(
            [(f, index) for f in val_files]
        )

        output["test"].extend(
            [(f, index) for f in test_files]
        )

    return names, output