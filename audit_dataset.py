from pathlib import Path
from PIL import Image
from collections import Counter
import json

ROOT = Path("dataset/raw/indian")

print("\n========== SIGNBRIDGE DATASET AUDIT ==========\n")

classes = sorted(
    [p for p in ROOT.iterdir() if p.is_dir()],
    key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else p.name)
)

corrupt = []
extensions = Counter()
dimensions = Counter()
total = 0

print(f"Total Classes: {len(classes)}\n")
print("CLASS-WISE IMAGE COUNTS")
print("-" * 45)

for folder in classes:
    files = list(folder.glob("*"))
    valid_count = 0

    for file in files:
        if not file.is_file():
            continue

        extensions[file.suffix.lower()] += 1

        try:
            with Image.open(file) as img:
                img.verify()

            with Image.open(file) as img:
                dimensions[img.size] += 1

            valid_count += 1
            total += 1

        except Exception:
            corrupt.append(str(file))

    print(f"{folder.name:>5}: {valid_count:>6} images")

print("\n========== SUMMARY ==========")
print("Total valid images:", total)
print("Corrupt images:", len(corrupt))
print("Extensions:", dict(extensions))
print("Most common dimensions:", dimensions.most_common(10))

print("\n========== EXPECTED CLASSES ==========")

expected = set("123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
actual = {p.name for p in classes}

print("Missing classes:", sorted(expected - actual))
print("Unexpected classes:", sorted(actual - expected))

report = {
    "total_classes": len(classes),
    "total_valid_images": total,
    "corrupt_images": len(corrupt),
    "class_counts": {
        p.name: sum(
            1 for f in p.iterdir()
            if f.is_file() and f.suffix.lower() == ".jpg"
        )
        for p in classes
    },
    "corrupt_files": corrupt,
    "dimensions": {
        str(k): v for k, v in dimensions.items()
    }
}

Path("dataset_audit_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("\nReport saved: dataset_audit_report.json")
print("\n========== AUDIT COMPLETE ==========")
