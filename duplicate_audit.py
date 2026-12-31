from pathlib import Path
from PIL import Image
from collections import defaultdict
import hashlib
import json

ROOT = Path("dataset/raw/indian")

hash_map = defaultdict(list)
total = 0

print("SIGNBRIDGE DUPLICATE IMAGE AUDIT")
print("Scanning images...\n")

for folder in ROOT.iterdir():
    if not folder.is_dir():
        continue

    for file in folder.glob("*.jpg"):
        try:
            with Image.open(file) as img:
                digest = hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()

            hash_map[digest].append({
                "class": folder.name,
                "file": str(file)
            })
            total += 1

        except Exception as e:
            print("Error:", file, e)

duplicates = {
    key: files
    for key, files in hash_map.items()
    if len(files) > 1
}

cross_class = {
    key: files
    for key, files in duplicates.items()
    if len(set(x["class"] for x in files)) > 1
}

print("Total images scanned:", total)
print("Unique image contents:", len(hash_map))
print("Duplicate groups:", len(duplicates))
print("Cross-class duplicate groups:", len(cross_class))

report = {
    "total_images": total,
    "unique_images": len(hash_map),
    "duplicate_groups": len(duplicates),
    "cross_class_duplicate_groups": len(cross_class),
    "duplicates": list(duplicates.values())
}

Path("duplicate_audit_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nSaved: duplicate_audit_report.json")
print("AUDIT COMPLETE")
