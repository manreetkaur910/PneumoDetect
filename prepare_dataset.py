
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "chest_xray"

CLASSES = ["NORMAL", "PNEUMONIA"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

records = []
invalid_images = []

# Collect original training and validation images
for split in ["train", "val"]:
    for label in CLASSES:
        folder = DATA_DIR / split / label

        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        for path in folder.iterdir():
            if path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            try:
                with Image.open(path) as img:
                    img.verify()

                records.append({
                    "filepath": path.relative_to(ROOT).as_posix(),
                    "label": label
                })

            except Exception:
                invalid_images.append(str(path))

# Create a stratified 80:20 split
df = pd.DataFrame(records)

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

train_df = train_df.copy()
val_df = val_df.copy()

train_df["split"] = "train"
val_df["split"] = "val"

# Keep original test images separate
test_records = []

for label in CLASSES:
    folder = DATA_DIR / "test" / label

    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")

    for path in folder.iterdir():
        if path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            test_records.append({
                "filepath": path.relative_to(ROOT).as_posix(),
                "label": label,
                "split": "test"
            })

        except Exception:
            invalid_images.append(str(path))

test_df = pd.DataFrame(test_records)

# Save the complete dataset manifest
final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

output_path = DATA_DIR / "splits.csv"
final_df.to_csv(output_path, index=False)

print("\nDATASET SPLIT SUMMARY")
print(final_df.groupby(["split", "label"]).size().unstack(fill_value=0))

print("\nTotal valid images:", len(final_df))
print("Invalid images:", len(invalid_images))

if invalid_images:
    print("\nInvalid image paths:")
    for path in invalid_images:
        print(path)

print("\nManifest saved to:", output_path)
