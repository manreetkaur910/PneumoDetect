
import os

DATASET_PATH = "data/chest_xray"

for split in ["train", "test", "val"]:
    print(f"\n{split.upper()} DATASET")

    split_path = os.path.join(DATASET_PATH, split)

    if not os.path.exists(split_path):
        print("Folder not found!")
        continue

    for class_name in ["NORMAL", "PNEUMONIA"]:
        class_path = os.path.join(split_path, class_name)

        if os.path.exists(class_path):
            images = [
                f for f in os.listdir(class_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            print(f"{class_name}: {len(images)} images")
        else:
            print(f"{class_name}: Folder missing!")
