import os
import shutil
import random
import argparse

parser = argparse.ArgumentParser(description="Prepare pneumonia severity dataset.")
parser.add_argument("--source", required=True, help="Path to root dataset (with train/ and val/)")
parser.add_argument("--dest", default="data", help="Destination folder (default: data)")
args = parser.parse_args()

SOURCE_PATH = args.source
DEST_PATH = args.dest

# -----------------------------
# COPY FUNCTION
# -----------------------------
def copy_images(src_folder, split):
    split_folder = os.path.join(DEST_PATH, split)
    os.makedirs(split_folder, exist_ok=True)

    for cls in os.listdir(src_folder):
        cls_path = os.path.join(src_folder, cls)
        if not os.path.isdir(cls_path):
            continue

        images = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        random.shuffle(images)

        if cls.upper() == "NORMAL":
            dest_cls = os.path.join(split_folder, "0")
            os.makedirs(dest_cls, exist_ok=True)
            for img in images:
                shutil.copy(os.path.join(cls_path, img), os.path.join(dest_cls, img))
            print(f"✅ Copied {len(images)} NORMAL images to class 0")

        elif cls.upper() == "PNEUMONIA":
            # Split pneumonia into fake severity levels 1–4
            n = len(images)
            chunk_size = n // 4
            severity_groups = {
                1: images[:chunk_size],
                2: images[chunk_size:2*chunk_size],
                3: images[2*chunk_size:3*chunk_size],
                4: images[3*chunk_size:],
            }
            for level, imgs in severity_groups.items():
                dest_cls = os.path.join(split_folder, str(level))
                os.makedirs(dest_cls, exist_ok=True)
                for img in imgs:
                    shutil.copy(os.path.join(cls_path, img), os.path.join(dest_cls, img))
                print(f"✅ Copied {len(imgs)} PNEUMONIA images to class {level}")

# -----------------------------
# MAIN EXECUTION
# -----------------------------
print(f"\n📁 Preparing dataset from: {SOURCE_PATH}")
splits = ["train", "val"]
for split in splits:
    split_path = os.path.join(SOURCE_PATH, split)
    if os.path.exists(split_path):
        copy_images(split_path, split)
    else:
        print(f"⚠️  Folder '{split}' not found, skipping.")

print("\n🎯 Dataset restructuring complete!")
print(f"✅ New organized data in: {os.path.abspath(DEST_PATH)}")
