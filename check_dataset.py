import os

for split in ("train", "val"):
    print("=== SPLIT:", split)
    for cls in range(5):
        p = os.path.join("data", split, str(cls))
        if os.path.exists(p):
            files = [f for f in os.listdir(p) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            print(f"  {p}: {len(files)} files")
        else:
            print(f"  {p}: (missing)")
