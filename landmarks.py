import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------- CONFIG ----------------

IMAGE_DIR = "/Users/ivorym/Library/CloudStorage/OneDrive-LancasterUniversity/Images/Firefly/Firefly_full"          # input folder (recursive)
OUTPUT_CSV = "face_landmarks_diffusion.csv"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# ---------------------------------------

mp_face_mesh = mp.solutions.face_mesh

def extract_landmarks(image_path, face_mesh):
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    h, w, _ = image.shape
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return None

    landmarks = result.multi_face_landmarks[0].landmark

    row = {"image": image_path.name}

    for i, lm in enumerate(landmarks):
        row[f"lm_{i}_x"] = lm.x * w
        row[f"lm_{i}_y"] = lm.y * h
        row[f"lm_{i}_z"] = lm.z * w

    return row

def main():
    rows = []

    image_paths = [
        p for p in Path(IMAGE_DIR).rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        refine_landmarks=True,
        max_num_faces=1
    ) as face_mesh:

        for img_path in image_paths:
            row = extract_landmarks(img_path, face_mesh)
            if row is not None:
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Processed {len(df)} images")
    print(f"Saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()

