import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
from pathlib import Path

# -------------------------------------------------
# sRGB → linear
# -------------------------------------------------
def srgb_to_linear(c):
    return np.where(
        c <= 0.04045,
        c / 12.92,
        ((c + 0.055) / 1.055) ** 2.4
    )

# -------------------------------------------------
# Relative luminance (Rec.709)
# -------------------------------------------------
def compute_luminance(rgb_image):
    rgb = rgb_image.astype(np.float32) / 255.0
    rgb_lin = srgb_to_linear(rgb)

    luminance = (
        0.2126 * rgb_lin[:, :, 0] +
        0.7152 * rgb_lin[:, :, 1] +
        0.0722 * rgb_lin[:, :, 2]
    )
    return luminance

# -------------------------------------------------
# Sobel gradients
# -------------------------------------------------
def compute_gradients(luminance):
    grad_x = cv2.Sobel(luminance, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(luminance, cv2.CV_64F, 0, 1, ksize=3)

    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    return grad_x, grad_y, grad_mag

# -------------------------------------------------
# Face Mesh mask
# -------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh

def get_face_mask(image_bgr):
    h, w, _ = image_bgr.shape

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False
    ) as face_mesh:

        results = face_mesh.process(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        )

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark

        points = np.array([
            [int(lm.x * w), int(lm.y * h)]
            for lm in landmarks
        ], dtype=np.int32)

        hull = cv2.convexHull(points)

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)

        return mask

# -------------------------------------------------
# Process single image
# -------------------------------------------------
def process_image(img_path):
    image_bgr = cv2.imread(str(img_path))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    luminance = compute_luminance(image_rgb)

    grad_x, grad_y, grad_mag = compute_gradients(luminance)

    results = {}

    # ---------- FULL IMAGE ----------
    results.update({
        "mean_abs_grad_x_full": float(np.mean(np.abs(grad_x))),
        "mean_abs_grad_y_full": float(np.mean(np.abs(grad_y))),
        "mean_grad_mag_full": float(np.mean(grad_mag))
    })

    # ---------- FACE REGION ----------
    mask = get_face_mask(image_bgr)

    if mask is not None:
        mask_bool = mask == 255

        results.update({
            "mean_abs_grad_x_face": float(np.mean(np.abs(grad_x)[mask_bool])),
            "mean_abs_grad_y_face": float(np.mean(np.abs(grad_y)[mask_bool])),
            "mean_grad_mag_face": float(np.mean(grad_mag[mask_bool]))
        })
    else:
        results.update({
            "mean_abs_grad_x_face": np.nan,
            "mean_abs_grad_y_face": np.nan,
            "mean_grad_mag_face": np.nan
        })

    return results

# -------------------------------------------------
# Process folder (robust recursive)
# -------------------------------------------------
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def process_folder(root_folder):
    results = []
    root = Path(root_folder)

    for img_path in root.rglob("*"):
        if img_path.suffix.lower() in VALID_EXTS:

            source_name = img_path.parent.name

            stats = process_image(img_path)

            results.append({
                "image_name": img_path.name,
                "source": source_name,
                **stats
            })

    return pd.DataFrame(results)

# -----------------------------
# Run
# -----------------------------
df = process_folder("/Users/ivorym/Library/CloudStorage/OneDrive-LancasterUniversity/Images/StyleGAN2/StyleGAN2_full")
df.to_csv("sobel_face_mesh_StyleGAN2.csv", index=False)

