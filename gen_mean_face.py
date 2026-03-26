import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt

# ---------- CONFIG ----------
CSV_PATH = "mean_real_shape.csv"
IMAGE_PATH = "images/3.S.W.F.match.png"
IMAGE_SIZE = (480, 480)

# ---------- HELPER FUNCTION FOR 2D ROTATION ----------
def rotate_2d(coords, angle_degrees):
    """Rotate 2D coordinates by given angle (in degrees) around center"""
    angle_rad = np.radians(angle_degrees)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    rotation_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])
    # Center the coordinates
    center = coords.mean(axis=0)
    coords_centered = coords - center
    # Rotate
    coords_rotated = coords_centered @ rotation_matrix.T
    # Move back
    coords_rotated += center
    return coords_rotated

# ---------- LOAD CANONICAL MESH ----------
df = pd.read_csv(CSV_PATH)
coords = df[["X", "Y", "Z"]].values
print(f"Canonical mesh vertices: {len(coords)}")

# Orthographic projection - just drop Z
canonical_2d = coords[:, :2].copy()
# Invert Y so origin is top-left
canonical_2d[:, 1] *= -1
# Normalize to [0, 1]
canonical_2d -= canonical_2d.min(axis=0)
canonical_2d /= canonical_2d.max(axis=0)
# Scale to canvas
canonical_2d[:, 0] *= IMAGE_SIZE[0]
canonical_2d[:, 1] *= IMAGE_SIZE[1]

# Rotate canonical face 90 degrees
canonical_2d = rotate_2d(canonical_2d, 90)

# ---------- DETECT FACE LANDMARKS ----------
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=True, refine_landmarks=True)
results = face_mesh.process(img_rgb)

if not results.multi_face_landmarks:
    raise ValueError("No face detected")

face_lms = results.multi_face_landmarks[0]

# Get 3D landmarks
detected_coords = np.array([[lm.x, lm.y, lm.z] for lm in face_lms.landmark])
print(f"Detected landmarks: {len(detected_coords)}")

# Orthographic projection - just drop Z
detected_2d = detected_coords[:, :2].copy()
# Invert Y so origin is top-left
detected_2d[:, 1] *= -1
# Normalize to [0, 1]
detected_2d -= detected_2d.min(axis=0)
detected_2d /= detected_2d.max(axis=0)
# Scale to canvas
detected_2d[:, 0] *= IMAGE_SIZE[0]
detected_2d[:, 1] *= IMAGE_SIZE[1]

# Rotate detected face 180 degrees
detected_2d = rotate_2d(detected_2d, 180)

# Check match
if len(coords) != len(detected_coords):
    print(f"WARNING: Mismatch! CSV has {len(coords)} points, detected {len(detected_coords)}")
    n_points = min(len(coords), len(detected_coords))
    canonical_2d = canonical_2d[:n_points]
    detected_2d = detected_2d[:n_points]

# ---------- GET MESH EDGES ----------
edges = list(mp.solutions.face_mesh.FACEMESH_TESSELATION)

# ---------- PLOT SIDE BY SIDE ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot 1: Mean Shape (Rotated 90°)
ax1 = axes[0]
ax1.set_xlim(0, IMAGE_SIZE[0])
ax1.set_ylim(0, IMAGE_SIZE[1])
ax1.set_aspect("equal")
ax1.invert_yaxis()
ax1.set_title('Mean Real Shape (Rotated 90°)', fontsize=14, fontweight='bold')

# Draw edges
for i, j in edges:
    if i < len(canonical_2d) and j < len(canonical_2d):
        x_values = [canonical_2d[i, 0], canonical_2d[j, 0]]
        y_values = [canonical_2d[i, 1], canonical_2d[j, 1]]
        ax1.plot(x_values, y_values, color='green', linewidth=0.5, alpha=0.6)

# Draw points
ax1.scatter(canonical_2d[:, 0], canonical_2d[:, 1], 
           c='red', s=5, alpha=0.5, zorder=5)
ax1.axis('off')

# Plot 2: Detected Face (Rotated 180°)
ax2 = axes[1]
ax2.set_xlim(0, IMAGE_SIZE[0])
ax2.set_ylim(0, IMAGE_SIZE[1])
ax2.set_aspect("equal")
ax2.invert_yaxis()
ax2.set_title('Detected Face (Rotated 180°)', fontsize=14, fontweight='bold')

# Draw edges
for i, j in edges:
    if i < len(detected_2d) and j < len(detected_2d):
        x_values = [detected_2d[i, 0], detected_2d[j, 0]]
        y_values = [detected_2d[i, 1], detected_2d[j, 1]]
        ax2.plot(x_values, y_values, color='blue', linewidth=0.5, alpha=0.6)

# Draw points
ax2.scatter(detected_2d[:, 0], detected_2d[:, 1], 
           c='red', s=5, alpha=0.5, zorder=5)
ax2.axis('off')

plt.tight_layout()
plt.savefig('mesh_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print("Saved to mesh_comparison.png")