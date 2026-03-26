import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mediapipe as mp

# ---------- CONFIG ----------
CSV_PATH = "mean_real_shape.csv"

# Key MediaPipe landmarks (stable anatomy anchors)
LEFT_EYE = 33
RIGHT_EYE = 263
CHIN = 152
FOREHEAD = 10
NOSE = 168

# ---------- LOAD ----------
df = pd.read_csv(CSV_PATH)
coords = df[["X", "Y", "Z"]].values  # (468, 3)

# ---------- CENTER ----------
X = coords - coords.mean(axis=0)

# ---------- DEFINE ANATOMICAL AXES ----------
# Left → Right
x_axis = X[RIGHT_EYE] - X[LEFT_EYE]
x_axis /= np.linalg.norm(x_axis)

# Up axis: eyes → nose bridge (pitch-stable)
EYES_CENTER = (X[LEFT_EYE] + X[RIGHT_EYE]) / 2

y_axis = EYES_CENTER - X[NOSE]
y_axis /= np.linalg.norm(y_axis)


# Face normal (forward)
z_axis = np.cross(x_axis, y_axis)
z_axis /= np.linalg.norm(z_axis)

# Re-orthogonalise y
y_axis = np.cross(z_axis, x_axis)
y_axis /= np.linalg.norm(y_axis)

# ---------- ROTATION ----------
R = np.vstack([x_axis, y_axis, z_axis]).T
X_rot = X @ R
X_rot[:, 1] *= -1

# ---------- MEDIAPIPE EDGES ----------
edges = mp.solutions.face_mesh.FACEMESH_TESSELATION

# ---------- PLOT ----------
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d")

for i, j in edges:
    ax.plot(
        [X_rot[i, 0], X_rot[j, 0]],
        [X_rot[i, 1], X_rot[j, 1]],
        [X_rot[i, 2], X_rot[j, 2]],
        linewidth=0.4,
        color="black"
    )

ax.set_aspect("equal")
ax.set_axis_off()

# Canonical frontal camera
ax.view_init(elev=0, azim=90)

plt.tight_layout()
plt.show()
