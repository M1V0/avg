import pandas as pd
import matplotlib.pyplot as plt
import mediapipe as mp

# ---------- CONFIG ----------
CSV_PATH = "mean_real_shape.csv"
OUTPUT_PATH = "Figure_1.png"
IMAGE_SIZE = (1024, 1024)
DPI = 100  # 1024px / 100dpi = 10.24 inches

# ---------- LOAD LANDMARKS ----------
df = pd.read_csv(CSV_PATH)
coords = df[["X", "Y", "Z"]].values

# ---------- ORTHOGRAPHIC PROJECTION ----------
coords_2d = coords[:, :2]
coords_2d[:, 1] *= -1

coords_2d -= coords_2d.min(axis=0)
coords_2d /= coords_2d.max(axis=0)

coords_2d[:, 0] *= IMAGE_SIZE[0]
coords_2d[:, 1] *= IMAGE_SIZE[1]

# ---------- ROTATE 90 DEGREES ----------
x_temp = coords_2d[:, 0].copy()
coords_2d[:, 0] = coords_2d[:, 1]
coords_2d[:, 1] = IMAGE_SIZE[0] - x_temp

# ---------- MEDIAPIPE EDGES ----------
edges = mp.solutions.face_mesh.FACEMESH_TESSELATION

# ---------- PLOT STATIC MESH ----------
fig, ax = plt.subplots(figsize=(IMAGE_SIZE[0]/DPI, IMAGE_SIZE[1]/DPI), dpi=DPI)

fig.patch.set_alpha(0)
ax.patch.set_alpha(0)

for i, j in edges:
    x_values = [coords_2d[i, 0], coords_2d[j, 0]]
    y_values = [coords_2d[i, 1], coords_2d[j, 1]]
    ax.plot(x_values, y_values, color="black", linewidth=2)  # slightly thicker

ax.set_xlim(0, IMAGE_SIZE[0])
ax.set_ylim(0, IMAGE_SIZE[1])
ax.set_aspect("equal")
ax.axis("off")

plt.tight_layout(pad=0)

# ---------- SAVE INSTEAD OF SHOW ----------
plt.savefig(
    OUTPUT_PATH,
    dpi=DPI,
    transparent=False,
    bbox_inches="tight",
    pad_inches=0
)

plt.close(fig)