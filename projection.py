
import os
import numpy as np
import matplotlib.pyplot as plt

# My Roll number 
ROLL = 208
N = 8                 # last two digits of 208 -> "08"
d = 50 + N            # = 58

# Cube: 8 vertices (front face z = 40, back face z = 120), side 80

V = np.array([
    [-40, -40,  40],   # V1
    [ 40, -40,  40],   # V2
    [ 40,  40,  40],   # V3
    [-40,  40,  40],   # V4
    [-40, -40, 120],   # V5
    [ 40, -40, 120],   # V6
    [ 40,  40, 120],   # V7
    [-40,  40, 120],   # V8
], dtype=float)

# Twelve edges as pairs of vertex indices (0-based)
front_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]       # V1-V2-V3-V4-V1
back_edges  = [(4, 5), (5, 6), (6, 7), (7, 4)]       # V5-V6-V7-V8-V5
conn_edges  = [(0, 4), (1, 5), (2, 6), (3, 7)]       # V1-V5, V2-V6, V3-V7, V4-V8

# Homogeneous coordinates: each row becomes (x, y, z, 1)
P = np.hstack([V, np.ones((8, 1))])

# The two 4x4 matrices, exactly as given in the assignment

M_ortho = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 1],
], dtype=float)

M_persp = np.array([
    [1, 0, 0,     0],
    [0, 1, 0,     0],
    [0, 0, 0,     0],
    [0, 0, 1 / d, 1],
], dtype=float)

# Column-vector convention: p' = M . p  ->  for row-stored points use P @ M.T
# 1. Orthographic projection

Q_ortho = P @ M_ortho.T
# Fourth coordinate is always 1, so no division is needed
ortho_xy = Q_ortho[:, :2]

# 2. Perspective projection

Q_persp = P @ M_persp.T
w = Q_persp[:, 3]                       # w = z/d + 1  (not 1!)
persp_xy = Q_persp[:, :2] / w[:, None]  # divide x and y by w

# Printing helpers

def print_points(title, xy, extra=None):
    print(title)
    for i, (x, y) in enumerate(xy, start=1):
        line = f"  V{i}: ({x:9.3f}, {y:9.3f})"
        if extra is not None:
            line += f"   w = {extra[i - 1]:.3f}"
        print(line)
    print()


print(f"Roll number = {ROLL},  N = {N},  d = 50 + N = {d}")
print(f"Centre of projection = (0, 0, {-d})\n")

print_points("1. ORTHOGRAPHIC projection (x, y):", ortho_xy)
print_points("2. PERSPECTIVE projection (x/w, y/w):", persp_xy, extra=w)

# 3. Measure and compare: face widths and ratio

def widths(xy):
    # front face = V1..V4 (indices 0-3); back face = V5..V8 (indices 4-7)
    front_w = xy[0:4, 0].max() - xy[0:4, 0].min()
    back_w = xy[4:8, 0].max() - xy[4:8, 0].min()
    return front_w, back_w, back_w / front_w


print("3. MEASUREMENTS")
for name, xy in (("Orthographic", ortho_xy), ("Perspective ", persp_xy)):
    fw, bw, ratio = widths(xy)
    print(f"  {name}: front width = {fw:8.3f}   back width = {bw:8.3f}   "
          f"back/front = {ratio:.3f}")
print()

# 4. Draw both figures side by side

def draw(ax, xy, title, note):
    # Connecting edges first (grey), so the faces are drawn on top
    for i, j in conn_edges:
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]],
                color="gray", linewidth=1.2, label="connecting edges"
                if (i, j) == conn_edges[0] else None)
    # Back face (solid blue)
    for k, (i, j) in enumerate(back_edges):
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]],
                color="tab:blue", linewidth=2.2,
                label="back face, z = 120" if k == 0 else None)
    # Front face (dashed red)
    for k, (i, j) in enumerate(front_edges):
        ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]],
                color="tab:red", linewidth=2.0, linestyle="--",
                label="front face, z = 40" if k == 0 else None)
    # Vertices
    ax.scatter(xy[0:4, 0], xy[0:4, 1], color="tab:red", s=22, zorder=5)
    ax.scatter(xy[4:8, 0], xy[4:8, 1], color="tab:blue", s=22, zorder=5)

    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal", adjustable="box")      # 1 : 1 aspect ratio
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.axhline(0, color="black", linewidth=0.8)   # x-axis
    ax.axvline(0, color="black", linewidth=0.8)   # y-axis
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.text(0, -47, note, ha="center", fontsize=8, style="italic")
    ax.legend(loc="upper right", fontsize=7)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
draw(ax1, ortho_xy, "(a) Orthographic projection on the xy-plane",
     "the two faces fall exactly on top of each other")
draw(ax2, persp_xy, f"(b) Perspective projection, d = {d}",
     "the far face comes out smaller")
fig.suptitle(f"Roll {ROLL}:  N = {N},  d = {d}", fontsize=12)
plt.tight_layout()

# Create the figure folder first, then save the PNG
os.makedirs("figures", exist_ok=True)
png_path = os.path.join("figures", f"projection_{ROLL}.png")
plt.savefig(png_path, dpi=150)
print(f"Figure saved to: {png_path}")

# Pop the window up on screen
plt.show()
