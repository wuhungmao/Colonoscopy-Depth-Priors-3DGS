# undistorted_data.py
# Turn fisheye (Scaramuzza / OCamCalib) frames into pinhole frames with a known K.
# Input : DATA/rgb/NNNN.png, DATA/depth/NNNN_depth.tiff, camera_intrinsics.txt
# Output: OUT/rgb/NNNN.png, OUT/depth/NNNN_depth.tiff, OUT/K.txt, OUT/check_0000.png
#
# Why: the colonoscope has a fisheye lens, but 3DGS only understands pinhole cameras
#      (u = f·X/Z + cx, described by K). So every frame is re-created as if a pinhole
#      camera had taken it. Verified by check_backproject.py (median 0.034 mm to the mesh).


# ---------------- 0. SETUP ----------------
# Paths: original frames (DATA) → undistorted frames (OUT, on /virtual because of the home quota)
import cv2
import numpy as np
import os

# [paths] header block below was added by AI
# ---- which video to process (change only this line) ----
VIDEO = "c1_cecum_t1_v2"   # c1_cecum_t1_v1 | c1_cecum_t1_v2 | c1_cecum_t1_v3
SUF = "" if VIDEO == "c1_cecum_t1_v1" else f"_{VIDEO}"   # v1 keeps its original (legacy) folder names
R = "/virtual/wuhungma"   # [paths]
DATA = f"{R}/data/{VIDEO}/"   # [paths]
OUT = f"{R}/undistorted{SUF}/"   # [paths]
os.makedirs(OUT + "rgb", exist_ok=True)     # [paths] new output folder must exist, else cv2.imwrite fails silently
os.makedirs(OUT + "depth", exist_ok=True)   # [paths]

# ---------------- 1. READ CALIBRATION ----------------
# camera_intrinsics.txt → fisheye lens model:
#   cx, cy         : fisheye image centre (px)
#   a0, a2, a3, a4 : f(rho) = a0 + a2·rho² + a3·rho³ + a4·rho⁴ → pixel at distance rho looks along tilt rho / f(rho)
#   c, d, e        : tiny correction for a not-quite-square sensor
with open(os.path.join(DATA, "camera_intrinsics.txt")) as f:
    for line in f:
        print(line.strip())
width = 1350
height = 1080
cx = 677.739464094188
cy = 543.057997844875
a0 = 767.733695862103
a1 = 0.0
a2 = -0.000592506426558248
a3 = -2.69440266600040e-07
a4 = -2.16380341010063e-10
c = 0.9999
d = 1.10e-4
e = -1.83e-4

# ---------------- 2. CHOOSE THE NEW PINHOLE CAMERA ----------------
# Output size + focal length f (zoom: smaller = wider view, more stretched edges) + centre → K
W_out, H_out = 1350, 1080
f = 500
cx_out, cy_out = W_out / 2, H_out / 2
K = np.array([[f, 0, cx_out],
              [0, f, cy_out],
              [0, 0, 1]])

# ---------------- 3. BUILD THE LOOKUP TABLE (map_x, map_y), done ONCE ----------------
# For every NEW pinhole pixel → which OLD fisheye pixel saw the same ray
# Every new pixel (u, v) → its ray via K⁻¹: x = (u - cx_out)/f, y = (v - cy_out)/f, z = 1
map_x, map_y = np.meshgrid(np.arange(W_out, dtype=np.float32), np.arange(H_out, dtype=np.float32))
x = (map_x - cx_out) / f
y = (map_y - cy_out) / f
z = 1.0

# Ray → tilt r (how far it leans from straight ahead); tiny minimum avoids dividing by 0 at the centre
r = np.maximum(np.sqrt(x**2 + y**2), 1e-8)

# Tilt r → rho (distance from fisheye centre with the same tilt):
#   table of rho → tilt from the polynomial, then look it up backwards with np.interp
rho_table = np.linspace(0, 800, 2000)  # Example range for rho
f_table    = a0 + a2 * rho_table**2 + a3 * rho_table ** 3 + a4 * rho_table ** 4
tilt_table = rho_table / f_table
rho = np.interp(r, tilt_table, rho_table)
# rho + the ray's direction (x/r, y/r) → offset from the fisheye centre
xd = x / r * rho
yd = y / r * rho
# Offset + correction (c, d, e) + fisheye centre → fisheye pixel coordinates (float32 for cv2.remap)
map_x = c * xd + d * yd + cx
map_y = e * xd + 1 * yd + cy
map_x = map_x.astype(np.float32)
map_y = map_y.astype(np.float32)

# ---------------- 4. APPLY TO EVERY FRAME ----------------
# Each fisheye RGB + depth frame → pinhole version via the lookup table, saved under OUT
#   RGB   : INTER_LINEAR  (blend neighbours → smooth colours)
#   depth : INTER_NEAREST (copy one pixel → never invent depths at edges); no source → 0 = invalid
for frame in sorted(os.listdir(DATA + "rgb")):
    rgb = cv2.imread(DATA + "rgb/" + frame)
    depth = cv2.imread(DATA + "depth/" + frame.replace(".png", "_depth.tiff"), cv2.IMREAD_UNCHANGED)
    rgb_u = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)
    depth_u = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST)
    cv2.imwrite(OUT + "rgb/" + frame, rgb_u)
    cv2.imwrite(OUT + "depth/" + frame.replace(".png", "_depth.tiff"), depth_u)

# ---------------- 5. SAVE K ----------------
# K → K.txt (used by 3DGS and every later script)
np.savetxt(OUT + "K.txt", K)

# ---------------- 6. QUICK VISUAL CHECK ----------------
# Original frame 0 + undistorted frame 0 → side-by-side check_0000.png
# (expected: zoomed-in centre, straighter edges, black arcs top/bottom, not mirrored)
rgb_u0 = cv2.imread(OUT + "rgb/0000.png")
rgb0 = cv2.imread(DATA + "rgb/0000.png")
combined = np.hstack((rgb0, rgb_u0))
cv2.imwrite(OUT + "check_0000.png", combined)
