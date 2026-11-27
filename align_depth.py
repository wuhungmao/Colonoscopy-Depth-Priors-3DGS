# this script converts depth unit to mm
import numpy as np
import os
import cv2

VIDEO = "c1_cecum_t1_v2"   # c1_cecum_t1_v1 | c1_cecum_t1_v2 | c1_cecum_t1_v3
path = f"/virtual/wuhungma/{VIDEO}/datasets/stereo_gt/depth/"
C1_FILE_PATH = f"/virtual/wuhungma/{VIDEO}/depth_raw/c1/"
C2_images_depths = f"/virtual/wuhungma/{VIDEO}/depth_raw/c2/images_depths.npz"

N_SAMPLES = 1_000_000
MIN_MM = 1
MAX_MM = 100
COND = "c1"
# only c1 and c2 needs to use this script
if COND == "c1":
    # The depth anything v2 model save one file per frame
    files = sorted(os.listdir(C1_FILE_PATH))
    for f in files:
        loaded_c1_file = np.load(os.path.join(C1_FILE_PATH, f))
        pred = np.stack(loaded_c1_file)
else:
    # the video depth anything save the whole video in one file
    pred = np.load(C2_images_depths)['depths']

# load ground truth
gt = []
for f in sorted(os.listdir(path)):
    gt.append(cv2.imread(os.path.join(path, f), -1))
gt = np.array(gt)

# get mask
mask = gt > 0

x = pred[mask]
y = 1 / gt[mask]
np.random.seed(42)
if len(x) > N_SAMPLES:
    indices = np.random.choice(len(x), N_SAMPLES, replace=False)
    x = x[indices]
    y = y[indices]

# STEP 4 — Fit s, t (least squares)
#   A = [x, 1]  (two columns),  solve A @ [s, t] ≈ y  with np.linalg.lstsq
#   print s, t
#   (later, optional: RANSAC if outliers pull the fit)
A = np.vstack([x, np.ones_like(x)]).T
s, t = np.linalg.lstsq(A, y, rcond=None)[0]
print(f"Fitted scale s: {s}, shift t: {t}")

# STEP 5 — Convert all frames to mm
#   inv = s * pred + t
#   depth_mm = 1 / inv  where inv > 0, else invalid
#   clip to [MIN_MM, MAX_MM]
inv = s * pred + t
depth_mm = np.where(inv > 0, np.clip(1 / inv, MIN_MM, MAX_MM), 0)

# STEP 6 — Evaluate
#   overall RMSE (mm) on mask
#   per-frame RMSE -> list of N numbers; print mean / max
#   save per-frame RMSE (.npy or .csv) for the C1-vs-C2 plot later
RMSE = np.sqrt(np.mean((depth_mm[mask] - gt[mask]) ** 2))
print(f"Overall RMSE (mm): {RMSE}")
per_frame_rmse = [np.sqrt(np.mean((depth_mm[i][mask[i]] - gt[i][mask[i]]) ** 2)) for i in range(len(gt))]
print(f"Per-frame RMSE (mm) - Mean: {np.mean(per_frame_rmse)}, Max: {np.max(per_frame_rmse)}")

# STEP 7 — Save   (do this only after STEP 6 numbers look sane, ~a few mm)
#   round depth_mm -> uint16, write NNNN.png into output folder (same format as GT)
uint16_depth_mm = np.round(depth_mm).astype(np.uint16)
output_folder = f"/virtual/wuhungma/{VIDEO}/depth_aligned/{COND}/"
os.makedirs(output_folder, exist_ok=True)
for i, depth in enumerate(uint16_depth_mm):
    cv2.imwrite(os.path.join(output_folder, f"{i:04d}.png"), depth)