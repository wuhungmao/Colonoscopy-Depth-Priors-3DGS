# this script converts depth unit to mm
import numpy as np
import os
import cv2

VIDEO = "c1_cecum_t1_v2"   # c1_cecum_t1_v1 | c1_cecum_t1_v2 | c1_cecum_t1_v3
path = f"/virtual/wuhungma/{VIDEO}/datasets/stereo_gt/depth/"
C1_FILE_PATH = f"/virtual/wuhungma/{VIDEO}/depth_raw/c1/"
C2_images_depths = f"/virtual/wuhungma/{VIDEO}/depth_raw/c2/images_depths.npz"

N_SAMPLES = 1000000
MIN_MM = 1
MAX_MM = 100
COND = "c1"
# only c1 and c2 needs to use this script
if COND == "c1":
    # The depth anything v2 model save one file per frame
    files = sorted(os.listdir(C1_FILE_PATH))
    frames = []                                    # empty list to collect every frame
    for f in files:
        frames.append(np.load(os.path.join(C1_FILE_PATH, f)))   # add this frame to the list
    pred = np.stack(frames)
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

# need the mask to pick the pixels where ground truth actually exists
x = pred[mask]
y = 1 / gt[mask]
np.random.seed(42)
if len(x) > N_SAMPLES:
    # randomly sample 100000 indices
    indices = np.random.choice(len(x), N_SAMPLES, replace=False)
    x = x[indices]
    y = y[indices]

# find the best s and t so for every pixel, 1 / ground truth distance = s * model_model + t
A = np.vstack([x, np.ones_like(x)]).T
# find best fit line
s, t = np.linalg.lstsq(A, y, rcond=None)[0]
# print(f"Fitted scale s: {s}, shift t: {t}")
# do the math
inverse = s * pred + t
# turns into real distance in mm
depth_mm = 1 / inverse
# squash distance into 1-100 mm
depth_mm = np.clip(depth_mm, MIN_MM, MAX_MM)
bad = inverse <= 0
# remove numbers out of bound
depth_mm[bad] = 0

# 
diff = depth_mm[mask] - gt[mask]
# square it, so negative and positive errors don't cancel out
squared = diff ** 2
# average over all those pixels
mean_squared = np.mean(squared)
# square root, to get back to mm
RMSE = np.sqrt(mean_squared)
print(f"Overall RMSE (mm): {RMSE}")

# we need to find root mean square error(RMSE)
per_frame_rmse = []
for i in range(len(gt)):
    # pixels in this frame that have ground truth
    frame_mask = mask[i]
    # difference in this frame only
    frame_diff = depth_mm[i][frame_mask] - gt[i][frame_mask]
    # square, average, square root -> this frame's error in mm
    frame_rmse = np.sqrt(np.mean(frame_diff ** 2))
    per_frame_rmse.append(frame_rmse)
# average error per frame, and the worst frame
print(f"Per-frame RMSE (mm) - Mean: {np.mean(per_frame_rmse)}, Max: {np.max(per_frame_rmse)}")

# save each frame's error, so we can plot C1 vs C2 per frame later
np.save(f"/virtual/wuhungma/{VIDEO}/depth_aligned/per_frame_rmse_{COND}.npy", np.array(per_frame_rmse))

# save the mm depth as pictures, in the same format as the ground truth depth
# round to whole mm and store as 16-bit numbers (0 to 65535), the format Deform3DGS reads
uint16_depth_mm = np.round(depth_mm).astype(np.uint16)

# one folder per video and condition
output_folder = f"/virtual/wuhungma/{VIDEO}/depth_aligned/{COND}/"

# create the folder if it doesn't exist yet
os.makedirs(output_folder, exist_ok=True)
# save each frame
for i, depth in enumerate(uint16_depth_mm):
    file_name = f"{i:04d}.png"
    cv2.imwrite(os.path.join(output_folder, file_name), depth)