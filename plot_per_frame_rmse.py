# plot_per_frame_rmse.py
# Depth error of every frame, C1 (per-frame depth) vs C2 (steady depth), one panel per video.
# Input : /virtual/wuhungma/{VIDEO}/depth_aligned/per_frame_rmse_c1.npy and _c2.npy  (saved by align_depth.py)
# Output: figures/per_frame_rmse.png
import numpy as np
import matplotlib.pyplot as plt

# STEP 1 — imports
#   numpy as np, matplotlib.pyplot as plt

# STEP 2 — the three videos
#   VIDEOS = list of "c1_cecum_t1_v1", "c1_cecum_t1_v2", "c1_cecum_t1_v3"
VIDEOS = ["c1_cecum_t1_v1", 'c1_cecum_t1_v2', "c1_cecum_t1_v3"]

# STEP 3 — make an empty figure: 1 row, 3 panels side by side
#   fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# STEP 4 — fill one panel per video
#   for i, video in enumerate(VIDEOS):
#       load c1 = np.load(f"/virtual/wuhungma/{video}/depth_aligned/per_frame_rmse_c1.npy")
#       load c2 = the same with _c2
for idx, video in enumerate(VIDEOS):
    c1 = np.load(f"/virtual/wuhungma/{video}/depth_aligned/per_frame_rmse_c1.npy")
    c2 = np.load(f"/virtual/wuhungma/{video}/depth_aligned/per_frame_rmse_c2.npy")
    axes[idx].plot(c1, label="C1 per-frame", color="orange")
    axes[idx].plot(c2, label="C2 steady",    color="tab:blue")
    axes[idx].set_title(video)
    axes[idx].set_xlabel("frame")
    axes[idx].set_ylabel("depth error (mm)")

# STEP 5 — finish and save
#   legend on the first panel only: axes[0].legend()
plt.tight_layout()
plt.savefig("/student/wuhungma/CSC478/CSC478-PROJECT/figures/per_frame_rmse.png")
