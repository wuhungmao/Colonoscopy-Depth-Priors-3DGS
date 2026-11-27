# inspect_data.py
# Sanity-check the C3VDv2 data formats before building on them. Findings:
#   RGB   : 1080x1350x3 uint8 (BGR)
#   Depth : uint16 0..65535 -> 0..100 mm; 0 = invalid, 100 = clamped "too far" (also invalid)
#   Pose  : N_frames rows (218 for v1, 423 for v2/v3) x 16 numbers, stored COLUMN-major -> reshape(4,4) then transpose   # [paths]
#           T = [R t; 0 1], t in mm, same world frame as coverage_mesh.obj
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
VIDEO = "c1_cecum_t1_v2"   # c1_cecum_t1_v1 | c1_cecum_t1_v2 | c1_cecum_t1_v3
DATA = f"/virtual/wuhungma/data/{VIDEO}/"   

# read RGB, the shape values are (1080, 1350, 3), dtype uint8, 
loaded_png = cv2.imread(DATA + "rgb/0000.png")
print("shape", loaded_png.shape)
print("dtype", loaded_png.dtype)

# read depth, minimum is 0, maximum is 100, median 37 - 44, distance from camera to colon wall
loaded_tiff = cv2.imread(DATA + "depth/0000_depth.tiff", cv2.IMREAD_UNCHANGED)
mm = loaded_tiff.astype(np.float32) / 65535 * 100
print("min", mm.min())
print("max", mm.max())
print("median", np.median(mm))

# ~ 100k pixels
print("dtype", loaded_tiff.dtype)
print("num of pixels", (loaded_tiff == 0).sum())

# where camera is and where it's pointing
pose = np.loadtxt(os.path.join(DATA, "pose.txt"), delimiter=",")
print("shape", pose.shape)

# get_T: row i of pose.txt → 4x4 camera pose T (transposed, since the file is column-major)
#        also prints checks that R is a valid rotation: R @ R.T ≈ I, det(R) ≈ 1
def get_T(pose, i):
    load_row = pose[i]
    load_row = load_row.reshape((4, 4))
    if load_row[3, 0] != 0 or load_row[3, 1] != 0 or load_row[3, 2] != 0 or load_row[3, 3] != 1:
        print("Bottom row is not [0 0 0 1], transposing T")
        load_row = load_row.T
    print("R:\n", load_row[:3, :3])
    print("R @ R.T:\n", load_row[:3, :3] @ load_row[:3, :3].T)
    print("det(R):", np.linalg.det(load_row[:3, :3]))
    return load_row

# camera poses
T0 = get_T(pose, 0)
T1 = get_T(pose, 1)

# position in frame 0 vs frame 1
P0 = T0[:3, 3]
P1 = T1[:3, 3]
print("T0:\n", T0)
print("P0", P0)
print("P1", P1)

# how far camera move
print("distance", np.linalg.norm(P1 - P0))

# count how many frames
print("frame count", len(os.listdir(DATA + "rgb")))
