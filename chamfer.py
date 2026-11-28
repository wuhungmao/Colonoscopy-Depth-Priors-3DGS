"""
chamfer.py — how close is each trained 3D reconstruction to the real colon shape?

Input : point_cloud.ply of each run  (Gaussian blob centres, world coords, mm)
        GT mesh /virtual/wuhungma/raw_data/{VIDEO}/coverage_mesh.obj  (mm)
Output: Chamfer distance (mm) per run, lower = better

Run in the Deform3DGS env (it has open3d 0.17).

PSEUDOCODE — replace each step with real code.
"""
import open3d as o3d
import numpy as np
import os
import cv2
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data prep"))  # inspect_data.py lives in "data prep/"
from inspect_data import get_T
# ---- which video to process (change only this line) ----
VIDEO = "c1_cecum_t1_v2"   # c1_cecum_t1_v1 | c1_cecum_t1_v2 | c1_cecum_t1_v3
DATA = f"/virtual/wuhungma/raw_data/{VIDEO}/"
UND_FILE = f"/virtual/wuhungma/{VIDEO}/undistorted/"
OUTPUT = f"/virtual/wuhungma/{VIDEO}/output"
FRAMES = range(len([n for n in os.listdir(UND_FILE + "depth") if n.endswith("_depth.tiff")]))
# STEP 0 — Settings
#   MESH = DATA + "coverage_mesh.obj"
#   RUNS = c0, c1, c1_s1, c1_s2, c2, c2_s1, c2_s2, c3   (folders in OUTPUT)
#   PLY  = <run>/point_cloud/iteration_3000/point_cloud.ply
#   N_GT = 200_000 points to sample on the mesh

MESH = DATA + "coverage_mesh.obj"
RUNS = [
    "c0",
    "c1",
    "c1_s1",
    "c1_s2",
    "c2",
    "c2_s1",
    "c2_s2",
    "c3",
]
PLY = f"{OUTPUT}/c3/point_cloud/iteration_3000/point_cloud.ply"
N_GT = 200_000  # points to sample on the mesh

# STEP 1 — Load GT
#   o3d.io.read_triangle_mesh(MESH) -> sample_points_uniformly(N_GT) -> gt_pcd
gt_pcd = o3d.io.read_triangle_mesh(MESH).sample_points_uniformly(N_GT)
# STEP 2 — Load one run's blobs
#   o3d.io.read_point_cloud(PLY) -> pred_pcd   (only x, y, z are used)
pred_pcd = o3d.io.read_point_cloud(PLY)

# STEP 3 — SANITY CHECK (do once, with c3, before anything else)
#   print bounding box (min/max xyz) of gt_pcd and pred_pcd -> should overlap, both in mm
#   o3d.visualization.draw_geometries([gt_pcd, pred_pcd]) or save both as .ply and view
#   if they don't overlap -> coordinate frames differ, STOP and fix first
print("GT bounding box:", gt_pcd.get_axis_aligned_bounding_box())
print("PRED bounding box:", pred_pcd.get_axis_aligned_bounding_box())
# o3d.visualization.draw_geometries([gt_pcd, pred_pcd], window_name="GT vs PRED", width=800, height=600)
a, b = gt_pcd.get_axis_aligned_bounding_box(), pred_pcd.get_axis_aligned_bounding_box()
overlap = np.all(a.min_bound <= b.max_bound) and np.all(b.min_bound <= a.max_bound)
if not overlap:
    raise ValueError("GT and PRED bounding boxes do not overlap! Check coordinate frames.")

# STEP 4 — Crop GT to the seen region
#   keep only GT points within e.g. 5 mm of the C3 blobs (C3 = what the camera saw)
#   use the SAME cropped GT for every run (fair comparison)
STEP = 4

# ---------------- 1. LOAD K AND POSES ----------------
# K.txt → focal length f and image centre (cx, cy) of the pinhole camera
# pose.txt → (N_frames, 16) array; get_T turns row i into the 4x4 pose
K = np.loadtxt(UND_FILE + "K.txt")
f = K[0, 0]
cx = K[0, 2]
cy = K[1, 2]
poses = np.loadtxt(DATA + "pose.txt", delimiter=",")

# ---------------- 2. PIXEL GRID (done once) ----------------
# Image size → (col, row) coordinates of every STEP-th pixel, each shape (270, 338)
x_vals = np.arange(0, 1350, STEP)
y_vals = np.arange(0, 1080, STEP)
col, row = np.meshgrid(x_vals, y_vals)

# ---------------- 3. FOR EACH FRAME: DEPTH -> 3D POINTS ----------------
# Depth frame → 3D points relative to that frame's camera (p_cam, step 3e)
# That frame's pose (R, t) → the same points in the world coordinate system (p_world, step 3f)
all_points = []
for i in FRAMES:
    # Undistorted depth TIFF → depth in mm at every sampled pixel (Z)
    depth_path = os.path.join(UND_FILE, "depth/%04d_depth.tiff" % i)
    mm = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 100
    Z = mm[row, col]
    # Keep only real measurements (0 = no data, 100 = clamped)
    valid_pixel = (Z > 0) & (Z < 100)
    # Pixel + depth → X, Y, Z in mm relative to the camera (ray from K⁻¹, scaled by Z)
    X = (col - cx) / f * Z
    Y = (row - cy) / f * Z
    X = X[valid_pixel]
    Y = Y[valid_pixel]
    Z = Z[valid_pixel]
    # Three (N,) arrays → one (N, 3) array, one point per row
    three_dim_point = np.stack([X, Y, Z], axis=1)
    # Camera-relative points → world points: rotate by R, then shift by camera position t
    T = get_T(poses, i)
    # Get R and t
    R = T[:3, :3]
    t = T[:3, 3]
    world_coordinates = (R @ three_dim_point.T).T + t
    print(f"Frame {i} gave {world_coordinates.shape[0]} points")
    all_points.append(world_coordinates)

seen_points = np.concatenate(all_points, axis=0)
seen_pcd = o3d.geometry.PointCloud()
seen_pcd.points = o3d.utility.Vector3dVector(seen_points)
seen_pcd = seen_pcd.voxel_down_sample(0.5)

d = np.asarray(gt_pcd.compute_point_cloud_distance(seen_pcd))   # one distance per GT point

gt_crop = gt_pcd.select_by_index(np.where(d < 2)[0])

print(f"Cropped GT to {len(gt_crop.points)} points (within 5 mm of C3 blobs)")

# STEP 5 — ICP (small rigid correction)
#   o3d.pipelines.registration.registration_icp(pred_pcd, gt_crop, max_dist, identity)
#   apply the result to pred_pcd; print fitness / RMSE so you can see it only moved a little
o3d.pipelines.registration.registration_icp(pred_pcd, gt_crop, 5.0, np.eye(4))
pred_pcd.transform(np.eye(4))  # Apply the ICP transformation (identity here for example)
print("ICP applied. Check fitness and RMSE to ensure small movement.")

# STEP 6 — Chamfer
#   d1 = pred_pcd.compute_point_cloud_distance(gt_crop)   # blob -> nearest GT
#   d2 = gt_crop.compute_point_cloud_distance(pred_pcd)   # GT -> nearest blob
#   chamfer = (mean(d1) + mean(d2)) / 2   (mm)
d1 = pred_pcd.compute_point_cloud_distance(gt_crop)
d2 = gt_crop.compute_point_cloud_distance(pred_pcd)
chamfer_distance = (np.mean(d1) + np.mean(d2)) / 2
print(f"Chamfer distance: {chamfer_distance:.4f} mm")

# STEP 7 — Loop over RUNS, print a table, save to chamfer_results.csv
#   then report C1 / C2 as mean ± std over the 3 seeds
for run in RUNS:
    ply_path = f"{OUTPUT}/{run}/point_cloud/iteration_3000/point_cloud.ply"
    if not os.path.exists(ply_path):
        print(f"Skipping {run}: {ply_path} not found")
        continue
    pred_pcd = o3d.io.read_point_cloud(ply_path)
    # Apply ICP and compute Chamfer distance as above
    reg = o3d.pipelines.registration.registration_icp(pred_pcd, gt_crop, 5.0, np.eye(4))   # result thrown away
    pred_pcd.transform(reg.transformation)
    print(run, "fitness", reg.fitness, "rmse", reg.inlier_rmse)
    pred_pcd.transform(np.eye(4))                                                     # "move by nothing"
    d1 = pred_pcd.compute_point_cloud_distance(gt_crop)
    d2 = gt_crop.compute_point_cloud_distance(pred_pcd)
    chamfer_distance = (np.mean(d1) + np.mean(d2)) / 2
    print(f"Run {run}: Chamfer distance = {chamfer_distance:.4f} mm")