# Convert our undistorted C3VDv2 video into the folder format Deform3DGS needs
import cv2
import numpy as np
import os
from inspect_data import get_T
VIDEO = "c1_cecum_t1_v2"   # c1_cecum_t1_v1 | c1_cecum_t1_v2 | c1_cecum_t1_v3
UNDISTORTED = f"/virtual/wuhungma/{VIDEO}/undistorted/"
DATA = f"/virtual/wuhungma/raw_data/{VIDEO}/"
OUT = f"/virtual/wuhungma/{VIDEO}/datasets/stereo_gt/"

# The Deform3DGS thingy needs, according to claude:
#   folder name must contain "stereo_"
#   images/  : colour frames, PNG, 640 x 512
#   depth/   : depth per frame, 16-bit PNG, in whole mm, 0 = no data
#   masks/   : PNG, white = use this pixel, black = ignore it
#   poses_bounds.npy : one row of 17 numbers per frame
#         12 = camera pose (where the camera is and where it points, in mm)
#          3 = image height, width, zoom (focal)
#          2 = nearest / farthest distance (not used by the loader)
#   same number of images, depths, masks and pose rows, matched by sorted file name
new_width, new_height = 640, 512
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
os.makedirs(os.path.join(OUT, "depth"), exist_ok=True)
os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)

# load K saved from undistroted_data.py
K = np.loadtxt(os.path.join(UNDISTORTED, "K.txt"))
scale = new_width / 1350
# rescale focal length
f_new = K[0, 0] * scale
# load camera poses given by dataset
poses = np.loadtxt(os.path.join(DATA, "pose.txt"), delimiter=",")

# 
poses_bounds = []
for i, name in enumerate(sorted(os.listdir(UNDISTORTED + "rgb"))):
    # read rgb and depth for each frame
    frame_rgb = cv2.imread(os.path.join(UNDISTORTED, "rgb", name))
    frame_depth = cv2.imread(os.path.join(UNDISTORTED, "depth", name.replace(".png", "_depth.tiff")), cv2.IMREAD_UNCHANGED)
    
    # rescale rgb
    rgb_rescaled = cv2.resize(frame_rgb, (new_width, new_height), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "images", name), rgb_rescaled)
    
    depth_rescaled = cv2.resize(frame_depth, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
    # convert to mm
    depth_mm = (depth_rescaled.astype(np.float32) / 65535 * 100).round().astype(np.uint16)
    
    # need to remove those outliers, either too close or too far
    depth_mm[(depth_mm <= 0) | (depth_mm >= 100)] = 0
    cv2.imwrite(os.path.join(OUT, "depth", name.replace(".png", ".png")), depth_mm)
   
    # black for invalid depth, white for valid depth
    mask = np.where(depth_mm > 0, 255, 0).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "masks", name), mask)

    # camera poses in matrix T, P is rotation plus position
    T = get_T(poses, i)
    P = T[:3, :4]
    
    # need to arrange the 17 number, stack everything into a row
    height_width_focal = np.array([[new_height], [new_width], [f_new]])
    the_row = np.hstack((P, height_width_focal)).flatten()
    nearest_and_furthest = np.array([1, 100])
    the_row = np.hstack((the_row, nearest_and_furthest))
    poses_bounds.append(the_row)

    if i % 50 == 0:
        print(f"Processed frame {i}")

# save the poses bounds for all frames
np.save(os.path.join(OUT, "poses_bounds.npy"), np.array(poses_bounds))

# print!
print("poses_bounds shape:", np.array(poses_bounds).shape)
print("Number of images:", len(os.listdir(os.path.join(OUT, "images"))))
print("Number of depth maps:", len(os.listdir(os.path.join(OUT, "depth"))))
print("Number of masks:", len(os.listdir(os.path.join(OUT, "masks"))))
depth_check = cv2.imread(os.path.join(OUT, "depth", "0000.png"), cv2.IMREAD_UNCHANGED)
print("Depth check dtype:", depth_check.dtype)
non_zero_depths = depth_check[depth_check > 0]
if non_zero_depths.size > 0:
    print("Median of non-zero depths:", np.median(non_zero_depths)) 