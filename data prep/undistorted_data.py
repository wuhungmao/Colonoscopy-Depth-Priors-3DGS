# input: DATA/rgb/NNNN.png, DATA/depth/NNNN_depth.tiff, camera_intrinsics.txt
# output: OUT/rgb/NNNN.png, OUT/depth/NNNN_depth.tiff, OUT/K.txt, OUT/check_0000.png

# Turn fisheye lens, which is the camera they use in the dataset, into pinhole cameras,
# which the 3DGS thingy needs
import cv2
import numpy as np
import os

VIDEO = "c1_cecum_t1_v2"   # options are c1_cecum_t1_v1 | c1_cecum_t1_v2 | c1_cecum_t1_v3
DATA = f"/virtual/wuhungma/raw_data/{VIDEO}/"
OUT = f"/virtual/wuhungma/{VIDEO}/undistorted/"
os.makedirs(OUT + "rgb", exist_ok=True)
os.makedirs(OUT + "depth", exist_ok=True)
# the file camera intrinsic stores information about image size, lens centers, fisheye curve
# sensor correction, the file is downloaded from their website
camera_intrinsic = {}
with open(os.path.join(DATA, "camera_intrinsics.txt")) as f:
    for line in f:
        if "=" in line:
            key, value = line.split("=")
            camera_intrinsic[key.strip()] = float(value.strip())

# define output image size, focal length in pixels, image centers and the camera matrix K
# K converts 3d point to pixel, like we learnt in lecture
width, height = 1350, 1080
focal = 500
cx, cy = width / 2, height / 2
K = np.array([[focal, 0, cx],
              [0, focal, cy],
              [0, 0, 1]])

# save K
np.savetxt(OUT + "K.txt", K)

# So, we need to find the corresponding fisheye pixel for every pixel in pinhole image
# this is buidling the lookup table that converts a pixel in pinhole image to fisheye image
# The code below does a couple things, given a pinhole pixel location from the image center, we convert it to an angle
# then, we convert the angle to fisheye pixel location from the image center, grab the rgb and depth value(provided by the dataset)
# from that pixel, then put it in our pinhole image at corresponding pixel location

# for every pinhole pixel, work out which direction it looks in
pin_u, pin_v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))   # the column and row of every pixel in the new pinhole image
ray_x = (pin_u - cx) / focal   # how far the pixel is from the centre, divided by the focal
ray_y = (pin_v - cy) / focal
ray_tilt = np.maximum(np.sqrt(ray_x**2 + ray_y**2), 1e-8)   # how sideways the pixel looks

# the lens formula only answers at this distance from the fisheye centre, how sideways am I looking
# We need the opposite, so we make a list of answers and look it up the other way round. Bascially doing inverted search
fish_dist_table = np.linspace(0, 800, 2000)
lens_poly_table = camera_intrinsic["a0"] + camera_intrinsic["a2"] * fish_dist_table**2 + camera_intrinsic["a3"] * fish_dist_table ** 3 + camera_intrinsic["a4"] * fish_dist_table ** 4   # the lens formula (from the dataset) for each distance
fish_tilt_table = fish_dist_table / lens_poly_table
fish_dist = np.interp(ray_tilt, fish_tilt_table, fish_dist_table)

# go that distance from the fisheye centre, in the same direction as the pinhole pixel
fish_dx = ray_x / ray_tilt * fish_dist   # offset from the fisheye center
fish_dy = ray_y / ray_tilt * fish_dist
fish_u = camera_intrinsic["c"] * fish_dx + camera_intrinsic["d"] * fish_dy + camera_intrinsic["cx"]   # add the fisheye center to fisheye column to copy from
fish_v = camera_intrinsic["e"] * fish_dx + 1 * fish_dy + camera_intrinsic["cy"]   # the fisheye row to copy from
# this is the lookup table, you give it a pinhole row and column, it will tell you which fisheye pixel to grab
# the rgb and depth
fish_u = fish_u.astype(np.float32)
fish_v = fish_v.astype(np.float32)

# convert every fisheye image to pinhole rgb and depth image
for frame in sorted(os.listdir(DATA + "rgb")):
    rgb = cv2.imread(DATA + "rgb/" + frame)
    depth = cv2.imread(DATA + "depth/" + frame.replace(".png", "_depth.tiff"), cv2.IMREAD_UNCHANGED)
    rgb_u = cv2.remap(rgb, fish_u, fish_v, cv2.INTER_LINEAR)
    depth_u = cv2.remap(depth, fish_u, fish_v, cv2.INTER_NEAREST)
    cv2.imwrite(OUT + "rgb/" + frame, rgb_u)
    cv2.imwrite(OUT + "depth/" + frame.replace(".png", "_depth.tiff"), depth_u)


# checking code is working
rgb_u0 = cv2.imread(OUT + "rgb/0000.png")
rgb0 = cv2.imread(DATA + "rgb/0000.png")
combined = np.hstack((rgb0, rgb_u0))
cv2.imwrite(OUT + "check_0000.png", combined)