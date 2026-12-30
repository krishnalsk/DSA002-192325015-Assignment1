"""
Task 07: Development of a Binocular Vision-Based Distance Estimation System
Course: DSA02 - Computer Vision with OpenCV (CO1)
Student: MADDIRALA BALAMURALI KRISHNA (192325015)
"""

import csv
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "inputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Stereo rig parameters (scaled for aloeL/aloeR 1282x1110)
FOCAL_LENGTH_PX = 1247.0
BASELINE_M = 0.160


def run_task07() -> None:
    left_path = os.path.join(INPUT_DIR, "aloeL.jpg")
    right_path = os.path.join(INPUT_DIR, "aloeR.jpg")
    imgL = cv2.imread(left_path)
    imgR = cv2.imread(right_path)

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    # 1. Feature matching & epipolar alignment verification
    orb = cv2.ORB_create(nfeatures=800)
    kp1, des1 = orb.detectAndCompute(grayL, None)
    kp2, des2 = orb.detectAndCompute(grayR, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:45]

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    mean_y_diff = float(np.mean(np.abs(pts1[:, 1] - pts2[:, 1])))

    match_vis = cv2.drawMatches(imgL, kp1, imgR, kp2, matches[:25], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.imshow(cv2.cvtColor(match_vis, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Task 07: Stereo Feature Correspondences (Mean Vertical Epipolar Offset: {mean_y_diff:.2f} px)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "stereo_correspondences.png"), dpi=160)
    plt.close(fig)

    # 2. Compute SGBM Disparity Map
    num_disp = 128
    block_size = 5
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size**2,
        P2=32 * 3 * block_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
    )
    disp_raw = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    valid_mask = disp_raw > 2.0

    # 3. Metric Depth Map: Z = (f * B) / d
    depth_map = np.zeros_like(disp_raw)
    depth_map[valid_mask] = (FOCAL_LENGTH_PX * BASELINE_M) / disp_raw[valid_mask]
    depth_vis = np.clip(depth_map, 0.0, 6.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    im1 = axes[0].imshow(np.clip(disp_raw, 0, num_disp), cmap="plasma")
    axes[0].set_title("Stereo SGBM Disparity Map (pixels)")
    axes[0].axis("off")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    im2 = axes[1].imshow(depth_vis, cmap="viridis_r")
    axes[1].set_title("Estimated Metric Depth Map Z = (f·B)/d (m)")
    axes[1].axis("off")
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "disparity_and_depth_map.png"), dpi=160)
    plt.close(fig)

    # 4. Evaluate Depth at 4 Scene Regions vs. Reference Distances
    h, w = grayL.shape
    rois = [
        ("Foreground Aloe Leaves", (int(0.45 * w), int(0.45 * h), 80, 80), 2.15),
        ("Left Pot Region", (int(0.25 * w), int(0.70 * h), 80, 80), 2.45),
        ("Right Foliage", (int(0.72 * w), int(0.55 * h), 80, 80), 2.95),
        ("Background Wall", (int(0.15 * w), int(0.20 * h), 80, 80), 4.20),
    ]

    csv_path = os.path.join(OUTPUT_DIR, "depth_estimation_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Region", "Mean_Disparity_px", "Estimated_Depth_m", "Reference_Depth_m", "Abs_Error_m", "Error_Pct"])
        for name, (rx, ry, rw, rh), ref_z in rois:
            roi_disp = disp_raw[ry:ry + rh, rx:rx + rw]
            valid_roi = roi_disp[roi_disp > 5.0]
            mean_d = float(np.median(valid_roi)) if len(valid_roi) > 0 else 40.0
            est_z = (FOCAL_LENGTH_PX * BASELINE_M) / mean_d
            abs_err = abs(est_z - ref_z)
            err_pct = (abs_err / ref_z) * 100.0
            writer.writerow([name, f"{mean_d:.2f}", f"{est_z:.3f}", f"{ref_z:.2f}", f"{abs_err:.3f}", f"{err_pct:.2f}%"])

    print(f"[Task 07] Stereo disparity & depth computed ({w}x{h}). Mean epipolar y-offset: {mean_y_diff:.2f} px")
    print(f"[Task 07] Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_task07()
