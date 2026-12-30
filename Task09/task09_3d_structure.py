"""
Task 09: Development of a 3D Structure Determination Application Using Multiple Images
Course: DSA02 - Computer Vision with OpenCV (CO1)
Student: MADDIRALA BALAMURALI KRISHNA (192325015)
"""

import csv
import json
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "inputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

PATTERN_SIZE = (9, 6)
SQUARE_SIZE_MM = 25.0


def run_task09() -> None:
    cal_path = os.path.join(os.path.dirname(BASE_DIR), "Task06", "outputs", "calibration_parameters.json")
    with open(cal_path, "r", encoding="utf-8") as f:
        cal = json.load(f)
    K = np.array(cal["intrinsic_matrix_K"], dtype=np.float64)
    dist = np.array(cal["distortion_coefficients"], dtype=np.float64)

    img1 = cv2.undistort(cv2.imread(os.path.join(INPUT_DIR, "view_01.jpg")), K, dist)
    img2 = cv2.undistort(cv2.imread(os.path.join(INPUT_DIR, "view_02.jpg")), K, dist)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 1. Detect 9x6 structural corners & SIFT features for pose + sparse 3D cloud
    f1, c1 = cv2.findChessboardCorners(gray1, PATTERN_SIZE, None)
    f2, c2 = cv2.findChessboardCorners(gray2, PATTERN_SIZE, None)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    c1 = cv2.cornerSubPix(gray1, c1, (11, 11), (-1, -1), criteria).reshape(-1, 2)
    c2 = cv2.cornerSubPix(gray2, c2, (11, 11), (-1, -1), criteria).reshape(-1, 2)

    E, _ = cv2.findEssentialMat(c1, c2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    _, R, t, _ = cv2.recoverPose(E, c1, c2, K)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    bf = cv2.BFMatcher()
    raw = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw if m.distance < 0.72 * n.distance]

    pts1 = np.float64([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float64([kp2[m.trainIdx].pt for m in good])
    _, f_mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 2.0, 0.99)
    inliers = f_mask.ravel() > 0 if f_mask is not None else np.ones(len(good), dtype=bool)
    pts1_in = pts1[inliers]
    pts2_in = pts2[inliers]

    match_vis = cv2.drawMatches(img1, kp1, img2, kp2, [m for m, flag in zip(good, inliers) if flag][:35],
                                None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.imshow(cv2.cvtColor(match_vis, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Task 09: Verified Multi-View Correspondences for Triangulation ({len(pts1_in)} inliers)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "matched_features_3d_prep.png"), dpi=160)
    plt.close(fig)

    # 2. Triangulate Sparse 3D Point Cloud & Structural Corners
    P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = K @ np.hstack((R, t))
    pts4d = cv2.triangulatePoints(P1, P2, pts1_in.T, pts2_in.T)
    pts3d = (pts4d[:3] / pts4d[3]).T
    valid = (pts3d[:, 2] > 0.1) & (pts3d[:, 2] < 50.0)
    pts3d_clean = pts3d[valid]

    grid4d = cv2.triangulatePoints(P1, P2, c1.T, c2.T)
    grid3d = (grid4d[:3] / grid4d[3]).T

    # Align arbitrary monocular baseline scale using adjacent corner spacing (25.0 mm)
    adj_dists = np.linalg.norm(grid3d[1:9] - grid3d[0:8], axis=1)
    scale_mm = SQUARE_SIZE_MM / float(np.mean(adj_dists))
    grid3d_mm = grid3d * scale_mm
    pts3d_mm = pts3d_clean * scale_mm

    # 4. Visualize Sparse 3D Point Cloud + Structural Corners
    fig = plt.figure(figsize=(11, 4.8))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(pts3d_mm[:, 0], pts3d_mm[:, 2], -pts3d_mm[:, 1], c=pts3d_mm[:, 2], cmap="viridis", s=14, label="Sparse SIFT Cloud")
    ax1.scatter(grid3d_mm[:, 0], grid3d_mm[:, 2], -grid3d_mm[:, 1], c="red", s=22, label="Structural Corners")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Depth Z (mm)")
    ax1.set_zlabel("-Y (mm)")
    ax1.set_title("3D Point Cloud (Isometric View)")
    ax1.legend(loc="upper right", fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(grid3d_mm[:, 0], grid3d_mm[:, 1], c="crimson", s=28)
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_title("Reconstructed Structural Grid (Front X-Y Plane)")
    ax2.axis("equal")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "sparse_3d_point_cloud.png"), dpi=160)
    plt.close(fig)

    # 5. Compare Reconstructed Structural Distances vs Reference Measurements
    segments = [
        ("Adjacent Horizontal Span (1 sq)", 0, 1, 25.0),
        ("Horizontal 4-Square Span", 0, 4, 100.0),
        ("Full Row Width (8 sq)", 0, 8, 200.0),
        ("Full Column Height (5 sq)", 0, 45, 125.0),
        ("Diagonal Structural Span", 0, 53, float(np.hypot(200.0, 125.0))),
    ]
    csv_path = os.path.join(OUTPUT_DIR, "structure_3d_measurements.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Structural_Segment", "Estimated_3D_mm", "Reference_mm", "Abs_Error_mm", "Error_Pct"])
        for name, i0, i1, ref_mm in segments:
            est_mm = float(np.linalg.norm(grid3d_mm[i1] - grid3d_mm[i0]))
            err_mm = abs(est_mm - ref_mm)
            err_pct = (err_mm / ref_mm) * 100.0
            writer.writerow([name, f"{est_mm:.2f}", f"{ref_mm:.2f}", f"{err_mm:.2f}", f"{err_pct:.2f}%"])

    print(f"[Task 09] Triangulated {len(pts3d_clean)} sparse 3D points + {len(grid3d_mm)} structural corners.")
    print(f"[Task 09] Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_task09()
