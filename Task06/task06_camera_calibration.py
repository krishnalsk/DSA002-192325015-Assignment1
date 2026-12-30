"""
Task 06: Design and Implementation of Camera Modeling and Calibration for Smart Traffic Monitoring
Course: DSA02 - Computer Vision with OpenCV (CO1)
Student: MADDIRALA BALAMURALI KRISHNA (192325015)
"""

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

PATTERN_SIZE = (9, 6)  # 9x6 inner chessboard corners
SQUARE_SIZE_MM = 25.0


def generate_chessboard_texture(cols: int = 10, rows: int = 7, sq_px: int = 60) -> np.ndarray:
    """Create a high-contrast 10x7 square (9x6 inner corners) chessboard pattern."""
    board = np.full((rows * sq_px, cols * sq_px), 245, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                board[r * sq_px:(r + 1) * sq_px, c * sq_px:(c + 1) * sq_px] = 15
    return cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)


def generate_calibration_images(num_views: int = 10) -> list[str]:
    """Render 10 multi-pose chessboard images through a pinhole + lens distortion model."""
    img_w, img_h = 640, 480
    # Ground-truth pinhole camera intrinsics & radial/tangential distortion
    K_true = np.array([[560.0, 0.0, 320.0], [0.0, 560.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.array([-0.26, 0.08, 0.001, -0.001, 0.0], dtype=np.float64)

    board_img = generate_chessboard_texture(10, 7, 60)
    bh, bw = board_img.shape[:2]

    poses = [
        (0.15, -0.20, 0.05, -110, -85, 360),
        (-0.22, 0.18, -0.08, -95, -75, 380),
        (0.28, 0.10, 0.12, -115, -90, 400),
        (-0.12, -0.28, 0.04, -100, -70, 350),
        (0.05, 0.25, -0.15, -120, -80, 410),
        (-0.25, -0.10, 0.18, -90, -85, 390),
        (0.20, -0.15, -0.20, -105, -75, 370),
        (0.08, 0.08, 0.22, -110, -80, 345),
        (-0.18, 0.24, 0.10, -98, -82, 420),
        (0.22, 0.22, -0.10, -115, -88, 365),
    ]

    paths = []
    # Map each pixel of board_img to 3D world coords, then warp via homography + distortion
    src_corners = np.array([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]], dtype=np.float32)
    world_corners = np.array([
        [-SQUARE_SIZE_MM, -SQUARE_SIZE_MM, 0.0],
        [9 * SQUARE_SIZE_MM, -SQUARE_SIZE_MM, 0.0],
        [9 * SQUARE_SIZE_MM, 6 * SQUARE_SIZE_MM, 0.0],
        [-SQUARE_SIZE_MM, 6 * SQUARE_SIZE_MM, 0.0],
    ], dtype=np.float64)

    # Precompute undistort-style remap grid to apply radial distortion cleanly
    map_x, map_y = np.meshgrid(np.arange(img_w, dtype=np.float32), np.arange(img_h, dtype=np.float32))
    xn = (map_x - K_true[0, 2]) / K_true[0, 0]
    yn = (map_y - K_true[1, 2]) / K_true[1, 1]
    r2 = xn**2 + yn**2
    # Approximate inverse distortion for rendering
    radial = 1.0 - dist_true[0] * r2 - dist_true[1] * (r2**2)
    xu = (xn * radial * K_true[0, 0] + K_true[0, 2]).astype(np.float32)
    yu = (yn * radial * K_true[1, 1] + K_true[1, 2]).astype(np.float32)

    for i, (rx, ry, rz, tx, ty, tz) in enumerate(poses[:num_views], start=1):
        rvec = np.array([[rx], [ry], [rz]], dtype=np.float64)
        tvec = np.array([[tx], [ty], [tz]], dtype=np.float64)
        proj_pts, _ = cv2.projectPoints(world_corners, rvec, tvec, K_true, np.zeros(5))
        H, _ = cv2.findHomography(src_corners, proj_pts.reshape(-1, 2).astype(np.float32))

        pinhole_view = cv2.warpPerspective(board_img, H, (img_w, img_h), borderValue=(195, 200, 205))
        distorted_view = cv2.remap(pinhole_view, xu, yu, cv2.INTER_LINEAR, borderValue=(195, 200, 205))

        out_path = os.path.join(INPUT_DIR, f"chessboard_{i:02d}.png")
        cv2.imwrite(out_path, distorted_view)
        paths.append(out_path)

    return paths


def run_task06() -> None:
    real_paths = sorted(
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if f.startswith("real_chessboard_") and f.endswith(".jpg")
    )
    image_paths = real_paths if len(real_paths) >= 5 else generate_calibration_images(10)

    objp = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE_MM

    objpoints, imgpoints, valid_images = [], [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    corner_previews = []
    for path in image_paths:
        img = cv2.imread(path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE, None)
        if found:
            corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(corners_sub)
            valid_images.append(path)
            if len(corner_previews) < 4:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, PATTERN_SIZE, corners_sub, found)
                corner_previews.append((os.path.basename(path), vis))

    # Save detected corners grid
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for ax, (title, vis) in zip(axes.flat, corner_previews):
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Sub-Pixel Corners: {title}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "detected_corners_grid.png"), dpi=160)
    plt.close(fig)

    # Calibrate camera
    img_shape = cv2.imread(valid_images[0], cv2.IMREAD_GRAYSCALE).shape[::-1]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)

    # Per-image reprojection error
    per_view_errors = []
    for i in range(len(objpoints)):
        reproj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        err = cv2.norm(imgpoints[i], reproj, cv2.NORM_L2) / len(reproj)
        per_view_errors.append(float(err))

    # Undistort sample image & compare straightness
    sample_img = cv2.imread(valid_images[0])
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, img_shape, 1, img_shape)
    undistorted = cv2.undistort(sample_img, K, dist, None, new_K)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].imshow(cv2.cvtColor(sample_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Distorted View")
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(undistorted, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Undistorted View (RMS Error: {rms:.4f} px)")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "undistorted_comparison.png"), dpi=160)
    plt.close(fig)

    # Plot per-image reprojection error
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    views = [f"View {i+1}" for i in range(len(per_view_errors))]
    ax.bar(views, per_view_errors, color="#2b6cb0")
    ax.axhline(rms, color="red", linestyle="--", label=f"Mean RMS = {rms:.4f} px")
    ax.set_ylabel("Reprojection Error (pixels)")
    ax.set_title("Task 06: Per-View Chessboard Reprojection Error")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "reprojection_error_plot.png"), dpi=160)
    plt.close(fig)

    # Save JSON parameters
    params = {
        "valid_views": len(valid_images),
        "rms_reprojection_error_px": round(float(rms), 6),
        "intrinsic_matrix_K": np.round(K, 4).tolist(),
        "distortion_coefficients": np.round(dist.flatten(), 6).tolist(),
        "sample_extrinsics_view1": {
            "rvec": np.round(rvecs[0].flatten(), 6).tolist(),
            "tvec_mm": np.round(tvecs[0].flatten(), 4).tolist(),
        },
        "per_view_errors_px": [round(e, 6) for e in per_view_errors],
    }
    with open(os.path.join(OUTPUT_DIR, "calibration_parameters.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    print(f"[Task 06] Calibrated on {len(valid_images)}/{len(image_paths)} views. RMS Error: {rms:.4f} px")
    print(f"[Task 06] fx={K[0,0]:.2f}, fy={K[1,1]:.2f}, cx={K[0,2]:.2f}, cy={K[1,2]:.2f}")
    print(f"[Task 06] Distortion: {np.round(dist.flatten(), 4).tolist()}")


if __name__ == "__main__":
    run_task06()
