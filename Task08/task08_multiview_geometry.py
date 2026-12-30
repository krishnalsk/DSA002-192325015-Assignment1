"""
Task 08: Analysis of Multiple View Geometry for 3D Scene Understanding
Course: DSA02 - Computer Vision with OpenCV (CO1)
Student: MADDIRALA BALAMURALI KRISHNA (192325015)
"""

import json
import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "inputs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def evaluate_detector(name: str, detector, norm_type: int, img1: np.ndarray, img2: np.ndarray) -> dict:
    """Run feature extraction, ratio-test matching, and RANSAC Fundamental Matrix estimation."""
    t0 = time.perf_counter()
    kp1, des1 = detector.detectAndCompute(img1, None)
    kp2, des2 = detector.detectAndCompute(img2, None)
    bf = cv2.BFMatcher(norm_type)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw_matches if m.distance < 0.75 * n.distance]

    inliers = 0
    F = None
    mask = None
    if len(good) >= 8:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.5, 0.99)
        if mask is not None:
            inliers = int(mask.ravel().sum())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    inlier_ratio = (inliers / max(len(good), 1)) * 100.0
    return {
        "detector": name,
        "kp1": len(kp1),
        "kp2": len(kp2),
        "good_matches": len(good),
        "ransac_inliers": inliers,
        "inlier_ratio_pct": round(inlier_ratio, 2),
        "time_ms": round(elapsed_ms, 2),
        "F": F,
        "kp1_obj": kp1,
        "kp2_obj": kp2,
        "good_obj": good,
        "mask": mask,
    }


def draw_epilines(img1: np.ndarray, img2: np.ndarray, lines: np.ndarray, pts1: np.ndarray, pts2: np.ndarray):
    """Draw epipolar lines on img1 corresponding to points in img2."""
    r, c = img1.shape[:2]
    vis1 = img1.copy()
    vis2 = img2.copy()
    rng = np.random.default_rng(12)
    for r_line, pt1, pt2 in zip(lines, pts1, pts2):
        color = tuple(int(x) for x in rng.integers(40, 255, size=3))
        x0, y0 = map(int, [0, -r_line[2] / (r_line[1] + 1e-6)])
        x1, y1 = map(int, [c, -(r_line[2] + r_line[0] * c) / (r_line[1] + 1e-6)])
        cv2.line(vis1, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        cv2.circle(vis1, tuple(map(int, pt1)), 5, color, -1)
        cv2.circle(vis2, tuple(map(int, pt2)), 5, color, -1)
    return vis1, vis2


def run_task08() -> None:
    g1 = cv2.imread(os.path.join(INPUT_DIR, "graf1.png"))
    g3 = cv2.imread(os.path.join(INPUT_DIR, "graf3.png"))
    gray1 = cv2.cvtColor(g1, cv2.COLOR_BGR2GRAY)
    gray3 = cv2.cvtColor(g3, cv2.COLOR_BGR2GRAY)

    # 1. Compare SIFT, ORB, AKAZE on wide-baseline real multi-view pair (graf1 vs graf3)
    res_sift = evaluate_detector("SIFT", cv2.SIFT_create(), cv2.NORM_L2, gray1, gray3)
    res_orb = evaluate_detector("ORB", cv2.ORB_create(nfeatures=1500), cv2.NORM_HAMMING, gray1, gray3)
    res_akaze = evaluate_detector("AKAZE", cv2.AKAZE_create(), cv2.NORM_HAMMING, gray1, gray3)
    results = [res_sift, res_orb, res_akaze]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, res in zip(axes, results):
        inlier_matches = [m for m, f in zip(res["good_obj"], res["mask"].ravel()) if f] if res["mask"] is not None else res["good_obj"]
        vis = cv2.drawMatches(g1, res["kp1_obj"], g3, res["kp2_obj"], inlier_matches[:25], None,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{res['detector']}: {res['ransac_inliers']} inliers ({res['inlier_ratio_pct']}%, {res['time_ms']} ms)")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_matcher_comparison.png"), dpi=160)
    plt.close(fig)

    # 2. Epipolar Geometry & Essential Matrix on Calibrated Multi-View Pair (view_01 vs view_02)
    v1 = cv2.imread(os.path.join(INPUT_DIR, "view_01.jpg"))
    v2 = cv2.imread(os.path.join(INPUT_DIR, "view_02.jpg"))
    cal_path = os.path.join(os.path.dirname(BASE_DIR), "Task06", "outputs", "calibration_parameters.json")
    with open(cal_path, "r", encoding="utf-8") as f:
        K = np.array(json.load(f)["intrinsic_matrix_K"], dtype=np.float64)

    res_cal = evaluate_detector("SIFT (Calibrated)", cv2.SIFT_create(), cv2.NORM_L2,
                                cv2.cvtColor(v1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(v2, cv2.COLOR_BGR2GRAY))
    F = res_cal["F"]
    E = K.T @ F @ K

    mask_bool = res_cal["mask"].ravel() == 1
    pts1 = np.float32([res_cal["kp1_obj"][m.queryIdx].pt for m in res_cal["good_obj"]])[mask_bool][:15]
    pts2 = np.float32([res_cal["kp2_obj"][m.trainIdx].pt for m in res_cal["good_obj"]])[mask_bool][:15]

    lines1 = cv2.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)
    lines2 = cv2.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    epi1, _ = draw_epilines(v1, v2, lines1, pts1, pts2)
    epi2, _ = draw_epilines(v2, v1, lines2, pts2, pts1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].imshow(cv2.cvtColor(epi1, cv2.COLOR_BGR2RGB))
    axes[0].set_title("View 1: Computed Epipolar Lines")
    axes[1].imshow(cv2.cvtColor(epi2, cv2.COLOR_BGR2RGB))
    axes[1].set_title("View 2: Corresponding Epipolar Lines")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "epipolar_lines_visualization.png"), dpi=160)
    plt.close(fig)

    # Save metrics JSON
    summary = {
        "detector_comparison": [
            {k: v for k, v in r.items() if k not in ("F", "kp1_obj", "kp2_obj", "good_obj", "mask")}
            for r in results
        ],
        "fundamental_matrix_F": np.round(F, 6).tolist(),
        "essential_matrix_E": np.round(E, 6).tolist(),
    }
    with open(os.path.join(OUTPUT_DIR, "multiview_geometry_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for r in summary["detector_comparison"]:
        print(f"[Task 08] {r['detector']}: kp=({r['kp1']},{r['kp2']}), good={r['good_matches']}, inliers={r['ransac_inliers']} ({r['inlier_ratio_pct']}%), time={r['time_ms']} ms")


if __name__ == "__main__":
    run_task08()
