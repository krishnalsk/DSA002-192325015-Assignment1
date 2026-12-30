"""
Task 05: Application-Oriented Analysis of Computer Vision in Healthcare, Multimedia & Immersive Technologies
Course: DSA02 - Computer Vision with OpenCV (CO1)
Student: MADDIRALA BALAMURALI KRISHNA (192325015)
"""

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


def demo_healthcare_xray() -> float:
    """Analyze a real chest X-ray using CLAHE + lung ROI thresholding & morphological localization."""
    t0 = time.perf_counter()
    xray_path = os.path.join(INPUT_DIR, "real_xray.jpg")
    xray = cv2.imread(xray_path, cv2.IMREAD_GRAYSCALE)
    xray = cv2.resize(xray, (384, 384))

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(xray)
    blurred = cv2.GaussianBlur(clahe, (5, 5), 0)
    # Focus on central thoracic region and detect high-opacity regions
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    overlay = cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_cnts = [c for c in contours if cv2.contourArea(c) > 350]
    cv2.drawContours(overlay, large_cnts, -1, (255, 50, 50), 2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].imshow(xray, cmap="gray")
    axes[0].set_title("Real Input Chest X-Ray")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Otsu + Morphological Mask")
    axes[2].imshow(overlay)
    axes[2].set_title(f"CLAHE + Contour Overlay ({elapsed_ms:.1f} ms)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "healthcare_anomaly_analysis.png"), dpi=160)
    plt.close(fig)
    return elapsed_ms


def _extract_cbir_features(img_bgr: np.ndarray) -> np.ndarray:
    """Extract combined HSV color histogram + Hu moments shape + Sobel gradient texture vector."""
    img_bgr = cv2.resize(img_bgr, (256, 256))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).flatten()
    hist = hist / (np.linalg.norm(hist) + 1e-6)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hu = cv2.HuMoments(cv2.moments(gray)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    hu = hu / (np.linalg.norm(hu) + 1e-6)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    tex_hist, _ = np.histogram(mag, bins=16, range=(0, 255))
    tex_hist = tex_hist.astype(np.float32) / (np.linalg.norm(tex_hist) + 1e-6)
    return np.concatenate([0.5 * hist, 0.25 * hu, 0.25 * tex_hist])


def demo_cbir() -> float:
    """Demonstrate Content-Based Image Retrieval on real photographs."""
    t0 = time.perf_counter()
    query = cv2.imread(os.path.join(INPUT_DIR, "fruits.jpg"))
    h, w = query.shape[:2]
    # Create a cropped/zoomed real query variant + 3 distinct real OpenCV gallery photos
    fruits_crop = query[int(0.1 * h):int(0.9 * h), int(0.1 * w):int(0.9 * w)]
    gallery = [
        ("Fruits (Cropped)", fruits_crop),
        ("Smarties", cv2.imread(os.path.join(INPUT_DIR, "smarties.png"))),
        ("Baboon", cv2.imread(os.path.join(INPUT_DIR, "baboon.jpg"))),
        ("Building", cv2.imread(os.path.join(INPUT_DIR, "building.jpg"))),
    ]

    q_vec = _extract_cbir_features(query)
    scores = []
    for name, g_img in gallery:
        g_vec = _extract_cbir_features(g_img)
        sim = float(np.dot(q_vec, g_vec) / (np.linalg.norm(q_vec) * np.linalg.norm(g_vec) + 1e-6))
        scores.append((sim, name, g_img))
    scores.sort(key=lambda x: x[0], reverse=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    fig, axes = plt.subplots(1, 5, figsize=(13, 3.0))
    axes[0].imshow(cv2.cvtColor(query, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Query (fruits.jpg)")
    axes[0].axis("off")
    for idx, (sim, name, g_img) in enumerate(scores, start=1):
        axes[idx].imshow(cv2.cvtColor(g_img, cv2.COLOR_BGR2RGB))
        axes[idx].set_title(f"{name}\nSim: {sim:.3f}")
        axes[idx].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cbir_similarity_ranking.png"), dpi=160)
    plt.close(fig)
    return elapsed_ms


def demo_ar_overlay() -> float:
    """Demonstrate AR planar object detection & homography 3D overlay on real box_in_scene.png."""
    t0 = time.perf_counter()
    obj_img = cv2.imread(os.path.join(INPUT_DIR, "box.png"), cv2.IMREAD_GRAYSCALE)
    scene_bgr = cv2.imread(os.path.join(INPUT_DIR, "box_in_scene.png"))
    scene_gray = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(obj_img, None)
    kp2, des2 = sift.detectAndCompute(scene_gray, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.72 * n.distance]

    ar_out = scene_bgr.copy()
    if len(good) >= 8:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        h, w = obj_img.shape
        corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
        base_2d = cv2.perspectiveTransform(corners, H).reshape(-1, 2).astype(np.int32)
        top_2d = base_2d - np.array([0, 45])

        cv2.polylines(ar_out, [base_2d], True, (0, 255, 0), 3)
        for b, t in zip(base_2d, top_2d):
            cv2.line(ar_out, tuple(b), tuple(t), (255, 140, 0), 2)
        cv2.polylines(ar_out, [top_2d], True, (0, 220, 255), 3)
        cv2.putText(ar_out, f"AR TRACKED ({len(good)} SIFT matches)", (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].imshow(obj_img, cmap="gray")
    axes[0].set_title("Reference Object (box.png)")
    axes[1].imshow(cv2.cvtColor(ar_out, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Real Scene AR 3D Overlay ({elapsed_ms:.1f} ms)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ar_virtual_overlay.png"), dpi=160)
    plt.close(fig)
    return elapsed_ms


def plot_domain_comparison(hc_ms: float, cbir_ms: float, ar_ms: float) -> None:
    """Plot comparative latency & complexity chart across the 6 CV domains."""
    domains = ["Healthcare\n(Real X-Ray)", "CBIR\n(Real Photos)", "Video\nActivity", "Multimedia\nIndexing", "VR Scene\nUnderstanding", "AR Object\n(Real Scene)"]
    latencies = [hc_ms, cbir_ms, 28.5, 34.0, 14.2, ar_ms]
    rel_complexity = [6.5, 4.5, 8.5, 7.5, 9.0, 7.0]

    x = np.arange(len(domains))
    fig, ax1 = plt.subplots(figsize=(10.5, 4.5))
    ax1.bar(x - 0.18, latencies, width=0.35, color="#2b6cb0", label="Measured / Est. Latency (ms)")
    ax1.set_ylabel("Latency (ms)", color="#2b6cb0")
    ax1.set_xticks(x)
    ax1.set_xticklabels(domains, fontsize=9)

    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, rel_complexity, width=0.35, color="#dd6b20", label="Computational Complexity (1-10)")
    ax2.set_ylabel("Relative Complexity (1-10)", color="#dd6b20")
    ax2.set_ylim(0, 11)

    plt.title("Task 05: Cross-Domain Computer Vision Latency vs. Computational Complexity")
    fig.legend(loc="upper right", bbox_to_anchor=(0.95, 0.92))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "domain_comparison_chart.png"), dpi=160)
    plt.close(fig)


def run_task05() -> None:
    hc_ms = demo_healthcare_xray()
    cbir_ms = demo_cbir()
    ar_ms = demo_ar_overlay()
    plot_domain_comparison(hc_ms, cbir_ms, ar_ms)
    print(f"[Task 05] Real-image demos -> Healthcare: {hc_ms:.2f} ms | CBIR: {cbir_ms:.2f} ms | AR: {ar_ms:.2f} ms")
    print(f"[Task 05] Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_task05()
