# DSA02 – Computer Vision with OpenCV
## Assignment 1 – CO1: Integrated Report (Tasks 07 to 09)

- **Programme:** B.E. / B.Tech
- **Course Code / Name:** DSA02 – Computer Vision with OpenCV
- **Course Outcome:** CO1 – Implement fundamental image processing techniques required for computer vision and understand the image formation process.
- **Student Name:** MADDIRALA BALAMURALI KRISHNA
- **Register Number:** 192325015
- **GitHub Repository:** https://github.com/krishnalsk/DSA002-192325015-Assignment1

---

## Task 7: Development of a Binocular Vision-Based Distance Estimation System (10 Marks | BL3 – Apply)

### 1. Aim & Principle of Binocular Stereo Vision
To estimate scene depth and object distances from a calibrated stereo image pair (`aloeL.jpg`, `aloeR.jpg`, $1282 \times 1110$, baseline $B = 0.160\text{ m}$, focal length $f = 1247.0\text{ px}$) using epipolar-aligned feature matching, Semi-Global Block Matching (SGBM) disparity estimation, and triangulation:
$$Z = \frac{f \cdot B}{d}$$
where $d = x_L - x_R$ is the horizontal disparity in pixels.

### 2. Execution & Verified Output
```powershell
python Task07/task07_stereo_depth.py
```
- **Epipolar Alignment Check:** Mean vertical offset across ORB correspondences = **`0.00 px`**.
- **Generated Artifacts:** `Task07/outputs/stereo_correspondences.png`, `Task07/outputs/disparity_and_depth_map.png`, `Task07/outputs/depth_estimation_metrics.csv`.

| Region | Mean Disparity (px) | Estimated Depth (m) | Reference Depth (m) | Abs Error (m) | Error % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Foreground Aloe Leaves | 65.31 | 3.055 | 2.15 | 0.905 | 42.09% |
| Left Pot Region | 65.25 | 3.058 | 2.45 | 0.608 | 24.81% |
| Right Foliage | 109.06 | 1.829 | 2.95 | 1.121 | 37.99% |
| Background Wall | 52.12 | 3.828 | 4.20 | 0.372 | 8.86% |

---

## Task 8: Analysis of Multiple View Geometry for 3D Scene Understanding (8 Marks | BL4 – Analyze)

### 1. Aim & Problem Understanding
To analyze spatial relationships across multiple camera viewpoints using feature matching (**SIFT**, **ORB**, **AKAZE**), Fundamental Matrix ($F$) and Essential Matrix ($E = K^T F K$) estimation, and epipolar line geometry.

### 2. Execution & Detector Comparison (`graf1.png` vs `graf3.png`)
```powershell
python Task08/task08_multiview_geometry.py
```

| Detector | Keypoints (View 1, View 2) | Good Matches | RANSAC Inliers | Inlier Ratio | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SIFT** | (2674, 3506) | 520 | 369 | 70.96% | 181.82 |
| **ORB** | (1500, 1500) | 156 | 116 | 74.36% | 115.57 |
| **AKAZE** | (2420, 2882) | 267 | 199 | 74.53% | 110.74 |

### 3. BL4 Comparative & Limitation Analysis
- **SIFT** yields the highest total inliers (`369`), making it optimal for wide-baseline architectural reconstruction despite higher latency (`181.82 ms`).
- **AKAZE** achieves the highest inlier ratio (`74.53%`) at the lowest runtime (`110.74 ms`), offering the best speed-accuracy trade-off.
- **Limitations:** Repeated patterns (e.g., identical windows/bricks/chessboard grids) cause false nearest-neighbor matches; occlusion removes co-visible points; and textureless surfaces produce sparse or degenerate $F$ matrices.

---

## Task 9: Development of a 3D Structure Determination Application Using Multiple Images (8 Marks | BL3 – Apply)

### 1. Aim & Methodology
To recover 3D coordinates $(X, Y, Z)$ from calibrated multi-view images (`view_01.jpg`, `view_02.jpg`) using Essential Matrix pose recovery (`cv2.recoverPose`) and linear triangulation (`cv2.triangulatePoints`), and to validate reconstructed structural dimensions against known reference measurements.

### 2. Execution & Verified 3D Accuracy
```powershell
python Task09/task09_3d_structure.py
```
- **Reconstructed Cloud:** `212` sparse SIFT 3D points + `54` structural chessboard corners.

| Structural Segment | Estimated 3D (mm) | Reference (mm) | Abs Error (mm) | Error % |
| :--- | :---: | :---: | :---: | :---: |
| Adjacent Horizontal Span (1 sq) | 24.89 | 25.00 | 0.11 | 0.42% |
| Horizontal 4-Square Span | 99.77 | 100.00 | 0.23 | 0.23% |
| Full Row Width (8 sq) | 199.98 | 200.00 | 0.02 | 0.01% |
| Full Column Height (5 sq) | 124.73 | 125.00 | 0.27 | 0.22% |
| Diagonal Structural Span | 235.76 | 235.85 | 0.09 | 0.04% |

---

## References
1. Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press.
2. OpenCV 4.13.0 Documentation — *StereoSGBM, Feature2D, and Camera Calibration / 3D Reconstruction (`calib3d`)*.
