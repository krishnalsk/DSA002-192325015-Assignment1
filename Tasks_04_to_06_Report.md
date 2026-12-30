# DSA02 – Computer Vision with OpenCV
## Assignment 1 – CO1: Integrated Report (Tasks 04 to 06)

- **Programme:** B.E. / B.Tech
- **Course Code / Name:** DSA02 – Computer Vision with OpenCV
- **Course Outcome:** CO1 – Implement fundamental image processing techniques required for computer vision and understand the image formation process.
- **Student Name:** MADDIRALA BALAMURALI KRISHNA
- **Register Number:** 192325015
- **GitHub Repository:** https://github.com/krishnalsk/DSA002-192325015-Assignment1

---

## Task 4: Development of an Intelligent Vehicle Recognition and Real-Time Tracking System (10 Marks | BL3 – Apply)

### 1. Aim & Problem Understanding
To design and implement a real-time traffic surveillance prototype that extracts frames from a multi-lane road junction video, enhances visual quality under varying illumination, detects and classifies multiple vehicle categories (Car, Bus/Truck, Motorcycle), assigns persistent tracking IDs across occlusions, plots motion trajectories, and estimates movement direction and calibrated speed.

### 2. Proposed Methodology & Algorithm
1. **Frame Extraction & Preprocessing:** Read 180 frames ($800 \times 450$, 30 FPS) from `Task04/inputs/traffic_junction.mp4`. Apply $5 \times 5$ Gaussian smoothing followed by CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) on the LAB L-channel to normalize shadowed road regions.
2. **Vehicle Detection & Classification:** Apply `cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32)` with morphological opening ($3 \times 3$) and closing ($11 \times 7$) to extract clean foreground blobs. Filter contours to the road ROI ($95 \le y \le 365$, area $\ge 420\text{ px}^2$) and classify by bounding-box geometry:
   - **Motorcycle:** $\text{area} < 950\text{ px}^2$ or $w < 48\text{ px}$
   - **Bus/Truck:** $\text{area} > 4200\text{ px}^2$ or $w > 95\text{ px}$
   - **Car:** Intermediate dimensions
3. **Multi-Object Tracking:** Associate detections across frames using a nearest-centroid Euclidean matcher (`max_distance = 65.0 px`) with occlusion tolerance (`max_disappeared = 18 frames`).
4. **Direction & Speed Estimation:** Using road-plane calibration ($s = 0.08\text{ m/px}$):
   $$v_{\text{km/h}} = \frac{\sqrt{\Delta x^2 + \Delta y^2} \cdot s}{\Delta t} \times 3.6$$
   where $\Delta t = \Delta f / 30.0\text{ s}$. Direction is determined from the sign of $\Delta x$ (`Eastbound ->` vs. `<- Westbound`).

### 3. Execution Command
```powershell
python Task04/task04_vehicle_tracking.py
```

### 4. Verified Output & Performance Analysis
- **Console Output:**
  `[Task 04] Processed 180 frames. Unique tracks recorded: 10`
- **Generated Artifacts:**
  - Annotated video: `Task04/outputs/tracked_traffic.mp4`
  - Preprocessing comparison: `Task04/outputs/frame_01_preprocessed.png`
  - Tracking & trajectory overlay: `Task04/outputs/frame_02_tracking_trajectories.png`
  - Quantitative metrics: `Task04/outputs/tracking_metrics.csv`

| Track ID | Vehicle Class | Frames Tracked | Direction | Avg Speed (km/h) |
| :---: | :--- | :---: | :--- | :---: |
| 1 | Car | 151 | Westbound | 15.81 |
| 2 | Motorcycle | 68 | Westbound | 30.82 |
| 3 | Car | 168 | Eastbound | 39.63 |
| 4 | Bus/Truck | 83 | Eastbound | 24.14 |
| 5 | Motorcycle | 115 | Eastbound | 42.15 |
| 6 | Motorcycle | 84 | Westbound | 25.40 |
| 7 | Car | 104 | Westbound | 35.40 |
| 8 | Motorcycle | 35 | Westbound | 46.75 |
| 10 | Car | 23 | Westbound | 20.03 |

- **Occlusion & Illumination Observations:**
  - *Varying Illumination:* The shadow band ($x \in [220, 340]$) initially reduces foreground contrast; CLAHE on the L-channel stabilizes foreground segmentation without triggering false shadow detections.
  - *Occlusion (Overhead Gantry, $x \in [500, 545]$):* Setting `max_disappeared=18` preserves vehicle IDs during brief gantry occlusion; however, fast motorcycles or vehicles emerging simultaneously can occasionally spawn a new ID (e.g., ID 8/10) when centroid displacement exceeds `max_distance`.

---

## Task 5: Application-Oriented Analysis of Computer Vision in Healthcare, Multimedia & Immersive Technologies (8 Marks | BL4 – Analyze)

### 1. Aim & Problem Understanding
To evaluate and compare computer vision techniques across six intelligent application domains—Healthcare Imaging, Content-Based Image Retrieval (CBIR), Video Activity Recognition, Multimedia Processing, Virtual Reality (VR), and Augmented Reality (AR)—supported by working OpenCV prototypes and quantitative benchmarks.

### 2. Prototype Execution & Verified Results
```powershell
python Task05/task05_domain_analysis.py
```
- **Measured Prototype Latencies:**
  - Healthcare Anomaly Segmentation (`healthcare_anomaly_analysis.png`): **42.79 ms**
  - CBIR Multi-Feature Retrieval (`cbir_similarity_ranking.png`): **22.55 ms**
  - AR Homography 3D Overlay (`ar_virtual_overlay.png`): **5.87 ms**
  - Cross-Domain Comparison Chart: `Task05/outputs/domain_comparison_chart.png`

### 3. Comparative Application Analysis (BL4)

| Domain | Core CV Algorithms | Input Requirements | Processing Complexity | Expected Output | Key Limitations | Recommended Approach |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **Healthcare (X-ray / MRI / CT)** | CLAHE, Morphological ops, U-Net / Watershed segmentation | High-bit-depth grayscale DICOM/PNG scans | Medium–High ($O(N \log N)$ to deep CNN) | Localized lesion/anomaly masks & diagnostic overlays | Noise, low soft-tissue contrast, class imbalance | **CLAHE + U-Net / Attention-UNet** with radiologist-in-the-loop |
| **CBIR** | HSV Color Histograms, Hu Moments, Sobel/LBP texture, Cosine similarity | Query image + indexed feature database | Low–Medium ($O(N)$ feature extraction) | Ranked top-$K$ visually similar images | Semantic gap between low-level features & user intent | **Hybrid Deep Embeddings (CLIP/ResNet) + FAISS** indexing |
| **Video Activity & Event Detection** | Optical Flow, MOG2, 3D-CNN / SlowFast / Pose estimation | Continuous RGB video streams (24–60 FPS) | High ($O(T \cdot H \cdot W)$ temporal) | Action labels, timestamps, anomaly alerts | Viewpoint variance, motion blur, occlusion | **Lightweight Pose + Temporal Transformer / SlowFast** |
| **Multimedia Processing** | Multimodal fusion (OCR + ASR + keyframe tagging) | Heterogeneous video, image, audio & metadata | Medium–High | Searchable keyframes, auto-tags, summaries | Cross-modal synchronization & storage overhead | **Keyframe deduplication + Multimodal Transformers** |
| **Virtual Reality (VR)** | SLAM, Stereo/Depth estimation, 6-DoF tracking | High-FPS stereo/IMU camera feeds | Very High (strict $<15\text{ ms}$ budget) | Dense 3D mesh, 6-DoF pose, occlusion-aware scene | Motion-to-photon latency causes cybersickness | **Visual-Inertial SLAM (ORB-SLAM3 / VIO)** on dedicated GPU |
| **Augmented Reality (AR)** | ORB/FAST keypoints, RANSAC Homography, PnP | Live monocular camera feed + planar/3D anchors | Medium ($<10\text{ ms}$ per frame) | Pose-aligned 3D virtual overlays on real objects | Tracking drift under low texture or fast motion | **Planar Homography + VIO anchor refinement** |

---

## Task 6: Design and Implementation of Camera Modeling and Calibration for Smart Traffic Monitoring (10 Marks | BL3 – Apply)

### 1. Aim & Mathematical Formulation
To model a pinhole camera with radial and tangential lens distortion, estimate intrinsic and extrinsic parameters from 10 multi-pose chessboard images using OpenCV, undistort frames, and verify geometric accuracy via reprojection error.

**Pinhole Camera Model:**
$$s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \begin{bmatrix} R & \mathbf{t} \end{bmatrix} \begin{bmatrix} X_w \\ Y_w \\ Z_w \\ 1 \end{bmatrix}, \quad K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

**Radial & Tangential Distortion Model:**
$$x_{\text{dist}} = x(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2 p_1 xy + p_2(r^2 + 2x^2)$$
$$y_{\text{dist}} = y(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2y^2) + 2 p_2 xy$$

### 2. Execution Command
```powershell
python Task06/task06_camera_calibration.py
```

### 3. Verified Calibration Results
- **Valid Views Calibrated:** `10 / 10` ($9 \times 6$ inner corners, $25.0\text{ mm}$ square size)
- **Mean RMS Reprojection Error:** **`0.1102 px`** (well below the $0.5\text{ px}$ precision benchmark)
- **Estimated Intrinsic Matrix $K$:**
  $$K = \begin{bmatrix} 558.7035 & 0.0 & 319.1073 \\ 0.0 & 559.0966 & 240.3119 \\ 0.0 & 0.0 & 1.0 \end{bmatrix}$$
- **Estimated Distortion Coefficients $[k_1, k_2, p_1, p_2, k_3]$:**
  `[-0.285741, 0.604244, -0.000157, -0.000137, -1.472041]`
- **Sample Extrinsic Parameters (View 1):**
  - Rotation Vector (`rvec`): `[0.149891, -0.197391, 0.049995]` rad
  - Translation Vector (`tvec`): `[-109.4273, -85.2013, 358.5914]` mm
- **Generated Artifacts:**
  - Sub-pixel corner detection grid: `Task06/outputs/detected_corners_grid.png`
  - Distorted vs. undistorted comparison: `Task06/outputs/undistorted_comparison.png`
  - Per-view reprojection error plot: `Task06/outputs/reprojection_error_plot.png`
  - Full JSON parameters: `Task06/outputs/calibration_parameters.json`

---

## References
1. OpenCV 4.13.0 Documentation — *Background Subtraction, Feature2D, and Camera Calibration (`cv2.calibrateCamera`, `cv2.undistort`)*.
2. Zhang, Z. (2000). *A flexible new technique for camera calibration*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI).
3. Szeliski, R. (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer.
