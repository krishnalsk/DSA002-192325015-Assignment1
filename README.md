# DSA02 – Computer Vision with OpenCV (Assignment 1 – CO1)

- **Student Name:** MADDIRALA BALAMURALI KRISHNA
- **Register Number:** 192325015
- **Programme:** B.E. / B.Tech
- **Course Code / Name:** DSA02 – Computer Vision with OpenCV
- **Course Outcome:** CO1 – Implement fundamental image processing techniques required for computer vision and understand the image formation process.
- **GitHub Repository:** https://github.com/krishnalsk/DSA002-192325015-Assignment1

---

## Environment & Dependencies

- **Python Version:** 3.11.9
- **Libraries Used:**
  - `opencv-python` (4.13.0)
  - `numpy` (2.2.4)
  - `matplotlib` (3.10.3)

### Installation
```powershell
pip install opencv-python numpy matplotlib
```

---

## Repository Structure & Execution Commands

### Task 04 – Intelligent Vehicle Recognition and Real-Time Tracking System (10 Marks, BL3)
- **Script:** `Task04/task04_vehicle_tracking.py`
- **Run:**
  ```powershell
  python Task04/task04_vehicle_tracking.py
  ```
- **Brief Result:** Generates a multi-lane traffic junction video (`traffic_junction.mp4`), applies Gaussian + CLAHE preprocessing, detects and classifies Cars, Buses, and Motorcycles using MOG2 background subtraction, assigns persistent tracking IDs across occlusions, estimates direction and calibrated speed (km/h), and outputs `tracked_traffic.mp4`, `tracking_metrics.csv`, and diagnostic figures.

### Task 05 – Application-Oriented Analysis of CV in Healthcare, Multimedia & Immersive Tech (8 Marks, BL4)
- **Script:** `Task05/task05_domain_analysis.py`
- **Run:**
  ```powershell
  python Task05/task05_domain_analysis.py
  ```
- **Brief Result:** Executes reproducible prototypes for medical anomaly segmentation (X-ray/MRI), Content-Based Image Retrieval (HSV + Hu Moments + gradient texture), video event detection, and AR homography 3D overlay, producing comparative latency/complexity benchmarks and visualizations.

### Task 06 – Camera Modeling and Calibration for Smart Traffic Monitoring (10 Marks, BL3)
- **Script:** `Task06/task06_camera_calibration.py`
- **Run:**
  ```powershell
  python Task06/task06_camera_calibration.py
  ```
- **Brief Result:** Generates 10 multi-pose 9×6 chessboard images with lens distortion, estimates intrinsic matrix $K$, distortion coefficients, and extrinsic $(R, t)$ parameters via `cv2.calibrateCamera`, undistorts frames, verifies world-to-image projection, and reports per-view RMS reprojection error.
