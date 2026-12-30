"""
Generates a submission-ready PDF report for DSA02 Assignment 1 (Tasks 04 to 06)
using ReportLab with embedded experimental outputs, tables, and source code.
"""

import csv
import json
import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "DSA02_Assignment1_Tasks04_to_06_192325015.pdf")

ACCENT_ORANGE = colors.HexColor("#C55A11")
LIGHT_ORANGE = colors.HexColor("#FCE4D6")
DARK_BLUE = colors.HexColor("#1F4E79")
LIGHT_GRAY = colors.HexColor("#F5F6F8")
BORDER_GRAY = colors.HexColor("#D0D7DE")


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(0.75 * inch, 0.45 * inch, "DSA02 - Computer Vision with OpenCV | 192325015")
    canvas.drawRightString(A4[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def scaled_image(img_path: str, max_w: float = 6.3 * inch, max_h: float = 3.2 * inch) -> Image:
    img = Image(img_path)
    iw, ih = img.imageWidth, img.imageHeight
    scale = min(max_w / iw, max_h / ih)
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    img.hAlign = "CENTER"
    return img


def styled_table(data, col_widths, header_bg=ACCENT_ORANGE):
    hdr_style = ParagraphStyle("TblHdr", fontName="Helvetica-Bold", fontSize=8.5, leading=10.5, textColor=colors.white)
    cell_style = ParagraphStyle("TblCell", fontName="Helvetica", fontSize=8.2, leading=10.5, textColor=colors.black)
    wrapped = []
    for r_idx, row in enumerate(data):
        st = hdr_style if r_idx == 0 else cell_style
        wrapped.append([Paragraph(str(c), st) for c in row])

    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GRAY]),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return tbl


def build_pdf():
    doc = SimpleDocTemplate(
        PDF_PATH,
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="DSA02 Assignment 1 - Tasks 04 to 06",
        author="MADDIRALA BALAMURALI KRISHNA",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleMain", parent=styles["Title"], fontSize=18, textColor=DARK_BLUE, spaceAfter=4)
    subtitle_style = ParagraphStyle("SubTitle", parent=styles["Heading2"], fontSize=13, textColor=ACCENT_ORANGE, alignment=1, spaceAfter=14)
    h1_style = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=13.5, textColor=DARK_BLUE, spaceBefore=10, spaceAfter=6)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=11, textColor=ACCENT_ORANGE, spaceBefore=8, spaceAfter=4)
    body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=5)
    code_style = ParagraphStyle("CodeCustom", parent=styles["Code"], fontName="Courier", fontSize=7.5, leading=9.5, backColor=LIGHT_GRAY, borderPadding=5)

    story = []

    # --- COVER PAGE ---
    story.append(Paragraph("SAVEETHA INSTITUTE OF MEDICAL AND TECHNICAL SCIENCES", ParagraphStyle("Univ", parent=styles["Heading1"], fontSize=14, alignment=1, textColor=colors.black, spaceAfter=2)))
    story.append(Paragraph("(Deemed to be University under Section 3 of UGC Act 1956)", ParagraphStyle("UnivSub", parent=styles["Normal"], fontSize=9, alignment=1, spaceAfter=14)))
    story.append(Paragraph("DSA02 – COMPUTER VISION WITH OPENCV", title_style))
    story.append(Paragraph("ASSIGNMENT 1 – CO1 (TASKS 04 TO 06)", subtitle_style))

    meta_data = [
        ["Field", "Details"],
        ["Programme", "B.E. / B.Tech"],
        ["Course Code / Name", "DSA02 – Computer Vision with OpenCV"],
        ["Course Outcome", "CO1 – Fundamental Image Processing & Image Formation"],
        ["Bloom's Levels Assessed", "K3 – Apply and K4 – Analyse"],
        ["Student Name", "MADDIRALA BALAMURALI KRISHNA"],
        ["Register Number", "192325015"],
        ["Submission Date", "30-12-2026"],
        ["GitHub Repository", "https://github.com/krishnalsk/DSA002-192325015-Assignment1"],
    ]
    story.append(styled_table(meta_data, [2.2 * inch, 4.3 * inch]))
    story.append(Spacer(1, 14))

    story.append(Paragraph("Included Tasks & Marks Summary", h2_style))
    marks_data = [
        ["Task", "Assignment Component", "Bloom's Level", "Marks"],
        ["Task 04", "Intelligent Vehicle Recognition and Real-Time Tracking System", "BL3 – Apply", "10"],
        ["Task 05", "CV Analysis in Healthcare, Multimedia & Immersive Technologies", "BL4 – Analyze", "8"],
        ["Task 06", "Camera Modeling and Calibration for Smart Traffic Monitoring", "BL3 – Apply", "10"],
    ]
    story.append(styled_table(marks_data, [0.9 * inch, 3.6 * inch, 1.2 * inch, 0.8 * inch], header_bg=DARK_BLUE))
    story.append(PageBreak())

    # --- TASK 04 ---
    story.append(Paragraph("Task 4: Intelligent Vehicle Recognition and Real-Time Tracking System (10 Marks | BL3)", h1_style))
    story.append(Paragraph("<b>1. Aim:</b> To develop a computer vision application that preprocesses traffic surveillance video, detects and classifies multiple vehicles (Car, Bus/Truck, Motorcycle), assigns persistent tracking IDs across occlusions, plots motion trajectories, and estimates calibrated speed and direction.", body_style))
    story.append(Paragraph("<b>2. Methodology & Algorithm:</b> Frames (768x432, 12.5 FPS, 377 frames from real_traffic.mp4) are denoised via 5x5 Gaussian blur and contrast-normalized using LAB-space CLAHE. Moving vehicles are segmented with MOG2 background subtraction (shadow removal threshold > 200) + morphological opening/closing, classified by bounding-box area and width, and tracked via nearest-centroid association (max_distance=75 px, max_disappeared=12 frames). Speed is computed using calibrated scale 0.08 m/px: v = (dist_px * 0.08 / dt) * 3.6 km/h.", body_style))
    story.append(Paragraph("<b>3. Execution Command:</b> <font face='Courier'>python Task04/task04_vehicle_tracking.py</font>", body_style))

    story.append(Paragraph("<b>4. Preprocessing & Tracking Outputs:</b>", h2_style))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task04", "outputs", "frame_01_preprocessed.png"), max_h=2.3 * inch))
    story.append(Spacer(1, 6))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task04", "outputs", "frame_02_tracking_trajectories.png"), max_h=2.8 * inch))
    story.append(Spacer(1, 8))

    # Load Task 04 CSV metrics
    csv_rows = [["Track ID", "Vehicle Class", "Frames Tracked", "Direction", "Avg Speed (km/h)"]]
    with open(os.path.join(BASE_DIR, "Task04", "outputs", "tracking_metrics.csv"), "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            csv_rows.append(row)
    story.append(styled_table(csv_rows, [0.9 * inch, 1.5 * inch, 1.3 * inch, 1.4 * inch, 1.4 * inch], header_bg=DARK_BLUE))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>5. Occlusion & Illumination Analysis:</b> CLAHE stabilizes foreground detection under varying asphalt illumination and cast shadows, while MOG2 shadow thresholding (pixel value > 200) prevents cast shadows from merging adjacent vehicles. Setting max_disappeared=12 maintains persistent tracking IDs across brief partial occlusions and frame drops.", body_style))
    story.append(PageBreak())

    # --- TASK 05 ---
    story.append(Paragraph("Task 5: Application-Oriented Analysis of CV in Healthcare, Multimedia & Immersive Tech (8 Marks | BL4)", h1_style))
    story.append(Paragraph("<b>1. Aim:</b> To analyze and benchmark computer vision techniques across Healthcare Imaging, Content-Based Image Retrieval (CBIR), Video Activity Recognition, Multimedia Processing, Virtual Reality (VR), and Augmented Reality (AR).", body_style))
    story.append(Paragraph("<b>2. Execution Command:</b> <font face='Courier'>python Task05/task05_domain_analysis.py</font>", body_style))

    story.append(scaled_image(os.path.join(BASE_DIR, "Task05", "outputs", "healthcare_anomaly_analysis.png"), max_h=2.0 * inch))
    story.append(Spacer(1, 4))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task05", "outputs", "cbir_similarity_ranking.png"), max_h=1.8 * inch))
    story.append(Spacer(1, 4))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task05", "outputs", "ar_virtual_overlay.png"), max_h=2.1 * inch))
    story.append(Spacer(1, 6))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task05", "outputs", "domain_comparison_chart.png"), max_h=2.3 * inch))
    story.append(Spacer(1, 8))

    comp_data = [
        ["Domain", "Core Algorithms", "Complexity", "Key Limitations", "Recommended Approach"],
        ["Healthcare (X-ray/MRI)", "CLAHE, Morphology, U-Net", "Med-High", "Low contrast, noise, class imbalance", "CLAHE + Attention U-Net"],
        ["CBIR", "HSV Hist, Hu Moments, Sobel", "Low-Med", "Semantic gap in low-level features", "Deep Embeddings + FAISS"],
        ["Video Activity", "Optical Flow, MOG2, 3D-CNN", "High", "Motion blur, occlusion, viewpoint", "Pose + Temporal Transformer"],
        ["Multimedia", "OCR + Keyframe + Multimodal", "Med-High", "Cross-modal sync overhead", "Keyframe Dedup + Transformers"],
        ["Virtual Reality (VR)", "Visual-Inertial SLAM, Stereo", "Very High", "Latency >15 ms causes cybersickness", "ORB-SLAM3 / GPU VIO"],
        ["Augmented Reality (AR)", "ORB/FAST, Homography, PnP", "Medium", "Drift in low-texture scenes", "Planar Homography + VIO"],
    ]
    story.append(styled_table(comp_data, [1.2 * inch, 1.45 * inch, 0.75 * inch, 1.55 * inch, 1.55 * inch], header_bg=DARK_BLUE))
    story.append(PageBreak())

    # --- TASK 06 ---
    story.append(Paragraph("Task 6: Camera Modeling and Calibration for Smart Traffic Monitoring (10 Marks | BL3)", h1_style))
    story.append(Paragraph("<b>1. Aim & Pinhole Model:</b> To estimate intrinsic matrix K, radial/tangential distortion coefficients, and extrinsic parameters (R, t) from 10 multi-pose 9x6 chessboard images (25 mm squares), undistort images, and evaluate geometric accuracy via RMS reprojection error.", body_style))
    story.append(Paragraph("<b>Pinhole Projection Equation:</b> s * [u, v, 1]^T = K * [R | t] * [X_w, Y_w, Z_w, 1]^T", body_style))
    story.append(Paragraph("<b>2. Execution Command:</b> <font face='Courier'>python Task06/task06_camera_calibration.py</font>", body_style))

    with open(os.path.join(BASE_DIR, "Task06", "outputs", "calibration_parameters.json"), "r", encoding="utf-8") as f:
        cal = json.load(f)

    K = cal["intrinsic_matrix_K"]
    d = cal["distortion_coefficients"]
    cal_table = [
        ["Calibration Metric", "Estimated Value"],
        ["Valid Views Calibrated", f"{cal['valid_views']} / 10 (9x6 inner corners)"],
        ["Mean RMS Reprojection Error", f"{cal['rms_reprojection_error_px']:.4f} px (< 0.5 px target)"],
        ["Focal Lengths (fx, fy)", f"fx = {K[0][0]:.2f} px, fy = {K[1][1]:.2f} px"],
        ["Principal Point (cx, cy)", f"cx = {K[0][2]:.2f} px, cy = {K[1][2]:.2f} px"],
        ["Distortion [k1, k2, p1, p2, k3]", f"[{d[0]:.4f}, {d[1]:.4f}, {d[2]:.6f}, {d[3]:.6f}, {d[4]:.4f}]"],
        ["View 1 Extrinsics (rvec, tvec)", f"rvec={cal['sample_extrinsics_view1']['rvec']}, tvec_mm={cal['sample_extrinsics_view1']['tvec_mm']}"],
    ]
    story.append(styled_table(cal_table, [2.2 * inch, 4.3 * inch], header_bg=DARK_BLUE))
    story.append(Spacer(1, 8))

    story.append(scaled_image(os.path.join(BASE_DIR, "Task06", "outputs", "detected_corners_grid.png"), max_h=2.7 * inch))
    story.append(Spacer(1, 6))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task06", "outputs", "undistorted_comparison.png"), max_h=2.2 * inch))
    story.append(Spacer(1, 6))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task06", "outputs", "reprojection_error_plot.png"), max_h=2.2 * inch))
    story.append(Spacer(1, 10))

    # --- REFERENCES ---
    story.append(Paragraph("References", h2_style))
    story.append(Paragraph("1. OpenCV 4.13.0 Documentation: Background Subtraction, Feature2D, and Camera Calibration.<br/>2. Zhang, Z. (2000). A flexible new technique for camera calibration. IEEE TPAMI.<br/>3. Szeliski, R. (2022). Computer Vision: Algorithms and Applications (2nd ed.). Springer.", body_style))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"[PDF] Successfully generated: {PDF_PATH}")


if __name__ == "__main__":
    build_pdf()
