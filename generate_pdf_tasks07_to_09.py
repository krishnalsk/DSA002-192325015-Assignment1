"""
Generates a submission-ready PDF report for DSA02 Assignment 1 (Tasks 07 to 09)
using ReportLab with embedded real-image outputs, tables, and metrics.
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
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "DSA02_Assignment1_Tasks07_to_09_192325015.pdf")

ACCENT_ORANGE = colors.HexColor("#C55A11")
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


def scaled_image(img_path: str, max_w: float = 6.3 * inch, max_h: float = 2.9 * inch) -> Image:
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
        title="DSA02 Assignment 1 - Tasks 07 to 09",
        author="MADDIRALA BALAMURALI KRISHNA",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleMain", parent=styles["Title"], fontSize=18, textColor=DARK_BLUE, spaceAfter=4)
    subtitle_style = ParagraphStyle("SubTitle", parent=styles["Heading2"], fontSize=13, textColor=ACCENT_ORANGE, alignment=1, spaceAfter=14)
    h1_style = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=13.5, textColor=DARK_BLUE, spaceBefore=10, spaceAfter=6)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=11, textColor=ACCENT_ORANGE, spaceBefore=8, spaceAfter=4)
    body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=5)

    story = []

    # --- COVER PAGE ---
    story.append(Paragraph("SAVEETHA INSTITUTE OF MEDICAL AND TECHNICAL SCIENCES", ParagraphStyle("Univ", parent=styles["Heading1"], fontSize=14, alignment=1, textColor=colors.black, spaceAfter=2)))
    story.append(Paragraph("(Deemed to be University under Section 3 of UGC Act 1956)", ParagraphStyle("UnivSub", parent=styles["Normal"], fontSize=9, alignment=1, spaceAfter=14)))
    story.append(Paragraph("DSA02 – COMPUTER VISION WITH OPENCV", title_style))
    story.append(Paragraph("ASSIGNMENT 1 – CO1 (TASKS 07 TO 09)", subtitle_style))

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
        ["Task 07", "Binocular Vision-Based Distance Estimation System", "BL3 – Apply", "10"],
        ["Task 08", "Analysis of Multiple View Geometry for 3D Scene Understanding", "BL4 – Analyze", "8"],
        ["Task 09", "3D Structure Determination Using Multiple Images", "BL3 – Apply", "8"],
    ]
    story.append(styled_table(marks_data, [0.9 * inch, 3.6 * inch, 1.2 * inch, 0.8 * inch], header_bg=DARK_BLUE))
    story.append(PageBreak())

    # --- TASK 07 ---
    story.append(Paragraph("Task 7: Binocular Vision-Based Distance Estimation System (10 Marks | BL3)", h1_style))
    story.append(Paragraph("<b>1. Aim & Stereo Principle:</b> To estimate object depth from a calibrated stereo pair (aloeL.jpg, aloeR.jpg; 1282x1110; baseline B = 0.160 m; focal length f = 1247.0 px) using Semi-Global Block Matching (SGBM) disparity and triangulation: Z = (f * B) / d.", body_style))
    story.append(Paragraph("<b>2. Execution Command:</b> <font face='Courier'>python Task07/task07_stereo_depth.py</font>", body_style))

    story.append(scaled_image(os.path.join(BASE_DIR, "Task07", "outputs", "stereo_correspondences.png"), max_h=2.3 * inch))
    story.append(Spacer(1, 6))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task07", "outputs", "disparity_and_depth_map.png"), max_h=2.5 * inch))
    story.append(Spacer(1, 8))

    t7_rows = [["Region", "Mean Disparity (px)", "Est. Depth (m)", "Ref. Depth (m)", "Abs Error (m)", "Error %"]]
    with open(os.path.join(BASE_DIR, "Task07", "outputs", "depth_estimation_metrics.csv"), "r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            t7_rows.append(row)
    story.append(styled_table(t7_rows, [1.7 * inch, 1.0 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch], header_bg=DARK_BLUE))
    story.append(PageBreak())

    # --- TASK 08 ---
    story.append(Paragraph("Task 8: Analysis of Multiple View Geometry for 3D Scene Understanding (8 Marks | BL4)", h1_style))
    story.append(Paragraph("<b>1. Aim & Methodology:</b> To compare SIFT, ORB, and AKAZE feature matching across wide-baseline real images (graf1.png vs graf3.png), estimate Fundamental Matrix F and Essential Matrix E = K^T F K, and visualize epipolar geometry on calibrated views.", body_style))
    story.append(Paragraph("<b>2. Execution Command:</b> <font face='Courier'>python Task08/task08_multiview_geometry.py</font>", body_style))

    with open(os.path.join(BASE_DIR, "Task08", "outputs", "multiview_geometry_metrics.json"), "r", encoding="utf-8") as f:
        mv = json.load(f)

    t8_rows = [["Detector", "Keypoints (V1, V2)", "Good Matches", "RANSAC Inliers", "Inlier Ratio", "Runtime (ms)"]]
    for d in mv["detector_comparison"]:
        t8_rows.append([d["detector"], f"({d['kp1']}, {d['kp2']})", d["good_matches"], d["ransac_inliers"], f"{d['inlier_ratio_pct']}%", d["time_ms"]])
    story.append(styled_table(t8_rows, [1.0 * inch, 1.3 * inch, 1.05 * inch, 1.1 * inch, 1.0 * inch, 1.05 * inch], header_bg=DARK_BLUE))
    story.append(Spacer(1, 8))

    story.append(scaled_image(os.path.join(BASE_DIR, "Task08", "outputs", "feature_matcher_comparison.png"), max_h=2.2 * inch))
    story.append(Spacer(1, 6))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task08", "outputs", "epipolar_lines_visualization.png"), max_h=2.4 * inch))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>3. BL4 Limitations & Recommendations:</b> SIFT provides the largest inlier count (369) for wide-baseline geometry, while AKAZE offers the fastest runtime (110.74 ms) and highest inlier ratio (74.53%). Repeated textures, occlusions, and textureless surfaces degrade Fundamental Matrix estimation.", body_style))
    story.append(PageBreak())

    # --- TASK 09 ---
    story.append(Paragraph("Task 9: 3D Structure Determination Using Multiple Images (8 Marks | BL3)", h1_style))
    story.append(Paragraph("<b>1. Aim & Methodology:</b> To recover camera pose (R, t) via Essential Matrix decomposition (cv2.recoverPose), triangulate 3D points (cv2.triangulatePoints) from calibrated views, visualize the sparse 3D point cloud, and validate reconstructed structural lengths against known reference dimensions.", body_style))
    story.append(Paragraph("<b>2. Execution Command:</b> <font face='Courier'>python Task09/task09_3d_structure.py</font>", body_style))

    story.append(scaled_image(os.path.join(BASE_DIR, "Task09", "outputs", "matched_features_3d_prep.png"), max_h=2.2 * inch))
    story.append(Spacer(1, 6))
    story.append(scaled_image(os.path.join(BASE_DIR, "Task09", "outputs", "sparse_3d_point_cloud.png"), max_h=2.6 * inch))
    story.append(Spacer(1, 8))

    t9_rows = [["Structural Segment", "Estimated 3D (mm)", "Reference (mm)", "Abs Error (mm)", "Error %"]]
    with open(os.path.join(BASE_DIR, "Task09", "outputs", "structure_3d_measurements.csv"), "r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            t9_rows.append(row)
    story.append(styled_table(t9_rows, [2.1 * inch, 1.15 * inch, 1.15 * inch, 1.1 * inch, 1.0 * inch], header_bg=DARK_BLUE))
    story.append(Spacer(1, 10))

    story.append(Paragraph("References", h2_style))
    story.append(Paragraph("1. Hartley, R., & Zisserman, A. (2004). Multiple View Geometry in Computer Vision (2nd ed.). Cambridge University Press.<br/>2. OpenCV 4.13.0 Documentation: StereoSGBM, Feature2D, and 3D Reconstruction (calib3d).", body_style))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"[PDF] Successfully generated: {PDF_PATH}")


if __name__ == "__main__":
    build_pdf()
