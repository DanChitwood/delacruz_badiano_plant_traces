#!/usr/bin/env python3
"""
Register and combine hand-annotated scans using ArUco markers.

Run from the project scripts directory:

    python 2_register_combine_plant_traces.py

Inputs:
    ../data/corrected_plant_traces/       corrected/rescanned scans (priority)
    ../data/plant_traces/                 scanned TIFF/JPG/PNG/etc.
    ../outputs/color_pages/               original color pages (p001.png...)
    ../outputs/watermarked_pages/         generated print pages and JSON metadata

Outputs:
    ../outputs/plant_traces/
        registered_scans/<page>/          each scan registered to its print page
        individual_masks/<page>/          color-annotation mask for each scan
        combined_masks/                   union of annotations from all scans
        combined_overlays/                combined annotations over original page
        bbox_previews/                    bounding-box preview images (unmerged)
        crops/<page>/                     individual plant crops from original color page
        metadata/                         per-page processing records
        diagnostics/                      marker detection and scan diagnostics
"""

from pathlib import Path
from collections import defaultdict
import json
import traceback

import cv2
import numpy as np
from PIL import Image


# ============================================================================
# CONFIGURATION
# ============================================================================

CORRECTED_SCAN_DIR = Path("../data/corrected_plant_traces")
SCAN_DIR = Path("../data/plant_traces")
COLOR_PAGE_DIR = Path("../outputs/color_pages")
WATERMARK_DIR = Path("../outputs/watermarked_pages")
OUTPUT_ROOT = Path("../outputs/plant_traces")

# ArUco dictionary must match the print-page generator.
ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_1000

# Known false-positive ArUco IDs to ignore during detection.
IGNORED_MARKER_IDS = {190}

# Marker detection / registration.
MINIMUM_MARKERS_PER_SCAN = 1
RANSAC_REPROJECTION_THRESHOLD = 5.0

# Color extraction.
MINIMUM_SATURATION = 70
MINIMUM_CHROMA = 60
MINIMUM_BRIGHTNESS = 45

# Morphological closing reconnects small gaps in pen strokes.
CLOSING_KERNEL_SIZE = 7

# Component filters for coarse plant circles.
MINIMUM_COMPONENT_PIXELS = 100
MINIMUM_BBOX_WIDTH = 100
MINIMUM_BBOX_HEIGHT = 100

# Reading-order vertical band tolerance (in pixels). Components whose vertical
# centers fall within this tolerance are grouped into the same row band and
# sorted left-to-right; bands themselves are ordered top-to-bottom.
READING_ORDER_ROW_TOLERANCE_PX = 250

# Optional padding around each crop, in ORIGINAL color-page pixels.
CROP_PADDING = 35

# If True, save each scan's registered color image at full watermarked-page
# dimensions.
SAVE_REGISTERED_SCANS = True

# If True, save each scan's individual color mask.
SAVE_INDIVIDUAL_MASKS = True

SUPPORTED_EXTENSIONS = {
    ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp"
}


# ============================================================================
# OUTPUT DIRECTORIES
# ============================================================================

DIR_REGISTERED = OUTPUT_ROOT / "registered_scans"
DIR_INDIVIDUAL_MASKS = OUTPUT_ROOT / "individual_masks"
DIR_COMBINED_MASKS = OUTPUT_ROOT / "combined_masks"
DIR_OVERLAYS = OUTPUT_ROOT / "combined_overlays"
DIR_PREVIEWS = OUTPUT_ROOT / "bbox_previews"
DIR_CROPS = OUTPUT_ROOT / "crops"
DIR_METADATA = OUTPUT_ROOT / "metadata"
DIR_DIAGNOSTICS = OUTPUT_ROOT / "diagnostics"


def make_output_directories():
    for directory in [
        DIR_REGISTERED,
        DIR_INDIVIDUAL_MASKS,
        DIR_COMBINED_MASKS,
        DIR_OVERLAYS,
        DIR_PREVIEWS,
        DIR_CROPS,
        DIR_METADATA,
        DIR_DIAGNOSTICS,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


# ============================================================================
# IMAGE I/O
# ============================================================================

def load_color_image(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def save_rgb(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def save_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(path)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# ARUCO DETECTION
# ============================================================================

def get_aruco_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY)
    parameters = cv2.aruco.DetectorParameters()

    if hasattr(parameters, "cornerRefinementMethod"):
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        return detector, dictionary, parameters

    return None, dictionary, parameters


def detect_markers(rgb, detector, dictionary, parameters):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if detector is not None:
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray,
            dictionary,
            parameters=parameters
        )

    if ids is None or len(ids) == 0:
        return {}, []

    detected = {}
    ignored = []

    for marker_corners, marker_id in zip(corners, ids.flatten()):
        marker_id = int(marker_id)
        if marker_id in IGNORED_MARKER_IDS:
            ignored.append(marker_id)
            continue
        detected[marker_id] = np.asarray(
            marker_corners,
            dtype=np.float32
        ).reshape(4, 2)

    return detected, sorted(set(ignored))


# ============================================================================
# PAGE IDENTITY AND METADATA
# ============================================================================

def decode_page_and_corner(marker_id):
    page_number = int(marker_id) // 4
    corner_index = int(marker_id) % 4
    return page_number, corner_index


def expected_marker_records(metadata):
    return {int(record["marker_id"]): record for record in metadata["markers"]}


def find_page_files(page_number):
    page_stem = f"p{page_number:03d}"

    candidates = [
        COLOR_PAGE_DIR / f"{page_stem}.png",
        COLOR_PAGE_DIR / f"{page_stem}.tif",
        COLOR_PAGE_DIR / f"{page_stem}.tiff",
        COLOR_PAGE_DIR / f"{page_stem}.jpg",
        COLOR_PAGE_DIR / f"{page_stem}.jpeg",
    ]

    color_path = next((p for p in candidates if p.exists()), None)
    if color_path is None:
        for p in COLOR_PAGE_DIR.iterdir():
            if p.is_file() and p.stem.lower() == page_stem.lower():
                color_path = p
                break

    json_path = WATERMARK_DIR / f"{page_stem}.json"
    watermark_path = WATERMARK_DIR / f"{page_stem}.png"

    if color_path is None:
        raise FileNotFoundError(
            f"Could not find original color page {page_stem} in "
            f"{COLOR_PAGE_DIR.resolve()}"
        )
    if not json_path.exists():
        raise FileNotFoundError(
            f"Could not find watermark metadata: {json_path.resolve()}"
        )
    if not watermark_path.exists():
        raise FileNotFoundError(
            f"Could not find watermarked page: {watermark_path.resolve()}"
        )

    return color_path, watermark_path, json_path


# ============================================================================
# REGISTRATION
# ============================================================================

def estimate_scan_to_watermark_transform(
    detected_markers,
    ignored_marker_ids,
    metadata,
    page_number,
    scan_name
):
    records = expected_marker_records(metadata)

    source_points = []
    target_points = []
    used_ids = []

    for marker_id, scan_corners in detected_markers.items():
        decoded_page, _ = decode_page_and_corner(marker_id)
        if decoded_page != page_number or marker_id not in records:
            continue

        target_corners = np.asarray(
            records[marker_id]["outer_black_square_corners_xy"],
            dtype=np.float32
        ).reshape(4, 2)

        source_points.append(scan_corners)
        target_points.append(target_corners)
        used_ids.append(marker_id)

    if len(used_ids) < MINIMUM_MARKERS_PER_SCAN:
        raise ValueError(
            f"{scan_name}: found only {len(used_ids)} usable markers for "
            f"page {page_number:03d}; minimum is "
            f"{MINIMUM_MARKERS_PER_SCAN}. Detected IDs: "
            f"{sorted(detected_markers.keys())}"
        )

    src = np.concatenate(source_points, axis=0).astype(np.float32)
    dst = np.concatenate(target_points, axis=0).astype(np.float32)

    if len(used_ids) == 1:
        H, inlier_mask = cv2.findHomography(src, dst, method=0)
    else:
        H, inlier_mask = cv2.findHomography(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=RANSAC_REPROJECTION_THRESHOLD
        )

    if H is None:
        raise RuntimeError(
            f"{scan_name}: could not estimate scan-to-page homography."
        )

    projected = cv2.perspectiveTransform(
        src.reshape(-1, 1, 2),
        H
    ).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst, axis=1)

    diagnostics = {
        "detected_marker_ids": sorted(detected_markers.keys()),
        "ignored_marker_ids": ignored_marker_ids,
        "used_marker_ids": sorted(used_ids),
        "number_of_markers_used": len(used_ids),
        "number_of_corner_correspondences": int(len(src)),
        "median_marker_corner_error_px": float(np.median(errors)),
        "maximum_marker_corner_error_px": float(np.max(errors)),
        "mean_marker_corner_error_px": float(np.mean(errors)),
        "ransac_inlier_count": (
            int(inlier_mask.sum()) if inlier_mask is not None else None
        ),
        "homography_scan_to_watermark": H.tolist(),
    }

    if len(used_ids) == 1:
        diagnostics["warning"] = (
            "Only one marker was used. Registration is possible, but "
            "multiple spatially separated markers provide a stronger "
            "check on page-wide geometry."
        )

    return H, diagnostics


# ============================================================================
# COLOR EXTRACTION & INDIVIDUAL COMPONENTS
# ============================================================================

def extract_chromatic_annotation_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.int16)
    brightness = hsv[:, :, 2].astype(np.int16)

    rgb16 = rgb.astype(np.int16)
    chroma = rgb16.max(axis=2) - rgb16.min(axis=2)

    mask = (
        (saturation >= MINIMUM_SATURATION)
        & (chroma >= MINIMUM_CHROMA)
        & (brightness >= MINIMUM_BRIGHTNESS)
    )
    return mask.astype(np.uint8) * 255


def clean_annotation_mask(mask):
    cleaned = mask.copy()

    if CLOSING_KERNEL_SIZE > 1:
        k = int(CLOSING_KERNEL_SIZE)
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        cleaned,
        connectivity=8
    )

    filtered = np.zeros_like(cleaned)
    kept_components = []

    for component_id in range(1, count):
        x, y, w, h, area = stats[component_id]

        if area < MINIMUM_COMPONENT_PIXELS:
            continue
        if w < MINIMUM_BBOX_WIDTH or h < MINIMUM_BBOX_HEIGHT:
            continue

        comp_mask = (labels == component_id).astype(np.uint8) * 255
        filtered[labels == component_id] = 255

        kept_components.append({
            "component_id": int(component_id),
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area_pixels": int(area),
            "centroid_x": float(centroids[component_id][0]),
            "centroid_y": float(centroids[component_id][1]),
            "mask": comp_mask,
        })

    return filtered, kept_components


def serialize_component(comp):
    return {k: v for k, v in comp.items() if k != "mask"}


def sort_components_reading_order(components, row_tolerance_px=READING_ORDER_ROW_TOLERANCE_PX):
    """
    Order components like reading: top bands first, bottom bands second;
    left-to-right within each band.
    """
    if not components:
        return []

    by_y = sorted(components, key=lambda c: (c["centroid_y"], c["y"], c["x"]))
    bands = []

    for comp in by_y:
        cy = comp["centroid_y"]
        placed = False
        for band in bands:
            band_mean_y = sum(item["centroid_y"] for item in band) / len(band)
            if abs(cy - band_mean_y) <= row_tolerance_px:
                band.append(comp)
                placed = True
                break
        if not placed:
            bands.append([comp])

    bands.sort(key=lambda band: sum(item["centroid_y"] for item in band) / len(band))

    ordered = []
    for band_idx, band in enumerate(bands, start=1):
        band.sort(key=lambda c: (c["centroid_x"], c["x"], c["y"]))
        for comp in band:
            comp_copy = dict(comp)
            comp_copy["reading_band"] = band_idx
            ordered.append(comp_copy)

    return ordered


# ============================================================================
# BOUNDING BOXES AND INDIVIDUAL CROPS
# ============================================================================

def make_bbox_preview(original_rgb, components):
    preview = original_rgb.copy()

    palette = [
        (255, 0, 0),
        (0, 180, 0),
        (0, 100, 255),
        (255, 140, 0),
        (180, 0, 255),
        (0, 200, 200),
    ]

    for index, comp in enumerate(components, start=1):
        x, y, w, h = comp["x"], comp["y"], comp["width"], comp["height"]
        color = palette[(index - 1) % len(palette)]

        cv2.rectangle(preview, (x, y), (x + w, y + h), color, 3)

        label = f"{index}"
        text_y = max(28, y - 8) if y > 35 else min(original_rgb.shape[0] - 8, y + 26)
        cv2.putText(
            preview,
            label,
            (x + (index % 3) * 14, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            color,
            2,
            cv2.LINE_AA
        )

    return preview


def save_plant_crops(original_rgb, components, page_number):
    crop_dir = DIR_CROPS / f"p{page_number:03d}"
    crop_dir.mkdir(parents=True, exist_ok=True)

    height, width = original_rgb.shape[:2]
    crop_records = []

    for index, comp in enumerate(components, start=1):
        x, y, w, h = comp["x"], comp["y"], comp["width"], comp["height"]

        x0 = max(0, x - CROP_PADDING)
        y0 = max(0, y - CROP_PADDING)
        x1 = min(width, x + w + CROP_PADDING)
        y1 = min(height, y + h + CROP_PADDING)

        crop = original_rgb[y0:y1, x0:x1]

        crop_name = f"p{page_number:03d}_plant_{index:03d}.png"
        crop_path = crop_dir / crop_name
        save_rgb(crop_path, crop)

        crop_records.append({
            "plant_index": index,
            "reading_band": comp.get("reading_band"),
            "source_scan_folder": comp.get("source_scan_folder"),
            "source_scan_filename": comp.get("source_scan_filename"),
            "source_component_id": comp.get("component_id"),
            "crop_filename": crop_name,
            "crop_path": str(crop_path),
            "original_color_bbox_xywh": [x, y, w, h],
            "crop_bounds_xyxy": [x0, y0, x1, y1],
            "padding_pixels": CROP_PADDING,
            "component_area_pixels": comp["area_pixels"],
        })

    return crop_records


# ============================================================================
# PER-SCAN PROCESSING
# ============================================================================

def process_one_scan(scan_path, source_label, detector, dictionary, parameters):
    print(f"\nProcessing scan [{source_label}]: {scan_path.name}")

    scan_rgb = load_color_image(scan_path)
    scan_height, scan_width = scan_rgb.shape[:2]

    detected_markers, ignored_marker_ids = detect_markers(
        scan_rgb,
        detector,
        dictionary,
        parameters
    )

    if ignored_marker_ids:
        print(f"  Ignored marker IDs: {ignored_marker_ids}")

    if not detected_markers:
        raise ValueError(f"No ArUco markers detected in {scan_path.name}.")

    decoded_pages = {
        decode_page_and_corner(marker_id)[0]
        for marker_id in detected_markers
    }

    if len(decoded_pages) != 1:
        raise ValueError(
            f"{scan_path.name} contains marker IDs from multiple pages: "
            f"{sorted(detected_markers.keys())}; decoded pages "
            f"{sorted(decoded_pages)}. This scan may contain multiple "
            "sheets or a false marker detection."
        )

    page_number = decoded_pages.pop()
    color_path, _, json_path = find_page_files(page_number)
    metadata = load_json(json_path)

    expected_page = int(metadata["page_number"])
    if expected_page != page_number:
        raise ValueError(
            f"Marker page {page_number} disagrees with JSON page "
            f"{expected_page} in {json_path}."
        )

    H, registration_diagnostics = estimate_scan_to_watermark_transform(
        detected_markers,
        ignored_marker_ids,
        metadata,
        page_number,
        scan_path.name
    )

    target_width = int(metadata["output_width_px"])
    target_height = int(metadata["output_height_px"])

    registered_rgb = cv2.warpPerspective(
        scan_rgb,
        H,
        (target_width, target_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    registered_mask = extract_chromatic_annotation_mask(registered_rgb)

    source_x, source_y = metadata["source_image_top_left_in_output_xy"]
    source_width = int(metadata["source_image_width_px"])
    source_height = int(metadata["source_image_height_px"])

    page_mask = registered_mask[
        source_y:source_y + source_height,
        source_x:source_x + source_width
    ].copy()

    page_mask_clean, kept_components = clean_annotation_mask(page_mask)

    original_rgb = load_color_image(color_path)
    if original_rgb.shape[:2] != (source_height, source_width):
        raise ValueError(
            f"Original color image dimensions {original_rgb.shape[1]}x"
            f"{original_rgb.shape[0]} disagree with JSON dimensions "
            f"{source_width}x{source_height} for page {page_number:03d}."
        )

    scan_stem = scan_path.stem
    diagnostic_dir = DIR_DIAGNOSTICS / f"p{page_number:03d}"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)

    marker_vis = cv2.cvtColor(scan_rgb, cv2.COLOR_RGB2BGR)
    marker_corners = [c.reshape(1, 4, 2) for c in detected_markers.values()]
    marker_ids = list(detected_markers.keys())

    if marker_corners:
        cv2.aruco.drawDetectedMarkers(
            marker_vis,
            marker_corners,
            np.asarray(marker_ids, dtype=np.int32).reshape(-1, 1)
        )

    cv2.imwrite(
        str(diagnostic_dir / f"{source_label}_{scan_stem}_detected_markers.png"),
        marker_vis
    )

    if SAVE_REGISTERED_SCANS:
        save_rgb(
            DIR_REGISTERED / f"p{page_number:03d}" / f"{source_label}_{scan_stem}.png",
            registered_rgb
        )

    if SAVE_INDIVIDUAL_MASKS:
        save_mask(
            DIR_INDIVIDUAL_MASKS / f"p{page_number:03d}" / f"{source_label}_{scan_stem}.png",
            page_mask
        )

    for comp in kept_components:
        comp["source_scan_folder"] = source_label
        comp["source_scan_filename"] = scan_path.name

    scan_record = {
        "source_folder": source_label,
        "scan_filename": scan_path.name,
        "scan_dimensions_px": [scan_width, scan_height],
        "decoded_page_number": page_number,
        "detected_marker_ids": sorted(detected_markers.keys()),
        "ignored_marker_ids": ignored_marker_ids,
        "registration": registration_diagnostics,
        "candidate_chromatic_pixels_in_source_region": int(
            np.count_nonzero(page_mask)
        ),
        "raw_chromatic_mask_pixels": int(np.count_nonzero(page_mask)),
        "individual_scan_component_count": len(kept_components),
        "retained_components": [serialize_component(c) for c in kept_components],
    }

    print(f"  Page identified from ArUcos: p{page_number:03d}")
    print(f"  Detected marker IDs: {sorted(detected_markers.keys())}")
    print(
        "  Marker corner error: "
        f"median={registration_diagnostics['median_marker_corner_error_px']:.2f} px; "
        f"max={registration_diagnostics['maximum_marker_corner_error_px']:.2f} px"
    )
    print(f"  Retained annotation components: {len(kept_components)}")

    return {
        "page_number": page_number,
        "source_folder": source_label,
        "scan_record": scan_record,
        "page_mask": page_mask,
        "kept_components": kept_components,
        "original_rgb": original_rgb,
        "metadata": metadata,
        "color_path": color_path,
    }


# ============================================================================
# COMBINE SCANS FOR EACH ORIGINAL PAGE (NO MERGING OF OVERLAPPING BOXES)
# ============================================================================

def combine_page_scans(page_number, page_results):
    source_folder = page_results[0]["source_folder"]
    print(
        f"\nCombining {len(page_results)} scan(s) for p{page_number:03d} "
        f""
    )

    first = page_results[0]
    original_rgb = first["original_rgb"]

    combined_mask = np.zeros(first["page_mask"].shape, dtype=np.uint8)
    individual_components = []

    for scan_idx, result in enumerate(page_results, start=1):
        if result["page_mask"].shape != combined_mask.shape:
            raise ValueError(
                f"Mask dimensions disagree among scans for page {page_number:03d}."
            )
        combined_mask = cv2.bitwise_or(combined_mask, result["page_mask"])

        for comp in result["kept_components"]:
            comp_copy = dict(comp)
            comp_copy["scan_index"] = scan_idx
            individual_components.append(comp_copy)

    combined_mask_clean, _ = clean_annotation_mask(combined_mask)
    ordered_components = sort_components_reading_order(individual_components)

    save_mask(
        DIR_COMBINED_MASKS / f"p{page_number:03d}.png",
        combined_mask_clean
    )

    overlay = original_rgb.copy()
    annotation_pixels = combined_mask_clean > 0
    overlay[annotation_pixels] = (
        0.65 * overlay[annotation_pixels]
        + 0.35 * np.array([255, 0, 0], dtype=np.float32)
    ).astype(np.uint8)
    save_rgb(DIR_OVERLAYS / f"p{page_number:03d}.png", overlay)

    preview = make_bbox_preview(original_rgb, ordered_components)
    save_rgb(DIR_PREVIEWS / f"p{page_number:03d}.png", preview)

    crop_records = save_plant_crops(original_rgb, ordered_components, page_number)

    page_record = {
        "page_number": page_number,
        "authoritative_scan_folder": source_folder,
        "original_color_filename": first["color_path"].name,
        "original_width_px": int(original_rgb.shape[1]),
        "original_height_px": int(original_rgb.shape[0]),
        "watermark_metadata": {
            "output_width_px": int(first["metadata"]["output_width_px"]),
            "output_height_px": int(first["metadata"]["output_height_px"]),
            "source_image_top_left_in_output_xy": first["metadata"]["source_image_top_left_in_output_xy"],
            "source_image_width_px": int(first["metadata"]["source_image_width_px"]),
            "source_image_height_px": int(first["metadata"]["source_image_height_px"]),
        },
        "number_of_scans_combined": len(page_results),
        "scan_filenames": [
            result["scan_record"]["scan_filename"]
            for result in page_results
        ],
        "scan_records": [result["scan_record"] for result in page_results],
        "color_extraction_parameters": {
            "ignored_marker_ids": sorted(IGNORED_MARKER_IDS),
            "minimum_saturation": MINIMUM_SATURATION,
            "minimum_chroma": MINIMUM_CHROMA,
            "minimum_brightness": MINIMUM_BRIGHTNESS,
            "closing_kernel_size": CLOSING_KERNEL_SIZE,
            "minimum_component_pixels": MINIMUM_COMPONENT_PIXELS,
            "minimum_bbox_width": MINIMUM_BBOX_WIDTH,
            "minimum_bbox_height": MINIMUM_BBOX_HEIGHT,
            "reading_order_row_tolerance_px": READING_ORDER_ROW_TOLERANCE_PX,
            "crop_padding": CROP_PADDING,
        },
        "combined_union_annotation_pixels": int(
            np.count_nonzero(combined_mask_clean)
        ),
        "number_of_individual_plants": len(ordered_components),
        "components": [serialize_component(c) for c in ordered_components],
        "crops": crop_records,
        "outputs": {
            "combined_mask": str(DIR_COMBINED_MASKS / f"p{page_number:03d}.png"),
            "overlay": str(DIR_OVERLAYS / f"p{page_number:03d}.png"),
            "bbox_preview": str(DIR_PREVIEWS / f"p{page_number:03d}.png"),
        }
    }

    metadata_path = DIR_METADATA / f"p{page_number:03d}.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(page_record, f, indent=2)

    print(f"  Individual plant boxes (unmerged): {len(ordered_components)}")
    print(f"  Combined union mask: {DIR_COMBINED_MASKS / f'p{page_number:03d}.png'}")
    print(f"  Preview:             {DIR_PREVIEWS / f'p{page_number:03d}.png'}")
    print(f"  Crops saved:         {len(crop_records)}")
    print(f"  Metadata:            {metadata_path}")

    return len(ordered_components)


# ============================================================================
# SCAN DISCOVERY & MAIN
# ============================================================================

def list_scan_files(folder):
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "OpenCV ArUco module unavailable. Install opencv-contrib-python."
        )

    if not SCAN_DIR.exists():
        raise FileNotFoundError(f"Scan folder not found: {SCAN_DIR.resolve()}")

    for required in [COLOR_PAGE_DIR, WATERMARK_DIR]:
        if not required.exists():
            raise FileNotFoundError(
                f"Required folder not found: {required.resolve()}"
            )

    make_output_directories()

    corrected_files = list_scan_files(CORRECTED_SCAN_DIR)
    primary_files = list_scan_files(SCAN_DIR)

    if not corrected_files and not primary_files:
        raise FileNotFoundError(
            f"No supported image files found in {CORRECTED_SCAN_DIR.resolve()} "
            f"or {SCAN_DIR.resolve()}"
        )

    detector, dictionary, parameters = get_aruco_detector()

    print("=" * 72)
    print("REGISTERING AND COMBINING PLANT ANNOTATION SCANS")
    print("=" * 72)
    print(f"Corrected scans found: {len(corrected_files)} ({CORRECTED_SCAN_DIR})")
    print(f"Primary scans found:   {len(primary_files)} ({SCAN_DIR})")
    print(f"Ignored ArUco IDs:     {sorted(IGNORED_MARKER_IDS)}")
    print(f"Output root:           {OUTPUT_ROOT}")

    corrected_by_page = defaultdict(list)
    primary_by_page = defaultdict(list)
    failures = []

    # 1. Process corrected_plant_traces first.
    for scan_path in corrected_files:
        try:
            result = process_one_scan(
                scan_path,
                "corrected_plant_traces",
                detector,
                dictionary,
                parameters
            )
            corrected_by_page[result["page_number"]].append(result)
        except Exception as exc:
            failures.append({
                "source_folder": "corrected_plant_traces",
                "scan_filename": scan_path.name,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
            print(f"\n  ERROR processing {scan_path.name}: {exc}")
            print("  This scan will be skipped; processing will continue.")

    # 2. Process plant_traces, ignoring any page already detected in corrected_plant_traces.
    overridden_pages = sorted(corrected_by_page.keys())
    overridden_scans = []

    for scan_path in primary_files:
        try:
            result = process_one_scan(
                scan_path,
                "plant_traces",
                detector,
                dictionary,
                parameters
            )
            page_num = result["page_number"]
            if page_num in corrected_by_page:
                overridden_scans.append({
                    "page_number": page_num,
                    "scan_filename": scan_path.name,
                    "reason": "Superseded by corrected_plant_traces",
                })
                print(
                    f"  OVERRIDDEN: ignoring {scan_path.name} for p{page_num:03d} "
                    f"(using corrected_plant_traces)."
                )
                continue

            primary_by_page[page_num].append(result)
        except Exception as exc:
            failures.append({
                "source_folder": "plant_traces",
                "scan_filename": scan_path.name,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
            print(f"\n  ERROR processing {scan_path.name}: {exc}")
            print("  This scan will be skipped; processing will continue.")

    # Merge authoritative per-page results.
    results_by_page = {}
    for page_num, results in corrected_by_page.items():
        results_by_page[page_num] = results
    for page_num, results in primary_by_page.items():
        results_by_page[page_num] = results

    total_individual_plants = 0
    page_plant_counts = {}

    for page_number in sorted(results_by_page):
        try:
            count = combine_page_scans(page_number, results_by_page[page_number])
            page_plant_counts[f"p{page_number:03d}"] = count
            total_individual_plants += count
        except Exception as exc:
            failures.append({
                "page_number": page_number,
                "error_during_combination": str(exc),
                "traceback": traceback.format_exc(),
            })
            print(f"ERROR combining scans for p{page_number:03d}: {exc}")

    summary = {
        "corrected_scans_found": len(corrected_files),
        "primary_scans_found": len(primary_files),
        "number_of_scans_successfully_registered": sum(
            len(v) for v in results_by_page.values()
        ),
        "number_of_scans_overridden_from_primary": len(overridden_scans),
        "overridden_pages": [f"p{p:03d}" for p in overridden_pages],
        "overridden_scans": overridden_scans,
        "number_of_scans_failed": len([
            item for item in failures if "scan_filename" in item
        ]),
        "number_of_original_pages_identified": len(results_by_page),
        "page_source_folders": {
            f"p{page:03d}": results[0]["source_folder"]
            for page, results in sorted(results_by_page.items())
        },
        "scans_per_page": {
            f"p{page:03d}": len(results)
            for page, results in sorted(results_by_page.items())
        },
        "plants_per_page": page_plant_counts,
        "total_individual_plants_detected": total_individual_plants,
        "failures": failures,
        "configuration": {
            "ignored_marker_ids": sorted(IGNORED_MARKER_IDS),
            "minimum_markers_per_scan": MINIMUM_MARKERS_PER_SCAN,
            "ransac_reprojection_threshold": RANSAC_REPROJECTION_THRESHOLD,
            "minimum_saturation": MINIMUM_SATURATION,
            "minimum_chroma": MINIMUM_CHROMA,
            "minimum_brightness": MINIMUM_BRIGHTNESS,
            "closing_kernel_size": CLOSING_KERNEL_SIZE,
            "minimum_component_pixels": MINIMUM_COMPONENT_PIXELS,
            "minimum_bbox_width": MINIMUM_BBOX_WIDTH,
            "minimum_bbox_height": MINIMUM_BBOX_HEIGHT,
            "reading_order_row_tolerance_px": READING_ORDER_ROW_TOLERANCE_PX,
            "crop_padding": CROP_PADDING,
        }
    }

    summary_path = OUTPUT_ROOT / "run_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("PROCESSING COMPLETE")
    print("=" * 72)
    print(f"Corrected scans found:   {len(corrected_files)}")
    print(f"Primary scans found:     {len(primary_files)}")
    print(
        "Scans registered:        "
        f"{summary['number_of_scans_successfully_registered']}"
    )
    print(f"Scans overridden:        {len(overridden_scans)}")
    print(f"Scans failed:            {summary['number_of_scans_failed']}")
    print(
        "Original pages found:    "
        f"{summary['number_of_original_pages_identified']}"
    )
    print(f"Total individual plants detected: {total_individual_plants}")
    print(f"Run summary:             {summary_path}")


if __name__ == "__main__":
    main()
