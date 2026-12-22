
#!/usr/bin/env python3
"""
Create grayscale, print-ready pages with four ArUco registration markers
and a human-readable filename in the added top margin.

Run from the project scripts directory:

    python 1b_generate_watermarked_pages.py

Inputs:
    ../outputs/color_pages/p001.png, p002.png, ...

Outputs:
    ../outputs/watermarked_pages/p001.png
    ../outputs/watermarked_pages/p001.json
    ...

The original color_pages files are never modified.

Marker IDs encode BOTH the source page number and marker position:

    marker_id = page_number * 4 + corner_index

Corner indices:
    0 = top-left
    1 = top-right
    2 = bottom-right
    3 = bottom-left

Example:
    p001.png -> marker IDs 4, 5, 6, 7

The page number can be recovered from any marker ID:

    page_number = marker_id // 4
    corner_index = marker_id % 4

The human-readable filename is placed in the top-center added margin,
between the two upper markers. It cannot overlap the original image
or any marker quiet zone.

Requires:
    pip install opencv-contrib-python pillow numpy
"""

from pathlib import Path
import json
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

INPUT_DIR = Path("../outputs/color_pages")
OUTPUT_DIR = Path("../outputs/watermarked_pages")

# White margin added around the original page image.
BORDER = 220

# ArUco marker dimensions in output-image pixels.
MARKER_SIZE = 150
MARKER_EDGE_MARGIN = 20

# White quiet zone around each marker.
MARKER_QUIET_ZONE = 18

# Minimum clearance between marker quiet zones and original image.
SOURCE_IMAGE_CLEARANCE = 14

# Filename label settings.
LABEL_FONT_SIZE = 38
LABEL_MIN_FONT_SIZE = 12
LABEL_TOP = 70
LABEL_HORIZONTAL_PADDING = 16

OUTPUT_DPI = 300

# Four marker IDs per page.
# DICT_4X4_1000 supports IDs 0 through 999.
ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_1000


# ---------------------------------------------------------------------
# ArUco utilities
# ---------------------------------------------------------------------

def get_aruco_dictionary():
    """Create the ArUco dictionary."""
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY)


def make_marker(dictionary, marker_id, size):
    """Render one ArUco marker across OpenCV API versions."""

    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(
            dictionary,
            marker_id,
            size
        )

    marker = np.zeros((size, size), dtype=np.uint8)

    cv2.aruco.drawMarker(
        dictionary,
        marker_id,
        size,
        marker,
        1
    )

    return marker


def parse_page_number(path):
    """
    Extract the numeric page identifier from filenames such as p001.png.
    """

    match = re.fullmatch(
        r"p(\d+)",
        path.stem,
        flags=re.IGNORECASE
    )

    if not match:
        raise ValueError(
            f"Expected a filename like p001.png, but found: {path.name}"
        )

    return int(match.group(1))


def marker_id_for(page_number, corner_index):

    marker_id = page_number * 4 + corner_index

    if not (0 <= marker_id < 1000):
        raise ValueError(
            f"Page {page_number:03d} produces marker ID {marker_id}. "
            "DICT_4X4_1000 supports IDs 0 through 999 "
            "(page numbers 1 through 249)."
        )

    return marker_id


# ---------------------------------------------------------------------
# Marker placement
# ---------------------------------------------------------------------

def paste_marker(canvas, dictionary, marker_id, x, y):
    """
    Paste an ArUco marker with its white quiet zone.

    x,y specify the top-left corner of the complete quiet-zone square.
    """

    total = MARKER_SIZE + 2 * MARKER_QUIET_ZONE

    marker = make_marker(
        dictionary,
        marker_id,
        MARKER_SIZE
    )

    tile = np.full(
        (total, total),
        255,
        dtype=np.uint8
    )

    tile[
        MARKER_QUIET_ZONE:MARKER_QUIET_ZONE + MARKER_SIZE,
        MARKER_QUIET_ZONE:MARKER_QUIET_ZONE + MARKER_SIZE
    ] = marker

    canvas[y:y + total, x:x + total] = tile

    # Outer black-square corners in output-image coordinates.
    corners = [
        [
            x + MARKER_QUIET_ZONE,
            y + MARKER_QUIET_ZONE
        ],
        [
            x + MARKER_QUIET_ZONE + MARKER_SIZE,
            y + MARKER_QUIET_ZONE
        ],
        [
            x + MARKER_QUIET_ZONE + MARKER_SIZE,
            y + MARKER_QUIET_ZONE + MARKER_SIZE
        ],
        [
            x + MARKER_QUIET_ZONE,
            y + MARKER_QUIET_ZONE + MARKER_SIZE
        ],
    ]

    return corners


# ---------------------------------------------------------------------
# Filename label
# ---------------------------------------------------------------------

def find_font(size):
    """
    Find a suitable TrueType font across common operating systems.
    """

    candidates = [
        "DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]

    for font_path in candidates:
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            continue

    return ImageFont.load_default()


def add_filename_label(canvas, filename, marker_positions,
                       canvas_width, source_top):
    """
    Add a centered filename in the top margin.

    The label is constrained to the horizontal space BETWEEN the
    two upper marker quiet zones.

    It is also constrained to remain completely above the original
    source image, with additional vertical clearance.
    """

    total = MARKER_SIZE + 2 * MARKER_QUIET_ZONE

    left_marker_x = marker_positions[0][0]
    right_marker_x = marker_positions[1][0]

    # Available horizontal space between the complete quiet-zone tiles.
    allowed_left = left_marker_x + total + LABEL_HORIZONTAL_PADDING
    allowed_right = right_marker_x - LABEL_HORIZONTAL_PADDING

    available_width = allowed_right - allowed_left

    if available_width <= 0:
        raise ValueError(
            "There is insufficient space between the upper markers "
            "for the filename label."
        )

    # The filename must remain entirely above the original image.
    maximum_label_bottom = source_top - SOURCE_IMAGE_CLEARANCE

    font = None
    text_bbox = None

    # Reduce font size if needed to fit the available space.
    for font_size in range(
        LABEL_FONT_SIZE,
        LABEL_MIN_FONT_SIZE - 1,
        -1
    ):

        candidate_font = find_font(font_size)

        draw_test = ImageDraw.Draw(
            Image.fromarray(canvas)
        )

        bbox = draw_test.textbbox(
            (0, 0),
            filename,
            font=candidate_font
        )

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        if (
            text_width <= available_width
            and LABEL_TOP + text_height <= maximum_label_bottom
        ):
            font = candidate_font
            text_bbox = bbox
            break

    if font is None:
        raise ValueError(
            f"Could not fit filename label {filename} safely "
            "between the markers and above the original image."
        )

    text_width = text_bbox[2] - text_bbox[0]

    # Center the actual glyph bounds in the available horizontal space.
    target_center_x = (allowed_left + allowed_right) / 2

    text_x = int(target_center_x - text_width / 2)

    # Account for font-specific glyph offsets.
    draw_x = text_x - text_bbox[0]
    draw_y = LABEL_TOP - text_bbox[1]

    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)

    draw.text(
        (draw_x, draw_y),
        filename,
        fill=0,
        font=font
    )

    return np.asarray(image, dtype=np.uint8), {
        "filename": filename,
        "font_size_px": getattr(font, "size", None),
        "text_bounds_xyxy": [
            text_x,
            LABEL_TOP,
            text_x + text_width,
            LABEL_TOP + (text_bbox[3] - text_bbox[1])
        ],
        "reserved_horizontal_region_px": [
            allowed_left,
            allowed_right
        ],
        "maximum_label_bottom_px": maximum_label_bottom
    }


# ---------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------

def main():

    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "OpenCV's ArUco module is unavailable. Install "
            "'opencv-contrib-python' rather than 'opencv-python'."
        )

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input folder not found: {INPUT_DIR.resolve()}\n"
            "Run this script from the project's ./scripts directory."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dictionary = get_aruco_dictionary()

    input_files = sorted(
        p for p in INPUT_DIR.glob("p*.png")
        if p.is_file()
    )

    if not input_files:
        raise FileNotFoundError(
            f"No p*.png files found in {INPUT_DIR.resolve()}"
        )

    total_marker_size = (
        MARKER_SIZE + 2 * MARKER_QUIET_ZONE
    )

    # Verify that markers fit entirely within the added margins.
    required_margin = (
        MARKER_EDGE_MARGIN
        + total_marker_size
        + SOURCE_IMAGE_CLEARANCE
    )

    if BORDER < required_margin:
        raise ValueError(
            f"BORDER={BORDER} is too small. "
            f"At least {required_margin} pixels are required."
        )

    print("Generating watermarked print pages")
    print(f"Input folder:  {INPUT_DIR}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Pages found:   {len(input_files)}")
    print()

    for input_path in input_files:

        page_number = parse_page_number(input_path)

        # -------------------------------------------------------------
        # Load source image and convert to grayscale.
        # -------------------------------------------------------------

        with Image.open(input_path) as im:
            gray = np.asarray(
                im.convert("L"),
                dtype=np.uint8
            )

        source_height, source_width = gray.shape

        # Create the enlarged white canvas.
        canvas_height = source_height + 2 * BORDER
        canvas_width = source_width + 2 * BORDER

        canvas = np.full(
            (canvas_height, canvas_width),
            255,
            dtype=np.uint8
        )

        # Preserve the complete source image, including its original
        # white border, at exactly its original pixel dimensions.
        canvas[
            BORDER:BORDER + source_height,
            BORDER:BORDER + source_width
        ] = gray

        # -------------------------------------------------------------
        # Place four ArUco markers.
        # -------------------------------------------------------------

        offset = MARKER_EDGE_MARGIN

        marker_positions = {
            0: (offset, offset),
            1: (
                canvas_width - offset - total_marker_size,
                offset
            ),
            2: (
                canvas_width - offset - total_marker_size,
                canvas_height - offset - total_marker_size
            ),
            3: (
                offset,
                canvas_height - offset - total_marker_size
            ),
        }

        # Explicitly verify all marker quiet zones are outside
        # the original source-image rectangle.
        source_left = BORDER
        source_top = BORDER
        source_right = BORDER + source_width
        source_bottom = BORDER + source_height

        marker_records = []

        for corner_index, corner_name in enumerate([
            "top_left",
            "top_right",
            "bottom_right",
            "bottom_left"
        ]):

            marker_id = marker_id_for(
                page_number,
                corner_index
            )

            x, y = marker_positions[corner_index]

            # Check complete marker tile, including quiet zone.
            marker_left = x
            marker_top = y
            marker_right = x + total_marker_size
            marker_bottom = y + total_marker_size

            overlaps_source = (
                marker_left < source_right
                and marker_right > source_left
                and marker_top < source_bottom
                and marker_bottom > source_top
            )

            if overlaps_source:
                raise RuntimeError(
                    f"Marker {marker_id} overlaps the original image!"
                )

            corners = paste_marker(
                canvas,
                dictionary,
                marker_id,
                x,
                y
            )

            marker_records.append({
                "marker_id": marker_id,
                "page_number": page_number,
                "corner_index": corner_index,
                "corner_name": corner_name,
                "outer_black_square_corners_xy": corners,
                "quiet_zone_top_left_xy": [x, y],
                "quiet_zone_size_px": total_marker_size,
                "source_image_overlap": False
            })

        # -------------------------------------------------------------
        # Add human-readable filename.
        # -------------------------------------------------------------

        canvas, label_metadata = add_filename_label(
            canvas,
            input_path.name,
            marker_positions,
            canvas_width,
            source_top=BORDER
        )

        # -------------------------------------------------------------
        # Save PNG.
        # -------------------------------------------------------------

        output_image_path = OUTPUT_DIR / input_path.name

        Image.fromarray(
            canvas,
            mode="L"
        ).save(
            output_image_path,
            format="PNG",
            dpi=(OUTPUT_DPI, OUTPUT_DPI),
            optimize=True
        )

        # -------------------------------------------------------------
        # Save metadata.
        # -------------------------------------------------------------

        metadata = {
            "source_filename": input_path.name,
            "page_number": page_number,
            "page_number_string": f"{page_number:03d}",

            "source_image_width_px": source_width,
            "source_image_height_px": source_height,
            "source_image_mode_for_printing": "grayscale",

            "output_filename": output_image_path.name,
            "output_width_px": canvas_width,
            "output_height_px": canvas_height,
            "output_dpi_metadata": OUTPUT_DPI,

            "source_image_top_left_in_output_xy": [
                BORDER,
                BORDER
            ],

            "source_image_bottom_right_exclusive_in_output_xy": [
                BORDER + source_width,
                BORDER + source_height
            ],

            "added_border_px": BORDER,

            "aruco_dictionary": "DICT_4X4_1000",

            "marker_id_encoding": (
                "marker_id = page_number * 4 + corner_index; "
                "page_number = marker_id // 4; "
                "corner_index = marker_id % 4"
            ),

            "markers": marker_records,

            "filename_label": label_metadata,

            "notes": [
                "Original source image, including its existing white "
                "border, is preserved at its original pixel dimensions.",

                "All four marker quiet zones are entirely outside "
                "the original source image.",

                "Filename label is in the added top margin, between "
                "the two upper marker quiet zones.",

                "Filename label does not overlap any marker quiet zone.",

                "Print with the entire page visible; do not crop "
                "off any marker.",

                "For red handwritten annotations, scan in color mode."
            ]
        }

        output_json_path = (
            OUTPUT_DIR / f"{input_path.stem}.json"
        )

        with open(
            output_json_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                metadata,
                f,
                indent=2
            )

        print(
            f"{input_path.name}: page {page_number:03d}; "
            f"markers {[m['marker_id'] for m in marker_records]}"
        )

        print(f"    image: {output_image_path}")
        print(f"    data:  {output_json_path}")
        print()

    print("All pages generated successfully.")
    print(
        "Print with all four markers visible; "
        "scan annotated sheets in COLOR mode."
    )


if __name__ == "__main__":
    main()

