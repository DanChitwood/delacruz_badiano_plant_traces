#!/usr/bin/env python3
"""
Flatten plant trace crops into a single directory and generate an
8.5 x 11 inch compact contact sheet (all_plants.png).

Run from the project scripts directory:

    python 3_flatten_and_montage_plants.py

Inputs:
    ../outputs/plant_traces/crops/<page>/<crop>.png

Outputs:
    ../outputs/plant_trace_crops/<crop>.png   (all crops, flat folder)
    ../outputs/all_plants.png                 (8.5 x 11 in compact montage)
"""

from pathlib import Path
import re
import shutil

from PIL import Image, ImageDraw, ImageOps


# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_CROPS_DIR = Path("../outputs/plant_traces/crops")
FLAT_CROPS_DIR = Path("../outputs/plant_trace_crops")
MONTAGE_OUTPUT_PATH = Path("../outputs/all_plants.png")

# 8.5 x 11 inches at 300 DPI (2550 x 3300 px)
PAGE_WIDTH_IN = 8.5
PAGE_HEIGHT_IN = 11.0
DPI = 300

PAGE_MARGIN_PX = 24
GAP_PX = 4
BACKGROUND_COLOR = (255, 255, 255)

# Optional thin border around each crop so tightly packed crops stay legible
DRAW_TILE_BORDER = False
BORDER_COLOR = (220, 220, 220)

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"
}


# ============================================================================
# HELPERS
# ============================================================================

def sort_key(path: Path):
    """
    Sort strictly by (page_number, plant_index) using the filename pattern
    p001_plant_001.png, falling back to natural numeric ordering if needed.
    """
    match = re.search(r"p(\d+)_plant_(\d+)", path.stem, re.IGNORECASE)
    if match:
        return (int(match.group(1)), int(match.group(2)), path.name.lower())

    numbers = [int(n) for n in re.findall(r"\d+", str(path))]
    return (*numbers, path.name.lower())


def collect_crops(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"Input crops folder not found: {root.resolve()}")

    files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort(key=sort_key)
    return files


def flatten_crops(crop_files, destination: Path):
    if destination.exists():
        # Remove only old images so repeated runs stay clean.
        for old in destination.iterdir():
            if old.is_file() and old.suffix.lower() in SUPPORTED_EXTENSIONS:
                old.unlink()
    else:
        destination.mkdir(parents=True, exist_ok=True)

    copied_paths = []
    for src in crop_files:
        dst = destination / src.name
        if dst.exists():
            # Safeguard in case two subfolders ever share an identical filename
            dst = destination / f"{src.parent.name}_{src.name}"
        shutil.copy2(src, dst)
        copied_paths.append(dst)

    return copied_paths


def pack_rows(aspect_ratios, row_height, max_width, gap):
    """
    Pack items sequentially into horizontal rows (left-to-right, top-to-bottom)
    at a uniform target row height while preserving each crop's aspect ratio.
    Returns (rows, total_height).
    """
    rows = []
    current_row = []
    current_x = 0

    for idx, ar in enumerate(aspect_ratios):
        w = max(1, int(round(row_height * ar)))
        # Clamp extremely wide images to max_width so a single crop never overflows.
        if w > max_width:
            w = max_width

        needed = w if not current_row else (gap + w)
        if current_row and (current_x + needed > max_width):
            rows.append(current_row)
            current_row = [(idx, w)]
            current_x = w
        else:
            current_row.append((idx, w))
            current_x += needed

    if current_row:
        rows.append(current_row)

    total_height = len(rows) * row_height + max(0, len(rows) - 1) * gap
    return rows, total_height


def find_max_row_height(aspect_ratios, usable_width, usable_height, gap):
    """
    Binary-search the largest uniform row height such that all crops pack
    sequentially into usable_width x usable_height.
    """
    lo = 1
    hi = usable_height
    best_h = 1
    best_rows = None

    while lo <= hi:
        mid = (lo + hi) // 2
        rows, total_h = pack_rows(aspect_ratios, mid, usable_width, gap)
        if total_h <= usable_height:
            best_h = mid
            best_rows = rows
            lo = mid + 1
        else:
            hi = mid - 1

    return best_h, best_rows


def build_montage(crop_paths, output_path: Path):
    canvas_w = int(round(PAGE_WIDTH_IN * DPI))
    canvas_h = int(round(PAGE_HEIGHT_IN * DPI))
    usable_w = canvas_w - 2 * PAGE_MARGIN_PX
    usable_h = canvas_h - 2 * PAGE_MARGIN_PX

    aspect_ratios = []
    for p in crop_paths:
        with Image.open(p) as im:
            w, h = im.size
            aspect_ratios.append(w / h if h > 0 else 1.0)

    row_height, rows = find_max_row_height(
        aspect_ratios, usable_w, usable_h, GAP_PX
    )

    # Center vertically if there is a small remainder at the bottom.
    total_content_h = len(rows) * row_height + max(0, len(rows) - 1) * GAP_PX
    y = PAGE_MARGIN_PX + (usable_h - total_content_h) // 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(canvas)

    for row in rows:
        x = PAGE_MARGIN_PX
        for idx, target_w in row:
            with Image.open(crop_paths[idx]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                # Scale strictly inside (target_w, row_height) keeping aspect ratio
                im.thumbnail((target_w, row_height), Image.Resampling.LANCZOS)
                paste_x = x + (target_w - im.width) // 2
                paste_y = y + (row_height - im.height) // 2
                canvas.paste(im, (paste_x, paste_y))

                if DRAW_TILE_BORDER:
                    draw.rectangle(
                        [paste_x, paste_y, paste_x + im.width - 1, paste_y + im.height - 1],
                        outline=BORDER_COLOR,
                        width=1
                    )
            x += target_w + GAP_PX
        y += row_height + GAP_PX

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(DPI, DPI))

    return canvas_w, canvas_h, row_height, len(rows)


# ============================================================================
# MAIN
# ============================================================================

def main():
    crop_files = collect_crops(INPUT_CROPS_DIR)
    if not crop_files:
        raise FileNotFoundError(
            f"No crop images found in {INPUT_CROPS_DIR.resolve()}"
        )

    print(f"Found {len(crop_files)} crop image(s) in {INPUT_CROPS_DIR}")

    copied_paths = flatten_crops(crop_files, FLAT_CROPS_DIR)
    print(f"Saved {len(copied_paths)} flat crop(s) to {FLAT_CROPS_DIR}")

    canvas_w, canvas_h, row_height, num_rows = build_montage(
        copied_paths, MONTAGE_OUTPUT_PATH
    )
    print(f"Saved montage to {MONTAGE_OUTPUT_PATH}")
    print(
        f"  Dimensions: {PAGE_WIDTH_IN} x {PAGE_HEIGHT_IN} in @ {DPI} DPI "
        f"({canvas_w} x {canvas_h} px)"
    )
    print(f"  Layout:     {num_rows} rows, {row_height} px row height")


if __name__ == "__main__":
    main()
