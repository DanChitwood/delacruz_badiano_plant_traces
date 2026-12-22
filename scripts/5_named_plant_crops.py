#!/usr/bin/env python3
"""
Copy flattened plant trace crops into a named directory using
gates_illustration_correspondence.csv, and generate an 8.5 x 11 inch
contact sheet (all_plants_named.png) with text-only titles above each crop.

Run from the project scripts directory:

    python 5_rename_and_montage_named_plants.py

Inputs:
    ../data/gates_illustration_correspondence.csv
    ../outputs/plant_trace_crops/<plant_trace_crops>

Outputs:
    ../outputs/named_plant_trace_crops/<illustration>_<name>.png
    ../outputs/all_plants_named.png
"""

from pathlib import Path
import csv
import math
import re
import shutil

from PIL import Image, ImageDraw, ImageFont, ImageOps


# ============================================================================
# CONFIGURATION
# ============================================================================

CORRESPONDENCE_CSV = Path("../data/gates_illustration_correspondence.csv")
SOURCE_CROPS_DIR = Path("../outputs/plant_trace_crops")
NAMED_CROPS_DIR = Path("../outputs/named_plant_trace_crops")
MONTAGE_OUTPUT_PATH = Path("../outputs/all_plants_named.png")

# 8.5 x 11 inches at 300 DPI (2550 x 3300 px)
PAGE_WIDTH_IN = 8.5
PAGE_HEIGHT_IN = 11.0
DPI = 300

PAGE_MARGIN_PX = 28
COL_GAP_PX = 8
ROW_GAP_PX = 10
LABEL_GAP_PX = 3
BACKGROUND_COLOR = (255, 255, 255)
TEXT_COLOR = (20, 20, 20)

# Preferred grid sizing (auto-adjusts columns if needed so all items fit)
TARGET_COLS = 6
MIN_FONT_SIZE = 15
MAX_FONT_SIZE = 24

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"
}


# ============================================================================
# HELPERS
# ============================================================================

def is_na(value: str) -> bool:
    if value is None:
        return True
    cleaned = value.strip()
    return cleaned == "" or cleaned.upper() == "NA"


def sanitize_filename_name(raw_name: str) -> str:
    # Replace spaces with underscores, then strip characters unsafe for filesystems.
    name = raw_name.strip().replace(" ", "_")
    name = re.sub(r"[\\/:\*\?\"<>|]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "unnamed"


def load_font(size: int):
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_candidates:
        p = Path(path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def fit_label_to_width(draw: ImageDraw.ImageDraw, text: str, max_width: int, base_size: int):
    size = min(MAX_FONT_SIZE, max(MIN_FONT_SIZE, base_size))
    font = load_font(size)
    w, h = text_size(draw, text, font)

    while size > MIN_FONT_SIZE and w > max_width:
        size -= 1
        font = load_font(size)
        w, h = text_size(draw, text, font)

    if w <= max_width:
        return text, font, w, h

    # Truncate with ellipsis if even minimum font size exceeds cell width.
    ellipsis = "..."
    trimmed = text
    while len(trimmed) > 1:
        trimmed = trimmed[:-1]
        candidate = trimmed + ellipsis
        cw, ch = text_size(draw, candidate, font)
        if cw <= max_width:
            return candidate, font, cw, ch

    return ellipsis, font, *text_size(draw, ellipsis, font)


def illustration_sort_key(illustration: str):
    match = re.fullmatch(r"p(\d+)[_-](\d+)", illustration.strip(), flags=re.IGNORECASE)
    if match:
        return (0, int(match.group(1)), int(match.group(2)), illustration.lower())
    nums = [int(n) for n in re.findall(r"\d+", illustration)]
    return (1, *nums, illustration.lower())


def resolve_source_crop(crop_filename: str) -> Path | None:
    direct = SOURCE_CROPS_DIR / crop_filename
    if direct.exists() and direct.is_file():
        return direct

    stem = Path(crop_filename).stem
    for ext in SUPPORTED_EXTENSIONS:
        candidate = SOURCE_CROPS_DIR / f"{stem}{ext}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


# ============================================================================
# MAIN
# ============================================================================

def main():
    if not CORRESPONDENCE_CSV.exists():
        raise FileNotFoundError(
            f"Correspondence CSV not found: {CORRESPONDENCE_CSV.resolve()}"
        )
    if not SOURCE_CROPS_DIR.exists():
        raise FileNotFoundError(
            f"Source crops folder not found: {SOURCE_CROPS_DIR.resolve()}"
        )

    records = []
    with open(CORRESPONDENCE_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = {"illustration", "official_name", "plant_trace_crops", "missing_names"}
        missing = required_cols - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Missing required column(s) in {CORRESPONDENCE_CSV}: {sorted(missing)}"
            )

        for row in reader:
            crop_name = (row.get("plant_trace_crops") or "").strip()
            illustration = (row.get("illustration") or "").strip()
            official_name = (row.get("official_name") or "").strip()
            missing_name = (row.get("missing_names") or "").strip()

            if is_na(crop_name):
                continue

            display_name = missing_name if is_na(official_name) else official_name
            file_name_part = sanitize_filename_name(display_name)
            ext = Path(crop_name).suffix.lower() or ".png"
            out_filename = f"{illustration}_{file_name_part}{ext}"

            records.append({
                "illustration": illustration,
                "display_name": display_name,
                "src_name": crop_name,
                "out_filename": out_filename,
            })

    if not records:
        raise ValueError("No rows with plant_trace_crops found in correspondence CSV.")

    # Clean output directory of prior image files before copying.
    NAMED_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    for old in NAMED_CROPS_DIR.iterdir():
        if old.is_file() and old.suffix.lower() in SUPPORTED_EXTENSIONS:
            old.unlink()

    copied_items = []
    missing_files = []

    for rec in records:
        src_path = resolve_source_crop(rec["src_name"])
        if src_path is None:
            missing_files.append(rec["src_name"])
            continue

        dst_path = NAMED_CROPS_DIR / rec["out_filename"]
        shutil.copy2(src_path, dst_path)
        copied_items.append({
            "illustration": rec["illustration"],
            "display_name": rec["display_name"],
            "dst_path": dst_path,
        })

    copied_items.sort(key=lambda item: illustration_sort_key(item["illustration"]))

    if not copied_items:
        raise RuntimeError("No crop files were copied; check paths and filenames.")

    # Build 8.5 x 11 inch montage with text-only title above each crop.
    canvas_w = int(round(PAGE_WIDTH_IN * DPI))
    canvas_h = int(round(PAGE_HEIGHT_IN * DPI))
    usable_w = canvas_w - 2 * PAGE_MARGIN_PX
    usable_h = canvas_h - 2 * PAGE_MARGIN_PX

    n = len(copied_items)
    cols = max(1, min(TARGET_COLS, n))
    rows = math.ceil(n / cols)

    # Choose the largest column count that keeps cell aspect ratios balanced
    # and still fits vertically on 8.5 x 11.
    best_layout = None
    for c in range(cols, max(cols, int(math.sqrt(n * 2)) + 2)):
        r = math.ceil(n / c)
        cell_w = (usable_w - (c - 1) * COL_GAP_PX) / c
        cell_h = (usable_h - (r - 1) * ROW_GAP_PX) / r
        if cell_w <= 20 or cell_h <= 30:
            continue
        score = min(cell_w, cell_h)
        if best_layout is None or score > best_layout[0]:
            best_layout = (score, c, r, cell_w, cell_h)

    if best_layout is not None:
        _, cols, rows, cell_w_f, cell_h_f = best_layout
    else:
        cell_w_f = (usable_w - (cols - 1) * COL_GAP_PX) / cols
        cell_h_f = (usable_h - (rows - 1) * ROW_GAP_PX) / rows

    cell_w = max(1, int(cell_w_f))
    cell_h = max(1, int(cell_h_f))

    canvas = Image.new("RGB", (canvas_w, canvas_h), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(canvas)

    base_font_size = max(MIN_FONT_SIZE, min(MAX_FONT_SIZE, int(cell_w * 0.055)))

    for idx, item in enumerate(copied_items):
        r_idx = idx // cols
        c_idx = idx % cols

        cell_x = PAGE_MARGIN_PX + c_idx * (cell_w + COL_GAP_PX)
        cell_y = PAGE_MARGIN_PX + r_idx * (cell_h + ROW_GAP_PX)

        label_text, font, tw, th = fit_label_to_width(
            draw, item["display_name"], cell_w, base_font_size
        )
        label_x = cell_x + (cell_w - tw) // 2
        label_y = cell_y
        draw.text((label_x, label_y), label_text, fill=TEXT_COLOR, font=font)

        img_area_y = cell_y + th + LABEL_GAP_PX
        img_area_h = max(1, (cell_y + cell_h) - img_area_y)

        with Image.open(item["dst_path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((cell_w, img_area_h), Image.Resampling.LANCZOS)
            paste_x = cell_x + (cell_w - im.width) // 2
            paste_y = img_area_y + (img_area_h - im.height) // 2
            canvas.paste(im, (paste_x, paste_y))

    MONTAGE_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(MONTAGE_OUTPUT_PATH, dpi=(DPI, DPI))

    print(f"Rows in CSV:             {len(records)}")
    print(f"Copied named crops:      {len(copied_items)} -> {NAMED_CROPS_DIR}")
    print(f"Missing source crops:    {len(missing_files)}")
    if missing_files:
        for name in missing_files[:20]:
            print(f"  MISSING: {name}")
        if len(missing_files) > 20:
            print(f"  ... and {len(missing_files) - 20} more")
    print(f"Saved montage:           {MONTAGE_OUTPUT_PATH} ({cols} cols x {rows} rows)")


if __name__ == "__main__":
    main()
