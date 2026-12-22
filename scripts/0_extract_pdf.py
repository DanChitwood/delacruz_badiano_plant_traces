
from pathlib import Path
import fitz  # PyMuPDF

# --------------------------------------------------
# Paths (script runs from ./scripts/)
# --------------------------------------------------

PDF_PATH = Path("../data/original_download/Libellus_de_Medicinalibus_Indorum_Herbis.pdf")
OUTPUT_DIR = Path("../outputs/color_pages")

# --------------------------------------------------
# Settings
# --------------------------------------------------

DPI = 300

# --------------------------------------------------
# Create output directory
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Open PDF
# --------------------------------------------------

if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

pdf = fitz.open(PDF_PATH)

print(f"PDF: {PDF_PATH}")
print(f"Number of pages: {len(pdf)}")
print(f"Rendering resolution: {DPI} dpi")

# --------------------------------------------------
# Extract individual pages in color
# --------------------------------------------------

for i, page in enumerate(pdf):

    filename = f"p{i + 1:03d}.png"

    pix = page.get_pixmap(
        dpi=DPI,
        colorspace=fitz.csRGB,
        alpha=False
    )

    pix.save(OUTPUT_DIR / filename)

    print(f"Saved {filename} ({pix.width} x {pix.height})")

# --------------------------------------------------
# Finish
# --------------------------------------------------

pdf.close()

print("\nExtraction complete!")
print(f"Output directory: {OUTPUT_DIR}")

