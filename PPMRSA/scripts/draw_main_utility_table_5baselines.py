from __future__ import annotations

import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIG_DIRS = [
    ROOT / "artifacts" / "ndss_all_experiment_figures",
    ROOT / "artifacts" / "main_experiment_figures",
]

ROWS = [
    ["FedPHE-adapted", "73.60", "84.09", "76.53", "0.6349"],
    ["Multi-RoundSecAgg-adapted", "77.45", "82.34", "80.02", "0.4365"],
    ["FedBiOT", "87.66", "88.88", "87.97", "--"],
    ["FedOT", "63.94", "64.19", "63.59", "--"],
    ["PP-MRSA (ours)", "76.92", "80.94", "78.61", "0.4260"],
]

HEADER = ["Method", "Final Acc. (%)", "Best Acc. (%)", "Last-20 Avg. Acc. (%)", "Release rate"]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_table(out_png: Path):
    width, height = 2100, 720
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    title_font = font(36, bold=True)
    header_font = font(28, bold=True)
    body_font = font(28)

    title = "Main Utility Comparison on MIVS"
    tb = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width - (tb[2] - tb[0])) / 2, 36), title, font=title_font, fill="#111111")

    left, top = 80, 110
    table_w = width - 160
    col_fracs = [0.32, 0.16, 0.16, 0.22, 0.14]
    col_w = [int(table_w * f) for f in col_fracs]
    col_w[-1] = table_w - sum(col_w[:-1])

    row_h = 82
    n_rows = len(ROWS) + 1
    table_h = row_h * n_rows

    # Outer border and header background.
    draw.rectangle((left, top, left + table_w, top + table_h), outline="#333333", width=2)
    draw.rectangle((left, top, left + table_w, top + row_h), fill="#F2F4F7", outline="#333333", width=2)

    # Grid.
    x = left
    for w in col_w[:-1]:
        x += w
        draw.line((x, top, x, top + table_h), fill="#555555", width=2)
    for i in range(1, n_rows):
        y = top + i * row_h
        draw.line((left, y, left + table_w, y), fill="#555555", width=2)

    def cell_text(text: str, col: int, row: int, fnt, bold: bool = False):
        x0 = left + sum(col_w[:col])
        y0 = top + row * row_h
        x1 = x0 + col_w[col]
        y1 = y0 + row_h
        box = draw.textbbox((0, 0), text, font=fnt)
        tw, th = box[2] - box[0], box[3] - box[1]
        if col == 0:
            tx = x0 + 22
        else:
            tx = x0 + (x1 - x0 - tw) / 2
        ty = y0 + (y1 - y0 - th) / 2 - 2
        draw.text((tx, ty), text, font=fnt, fill="#111111")

    for c, h in enumerate(HEADER):
        cell_text(h, c, 0, header_font)

    for r, row in enumerate(ROWS, start=1):
        for c, val in enumerate(row):
            fnt = body_font
            cell_text(val, c, r, fnt)

    note = "Release rate is not applicable to FedBiOT/FedOT because they do not use the proposed participation-release mechanism."
    note_font = font(20)
    draw.text((left, top + table_h + 28), note, font=note_font, fill="#555555")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", dpi=(300, 300))


def png_to_pdf(png_path: Path, pdf_path: Path):
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    img = Image.open(png_path)
    width_pt = img.width * 72 / 300
    height_pt = img.height * 72 / 300
    c = canvas.Canvas(str(pdf_path), pagesize=(width_pt, height_pt))
    c.drawImage(ImageReader(img), 0, 0, width=width_pt, height=height_pt)
    c.save()


def write_csv(out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(ROWS)


def main():
    primary = FIG_DIRS[0]
    png = primary / "table1_main_utility_comparison_5baselines.png"
    pdf = primary / "table1_main_utility_comparison_5baselines.pdf"
    csv_path = primary / "table1_main_utility_comparison_5baselines.csv"
    draw_table(png)
    png_to_pdf(png, pdf)
    write_csv(csv_path)

    # Keep generic names in sync with the complete 5-baseline version.
    shutil.copy2(png, primary / "table1_main_utility_comparison.png")
    shutil.copy2(pdf, primary / "table1_main_utility_comparison.pdf")
    shutil.copy2(csv_path, primary / "table1_main_utility_comparison.csv")

    for target in FIG_DIRS[1:]:
        target.mkdir(parents=True, exist_ok=True)
        for name in [
            "table1_main_utility_comparison_5baselines.png",
            "table1_main_utility_comparison_5baselines.pdf",
            "table1_main_utility_comparison_5baselines.csv",
            "table1_main_utility_comparison.png",
            "table1_main_utility_comparison.pdf",
            "table1_main_utility_comparison.csv",
        ]:
            shutil.copy2(primary / name, target / name)

    print(png)
    print(pdf)
    print(csv_path)


if __name__ == "__main__":
    main()
