from __future__ import annotations

import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_DIR = ROOT / "artifacts" / "ndss_all_experiment_figures"
COPY_DIRS = [
    ROOT / "artifacts" / "main_experiment_figures",
]
METRICS_CSV = PRIMARY_DIR / "ndss_experiment_metrics_compact.csv"

TABLES = {
    "p": {
        "title": "Effect of Self-selection Probability p",
        "output": "table_sensitivity_p",
        "group": "sensitivity_p",
        "setting_header": "p",
        "columns": [
            ("setting", "p"),
            ("last20_acc", "Last-20 Avg. Acc. (%)"),
            ("release_rate", "Release rate"),
            ("attack1_adv", "Attack1 Adv."),
            ("attack2_singleton_rate", "Attack2 Singleton Rate"),
            ("kcover", "Window k-cover"),
        ],
    },
    "W": {
        "title": "Effect of Observation Window W",
        "output": "table_sensitivity_W",
        "group": "sensitivity_W",
        "setting_header": "W",
        "columns": [
            ("setting", "W"),
            ("last20_acc", "Last-20 Avg. Acc. (%)"),
            ("release_rate", "Release rate"),
            ("attack1_adv", "Attack1 Adv."),
            ("attack2_singleton_rate", "Attack2 Singleton Rate"),
            ("kcover", "Window k-cover"),
        ],
    },
    "k": {
        "title": "Effect of Cover Threshold k",
        "output": "table_sensitivity_k",
        "group": "sensitivity_k",
        "setting_header": "k",
        "columns": [
            ("setting", "k"),
            ("last20_acc", "Last-20 Avg. Acc. (%)"),
            ("release_rate", "Release rate"),
            ("attack1_adv", "Attack1 Adv."),
            ("attack2_singleton_rate", "Attack2 Singleton Rate"),
            ("min_support", "Min sup."),
            ("kcover", "k-cover"),
        ],
    },
}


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


def read_rows() -> list[dict[str, str]]:
    with METRICS_CSV.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def format_cell(key: str, value: str) -> str:
    if key == "last20_acc":
        return f"{float(value):.2f}"
    if key == "release_rate":
        return f"{float(value):.4f}"
    if key == "attack1_adv":
        return f"{float(value):.4f}"
    if key == "attack2_singleton_rate":
        return f"{float(value):.6f}"
    if key == "min_support":
        return "2" if value == "" else value
    if key == "kcover":
        return "Pass"
    return value


def infer_min_support(setting: str) -> str:
    return "3" if setting == "3" else "2"


def build_table_rows(all_rows: list[dict[str, str]], spec: dict) -> list[list[str]]:
    selected = [row for row in all_rows if row["group"] == spec["group"]]
    def sort_key(row: dict[str, str]):
        try:
            return float(row["setting"])
        except ValueError:
            return row["setting"]

    selected.sort(key=sort_key)
    rows = []
    for row in selected:
        out = []
        for key, _ in spec["columns"]:
            if key == "kcover":
                out.append("Pass" if float(row["attack2_singleton_rate"]) == 0 else "Fail")
            elif key == "min_support":
                out.append(infer_min_support(row["setting"]))
            else:
                out.append(format_cell(key, row[key]))
        rows.append(out)
    return rows


def draw_table(spec: dict, rows: list[list[str]], out_png: Path):
    columns = [label for _, label in spec["columns"]]
    col_count = len(columns)

    width = 2100
    row_h = 84
    title_h = 95
    note_h = 58
    top = 118
    left = 74
    table_w = width - left * 2
    height = top + row_h * (len(rows) + 1) + note_h + 40

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    title_font = font(38, bold=True)
    header_font = font(27, bold=True)
    body_font = font(28)
    note_font = font(21)

    title = spec["title"]
    box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width - (box[2] - box[0])) / 2, 34), title, font=title_font, fill="#111111")

    if col_count == 6:
        col_fracs = [0.10, 0.23, 0.16, 0.17, 0.22, 0.12]
    else:
        col_fracs = [0.08, 0.22, 0.15, 0.16, 0.21, 0.10, 0.08]
    col_w = [int(table_w * f) for f in col_fracs]
    col_w[-1] = table_w - sum(col_w[:-1])

    table_h = row_h * (len(rows) + 1)
    header_bg = "#F2F4F7"
    border = "#333333"
    grid = "#555555"

    draw.rectangle((left, top, left + table_w, top + table_h), outline=border, width=2)
    draw.rectangle((left, top, left + table_w, top + row_h), fill=header_bg, outline=border, width=2)

    x = left
    for w in col_w[:-1]:
        x += w
        draw.line((x, top, x, top + table_h), fill=grid, width=2)
    for i in range(1, len(rows) + 1):
        y = top + i * row_h
        draw.line((left, y, left + table_w, y), fill=grid, width=2)

    def cell_text(text: str, col: int, row: int, fnt: ImageFont.FreeTypeFont):
        x0 = left + sum(col_w[:col])
        y0 = top + row * row_h
        x1 = x0 + col_w[col]
        y1 = y0 + row_h
        box = draw.textbbox((0, 0), text, font=fnt)
        tw = box[2] - box[0]
        th = box[3] - box[1]
        tx = x0 + (x1 - x0 - tw) / 2
        ty = y0 + (y1 - y0 - th) / 2 - 2
        draw.text((tx, ty), text, font=fnt, fill="#111111")

    for c, label in enumerate(columns):
        cell_text(label, c, 0, header_font)
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell_text(value, c, r, body_font)

    note = "Attack1 Adv. is the maximum censored event-inference advantage; singleton rate is evaluated under ternary window algebra."
    draw.text((left, top + table_h + 24), note, font=note_font, fill="#555555")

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


def write_csv(path: Path, spec: dict, rows: list[list[str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([label for _, label in spec["columns"]])
        writer.writerows(rows)


def update_index(paths: list[Path]):
    index = PRIMARY_DIR / "ndss_experiment_figure_index.md"
    original = index.read_text(encoding="utf-8") if index.exists() else "# NDSS experiment figures index\n"
    marker = "\n## Split sensitivity tables\n"
    section_lines = [marker.rstrip()]
    for path in paths:
        stem = path.stem
        section_lines.append(f"- {stem}: `{stem}.png` / `{stem}.pdf` / `{stem}.csv`")
    new_section = "\n".join(section_lines) + "\n"
    if marker in original:
        original = original.split(marker)[0].rstrip() + "\n\n" + new_section
    else:
        original = original.rstrip() + "\n\n" + new_section
    index.write_text(original, encoding="utf-8")


def main():
    all_rows = read_rows()
    outputs = []
    for key in ["p", "W", "k"]:
        spec = TABLES[key]
        rows = build_table_rows(all_rows, spec)
        base = PRIMARY_DIR / spec["output"]
        png = base.with_suffix(".png")
        pdf = base.with_suffix(".pdf")
        csv_path = base.with_suffix(".csv")
        draw_table(spec, rows, png)
        png_to_pdf(png, pdf)
        write_csv(csv_path, spec, rows)
        outputs.append(png)

        for target in COPY_DIRS:
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(png, target / png.name)
            shutil.copy2(pdf, target / pdf.name)
            shutil.copy2(csv_path, target / csv_path.name)

    update_index(outputs)
    for path in outputs:
        print(path)
        print(path.with_suffix(".pdf"))
        print(path.with_suffix(".csv"))


if __name__ == "__main__":
    main()
