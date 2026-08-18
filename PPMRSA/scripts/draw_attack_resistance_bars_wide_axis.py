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

METHODS = ["PP-MRSA", "MR-SecAgg", "FedPHE"]
ATTACK1 = [0.0779, 0.0285, 0.1176]
ATTACK2 = [0.0000, 0.007592, 0.0596]
COLORS = ["#0072B2", "#D55E00", "#009E73"]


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


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def draw_centered(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, fnt, fill="#111111"):
    w, h = text_size(draw, text, fnt)
    draw.text((x - w / 2, y - h / 2), text, font=fnt, fill=fill)


def draw_y_label(img: Image.Image, text: str, x: int, center_y: float, fnt: ImageFont.ImageFont):
    label = Image.new("RGBA", (390, 58), (255, 255, 255, 0))
    d = ImageDraw.Draw(label)
    d.text((0, 0), text, font=fnt, fill="#111111")
    label = label.rotate(90, expand=True)
    img.paste(label, (x, int(center_y - label.height / 2)), label)


def draw_panel(
    draw: ImageDraw.ImageDraw,
    img: Image.Image,
    left: int,
    top: int,
    width: int,
    height: int,
    ylabel: str,
    values: list[float],
    ymax: float,
    ticks: list[float],
    label_digits: int,
):
    tick_font = font(22)
    label_font = font(25, True)
    value_font = font(18)

    plot_left = left + 105
    plot_top = top + 28
    plot_right = left + width - 30
    plot_bottom = top + height - 85
    plot_w = plot_right - plot_left
    plot_h = plot_bottom - plot_top

    # grid and y ticks
    for t in ticks:
        y = plot_bottom - (t / ymax) * plot_h
        draw.line((plot_left, y, plot_right, y), fill="#E1E5EA", width=2)
        draw.text((plot_left - 72, y - 13), f"{t:.3f}" if ymax <= 0.2 else f"{t:.2f}", font=tick_font, fill="#333333")

    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill="#222222", width=4)
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill="#222222", width=4)

    bar_w = 90
    group_gap = plot_w / len(values)
    for i, (name, value, color) in enumerate(zip(METHODS, values, COLORS)):
        cx = plot_left + group_gap * (i + 0.5)
        bar_h = 0 if ymax == 0 else value / ymax * plot_h
        x0 = cx - bar_w / 2
        y0 = plot_bottom - bar_h
        x1 = cx + bar_w / 2
        y1 = plot_bottom
        draw.rectangle((x0, y0, x1, y1), fill=color, outline="#222222", width=2)
        draw_centered(draw, cx, plot_bottom + 34, name, tick_font)
        value_text = f"{value:.{label_digits}f}"
        draw_centered(draw, cx, y0 - 20 if bar_h > 22 else y0 - 24, value_text, value_font, "#333333")

    draw_y_label(img, ylabel, left + 2, (plot_top + plot_bottom) / 2, label_font)


def png_to_pdf(png_path: Path, pdf_path: Path):
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    img = Image.open(png_path)
    width_pt = img.width * 72 / 300
    height_pt = img.height * 72 / 300
    c = canvas.Canvas(str(pdf_path), pagesize=(width_pt, height_pt))
    c.drawImage(ImageReader(img), 0, 0, width=width_pt, height=height_pt)
    c.save()


def write_csv(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Attack1 Adv.", "Attack2 Singleton Rate"])
        for method, a1, a2 in zip(METHODS, ATTACK1, ATTACK2):
            writer.writerow([method, f"{a1:.4f}", f"{a2:.6f}"])


def draw_figure(out_png: Path):
    width, height = 1800, 650
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    draw_panel(
        draw,
        img,
        left=60,
        top=28,
        width=790,
        height=545,
        ylabel="Advantage over random",
        values=ATTACK1,
        ymax=0.30,
        ticks=[0.00, 0.075, 0.150, 0.225, 0.300],
        label_digits=4,
    )
    draw_panel(
        draw,
        img,
        left=935,
        top=28,
        width=790,
        height=545,
        ylabel="Singleton rate",
        values=ATTACK2,
        ymax=0.15,
        ticks=[0.00, 0.0375, 0.0750, 0.1125, 0.1500],
        label_digits=4,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", dpi=(300, 300))


def main():
    primary = FIG_DIRS[0]
    png = primary / "fig3_main_attack_resistance.png"
    pdf = primary / "fig3_main_attack_resistance.pdf"
    csv_path = primary / "fig3_main_attack_resistance.csv"
    draw_figure(png)
    png_to_pdf(png, pdf)
    write_csv(csv_path)

    for target in FIG_DIRS[1:]:
        target.mkdir(parents=True, exist_ok=True)
        for path in [png, pdf, csv_path]:
            shutil.copy2(path, target / path.name)

    print(png)
    print(pdf)
    print(csv_path)


if __name__ == "__main__":
    main()
