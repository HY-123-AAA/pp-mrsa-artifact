from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIG_DIRS = [
    ROOT / "artifacts" / "ndss_all_experiment_figures",
    ROOT / "artifacts" / "main_experiment_figures",
]

METHODS = [
    ("PP-MRSA (ours)", "#0072B2", "solid"),
    ("Multi-RoundSecAgg-adapted", "#D55E00", "solid"),
    ("FedPHE-adapted", "#009E73", "solid"),
    ("FedBiOT", "#CC79A7", "dash"),
    ("FedOT", "#666666", "dot"),
]

RELEASE_RATES = {
    "PP-MRSA (ours)": "0.4260",
    "Multi-RoundSecAgg-adapted": "0.4365",
    "FedPHE-adapted": "0.6349",
    "FedBiOT": "--",
    "FedOT": "--",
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


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fnt, fill="#111111"):
    w, h = text_size(draw, text, fnt)
    draw.text((xy[0] - w / 2, xy[1] - h / 2), text, font=fnt, fill=fill)


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    fill: str,
    width: int,
    dash: tuple[int, int],
):
    if len(pts) < 2:
        return
    on_len, off_len = dash
    phase = 0.0
    drawing = True
    remaining = on_len
    for p0, p1 in zip(pts[:-1], pts[1:]):
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len == 0:
            continue
        pos = 0.0
        while pos < seg_len:
            step = min(remaining, seg_len - pos)
            a = pos / seg_len
            b = (pos + step) / seg_len
            xa, ya = x0 + dx * a, y0 + dy * a
            xb, yb = x0 + dx * b, y0 + dy * b
            if drawing:
                draw.line((xa, ya, xb, yb), fill=fill, width=width)
            pos += step
            remaining -= step
            if remaining <= 1e-6:
                drawing = not drawing
                remaining = on_len if drawing else off_len
                phase = 0.0
        phase += seg_len


def read_curves(csv_path: Path) -> dict[str, list[float]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    curves = {"round": [int(r["round"]) for r in rows]}
    for name, _, _ in METHODS:
        # Older generated CSVs used an "-adapted" suffix for these two labels.
        # Read either form, but write the clean paper-facing labels.
        old_name = f"{name}-adapted"
        source_name = name if name in rows[0] else old_name
        curves[name] = [float(r[source_name]) for r in rows]
    return curves


def write_summary(curves: dict[str, list[float]], out_csv: Path):
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "final_acc", "best_acc", "last20_mean_acc", "last20_std_acc", "release_rate"])
        for name, _, _ in METHODS:
            vals = curves[name]
            last20 = vals[-20:]
            mean = sum(last20) / len(last20)
            var = sum((v - mean) ** 2 for v in last20) / len(last20)
            writer.writerow([
                name,
                f"{vals[-1]:.4f}",
                f"{max(vals):.4f}",
                f"{mean:.4f}",
                f"{math.sqrt(var):.4f}",
                RELEASE_RATES[name],
            ])


def write_curves(curves: dict[str, list[float]], out_csv: Path):
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round"] + [name for name, _, _ in METHODS])
        for idx, round_id in enumerate(curves["round"]):
            writer.writerow([round_id] + [f"{curves[name][idx]:.4f}" for name, _, _ in METHODS])


def draw_figure(curves: dict[str, list[float]], out_png: Path):
    width, height = 2400, 1350
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    title_f = font(54, bold=True)
    axis_f = font(42, bold=True)
    tick_f = font(31)
    legend_f = font(32)

    left, right = 150, width - 90
    top, bottom = 280, height - 165
    plot_w, plot_h = right - left, bottom - top

    draw_centered(draw, (width // 2, 70), "Accuracy Comparison on MIVS", title_f)

    # Legend above the plot, kept out of the data area.
    legend_y = 150
    col_x = [340, 930, 1510]
    row_y = [legend_y, legend_y + 56]
    legend_items = [
        METHODS[0],
        METHODS[1],
        METHODS[2],
        METHODS[3],
        METHODS[4],
    ]
    for idx, (name, color, style) in enumerate(legend_items):
        x = col_x[idx % 3]
        y = row_y[idx // 3]
        line = [(x, y), (x + 85, y)]
        if style == "dash":
            draw_dashed_line(draw, line, color, 7, (20, 13))
        elif style == "dot":
            draw_dashed_line(draw, line, color, 7, (5, 12))
        else:
            draw.line(line, fill=color, width=7)
        draw.text((x + 105, y - 20), name, font=legend_f, fill="#111111")

    def sx(x: float) -> float:
        return left + (x - 1) / (120 - 1) * plot_w

    def sy(y: float) -> float:
        return bottom - y / 100 * plot_h

    # Grid and ticks.
    for yv in range(0, 101, 20):
        y = sy(yv)
        draw.line((left, y, right, y), fill="#DCE2E8", width=2)
        tw, th = text_size(draw, str(yv), tick_f)
        draw.text((left - tw - 22, y - th / 2), str(yv), font=tick_f, fill="#111111")
    for xv in [1, 20, 40, 60, 80, 100, 120]:
        x = sx(xv)
        draw.line((x, top, x, bottom), fill="#E7EBEF", width=2)
        tw, th = text_size(draw, str(xv), tick_f)
        draw.text((x - tw / 2, bottom + 28), str(xv), font=tick_f, fill="#111111")

    # Axes.
    draw.line((left, top, left, bottom), fill="#111111", width=5)
    draw.line((left, bottom, right, bottom), fill="#111111", width=5)

    rounds = curves["round"]
    for name, color, style in METHODS:
        pts = [(sx(r), sy(acc)) for r, acc in zip(rounds, curves[name])]
        if style == "dash":
            draw_dashed_line(draw, pts, color, 7, (22, 14))
        elif style == "dot":
            draw_dashed_line(draw, pts, color, 7, (6, 12))
        else:
            draw.line(pts, fill=color, width=7, joint="curve")

    draw_centered(draw, (width // 2, height - 55), "Communication round", axis_f)
    # Rotated y-axis label.
    y_label = Image.new("RGBA", (430, 80), (255, 255, 255, 0))
    y_draw = ImageDraw.Draw(y_label)
    y_draw.text((0, 10), "Accuracy (%)", font=axis_f, fill="#111111")
    y_label = y_label.rotate(90, expand=True)
    img.paste(y_label, (28, top + plot_h // 2 - y_label.height // 2), y_label)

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


def main():
    source = FIG_DIRS[0] / "main_accuracy_curves_5baselines.csv"
    curves = read_curves(source)

    primary_png = FIG_DIRS[0] / "fig1_main_accuracy_curve_5baselines.png"
    draw_figure(curves, primary_png)
    png_to_pdf(primary_png, FIG_DIRS[0] / "fig1_main_accuracy_curve_5baselines.pdf")
    write_summary(curves, FIG_DIRS[0] / "main_utility_summary_5baselines.csv")
    write_curves(curves, FIG_DIRS[0] / "main_accuracy_curves_5baselines.csv")

    # Keep the generic figure name in sync so an old 3-baseline figure is not reused.
    shutil.copy2(primary_png, FIG_DIRS[0] / "fig1_main_accuracy_curve.png")
    shutil.copy2(FIG_DIRS[0] / "fig1_main_accuracy_curve_5baselines.pdf", FIG_DIRS[0] / "fig1_main_accuracy_curve.pdf")
    shutil.copy2(FIG_DIRS[0] / "main_accuracy_curves_5baselines.csv", FIG_DIRS[0] / "main_accuracy_curves.csv")

    for target_dir in FIG_DIRS[1:]:
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in [
            "fig1_main_accuracy_curve_5baselines.png",
            "fig1_main_accuracy_curve_5baselines.pdf",
            "fig1_main_accuracy_curve.png",
            "fig1_main_accuracy_curve.pdf",
            "main_accuracy_curves_5baselines.csv",
            "main_accuracy_curves.csv",
            "main_utility_summary_5baselines.csv",
        ]:
            shutil.copy2(FIG_DIRS[0] / name, target_dir / name)

    print(primary_png)
    print(FIG_DIRS[0] / "fig1_main_accuracy_curve_5baselines.pdf")


if __name__ == "__main__":
    main()
