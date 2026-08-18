from __future__ import annotations

import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "artifacts" / "ndss_all_experiment_figures"
COPY_DIRS = [ROOT / "artifacts" / "main_experiment_figures"]
METRICS_CSV = PRIMARY / "ndss_experiment_metrics_compact.csv"

COLORS = {
    "acc": "#0072B2",
    "release": "#009E73",
    "a1": "#CC79A7",
    "grid": "#E3E6EA",
    "axis": "#222222",
    "text": "#111111",
    "muted": "#555555",
}

SPECS = [
    ("sensitivity_p", "p", "fig4a_sensitivity_p", "fig10_sensitivity_p_privacy_utility"),
    ("sensitivity_W", "W", "fig4b_sensitivity_W", "fig11_sensitivity_window"),
    ("sensitivity_k", "k", "fig4c_sensitivity_k", "fig12_sensitivity_k"),
]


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


def read_rows(group: str) -> list[dict[str, str]]:
    with METRICS_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["group"] == group]
    rows.sort(key=lambda r: float(r["setting"]))
    return rows


def nice_range(values: list[float], pad: float = 1.0) -> tuple[float, float]:
    lo = min(values) - pad
    hi = max(values) + pad
    if hi - lo < 4:
        mid = (lo + hi) / 2
        lo = mid - 2
        hi = mid + 2
    return round(lo, 1), round(hi, 1)


def png_to_pdf(png_path: Path, pdf_path: Path):
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    img = Image.open(png_path)
    width_pt = img.width * 72 / 300
    height_pt = img.height * 72 / 300
    c = canvas.Canvas(str(pdf_path), pagesize=(width_pt, height_pt))
    c.drawImage(ImageReader(img), 0, 0, width=width_pt, height=height_pt)
    c.save()


def draw_legend(draw: ImageDraw.ImageDraw, x: int, y: int):
    legend_font = font(24)
    items = [
        ("Last-20 Avg. Acc.", COLORS["acc"]),
        ("Release rate", COLORS["release"]),
        ("Attack1 Adv.", COLORS["a1"]),
    ]
    cursor = x
    for label, color in items:
        draw.line((cursor, y, cursor + 48, y), fill=color, width=6)
        draw.ellipse((cursor + 16, y - 8, cursor + 32, y + 8), fill=color, outline=color)
        draw.text((cursor + 62, y - 15), label, font=legend_font, fill=COLORS["text"])
        cursor += 62 + text_size(draw, label, legend_font)[0] + 54


def draw_chart(group: str, x_label: str, out_base: str) -> tuple[Path, Path]:
    rows = read_rows(group)
    x_values = [row["setting"] for row in rows]
    acc = [float(row["last20_acc"]) for row in rows]
    release = [float(row["release_rate"]) for row in rows]
    attack1 = [float(row["attack1_adv"]) for row in rows]

    width, height = 1800, 850
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    axis_label_font = font(28, True)
    tick_font = font(23)
    value_font = font(20)

    left, top = 140, 120
    right, bottom = 1580, 700
    plot_w = right - left
    plot_h = bottom - top

    acc_min, acc_max = nice_range(acc, pad=1.0)
    priv_min, priv_max = 0.0, 0.55
    acc_fmt = "{:.1f}" if acc_max - acc_min < 8 else "{:.0f}"

    draw_legend(draw, left + 380, 64)
    draw.text((left, top - 48), "Accuracy (%)", font=axis_label_font, fill=COLORS["acc"])
    draw.text((right - 210, top - 48), "Privacy metric", font=axis_label_font, fill=COLORS["muted"])

    for i in range(6):
        y = bottom - i * plot_h / 5
        draw.line((left, y, right, y), fill=COLORS["grid"], width=2)
        acc_val = acc_min + i * (acc_max - acc_min) / 5
        priv_val = priv_min + i * (priv_max - priv_min) / 5
        draw.text((left - 86, y - 14), acc_fmt.format(acc_val), font=tick_font, fill="#333333")
        draw.text((right + 18, y - 14), f"{priv_val:.2f}", font=tick_font, fill="#333333")

    draw.line((left, bottom, right, bottom), fill=COLORS["axis"], width=4)
    draw.line((left, top, left, bottom), fill=COLORS["axis"], width=4)
    draw.line((right, top, right, bottom), fill=COLORS["axis"], width=4)

    def x_pos(i: int) -> float:
        if len(x_values) == 1:
            return (left + right) / 2
        return left + i * plot_w / (len(x_values) - 1)

    def y_acc(v: float) -> float:
        return bottom - (v - acc_min) / (acc_max - acc_min) * plot_h

    def y_priv(v: float) -> float:
        return bottom - (v - priv_min) / (priv_max - priv_min) * plot_h

    def draw_series(values: list[float], y_fn, color: str, width_px: int):
        points = [(x_pos(i), y_fn(v)) for i, v in enumerate(values)]
        if len(points) > 1:
            draw.line(points, fill=color, width=width_px, joint="curve")
        for x, y in points:
            r = 9
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline="white", width=2)

    draw_series(acc, y_acc, COLORS["acc"], 6)
    draw_series(release, y_priv, COLORS["release"], 5)
    draw_series(attack1, y_priv, COLORS["a1"], 5)

    def label_x(x: float, i: int) -> float:
        if i == len(x_values) - 1:
            return x - 74
        return x + 14

    for i, label in enumerate(x_values):
        x = x_pos(i)
        draw_centered(draw, x, bottom + 44, label, tick_font)

        acc_tx = x - 34 if i == 0 else label_x(x, i)
        draw.text((acc_tx, y_acc(acc[i]) - 42), f"{acc[i]:.2f}", font=value_font, fill=COLORS["acc"])
        draw.text((label_x(x, i), y_priv(release[i]) - 18), f"{release[i]:.3f}", font=value_font, fill=COLORS["release"])
        draw.text((label_x(x, i), y_priv(attack1[i]) - 18), f"{attack1[i]:.3f}", font=value_font, fill=COLORS["a1"])

    draw_centered(draw, (left + right) / 2, bottom + 92, x_label, axis_label_font)

    out_png = PRIMARY / f"{out_base}.png"
    out_pdf = PRIMARY / f"{out_base}.pdf"
    img.save(out_png, "PNG", dpi=(300, 300))
    png_to_pdf(out_png, out_pdf)
    return out_png, out_pdf


def main():
    outputs: list[Path] = []
    for group, x_label, out_base, legacy_base in SPECS:
        png, pdf = draw_chart(group, x_label, out_base)
        outputs.extend([png, pdf])

        legacy_png = PRIMARY / f"{legacy_base}.png"
        legacy_pdf = PRIMARY / f"{legacy_base}.pdf"
        shutil.copy2(png, legacy_png)
        shutil.copy2(pdf, legacy_pdf)
        outputs.extend([legacy_png, legacy_pdf])

    for target in COPY_DIRS:
        target.mkdir(parents=True, exist_ok=True)
        for path in outputs:
            shutil.copy2(path, target / path.name)

    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
